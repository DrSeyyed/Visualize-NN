"""Independent diffusion math, deterministic streams, replay and corruption checks.

Cache tests skip until the one final run exists; tests never train that run.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import inspect
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import diffusion as d


class MathAndModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def setUp(self):
        self.model = d._new_model()
        self.x0 = torch.linspace(-1,1,4*784).reshape(4,1,28,28)
        self.t = torch.tensor([0,35,128,199])
        self.noise = torch.randn(self.x0.shape, generator=torch.Generator().manual_seed(81))

    def test_schedule_matches_scalar_cosine_formula_and_clipping(self):
        ideal = [math.cos((k/200+.008)/1.008*math.pi/2)**2 for k in range(201)]
        betas = [min(1-ideal[k+1]/ideal[k],.999) for k in range(200)]
        running, cumulative = 1., []
        for beta in betas:
            running *= 1-beta
            cumulative.append(running)
        torch.testing.assert_close(d.SCHEDULE.betas, torch.tensor(betas),atol=0,rtol=0)
        torch.testing.assert_close(d.SCHEDULE.alpha_bar, torch.tensor(cumulative),atol=0,rtol=0)
        self.assertTrue(bool((d.SCHEDULE.alpha_bar.diff()<0).all()))
        self.assertGreater(d.SCHEDULE.alpha_bar[-1].item(),0)
        self.assertAlmostEqual(d.SCHEDULE.betas[-1].item(),.999,places=7)
        self.assertLess(d.SCHEDULE.alpha_bar[0].item(),1)

    def test_q_sample_independent_equation_and_inverse_edges(self):
        actual = d.q_sample(self.x0,self.t,self.noise)
        alpha = d.SCHEDULE.alpha_bar[self.t][:,None,None,None]
        expected = self.x0*torch.sqrt(alpha)+self.noise*torch.sqrt(1-alpha)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        restored=d.predict_x0(actual,self.t,self.noise,clip=False)
        torch.testing.assert_close(restored,self.x0,atol=.0006,rtol=.001)
        clipped=d.predict_x0(torch.full_like(self.x0,9),self.t,torch.zeros_like(self.noise))
        self.assertTrue(torch.equal(clipped,torch.ones_like(clipped)))
        self.assertGreater(actual.abs().max().item(),1)

    def test_parameter_count_shapes_stages_and_unbounded_output(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),54_753)
        f=self.model.forward_features(self.x0,self.t)
        self.assertEqual(list(f),['input','time_embedding','encoder','down','mid_base','mid_branch1',
                                 'mid_residual1','mid_branch2','mid','up','merged','v_pred','noise_pred'])
        self.assertEqual([tuple(v.shape) for v in f.values()],[(4,1,28,28),(4,32),(4,16,28,28),
            (4,32,14,14),(4,32,14,14),(4,32,14,14),(4,32,14,14),(4,32,14,14),
            (4,32,14,14),(4,16,28,28),(4,16,28,28),(4,1,28,28),(4,1,28,28)])
        freq=torch.tensor([math.exp(-math.log(10000)*i/7) for i in range(8)])
        angles=self.t.float()[:,None]*freq
        embedding=self.model.time_mlp(torch.cat((angles.sin(),angles.cos()),1))
        torch.testing.assert_close(f['time_embedding'],embedding)
        expected=F.silu(self.model.norm_encoder(self.model.in_conv(self.x0))+
                        self.model.time_encoder(embedding)[:,:,None,None])
        torch.testing.assert_close(f['encoder'],expected)
        torch.testing.assert_close(f['mid_residual1'],f['mid_base']+f['mid_branch1'],atol=0,rtol=0)
        torch.testing.assert_close(f['mid'],f['mid_residual1']+f['mid_branch2'],atol=0,rtol=0)
        merged=self.model.merge(torch.cat((f['up'],f['encoder']),1))
        torch.testing.assert_close(f['merged'],F.silu(self.model.norm_merged(merged)+
            self.model.time_merged(embedding)[:,:,None,None]))
        torch.testing.assert_close(f['v_pred'],self.model.out_conv(f['merged']))
        a=d.SCHEDULE.alpha_bar[self.t][:,None,None,None]
        torch.testing.assert_close(f['noise_pred'],(1-a).sqrt()*self.x0+a.sqrt()*f['v_pred'],atol=0,rtol=0)
        self.assertFalse(any(isinstance(m,(nn.Dropout,nn.BatchNorm2d)) for m in self.model.modules()))
        self.assertEqual(self.model.up.weight.shape,(32,16,4,4))
        with torch.no_grad():
            self.model.out_conv.weight.zero_()
            self.model.out_conv.bias.fill_(3.)
        torch.testing.assert_close(self.model(self.x0,self.t),(1-a).sqrt()*self.x0+3*a.sqrt(),atol=0,rtol=0)
        self.assertGreater(self.model(self.x0,self.t).max().item(),1)

    def test_model_rng_seed_and_independent_clones(self):
        rng=torch.random.get_rng_state().clone()
        other=d._new_model()
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        state=d.clone_state(self.model)
        self.assertTrue(all(torch.equal(v,other.state_dict()[k]) for k,v in state.items()))
        with torch.no_grad():
            self.model.in_conv.bias.add_(1)
        self.assertFalse(torch.equal(state['in_conv.bias'],self.model.in_conv.bias))
        second=d.clone_state(other)
        self.assertNotEqual(state['in_conv.bias'].untyped_storage().data_ptr(),
                            second['in_conv.bias'].untyped_storage().data_ptr())

    def test_invalid_inputs_timesteps_and_sampler_steps(self):
        for bad in (torch.zeros(1,784),torch.zeros(0,1,28,28),torch.zeros(1,1,28,28,dtype=torch.float64),
                    torch.full((1,1,28,28),float('nan'))):
            with self.assertRaises(ValueError): self.model(bad,torch.zeros(1,dtype=torch.long))
        for bad in (torch.tensor([-1,0,0,0]),torch.tensor([200,0,0,0]),self.t.float(),self.t[:2],self.t[:,None]):
            with self.assertRaises(ValueError): self.model(self.x0,bad)
        for steps in (0,1,201,2.5,True):
            with self.assertRaises(ValueError): d.ddim_sample(self.model,self.noise,steps)
        with self.assertRaises(ValueError): d.q_sample(self.x0,self.t,self.noise[:2])
        with self.assertRaises(ValueError): d.predict_x0(self.x0,self.t,self.noise[:2])

    def test_training_v_target_uniform_timesteps_and_all_gradients(self):
        self.assertEqual(list(inspect.signature(d.train_batch).parameters),['model','optimizer','clean','generator'])
        clean=(self.x0+1)/2
        before=clean.clone()
        generator=torch.Generator().manual_seed(43)
        independent=torch.Generator().manual_seed(43)
        t=torch.randint(0,200,(4,),generator=independent)
        noise=torch.randn(clean.shape,generator=independent)
        expected_x=d.q_sample(2*clean-1,t,noise)
        alpha=d.SCHEDULE.alpha_bar[t][:,None,None,None]
        v_target=alpha.sqrt()*noise-(1-alpha).sqrt()*(2*clean-1)
        expected_loss=F.mse_loss(self.model.forward_features(expected_x,t)['v_pred'],v_target).item()
        seen=[]
        original_features=self.model.forward_features
        def observe(x,ts):
            seen.append((x,ts))
            return original_features(x,ts)
        rng=torch.random.get_rng_state().clone()
        optimizer=torch.optim.Adam(self.model.parameters(),lr=.001)
        with patch.object(self.model,'forward_features',side_effect=observe):
            actual=d.train_batch(self.model,optimizer,clean,generator)
        self.assertEqual(actual,expected_loss)
        torch.testing.assert_close(seen[0][0],expected_x,atol=0,rtol=0)
        self.assertTrue(torch.equal(seen[0][1],t))
        self.assertTrue(torch.equal(clean,before))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(generator.get_state(),independent.get_state()))
        for name,p in self.model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(bool(torch.isfinite(p.grad).all()),name)
            self.assertGreater(p.grad.abs().sum().item(),0,name)

    def test_evaluation_is_epsilon_mse_no_rng_mutation_and_restores_mode(self):
        clean=(self.x0+1)/2
        before=d.clone_state(self.model)
        rng=torch.random.get_rng_state().clone()
        expected=F.mse_loss(self.model(d.q_sample(self.x0,self.t,self.noise),self.t),self.noise).item()
        actual=d.evaluate(self.model,clean,self.t,self.noise)['mse']
        self.assertAlmostEqual(actual,expected,places=6)
        self.assertAlmostEqual(actual,d.evaluate(self.model,clean,self.t,self.noise,2)['mse'],places=6)
        self.assertTrue(self.model.training)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(v,self.model.state_dict()[k]) for k,v in before.items()))
        self.model.eval()
        d.evaluate(self.model,clean,self.t,self.noise)
        self.assertFalse(self.model.training)
        with self.assertRaises(ValueError): d.evaluate(self.model,clean,self.t,self.noise,0)

    def test_ddim_independent_v_rotation_clipped_direction_and_exact_terminal(self):
        class Constant(nn.Module):
            def forward_features(self,x,t): return {'v_pred':torch.full_like(x,.2)}
        model=Constant()
        starts=self.noise*3
        result=d.ddim_sample(model,starts,steps=7)
        times=[199,166,133,100,66,33,0,-1]
        self.assertEqual(result['timesteps'].tolist(),times)
        self.assertEqual(result['trajectory'].shape,(8,4,1,28,28))
        x=starts.clone()
        for i,(current,previous) in enumerate(zip(times,times[1:])):
            a=float(d.SCHEDULE.alpha_bar[current])
            ap=float(d.SCHEDULE.alpha_bar[previous]) if previous>=0 else 1.
            x0=(math.sqrt(a)*x-math.sqrt(1-a)*.2).clamp(-1,1)
            eps=(x-math.sqrt(a)*x0)/math.sqrt(1-a)
            x=math.sqrt(ap)*x0+math.sqrt(1-ap)*eps
            torch.testing.assert_close(result['trajectory'][i+1],x,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(result['trajectory'][-1],x0,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(result['samples'],(x0+1)/2,atol=3e-6,rtol=3e-6)
        self.assertTrue(torch.equal(result['trajectory'][0],starts))
        self.assertTrue(model.training)

    def test_ddim_oracle_recovers_known_clean_image_and_is_pure(self):
        target=self.x0.clone()
        class Oracle(nn.Module):
            def forward_features(self,x,t):
                a=d.SCHEDULE.alpha_bar[t][:,None,None,None]
                return {'v_pred':(a.sqrt()*x-target)/(1-a).sqrt()}
        oracle=Oracle()
        result=d.ddim_sample(oracle,self.noise,steps=32)
        torch.testing.assert_close(result['samples'],(target+1)/2,atol=1e-6,rtol=1e-6)
        before=d.clone_state(self.model)
        original=self.noise.clone()
        rng=torch.random.get_rng_state().clone()
        first=d.ddim_sample(self.model,self.noise)
        second=d.ddim_sample(self.model,self.noise)
        self.assertTrue(torch.equal(first['samples'],second['samples']))
        self.assertTrue(torch.equal(first['trajectory'],second['trajectory']))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(original,self.noise))
        self.assertTrue(all(torch.equal(v,self.model.state_dict()[k]) for k,v in before.items()))
        self.assertTrue(self.model.training)
        self.model.eval()
        d.ddim_sample(self.model,self.noise,200)
        self.assertFalse(self.model.training)

    def test_v_rotation_recovers_epsilon_and_x0_without_terminal_division(self):
        noisy=d.q_sample(self.x0,self.t,self.noise)
        a=d.SCHEDULE.alpha_bar[self.t][:,None,None,None]
        v=a.sqrt()*self.noise-(1-a).sqrt()*self.x0
        epsilon=(1-a).sqrt()*noisy+a.sqrt()*v
        torch.testing.assert_close(epsilon,self.noise,atol=3e-7,rtol=3e-7)
        recovered=d.predict_x0_from_v(noisy,self.t,v,clip=False)
        torch.testing.assert_close(recovered,self.x0,atol=3e-7,rtol=3e-7)
        self.assertLess((recovered[-1]-self.x0[-1]).abs().max().item(),3e-7)
        with self.assertRaises(ValueError): d.predict_x0_from_v(noisy,self.t,v[:2])


class DataSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.data=d.prepare_training_data()

    def test_exact_split_monitor_disjoint_probes_and_labels(self):
        data=self.data
        order=torch.randperm(60000,generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(data['validation_ids'],order[:6000]))
        self.assertTrue(torch.equal(data['training_ids'],order[6000:]))
        self.assertEqual(data['train_clean'].shape,(54000,1,28,28))
        self.assertEqual(data['validation_clean'].shape,(6000,1,28,28))
        self.assertEqual(torch.cat((data['training_ids'],data['validation_ids'])).unique().numel(),60000)
        self.assertTrue(bool((data['probe_ids']>=256).all()))
        self.assertEqual(data['probe_ids'].unique().numel(),20)
        self.assertTrue(torch.equal(data['validation_y'][data['probe_ids']],torch.arange(10).repeat_interleave(2)))
        for key in ('train_clean','validation_clean'):
            self.assertEqual(data[key].dtype,torch.float32)
            self.assertTrue(bool(((0<=data[key])&(data[key]<=1)).all()))

    def test_exact_full_batches_and_independent_streams(self):
        rng=torch.random.get_rng_state().clone()
        batches=d.training_batches()
        self.assertEqual(batches.shape,(2400,100))
        stream=batches.flatten()
        independent=torch.Generator().manual_seed(42)
        expected=torch.cat([torch.randperm(54000,generator=independent) for _ in range(5)])[:240000]
        self.assertTrue(torch.equal(stream,expected))
        for offset in range(0,216000,54000):
            self.assertTrue(torch.equal(stream[offset:offset+54000].sort().values,torch.arange(54000)))
        self.assertEqual(stream[216000:].unique().numel(),24000)
        self.assertTrue(torch.equal(batches,d.training_batches()))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_fixed_validation_test_and_generation_streams(self):
        rng=torch.random.get_rng_state().clone()
        t,noise=d.fixed_noise(6000,44)
        again_t,again_noise=d.fixed_noise(6000,44)
        self.assertTrue(torch.equal(t,again_t))
        self.assertTrue(torch.equal(noise,again_noise))
        self.assertEqual(t[:256].min().item(),0)
        self.assertEqual(t[:256].max().item(),199)
        self.assertEqual(t.unique().numel(),200)
        _,test_noise=d.fixed_noise(6000,45)
        self.assertFalse(torch.equal(noise,test_noise))
        expected=torch.randn((8,1,28,28),generator=torch.Generator().manual_seed(2026))
        self.assertTrue(torch.equal(d.generation_noise(),expected))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_archive_checksum_and_idx_guards(self):
        code=d.ROOT/d.EPISODE/'code'
        code.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=code) as directory:
            path=Path(directory)/'train-labels-idx1-ubyte.gz'
            path.write_bytes(b'incorrect')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'): d._read_idx(path,(60000,))
            path.write_bytes(gzip.compress(b'bad IDX'))
            with patch.dict(d.ARCHIVE_MD5,{path.name:hashlib.md5(path.read_bytes()).hexdigest()}):
                with self.assertRaisesRegex(ValueError,'IDX header'): d._read_idx(path,(60000,))
        with self.assertRaises(ValueError): d.load_mnist(d.ROOT,'validation')

    def test_source_fingerprint_and_film_standard_guards(self):
        before=d.source_fingerprint()
        with patch.dict(d.CONFIG,{'learning_rate':.002}): self.assertNotEqual(before,d.source_fingerprint())
        with patch.object(d.Path,'read_bytes',return_value=b'changed source'): self.assertNotEqual(before,d.source_fingerprint())
        with tempfile.TemporaryDirectory(dir=d.ROOT/d.EPISODE/'code') as directory:
            (Path(directory)/'film_standard.json').write_text('{"updates":2401}')
            with self.assertRaises(ValueError): d._film_standard(Path(directory))

    def test_corrupt_existing_cache_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(dir=d.ROOT/d.EPISODE/'code') as directory:
            path=Path(directory)/'bad.pt'
            path.write_bytes(b'corrupt torch bytes')
            with self.assertRaisesRegex(d.InvalidCacheError,'refusing overwrite'): d.load_run(path)
            self.assertEqual(path.read_bytes(),b'corrupt torch bytes')


class VerifiedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.path=d.ROOT/d.EPISODE/'code'/'verified_run.pt'
        if not cls.path.is_file(): raise unittest.SkipTest('Final recorded run not trained yet.')
        cls.cached_run=d.load_run(cls.path)

    def test_ledger_unique_states_exact_ema_and_fixed_generation_bank(self):
        checkpoints=self.cached_run['checkpoints']
        self.assertEqual([c['step'] for c in checkpoints],list(range(2401)))
        self.assertEqual(len({c['state_sha256'] for c in checkpoints}),2401)
        self.assertEqual(checkpoints[-1]['images_seen'],240000)
        self.assertLess(checkpoints[-1]['full_val_mse'],checkpoints[0]['full_val_mse'])
        self.assertTrue(torch.equal(self.cached_run['generation_noise'],d.generation_noise()))
        ema=None
        for c in checkpoints[1:]:
            ema=c['batch_loss'] if ema is None else .95*ema+.05*c['batch_loss']
            self.assertEqual(ema,c['training_loss'])

    def test_every_full_validation_score_is_independently_recomputed(self):
        data=d.prepare_training_data()
        t,noise=d.fixed_noise(6000,44)
        model=d._new_model()
        for entry in self.cached_run['history']:
            model.load_state_dict(self.cached_run['checkpoints'][entry['step']]['state'],strict=True)
            actual=d.evaluate(model,data['validation_clean'],t,noise)['mse']
            self.assertEqual(actual,entry['validation_mse'])

    def test_sampled_states_reproduce_fixed_monitor(self):
        model=d._new_model()
        for step in (0,1,120,1200,2399,2400):
            checkpoint=self.cached_run['checkpoints'][step]
            model.load_state_dict(checkpoint['state'],strict=True)
            self.assertEqual(d.evaluate(model,self.cached_run['monitor_clean'],self.cached_run['monitor_t'],self.cached_run['monitor_noise'])['mse'],checkpoint['monitor_mse'])

    def test_official_test_is_independently_recomputed_after_final_state(self):
        clean,_=d.load_mnist(d.ROOT,'test')
        t,noise=d.fixed_noise(10000,45)
        model=d._new_model()
        model.load_state_dict(self.cached_run['checkpoints'][-1]['state'],strict=True)
        self.assertEqual(d.evaluate(model,clean,t,noise),self.cached_run['test_metrics'])
        self.assertNotIn('accuracy',self.cached_run['test_metrics'])

    def test_weights_only_and_reuse_cannot_enter_optimizer(self):
        before=self.path.stat()
        with patch.object(d.torch,'load',return_value=self.cached_run) as loader:
            self.assertIs(d.load_run(self.path),self.cached_run)
        loader.assert_called_once_with(self.path.resolve(),map_location='cpu',weights_only=True)
        with patch.object(d,'_train',side_effect=AssertionError('No retraining')) as trainer:
            with patch.object(d,'load_run',return_value=self.cached_run): self.assertIs(d.train_or_load(),self.cached_run)
            with patch.object(d,'load_run',side_effect=d.InvalidCacheError('stale')):
                with self.assertRaises(d.InvalidCacheError): d.train_or_load()
            trainer.assert_not_called()
        after=self.path.stat()
        self.assertEqual((before.st_size,before.st_mtime_ns),(after.st_size,after.st_mtime_ns))

    def invalid(self,run,message):
        with self.assertRaisesRegex(d.InvalidCacheError,message): d._validate_run(run,d.ROOT)

    def changed(self,step=1):
        run=self.cached_run.copy()
        run['checkpoints']=list(run['checkpoints'])
        c=copy.copy(run['checkpoints'][step])
        run['checkpoints'][step]=c
        return run,c

    def test_rejects_config_source_data_schedule_and_generation_tampering(self):
        self.invalid({**self.cached_run,'source_fingerprint':'0'*64},'source fingerprint')
        self.invalid({**self.cached_run,'config':{**d.CONFIG,'sample_steps':31}},'configuration')
        self.invalid({**self.cached_run,'film_standard':{**d.FILM_STANDARD,'updates':2399}},'film standard')
        self.invalid({**self.cached_run,'archive_md5':{}},'Archive provenance')
        self.invalid({**self.cached_run,'schedule':{**self.cached_run['schedule'],'alpha_bar':torch.ones(200)}},'schedule alpha_bar')
        self.invalid({**self.cached_run,'generation_noise':self.cached_run['generation_noise']+.001},'generation_noise')
        self.invalid({**self.cached_run,'probe_noisy':self.cached_run['probe_noisy']+.001},'probe_noisy')
        self.invalid({**self.cached_run,'monitor_clean':self.cached_run['monitor_clean']+.001},'monitor_clean')
        self.invalid({**self.cached_run,'data_split':{**self.cached_run['data_split'],'probe_ids':torch.arange(20)}},'probe_ids')
        self.invalid({**self.cached_run,'data_split':{**self.cached_run['data_split'],'batch_schedule_sha256':'0'}},'batch schedule')
        self.invalid({**self.cached_run,'data_split':{**self.cached_run['data_split'],'test_noise_sha256':'0'}},'test noise provenance')

    def test_rejects_alias_nonfinite_shape_checksum_and_duplicate_states(self):
        run,c=self.changed()
        c['state']=self.cached_run['checkpoints'][0]['state']
        self.invalid(run,'shares mutable tensor storage')
        c['state']=dict(self.cached_run['checkpoints'][1]['state'])
        c['state']['out_conv.bias']=torch.tensor([float('nan')])
        self.invalid(run,'Invalid state')
        c['state']['out_conv.bias']=torch.zeros(2)
        self.invalid(run,'Invalid state')
        c['state']['out_conv.bias']=self.cached_run['checkpoints'][1]['state']['out_conv.bias']+.1
        self.invalid(run,'State checksum')
        c['state']={k:v.clone() for k,v in self.cached_run['checkpoints'][0]['state'].items()}
        c['state_sha256']=self.cached_run['checkpoints'][0]['state_sha256']
        self.invalid(run,'repeats an earlier state')

    def test_rejects_record_ema_history_and_test_score_changes(self):
        run,c=self.changed()
        c['training_loss']+=.001
        self.invalid(run,'training EMA')
        run,c=self.changed()
        c['monitor_mse']+=.001
        self.invalid(run,'record checksum')
        self.invalid({**self.cached_run,'checkpoints':self.cached_run['checkpoints'][:-1]},'2,401')
        history=copy.deepcopy(self.cached_run['history'])
        history[-1]['validation_mse']+=.001
        self.invalid({**self.cached_run,'history':history},'history disagrees')
        self.invalid({**self.cached_run,'test_metrics':{'mse':self.cached_run['test_metrics']['mse']+.001}},'Test record checksum')


if __name__=='__main__':
    unittest.main()
