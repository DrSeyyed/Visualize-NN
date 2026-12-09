"""Declared topology/math preflight and full frozen-cache replay."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import diffusion as d
import pilot_fours as p
import four_residual as r
import four_attention_unet as a

class AttentionUNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_import_factory_and_exact_declared_topology(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path,"open",side_effect=AssertionError("No import/factory I/O")):
            importlib.reload(a)
            model,second = a._new_model(),a._new_model()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(sum(value.numel() for value in model.parameters()),540401)
        self.assertTrue(all(torch.equal(value,second.state_dict()[name]) for name,value in model.state_dict().items()))
        self.assertEqual(sum(isinstance(module,r.ResBlock) for module in model.modules()),12)
        self.assertEqual(sum(isinstance(module,a.SpatialAttention) for module in model.modules()),3)
        attentions = [model.attn_enc14,model.attn_mid7,model.attn_dec14]
        self.assertEqual(len({id(module) for module in attentions}),3)
        self.assertEqual(len({module.qkv.weight.data_ptr() for module in attentions}),3)
        self.assertEqual([module.qkv.in_channels for module in attentions],[32,64,32])
        for name,value in model.time_mlp.state_dict().items():
            self.assertTrue(torch.equal(value,r._new_model().time_mlp.state_dict()[name]))

    def test_scales_attention_locations_rotation_finite_gradients_and_update(self):
        model = a._new_model()
        clean = torch.rand((3,1,28,28),generator=torch.Generator().manual_seed(901))
        times,noise = torch.tensor([0,100,199]),p.declared_noise()[:3]
        calls = {}
        handles = [module.register_forward_hook(lambda module,args,out,key=name:calls.update({key:tuple(args[0].shape)}))
                   for name,module in (("enc14",model.attn_enc14),("mid7",model.attn_mid7),("dec14",model.attn_dec14))]
        features = model.forward_features(d.q_sample(2*clean-1,times,noise),times)
        for handle in handles:
            handle.remove()
        self.assertEqual(calls,{"enc14":(3,32,14,14),"mid7":(3,64,7,7),"dec14":(3,32,14,14)})
        for name,shape in (("enc28",(3,16,28,28)),("enc14",(3,32,14,14)),("enc7",(3,64,7,7)),("mid7",(3,64,7,7)),("dec14",(3,32,14,14)),("dec28",(3,16,28,28))):
            self.assertEqual(tuple(features[name].shape),shape)
        alpha = d.SCHEDULE.extract(times,3)
        self.assertTrue(torch.equal(features["noise_pred"],(1-alpha).sqrt()*features["input"]+alpha.sqrt()*features["v_pred"]))
        target = alpha.sqrt()*noise-(1-alpha).sqrt()*(2*clean-1)
        self.assertTrue(torch.allclose(d.predict_x0_from_v(features["input"],times,target,clip=False),2*clean-1,atol=4e-7))
        F.mse_loss(features["v_pred"],target).backward()
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()))
        before = model.out_conv.weight.detach().clone()
        loss = d.train_batch(model,torch.optim.Adam(model.parameters(),lr=.001),clean,torch.Generator().manual_seed(43))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before,model.out_conv.weight))

    def test_open_projections_have_global_sensitivity(self):
        model = a._new_model()
        generator = torch.Generator().manual_seed(902)
        with torch.no_grad():
            model.out_conv.weight.copy_(torch.randn(model.out_conv.weight.shape,generator=generator)*.02)
            for module in (model.attn_enc14,model.attn_mid7,model.attn_dec14):
                module.projection.weight.copy_(torch.randn(module.projection.weight.shape,generator=generator)*.02)
        image = torch.randn((1,1,28,28),generator=generator,requires_grad=True)
        model.forward_features(image,torch.tensor([100]))["v_pred"][0,0,0,0].backward()
        self.assertGreater(image.grad[0,0,-1,-1].abs().item(),1e-9)
        self.assertTrue(bool(torch.isfinite(image.grad).all()))

    def test_real_inputs_initial_control_and_pin_scope_guards(self):
        ready = a.prepare()
        inputs = ready["inputs"]
        self.assertEqual(tuple(inputs["batch_indices"].shape),(2400,100))
        self.assertEqual(p.evaluate_both(a._new_model(),ready["validation"],inputs["validation_t"],inputs["validation_noise"]),a.INITIAL_METRICS)
        with patch.object(p,"file_sha256",return_value="changed"):
            with self.assertRaises(ValueError):
                a.dependencies()
        with patch.object(a,"prepare",side_effect=AssertionError("No data before guards")):
            with self.assertRaises(ValueError):
                a.run(d.ROOT/d.EPISODE/"code/wrong")
            with patch.object(Path,"exists",return_value=True):
                with self.assertRaises(FileExistsError):
                    a.run()
        with self.assertRaises(ValueError):
            a.load_generator("best")

@unittest.skipUnless((a.OUTPUT/"freeze.json").is_file(),"Real attention UNet training has not been launched/frozen")
class RecordedAttentionUNetTests(unittest.TestCase):
    def test_all21_raw_ema_metrics_and_final_all100_reproduce(self):
        torch.set_num_threads(4)
        ready = a.prepare()
        cache = torch.load(a.OUTPUT/"pilot.pt",map_location="cpu",weights_only=True)
        model = a._new_model()
        for kind in ("raw","ema"):
            self.assertEqual([entry["step"] for entry in cache[kind+"_checkpoints"]],list(range(0,2401,120)))
            for checkpoint,metrics in zip(cache[kind+"_checkpoints"],cache["report"]["history"]):
                model.load_state_dict(checkpoint["state"],strict=True)
                self.assertEqual(d._state_sha256(checkpoint["state"]),checkpoint["state_sha256"])
                self.assertEqual(p.evaluate_both(model,ready["validation"],ready["inputs"]["validation_t"],ready["inputs"]["validation_noise"]),metrics[kind])
            rng = torch.get_rng_state().clone()
            with patch.object(torch.optim,"Adam",side_effect=AssertionError("No optimizer in loader")),patch.object(d,"train_batch",side_effect=AssertionError("No further training")):
                loaded = a.load_generator(kind)
                self.assertTrue(torch.equal(p.generate(loaded,p.declared_noise()),cache[kind+"_samples"]))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))

if __name__ == "__main__":
    unittest.main()
