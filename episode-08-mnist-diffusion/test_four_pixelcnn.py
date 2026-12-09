"""Mask math, no blind spot, cached raster agreement, and frozen-cache replay."""
import copy
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_pixelcnn as c

class PixelCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_pure_factory_masks_independence_and_no_normalization(self):
        rng=torch.get_rng_state().clone()
        with patch.object(Path,"open",side_effect=AssertionError("No import/factory I/O")):
            importlib.reload(c);model=c._new_model()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(c.CONFIG["channels"],8)
        self.assertEqual(model.channels,8)
        self.assertEqual(sum(value.numel() for value in model.parameters()),20401)
        self.assertEqual(len(model.blocks),10)
        self.assertEqual([block.vertical.dilation[0] for block in model.blocks],list(c.DILATIONS))
        self.assertEqual(len({block.vertical.weight.data_ptr() for block in model.blocks}),10)
        self.assertFalse(any(isinstance(module,(torch.nn.LayerNorm,torch.nn.GroupNorm,torch.nn.BatchNorm2d)) for module in model.modules()))
        self.assertTrue(bool(model.initial_vertical.mask[:,:,:3,:].all()))
        self.assertFalse(bool(model.initial_vertical.mask[:,:,3:,:].any()))
        self.assertTrue(bool(model.initial_horizontal.mask[:,:,:,:3].all()))
        self.assertFalse(bool(model.initial_horizontal.mask[:,:,:,3:].any()))
        for block in model.blocks:
            self.assertEqual(block.vertical.mask.dtype,torch.bool)
            self.assertTrue(bool(block.vertical.mask[:,:,:2,:].all()))
            self.assertFalse(bool(block.vertical.mask[:,:,2:,:].any()))

    def test_future_jacobian_zero_above_right_live_and_prefix_logits(self):
        model=c._new_model(8)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module,torch.nn.Conv2d):module.weight.fill_(.01);module.bias.zero_()
        image=torch.full((1,1,28,28),.1,requires_grad=True)
        model(image)[0,0,14,4].backward()
        gradient=image.grad[0,0].flatten();position=14*28+4
        self.assertEqual(gradient[position:].count_nonzero().item(),0)
        self.assertGreater(image.grad[0,0,13,25].item(),0)
        self.assertGreater(gradient[:position].abs().sum().item(),0)
        original=torch.rand((1,1,28,28),generator=torch.Generator().manual_seed(901))
        with torch.no_grad():full=model(original)
        for position in (0,1,24,27,28,396,783):
            prefix=original.clone();prefix.flatten(1)[:,position:]=0
            with torch.no_grad():predicted=model(prefix)
            self.assertTrue(torch.allclose(full.flatten(1)[:,position],predicted.flatten(1)[:,position],atol=1e-7,rtol=1e-5))

    def test_cached_teacher_logits_match_full_all784(self):
        model=c._new_model(8).eval()
        image=(torch.rand((2,1,28,28),generator=torch.Generator().manual_seed(902))>=.5).float()
        with torch.no_grad():expected=model(image)
        actual=c.cached_teacher_logits(model,image)
        self.assertTrue(torch.allclose(actual,expected,atol=2e-6,rtol=1e-5),(actual-expected).abs().max().item())

    def test_adam_decay_ema_preserve_boolean_masks_and_causality(self):
        raw=c._new_model(8);ema=copy.deepcopy(raw).eval().requires_grad_(False)
        images=(torch.rand((2,1,28,28),generator=torch.Generator().manual_seed(903))>=.5).float()
        loss=c.train_batch(raw,torch.optim.Adam(raw.parameters(),lr=.001,weight_decay=1e-4),images);o.update_ema(ema,raw)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        for name,value in raw.state_dict().items():
            if name.endswith("mask"):
                self.assertEqual(value.dtype,torch.bool);self.assertTrue(torch.equal(value,ema.state_dict()[name]))
        for model in (raw,ema):
            image=images[:1].clone().requires_grad_(True);model(image)[0,0,12,12].backward()
            self.assertEqual(image.grad.flatten()[12*28+12:].count_nonzero().item(),0)

    def test_bernoulli_edges_and_sampling_no_rng_or_input_mutation(self):
        probabilities=torch.tensor([0.,1.,.25,.25],dtype=torch.float64)
        uniforms=torch.tensor([1.,0.,.75,.749],dtype=torch.float64)
        self.assertTrue(torch.equal(c.bernoulli_quantile(probabilities,uniforms),torch.tensor([0.,1.,1.,0.])))
        model=c._new_model(8).train();noise=torch.zeros(1,1,28,28)
        before=d._state_sha256(model.state_dict());rng=torch.get_rng_state().clone()
        actual=model.generate(noise)
        self.assertTrue(bool(((actual["samples"]==0)|(actual["samples"]==1)).all()))
        self.assertTrue(model.training);self.assertTrue(torch.equal(noise,torch.zeros_like(noise)))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(before,d._state_sha256(model.state_dict()))

    def test_real_binary_split_pins_and_output_guards(self):
        ready=c.prepare();inputs=ready["inputs"]
        self.assertEqual(tuple(inputs["training_binary"].shape),(5277,1,28,28))
        self.assertEqual(tuple(inputs["validation_binary"].shape),(565,1,28,28))
        self.assertTrue(torch.equal(inputs["training_binary"],(ready["training_clean"]>=.5).float()))
        with patch.object(p,"file_sha256",return_value="changed"):
            with self.assertRaises(ValueError):c.dependencies()
        with patch.object(c,"prepare",side_effect=AssertionError("No data before guards")):
            with self.assertRaises(ValueError):c.run(d.ROOT/d.EPISODE/"code/wrong")
            with patch.object(Path,"exists",return_value=True):
                with self.assertRaises(FileExistsError):c.run()
        with self.assertRaises(ValueError):c.load_generator("best")

@unittest.skipUnless((c.OUTPUT/"freeze.json").is_file(),"Real PixelCNN training has not been launched/frozen")
class RecordedPixelCNNTests(unittest.TestCase):
    def test_all21_metrics_and_full100_raw_ema_samples_reproduce(self):
        torch.set_num_threads(4);ready=c.prepare();cache=torch.load(c.OUTPUT/"pilot.pt",map_location="cpu",weights_only=True)
        model=c._new_model()
        for kind in ("raw","ema"):
            for checkpoint,metric in zip(cache[kind+"_checkpoints"],cache["report"]["history"]):
                model.load_state_dict(checkpoint["state"],strict=True)
                self.assertEqual(c.evaluate(model,ready["inputs"]["validation_binary"]),metric[kind])
            rng=torch.get_rng_state().clone()
            with patch.object(torch.optim,"Adam",side_effect=AssertionError("No optimizer in loader")),patch.object(c,"train_batch",side_effect=AssertionError("No training")):
                actual=c.load_generator(kind).generate(cache["generation_noise"])["samples"]
            self.assertTrue(torch.equal(actual,cache[kind+"_samples"]));self.assertTrue(torch.equal(rng,torch.get_rng_state()))

if __name__=="__main__":unittest.main()
