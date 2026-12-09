"""CPU preflight first; CUDA tests require explicit PIXELCNN_CUDA_TESTS=1."""
import copy
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import diffusion as d
import four_pixelcnn as parent
import four_optimized as o
import four_pixelcnn_cuda as c

def tensor_leaves(value):
    if isinstance(value,torch.Tensor):return [value]
    if isinstance(value,dict):return [item for child in value.values() for item in tensor_leaves(child)]
    if isinstance(value,(list,tuple)):return [item for child in value for item in tensor_leaves(child)]
    return []

class TinyFakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.zeros(1))

class PixelCUDACPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_import_is_pure_and_cublas_guard_precedes_cuda_query(self):
        rng=torch.get_rng_state().clone()
        with patch.object(Path,"open",side_effect=AssertionError("No import I/O")),patch.object(torch.cuda,"is_available",side_effect=AssertionError("No import CUDA query")):
            importlib.reload(c)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        with patch.dict(os.environ,{},clear=True),patch.object(torch.cuda,"is_available",side_effect=AssertionError("Guard must run first")):
            with self.assertRaises(RuntimeError):c.configure_cuda()

    def test_cpu_factories_preserve_rng_and_exact_parent_structure(self):
        rng=torch.get_rng_state().clone()
        for channels,count in ((8,20401),(32,308161)):
            model=c._new_model(channels)
            comparison=c._new_model(channels,portable_parent=True)
            self.assertEqual(sum(value.numel() for value in model.parameters()),count)
            self.assertTrue(all(torch.equal(value,comparison.state_dict()[name]) for name,value in model.state_dict().items()))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_validator_masks_causality_and_full784_cached_logits(self):
        model=c._new_model(8).eval()
        image=(torch.rand((1,1,28,28),generator=torch.Generator().manual_seed(901))>=.5).float()
        with torch.no_grad():full=model(image)
        self.assertTrue(torch.allclose(parent.cached_teacher_logits(model,image),full,atol=2e-6,rtol=1e-5))
        differentiable=image.clone().requires_grad_(True);model(differentiable)[0,0,14,4].backward()
        self.assertEqual(differentiable.grad.flatten()[14*28+4:].count_nonzero().item(),0)
        self.assertGreater(differentiable.grad.flatten()[:14*28+4].abs().sum().item(),0)
        for invalid in (image.double(),image[:,:,0,:],torch.full_like(image,float("nan"))):
            with self.assertRaises(ValueError):c.validate_images(invalid,torch.device("cpu"))

    def test_frozen_real_tensors_no_rng_regeneration_and_scope(self):
        with patch.object(parent,"prepare",side_effect=AssertionError("No old RNG/data regeneration")),patch.object(parent.p,"declared_noise",side_effect=AssertionError("No new bank")),patch.object(parent.p,"batch_indices",side_effect=AssertionError("No old-version shuffle regeneration")):
            ready=c.prepare()
        self.assertEqual(tuple(ready["inputs"]["training_binary"].shape),(5277,1,28,28))
        self.assertEqual(tuple(ready["inputs"]["validation_binary"].shape),(565,1,28,28))
        with patch.object(c,"configure_cuda",side_effect=AssertionError("Guards before CUDA")):
            with self.assertRaises(ValueError):c.run_pair(d.ROOT/d.EPISODE/"code/wrong")
            with patch.object(Path,"exists",return_value=True):
                with self.assertRaises(FileExistsError):c.run_pair()
        with self.assertRaises(ValueError):c.load_generator(16)
        with self.assertRaises(ValueError):c.load_generator(8,"best")

    def test_nested_cpu_snapshot_is_detached_and_independent(self):
        original={"state":{0:{"moment":torch.tensor([1.,2.],requires_grad=True)}},
                  "group":[{"step":torch.tensor(7),"tuple":(torch.tensor([True]),None)}]}
        saved=c.cpu_snapshot(original)
        self.assertIsInstance(saved["group"],list)
        self.assertIsInstance(saved["group"][0]["tuple"],tuple)
        for left,right in zip(tensor_leaves(original),tensor_leaves(saved)):
            self.assertEqual(right.device.type,"cpu");self.assertFalse(right.requires_grad)
            self.assertNotEqual(left.data_ptr(),right.data_ptr());self.assertTrue(torch.equal(left,right))
        with torch.no_grad():original["state"][0]["moment"].add_(10)
        self.assertTrue(torch.equal(saved["state"][0]["moment"],torch.tensor([1.,2.])))

    def test_mocked_variant_retains_both_banks_then_rejects_mismatch_loader(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/"c8"
            noise=torch.zeros(100,1,28,28)
            ready={"inputs":{"generation_noise":noise},"protected":{},"source":c.fingerprint(),
                   "manifest":None,"training_gray":torch.zeros(1,1,28,28)}
            gpu_inputs={"training_binary":torch.zeros(1,1,28,28),"validation_binary":torch.zeros(1,1,28,28),
                        "batch_indices":torch.zeros(2400,100,dtype=torch.long)}
            generated=[]
            def fake_generate(model,passed_noise):
                samples=torch.full_like(passed_noise,float(len(generated)))
                generated.append(samples.clone())
                return {"samples":samples}
            checks=[{"mismatches":1,"pixels_checked":78400,"per_image_mismatches":[1]+[0]*99,"one_based_affected_images":[1]},
                    {"mismatches":2,"pixels_checked":78400,"per_image_mismatches":[2]+[0]*99,"one_based_affected_images":[1]}]
            with patch.object(c,"_variant_folder",return_value=output),patch.object(c,"_new_model",side_effect=lambda *args,**kwargs:TinyFakeModel()), \
                 patch.object(c,"train_batch",return_value=.1) as mocked_train,patch.object(c,"evaluate",return_value={"nll_nats_per_pixel":.1}), \
                 patch.object(torch.cuda,"reset_peak_memory_stats"),patch.object(torch.cuda,"synchronize"), \
                 patch.object(torch.cuda,"max_memory_allocated",return_value=4096),patch.object(torch.cuda,"get_rng_state_all",return_value=[torch.zeros(8,dtype=torch.uint8)]), \
                 patch.object(parent,"generate",side_effect=fake_generate),patch.object(c,"cpu_teacher_decision_check",side_effect=checks), \
                 patch.object(c.p,"nearest_training",return_value={"mocked":True}),patch("builtins.print"):
                with self.assertRaisesRegex(AssertionError,"both complete raw/EMA banks"):
                    c._run_variant(8,ready,{"torch":"mock-only"},gpu_inputs)
                self.assertEqual(mocked_train.call_count,2400)
                for name in ("raw_all100.png","ema_all100.png","pilot.pt","metrics.json","freeze.json"):
                    self.assertTrue((output/name).is_file(),name)
                recorded=torch.load(output/"pilot.pt",map_location="cpu",weights_only=True)
                for kind,expected in zip(("raw","ema"),generated):
                    self.assertEqual(tuple(recorded[kind+"_samples"].shape),(100,1,28,28))
                    self.assertTrue(torch.equal(recorded[kind+"_samples"],expected))
                    self.assertEqual([entry["step"] for entry in recorded[kind+"_checkpoints"]],list(range(0,2401,120)))
                self.assertEqual(recorded["report"]["raw_teacher_mismatches"],1)
                self.assertEqual(recorded["report"]["ema_teacher_mismatches"],2)
                self.assertFalse(recorded["report"]["sampler_consistency_passed"])
                self.assertEqual(json.loads((output/"metrics.json").read_text())["ema_teacher_mismatches"],2)
                self.assertFalse(json.loads((output/"freeze.json").read_text())["sampler_consistency_passed"])
                for path in output.glob("checkpoint_*.pt"):
                    saved=torch.load(path,map_location="cpu",weights_only=True)
                    self.assertTrue(all(value.device.type=="cpu" for value in tensor_leaves(saved)))
                for kind in ("raw","ema"):
                    with self.assertRaisesRegex(ValueError,"Sampler mismatch report"):
                        c.load_generator(8,kind)

@unittest.skipUnless(os.environ.get("PIXELCNN_CUDA_TESTS")=="1","Main must verify CUDA environment and explicitly enable GPU tests")
class PixelCUDADeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):c.configure_cuda()

    def test_gpu_factory_rng_finite_update_and_boolean_ema_masks(self):
        cpu=torch.get_rng_state().clone();gpu=[state.clone() for state in torch.cuda.get_rng_state_all()]
        model=c._new_model(8,"cuda:0")
        self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(before,after) for before,after in zip(gpu,torch.cuda.get_rng_state_all())))
        targets=torch.zeros(2,1,28,28,device="cuda:0");ema=copy.deepcopy(model).eval().requires_grad_(False)
        loss=c.train_batch(model,torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4),targets);o.update_ema(ema,model)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()))
        for name,value in model.state_dict().items():
            if name.endswith("mask"):self.assertEqual(value.dtype,torch.bool);self.assertTrue(torch.equal(value,ema.state_dict()[name]))
        with self.assertRaises(ValueError):model(torch.zeros(2,1,28,28))

    def test_full100_disposable_benchmarks_both_widths(self):
        for channels in (8,32):
            measured=c.benchmark_cuda(channels)
            self.assertEqual(measured["timed_updates"],3)
            self.assertGreater(measured["mean_batch_seconds"],0)
            self.assertGreater(measured["peak_allocated_bytes"],0)

    def test_actual_cuda_optimizer_snapshot_is_independent_and_cpu_only(self):
        model=c._new_model(8,"cuda:0")
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
        c.train_batch(model,optimizer,torch.zeros(2,1,28,28,device="cuda:0"))
        original=optimizer.state_dict();saved=c.cpu_snapshot(original)
        self.assertTrue(any(value.device.type=="cuda" for value in tensor_leaves(original)))
        self.assertTrue(all(value.device.type=="cpu" and not value.requires_grad for value in tensor_leaves(saved)))
        for before,after in zip(tensor_leaves(original),tensor_leaves(saved)):
            self.assertTrue(torch.equal(before.cpu(),after));self.assertNotEqual(before.data_ptr(),after.data_ptr())
        key=next(iter(original["state"]))
        remembered=saved["state"][key]["exp_avg"].clone()
        original["state"][key]["exp_avg"].add_(1)
        self.assertTrue(torch.equal(saved["state"][key]["exp_avg"],remembered))

@unittest.skipUnless(os.environ.get("PIXELCNN_CUDA_TESTS")=="1" and (c.OUTPUT/"paired_metrics.json").is_file(),"Await explicit paired training/freeze and CUDA test permission")
class RecordedPixelCUDADeviceTests(unittest.TestCase):
    def test_all21_gpu_metrics_and_both_cpu_banks_recompute_each_width(self):
        c.configure_cuda();ready=c.prepare();validation=ready["inputs"]["validation_binary"].to("cuda:0")
        for channels in (8,32):
            cache=torch.load(c._variant_folder(channels)/"pilot.pt",map_location="cpu",weights_only=True)
            model=c._new_model(channels,"cuda:0")
            for kind in ("raw","ema"):
                self.assertEqual([entry["step"] for entry in cache[kind+"_checkpoints"]],list(range(0,2401,120)))
                for checkpoint,metric in zip(cache[kind+"_checkpoints"],cache["report"]["history"]):
                    model.load_state_dict(checkpoint["state"],strict=True)
                    self.assertEqual(c.evaluate(model,validation),metric[kind])
                rng=torch.get_rng_state().clone();gpu=[state.clone() for state in torch.cuda.get_rng_state_all()]
                with patch.object(torch.optim,"Adam",side_effect=AssertionError("No optimizer in CPU loader")):
                    cpu_model=c.load_generator(channels,kind)
                    samples=parent.generate(cpu_model,cache["generation_noise"])["samples"]
                self.assertTrue(torch.equal(samples,cache[kind+"_samples"]))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertTrue(all(torch.equal(before,after) for before,after in zip(gpu,torch.cuda.get_rng_state_all())))

if __name__=="__main__":unittest.main()
