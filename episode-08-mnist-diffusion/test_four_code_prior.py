"""Causal alignment, sampling, codec immutability, and actual-cache replay."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import diffusion as d
import pilot_fours as p
import four_code_prior as c

class CodePriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_import_factory_independent_blocks_and_teacher_shift(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path,"open",side_effect=AssertionError("No import/factory I/O")):
            importlib.reload(c)
            prior = c._new_model()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(sum(value.numel() for value in prior.parameters()),207392)
        self.assertEqual(len({block.self_attn.in_proj_weight.data_ptr() for block in prior.blocks}),4)
        self.assertFalse(torch.equal(prior.blocks[0].linear1.weight,prior.blocks[1].linear1.weight))
        codes = torch.arange(49).remainder(32).reshape(1,49)
        inputs = c.teacher_inputs(codes)
        self.assertEqual(inputs[0,0].item(),32)
        self.assertTrue(torch.equal(inputs[:,1:],codes[:,:-1]))

    def test_causality_and_teacher_forced_prefix_alignment(self):
        prior = c._new_model()
        codes = torch.randint(0,32,(2,49),generator=torch.Generator().manual_seed(901))
        inputs = c.teacher_inputs(codes)
        for training in (True,False):
            prior.train(training)
            with torch.no_grad():
                full = prior(inputs)
                changed = inputs.clone();changed[:,25:] = (changed[:,25:]+7)%32
                self.assertTrue(torch.allclose(full[:,:25],prior(changed)[:,:25],atol=2e-6,rtol=1e-5))
                for position in (0,1,24,48):
                    prefix = prior(inputs[:,:position+1])[:,-1]
                    self.assertTrue(torch.allclose(full[:,position],prefix,atol=2e-6,rtol=1e-5),str(position))

    def test_gaussian_cdf_and_categorical_edges(self):
        noise = torch.zeros(2,1,28,28)
        noise[1].fill_(1.)
        uniforms = c.noise_to_uniforms(noise)
        self.assertEqual(uniforms.dtype,torch.float64)
        self.assertTrue(torch.equal(uniforms[0],torch.full((49,),.5,dtype=torch.float64)))
        self.assertAlmostEqual(uniforms[1,0].item(),.8413447460685429)
        probabilities = torch.zeros(4,32,dtype=torch.float64)
        probabilities[:,1] = .25;probabilities[:,3] = .75
        sampled = c.categorical_quantile(probabilities,torch.tensor([0.,.249,.25,1.],dtype=torch.float64))
        self.assertTrue(torch.equal(sampled,torch.tensor([1,1,3,3])))
        with self.assertRaises(ValueError):c.categorical_quantile(probabilities,torch.full((4,),1.1,dtype=torch.float64))

    def test_synthetic_update_sampling_state_mode_and_rng(self):
        prior = c._new_model()
        codes = torch.randint(0,32,(2,49),generator=torch.Generator().manual_seed(902))
        loss = c.train_batch(prior,torch.optim.Adam(prior.parameters(),lr=.001),codes)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        prior.train()
        before,rng = d._state_sha256(prior.state_dict()),torch.get_rng_state().clone()
        actual = c.generate_codes(prior,torch.full((2,49),.5,dtype=torch.float64))
        self.assertEqual(tuple(actual.shape),(2,49))
        self.assertTrue(prior.training)
        self.assertEqual(d._state_sha256(prior.state_dict()),before)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_code_space_copying_counts_duplicate_training_grids(self):
        training = torch.stack((torch.zeros(49),torch.ones(49),torch.zeros(49))).long()
        generated = torch.stack((torch.zeros(49),torch.ones(49),torch.full((49,),2))).long()
        actual = c.code_copying(generated,training,torch.tensor([11,22,33]))
        self.assertEqual(actual["exact_training_grid_matches_per_output"],[2,1,0])
        self.assertEqual(actual["distinct_generated_grids"],3)
        self.assertEqual(actual["minimum_hamming_distance_per_output"],[0,0,49])
        self.assertEqual(actual["unique_nearest_training_ids"],2)

    def test_exact_codec_split_decode_immutability_and_pins(self):
        ready = c.prepare()
        codec,inputs = ready["codec"],ready["inputs"]
        before,rng = d._state_sha256(codec.state_dict()),torch.get_rng_state().clone()
        images,_ = d.load_mnist(d.ROOT,"train")
        with torch.inference_mode():
            expected = codec(images[inputs["validation_ids"][:4]])
        self.assertTrue(torch.allclose(c.decode_codes(codec,inputs["validation_codes"][:4]),expected,atol=2e-7))
        self.assertFalse(any(value.requires_grad for value in codec.parameters()))
        self.assertFalse(codec.training)
        self.assertEqual(before,c.CODEC_STATE)
        self.assertEqual(before,d._state_sha256(codec.state_dict()))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(tuple(inputs["training_codes"].shape),(5277,49))
        self.assertEqual(tuple(inputs["validation_codes"].shape),(565,49))
        self.assertEqual(torch.isin(inputs["validation_ids"],ready["codec_metadata"]["training_ids"]).sum().item(),0)
        with patch.object(p,"file_sha256",return_value="changed"):
            with self.assertRaises(ValueError):c.dependencies()

    def test_scope_overwrite_loader_domain(self):
        with patch.object(c,"prepare",side_effect=AssertionError("Refuse before data access")):
            with self.assertRaises(ValueError):c.run(d.ROOT/d.EPISODE/"code/wrong")
            with patch.object(Path,"exists",return_value=True):
                with self.assertRaises(FileExistsError):c.run()
        with self.assertRaises(ValueError):c.load_generator("best")

@unittest.skipUnless((c.OUTPUT/"freeze.json").is_file(),"Real prior training has not been launched/frozen")
class RecordedCodePriorTests(unittest.TestCase):
    def test_all21_likelihood_metrics_and_final_codes_images_copying_reproduce(self):
        torch.set_num_threads(4)
        ready = c.prepare()
        cache = torch.load(c.OUTPUT/"pilot.pt",map_location="cpu",weights_only=True)
        model = c._new_model()
        for kind in ("raw","ema"):
            self.assertEqual([item["step"] for item in cache[kind+"_checkpoints"]],list(range(0,2401,120)))
            for checkpoint,metric in zip(cache[kind+"_checkpoints"],cache["report"]["history"]):
                model.load_state_dict(checkpoint["state"],strict=True)
                self.assertEqual(d._state_sha256(checkpoint["state"]),checkpoint["state_sha256"])
                self.assertEqual(c.evaluate(model,ready["inputs"]["validation_codes"]),metric[kind])
            rng = torch.get_rng_state().clone()
            with patch.object(torch.optim,"Adam",side_effect=AssertionError("No optimizer in generator loader")),patch.object(c,"train_batch",side_effect=AssertionError("No extra training")):
                generator = c.load_generator(kind)
                actual = generator.generate(cache["generation_noise"])
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertTrue(torch.equal(actual["codes"],cache[kind+"_codes"]))
            self.assertTrue(torch.equal(actual["samples"],cache[kind+"_samples"]))
            self.assertEqual(c.code_copying(actual["codes"],ready["inputs"]["training_codes"],ready["inputs"]["training_ids"]),cache["report"][kind+"_code_copying"])

if __name__ == "__main__":unittest.main()
