"""Focused dense-model preflight plus actual-cache metric/sample replay."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import diffusion as d
import pilot_fours as p
import four_global_mlp as parent
import four_global_identity as g

class GlobalIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_import_factory_parameter_count_and_zero_v_are_pure(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("No import/factory I/O")):
            importlib.reload(g)
            first, second = g._new_model(), g._new_model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(sum(value.numel() for value in first.parameters()), 3910592)
        self.assertTrue(all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items()))
        self.assertTrue(torch.equal(first.forward_features(torch.zeros(2, 1, 28, 28), torch.tensor([0, 199]))["v_pred"], torch.zeros(2, 1, 28, 28)))
        self.assertFalse(any(isinstance(module, (torch.nn.Conv2d, torch.nn.GroupNorm)) for module in first.modules()))

    def test_shape_rotation_finite_grad_and_synthetic_update(self):
        model = g._new_model()
        clean = torch.rand((3, 1, 28, 28), generator=torch.Generator().manual_seed(901))
        noise = p.declared_noise()[:3]
        times = torch.tensor([0, 100, 199])
        x0, alpha = clean * 2 - 1, d.SCHEDULE.extract(times, 3)
        noisy = d.q_sample(x0, times, noise)
        features = model.forward_features(noisy, times)
        self.assertEqual(tuple(features["hidden2"].shape), (3, 784))
        self.assertTrue(torch.equal(features["noise_pred"], (1 - alpha).sqrt() * noisy + alpha.sqrt() * features["v_pred"]))
        target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
        self.assertTrue(torch.allclose(d.predict_x0_from_v(noisy, times, target, clip=False), x0, atol=4e-7))
        F.mse_loss(features["v_pred"], target).backward()
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()))
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        before = model.out_linear.weight.detach().clone()
        loss = d.train_batch(model, optimizer, clean, torch.Generator().manual_seed(43))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, model.out_linear.weight))

    def test_open_head_has_whole_image_jacobian(self):
        model = g._new_model()
        generator = torch.Generator().manual_seed(902)
        with torch.no_grad():
            model.out_linear.weight.copy_(torch.randn(model.out_linear.weight.shape, generator=generator) * .01)
        image = torch.randn((1, 1, 28, 28), generator=generator, requires_grad=True)
        model.forward_features(image, torch.tensor([100]))["v_pred"][0, 0, 0, 0].backward()
        self.assertEqual(torch.count_nonzero(image.grad).item(), 784)
        self.assertGreater(image.grad[0, 0, -1, -1].abs().item(), 1e-9)

    def test_actual_data_noise_prefix_pins_and_initial_metric(self):
        ready = g.prepare()
        self.assertEqual(tuple(ready["inputs"]["batch_indices"].shape), (2400, 100))
        actual = p.evaluate_both(g._new_model(), ready["validation"], ready["inputs"]["validation_t"], ready["inputs"]["validation_noise"])
        self.assertEqual(actual, g.INITIAL_METRICS)
        with patch.object(p, "file_sha256", return_value="changed"):
            with self.assertRaises(ValueError):
                g.dependencies()

    def test_output_scope_overwrite_loader_domain(self):
        with patch.object(g, "prepare", side_effect=AssertionError("No data access")):
            with self.assertRaises(ValueError):
                g.run(d.ROOT / d.EPISODE / "code/wrong")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    g.run()
        with self.assertRaises(ValueError):
            g.load_generator("best")


    def test_only_input_initialization_changes_and_condition_is_one(self):
        rng = torch.get_rng_state().clone()
        original, identity = parent._new_model(), g._new_model()
        self.assertIs(type(identity), parent.GlobalMLPDenoiser)
        self.assertIs(g.GlobalMLPDenoiser.forward_features, parent.GlobalMLPDenoiser.forward_features)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        before, after = original.state_dict(), identity.state_dict()
        self.assertEqual(set(before), set(after))
        changed = {name for name in before if before[name].numpy().tobytes() != after[name].numpy().tobytes()}
        self.assertEqual(changed, {"in_linear.weight", "in_linear.bias"})
        self.assertTrue(torch.equal(identity.in_linear.weight, torch.eye(784)))
        self.assertEqual(identity.in_linear.bias.count_nonzero().item(), 0)
        singular = torch.linalg.svdvals(identity.in_linear.weight.detach().double())
        self.assertEqual(singular.max().item(), 1.)
        self.assertEqual(singular.min().item(), 1.)
        self.assertEqual((singular.max() / singular.min()).item(), 1.)
        self.assertEqual({key for key in parent.CONFIG if parent.CONFIG[key] != g.CONFIG[key]}, {"experiment"})
        self.assertEqual(g.CONFIG["parent_source_sha256"], g.PARENT_SOURCE_SHA256)

@unittest.skipUnless((g.OUTPUT / "freeze.json").is_file(), "Real identity-control training has not been launched/frozen")
class RecordedGlobalIdentityTests(unittest.TestCase):
    def test_all21_raw_ema_metrics_and_final_all100_samples_reproduce(self):
        torch.set_num_threads(4)
        ready = g.prepare()
        cache = torch.load(g.OUTPUT / "pilot.pt", map_location="cpu", weights_only=True)
        model = g._new_model()
        for kind in ("raw", "ema"):
            self.assertEqual([entry["step"] for entry in cache[kind + "_checkpoints"]], list(range(0, 2401, 120)))
            for checkpoint, metrics in zip(cache[kind + "_checkpoints"], cache["report"]["history"]):
                model.load_state_dict(checkpoint["state"], strict=True)
                self.assertEqual(d._state_sha256(checkpoint["state"]), checkpoint["state_sha256"])
                self.assertEqual(p.evaluate_both(model, ready["validation"], ready["inputs"]["validation_t"], ready["inputs"]["validation_noise"]), metrics[kind])
            rng = torch.get_rng_state().clone()
            with patch.object(torch.optim, "Adam", side_effect=AssertionError("No optimizer in generator loader")), patch.object(d, "train_batch", side_effect=AssertionError("No extra updates")):
                loaded = g.load_generator(kind)
                self.assertTrue(torch.equal(p.generate(loaded, p.declared_noise()), cache[kind + "_samples"]))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

if __name__ == "__main__":
    unittest.main()
