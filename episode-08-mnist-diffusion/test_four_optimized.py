import copy
import unittest
from pathlib import Path

import torch

import diffusion as d
import four_optimized as f
import pilot_fours as p


class OptimizationTests(unittest.TestCase):
    def test_learning_rate_preserves_first_half_then_monotonically_decays(self):
        values = [f.learning_rate(step) for step in range(1, 2401)]
        self.assertEqual(values[:1200], [.001] * 1200)
        self.assertEqual(values[-1], 1e-5)
        self.assertTrue(all(left >= right for left, right in zip(values, values[1:])))
        for invalid in (0, 2401, True, 2.5):
            with self.assertRaises(ValueError):
                f.learning_rate(invalid)

    def test_ema_exact_update_independent_storage_and_no_source_mutation(self):
        raw = torch.nn.Linear(2, 2)
        average = copy.deepcopy(raw).requires_grad_(False)
        with torch.no_grad():
            raw.weight.fill_(4)
            raw.bias.fill_(2)
            average.weight.fill_(0)
            average.bias.fill_(0)
        source = d.clone_state(raw)
        f.update_ema(average, raw, .75)
        self.assertTrue(torch.equal(average.weight, torch.ones(2, 2)))
        self.assertTrue(torch.equal(average.bias, torch.full((2,), .5)))
        self.assertTrue(all(torch.equal(value, source[key]) for key, value in raw.state_dict().items()))
        with self.assertRaises(ValueError):
            f.update_ema(raw, raw)
        for invalid in (-.1, 1., float("nan")):
            with self.assertRaises(ValueError):
                f.update_ema(average, raw, invalid)


RECORDED = d.ROOT / d.EPISODE / "code/fours_optimized_v1/pilot.pt"


@unittest.skipUnless(RECORDED.is_file(), "Optimization control not recorded yet")
class RecordedOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(RECORDED, map_location="cpu", weights_only=True)
        cls.first = torch.load(d.ROOT / d.EPISODE / "code/fours_pilot_v1/pilot.pt",
                               map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        train_ids, val_ids = p.four_split_ids(labels)
        cls.validation = clean[val_ids]
        order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
        selected = labels[order] == 4
        times, noise = d.fixed_noise(6000, 44)
        cls.times, cls.noise = times[selected], noise[selected]
        assert torch.equal(train_ids, cls.recorded["training_ids"])

    def test_first_half_exactly_matches_original_raw_training(self):
        for snapshot, original in zip(self.recorded["raw_checkpoints"][:11], self.first["checkpoints"][:11]):
            self.assertEqual(snapshot["step"], original["step"])
            self.assertTrue(all(torch.equal(value, original["state"][key]) for key, value in snapshot["state"].items()))

    def test_every_raw_and_ema_validation_and_all100_samples_recompute(self):
        recorded = self.recorded
        for prefix in ("raw", "ema"):
            model = d._new_model().eval()
            for snapshot, history in zip(recorded[prefix + "_checkpoints"], recorded["report"]["history"]):
                model.load_state_dict(snapshot["state"], strict=True)
                self.assertEqual(p.evaluate_both(model, self.validation, self.times, self.noise), history[prefix])
            self.assertTrue(torch.equal(p.generate(model, recorded["generation_noise"]), recorded[prefix + "_samples"]))
        self.assertTrue(torch.equal(recorded["generation_noise"], p.declared_noise()))

    def test_source_and_protected_asset_hashes_still_match(self):
        report = self.recorded["report"]
        self.assertEqual(p.file_sha256(Path(f.__file__)), report["source_sha256"])
        self.assertTrue(all(p.file_sha256(Path(path)) == expected
                            for path, expected in report["protected_assets_unchanged"].items()))


if __name__ == "__main__":
    unittest.main()
