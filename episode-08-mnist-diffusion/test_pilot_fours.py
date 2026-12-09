"""Focused development-pilot contracts; no optimization or official-test reads."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p


class FoursPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_original_split_then_filter_is_disjoint_and_only_four(self):
        labels = torch.arange(60000).remainder(10)
        rng = torch.get_rng_state().clone()
        training, validation = p.four_split_ids(labels)
        original = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(training, original[6000:][labels[original[6000:]] == 4]))
        self.assertTrue(torch.equal(validation, original[:6000][labels[original[:6000]] == 4]))
        self.assertFalse(bool(torch.isin(training, validation).any()))
        self.assertEqual(len(training) + len(validation), 6000)
        self.assertTrue(bool((labels[torch.cat((training, validation))] == 4).all()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for invalid in (labels.float(), labels[:100]):
            with self.assertRaises(ValueError):
                p.four_split_ids(invalid)

    def test_every_presentation_comes_from_shuffled_complete_passes(self):
        rng = torch.get_rng_state().clone()
        actual = p.batch_indices(17, updates=7, batch_size=4)
        generator = torch.Generator().manual_seed(42)
        expected = torch.cat([torch.randperm(17, generator=generator) for _ in range(2)])[:28]
        self.assertTrue(torch.equal(actual.flatten(), expected))
        self.assertEqual(tuple(p.batch_indices(5234).shape), (2400, 100))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                p.batch_indices(invalid)

    def test_noise_bank_is_large_exact_reproducible_and_not_clipped(self):
        rng = torch.get_rng_state().clone()
        actual = p.declared_noise()
        expected = torch.randn((100, 1, 28, 28), generator=torch.Generator().manual_seed(730041))
        self.assertTrue(torch.equal(actual, expected))
        self.assertGreater(actual.abs().max().item(), 3)
        self.assertEqual(len({x.numpy().tobytes() for x in actual}), 100)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_both_metrics_preserve_mode_rng_and_parameters(self):
        model = d._new_model().train()
        original = d.clone_state(model)
        clean = torch.full((4, 1, 28, 28), .3)
        times, noise = d.fixed_noise(4, 44)
        rng = torch.get_rng_state().clone()
        measured = p.evaluate_both(model, clean, times, noise)
        self.assertAlmostEqual(measured["epsilon_mse"], d.evaluate(model, clean, times, noise)["mse"], places=7)
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in measured.values()))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(original[key], value) for key, value in model.state_dict().items()))

    def test_copying_and_duplicate_metrics_detect_exact_copies(self):
        training = torch.stack([torch.zeros(1, 28, 28), torch.ones(1, 28, 28)])
        samples = training[[0, 0, 1]].clone()
        measured = p.nearest_training(samples, training)
        self.assertEqual(measured["unique_8bit_images"], 2)
        self.assertEqual(measured["unique_nearest_training_images"], 2)
        self.assertEqual(measured["nearest_training_pixel_mse"], [0., 0., 0.])
        self.assertEqual(measured["minimum_generated_pair_pixel_mse"], 0.)

    def test_refuses_existing_or_out_of_scope_outputs_before_data_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / d.EPISODE / "code" / "existing"
            output.mkdir(parents=True)
            with patch.object(d, "load_mnist", side_effect=AssertionError("Data must not load")):
                with self.assertRaises(FileExistsError):
                    p.run_pilot(root, output)
                with self.assertRaises(ValueError):
                    p.run_pilot(root, root / "wrong")


PILOT_CACHE = d.ROOT / d.EPISODE / "code" / "fours_pilot_v1" / "pilot.pt"


@unittest.skipUnless(PILOT_CACHE.is_file(), "Four-only development pilot is not recorded yet")
class RecordedFoursPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(PILOT_CACHE, map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        cls.training_ids, cls.validation_ids = p.four_split_ids(labels)
        cls.training, cls.validation = clean[cls.training_ids], clean[cls.validation_ids]
        original_validation = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
        selected = labels[original_validation] == 4
        times, noise = d.fixed_noise(6000, 44)
        cls.validation_t, cls.validation_noise = times[selected], noise[selected]

    def test_actual_split_noise_bank_and_frozen_sources(self):
        recorded = self.recorded
        self.assertTrue(torch.equal(recorded["training_ids"], self.training_ids))
        self.assertTrue(torch.equal(recorded["validation_ids"], self.validation_ids))
        self.assertEqual((len(self.training_ids), len(self.validation_ids)), (5277, 565))
        self.assertTrue(torch.equal(recorded["generation_noise"], p.declared_noise()))
        self.assertFalse(recorded["report"]["official_test_loaded"])
        self.assertEqual(recorded["report"]["pilot_sha256"], p.file_sha256(Path(p.__file__)))
        self.assertEqual(recorded["report"]["source_sha256"], p.file_sha256(Path(d.__file__)))

    def test_all21_validation_records_recompute_and_states_do_not_alias(self):
        recorded = self.recorded
        snapshots = recorded["checkpoints"]
        self.assertEqual([item["step"] for item in snapshots], list(range(0, 2401, 120)))
        storages, digests = set(), set()
        model = d._new_model()
        for snapshot, metrics in zip(snapshots, recorded["report"]["history"]):
            model.load_state_dict(snapshot["state"], strict=True)
            for value in snapshot["state"].values():
                address = value.untyped_storage().data_ptr()
                self.assertNotIn(address, storages)
                storages.add(address)
            digests.add(d._state_sha256(snapshot["state"]))
            actual = p.evaluate_both(model, self.validation, self.validation_t, self.validation_noise)
            self.assertEqual(metrics["step"], snapshot["step"])
            self.assertEqual(actual["v_mse"], metrics["v_mse"])
            self.assertEqual(actual["epsilon_mse"], metrics["epsilon_mse"])
        self.assertEqual(len(digests), 21)

    def test_all100_outputs_and_copying_diagnostics_recompute_without_training(self):
        recorded = self.recorded
        model = d._new_model().eval()
        model.load_state_dict(recorded["checkpoints"][-1]["state"], strict=True)
        with patch.object(d, "train_batch", side_effect=AssertionError("No further training")):
            actual = p.generate(model, recorded["generation_noise"])
        self.assertTrue(torch.equal(actual, recorded["four_samples"]))
        self.assertEqual(p.nearest_training(actual, self.training), recorded["report"]["diversity_diagnostics"])

    def test_every_protected_baseline_hash_is_still_unchanged(self):
        hashes = self.recorded["report"]["protected_assets_unchanged"]
        self.assertGreaterEqual(len(hashes), 7)
        self.assertTrue(all(p.file_sha256(Path(path)) == expected for path, expected in hashes.items()))


if __name__ == "__main__":
    unittest.main()
