"""Focused candidate contracts and recorded-data audit; never trains on MNIST."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_residual as r


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_import_and_seeded_factory_preserve_global_rng(self):
        state = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("Import must not open files")):
            importlib.reload(r)
            first, second = r._new_model(), r._new_model()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items()))
        self.assertEqual(sum(value.numel() for value in first.parameters()), 157585)

    def test_scales_rotation_and_finite_gradients(self):
        model = r._new_model()
        noise = torch.randn((3, 1, 28, 28), generator=torch.Generator().manual_seed(301))
        x0 = torch.rand(noise.shape, generator=torch.Generator().manual_seed(302)) * 2 - 1
        times = torch.tensor([0, 100, 199])
        noisy = d.q_sample(x0, times, noise)
        features = model.forward_features(noisy, times)
        for name, shape in (("encoder28", (3, 16, 28, 28)), ("encoder14", (3, 32, 14, 14)),
                            ("encoder7", (3, 32, 7, 7)), ("attention7", (3, 32, 7, 7))):
            self.assertEqual(tuple(features[name].shape), shape)
        alpha = d.SCHEDULE.extract(times, 3)
        expected = (1 - alpha).sqrt() * noisy + alpha.sqrt() * features["v_pred"]
        self.assertTrue(torch.equal(features["noise_pred"], expected))
        target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
        self.assertTrue(torch.allclose(d.predict_x0_from_v(noisy, times, target, clip=False), x0, atol=4e-7))
        F.mse_loss(features["v_pred"], target).backward()
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()))
        self.assertGreater(model.out_conv.weight.grad.abs().sum().item(), 0.)

    def test_film_and_attention_are_active_after_zero_projections_open(self):
        generator = torch.Generator().manual_seed(303)
        block = r.ResBlock(16, 16)
        attention = r.GlobalAttention()
        with torch.no_grad():
            block.conv2.weight.copy_(torch.randn(block.conv2.weight.shape, generator=generator) * .02)
            attention.projection.weight.copy_(torch.randn(attention.projection.weight.shape, generator=generator) * .02)
        x = torch.randn((2, 16, 7, 7), generator=generator)
        first = block(x, torch.zeros(2, 64))
        second = block(x, torch.ones(2, 64))
        self.assertFalse(torch.equal(first, second))
        spatial = torch.randn((2, 32, 7, 7), generator=generator, requires_grad=True)
        attention(spatial)[0, 0, 0, 0].backward()
        self.assertGreater(spatial.grad[0, :, -1, -1].abs().sum().item(), 0.)

    def test_parameter_ema_and_late_cosine(self):
        raw, averaged = r._new_model(), r._new_model()
        before = d.clone_state(averaged)
        with torch.no_grad():
            for value in raw.parameters():
                value.add_(.5)
        o.update_ema(averaged, raw)
        for name, value in averaged.state_dict().items():
            self.assertTrue(torch.allclose(value, before[name] * .995 + raw.state_dict()[name] * .005, atol=2e-7))
            self.assertNotEqual(value.data_ptr(), raw.state_dict()[name].data_ptr())
        self.assertEqual(o.learning_rate(1), .001)
        self.assertEqual(o.learning_rate(1200), .001)
        self.assertEqual(o.learning_rate(2400), 1e-5)
        self.assertGreater(o.learning_rate(1201), o.learning_rate(1800))

    def test_frozen_ddim_preserves_unclipped_start_and_mode(self):
        model = r._new_model().train()
        noise = p.declared_noise()[:2]
        state, rng = d.clone_state(model), torch.get_rng_state().clone()
        actual = d.ddim_sample(model, noise, steps=4)
        self.assertTrue(torch.equal(actual["trajectory"][0], noise))
        self.assertGreater(noise.abs().max().item(), 3.)
        self.assertTrue(bool(torch.isfinite(actual["trajectory"]).all()))
        self.assertTrue(bool(((actual["samples"] >= 0) & (actual["samples"] <= 1)).all()))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in state.items()))

    def test_output_scope_and_single_run_guard(self):
        with patch.object(d, "load_mnist", side_effect=AssertionError("No data read")):
            with self.assertRaises(ValueError):
                r.run(d.ROOT / d.EPISODE / "code/unauthorized")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    r.run(d.ROOT / d.EPISODE / "code/fours_residual_v1")


CACHE = d.ROOT / d.EPISODE / "code/fours_residual_v1/pilot.pt"


@unittest.skipUnless(CACHE.is_file(), "Single residual candidate run is not yet frozen")
class RecordedResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(CACHE, map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        cls.train_ids, cls.validation_ids = p.four_split_ids(labels)
        cls.training, cls.validation = clean[cls.train_ids], clean[cls.validation_ids]
        order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
        selected = labels[order] == 4
        times, noise = d.fixed_noise(6000, 44)
        cls.times, cls.corruption = times[selected], noise[selected]

    def test_actual_inputs_counts_and_sources(self):
        recorded, report = self.recorded, self.recorded["report"]
        self.assertTrue(torch.equal(recorded["training_ids"], self.train_ids))
        self.assertTrue(torch.equal(recorded["validation_ids"], self.validation_ids))
        self.assertEqual((len(self.train_ids), len(self.validation_ids)), (5277, 565))
        self.assertTrue(torch.equal(recorded["generation_noise"], p.declared_noise()))
        self.assertEqual(report["source_fingerprint"], r.fingerprints()["source_fingerprint"])
        self.assertEqual(report["updates"], 2400)
        self.assertFalse(report["official_test_loaded"])
        self.assertFalse(report["unseen_audit_bank_used"])
        self.assertTrue(all(p.file_sha256(Path(path)) == expected for path, expected in report["protected_assets_unchanged"].items()))
        declared = torch.load(CACHE.parent / "declared_inputs.pt", map_location="cpu", weights_only=True)
        expected = {"training_ids": self.train_ids, "validation_ids": self.validation_ids,
                    "generation_noise": p.declared_noise(), "validation_t": self.times,
                    "validation_noise": self.corruption, "batch_indices": p.batch_indices(5277)}
        for name, value in expected.items():
            self.assertTrue(torch.equal(declared[name], value), name)
        self.assertEqual(report["generation_noise_sha256"], d._tensor_sha256(expected["generation_noise"]))
        self.assertEqual(report["validation_noise_sha256"], d._tensor_sha256(self.corruption))
        self.assertEqual(report["batches_sha256"], d._tensor_sha256(expected["batch_indices"]))

    def test_all_21_raw_and_ema_validation_records_recompute(self):
        recorded = self.recorded
        model = r._new_model()
        for kind in ("raw", "ema"):
            checkpoints = recorded[kind + "_checkpoints"]
            self.assertEqual([entry["step"] for entry in checkpoints], list(range(0, 2401, 120)))
            for checkpoint, history in zip(checkpoints, recorded["report"]["history"]):
                self.assertEqual(checkpoint["state_sha256"], d._state_sha256(checkpoint["state"]))
                model.load_state_dict(checkpoint["state"], strict=True)
                self.assertEqual(p.evaluate_both(model, self.validation, self.times, self.corruption), history[kind])

    def test_all100_raw_and_ema_samples_reproduce_without_training(self):
        model = r._new_model()
        for kind in ("raw", "ema"):
            model.load_state_dict(self.recorded[kind + "_checkpoints"][-1]["state"], strict=True)
            with patch.object(d, "train_batch", side_effect=AssertionError("No extra updates")):
                samples = p.generate(model, self.recorded["generation_noise"])
            self.assertTrue(torch.equal(samples, self.recorded[kind + "_samples"]))
            self.assertEqual(p.nearest_training(samples, self.training), self.recorded["report"][kind + "_diversity"])

    def test_checkpoints_are_independent_and_match_incremental_records(self):
        storages = set()
        for raw, ema in zip(self.recorded["raw_checkpoints"], self.recorded["ema_checkpoints"]):
            saved = torch.load(CACHE.parent / f"checkpoint_{raw['step']:04d}.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["step"], raw["step"])
            self.assertEqual(len(saved["optimizer"]["param_groups"]), 1)
            for kind, checkpoint in (("raw", raw), ("ema", ema)):
                self.assertTrue(all(torch.equal(value, saved[kind + "_state"][name]) for name, value in checkpoint["state"].items()))
                for value in checkpoint["state"].values():
                    pointer = value.untyped_storage().data_ptr()
                    self.assertNotIn(pointer, storages)
                    storages.add(pointer)


if __name__ == "__main__":
    unittest.main()
