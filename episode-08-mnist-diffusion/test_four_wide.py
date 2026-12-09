"""Width-only contracts plus exact recorded-data replay; no MNIST optimization."""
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
import four_wide as w


class WideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_pure_import_seeded_factory_and_width_only_modules(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("Import/factory must not open files")):
            importlib.reload(w)
            model, second = w._new_model(), w._new_model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, second.state_dict()[name]) for name, value in model.state_dict().items()))
        self.assertIs(w.WideUNet.forward_features, r.ResidualUNet.forward_features)
        self.assertIs(w.WideUNet.forward, r.ResidualUNet.forward)
        self.assertEqual(list(model._modules), list(r._new_model()._modules))
        self.assertEqual(set(model.state_dict()), set(r._new_model().state_dict()))
        self.assertEqual(sum(value.numel() for value in model.parameters()), 566433)
        self.assertEqual({key for key in r.CONFIG if w.CONFIG[key] != r.CONFIG[key]}, {"experiment", "channels"})
        self.assertEqual(model.time_mlp.state_dict().keys(), r._new_model().time_mlp.state_dict().keys())
        for name, value in model.time_mlp.state_dict().items():
            self.assertTrue(torch.equal(value, r._new_model().time_mlp.state_dict()[name]))
        self.assertEqual(sum(isinstance(module, r.ResBlock) for module in model.modules()), 6)

    def test_scales_v_rotation_and_finite_gradients(self):
        model = w._new_model()
        noise = torch.randn((3, 1, 28, 28), generator=torch.Generator().manual_seed(301))
        x0 = torch.rand(noise.shape, generator=torch.Generator().manual_seed(302)) * 2 - 1
        times = torch.tensor([0, 100, 199])
        noisy = d.q_sample(x0, times, noise)
        features = model.forward_features(noisy, times)
        for name, shape in (("encoder28", (3, 32, 28, 28)), ("encoder14", (3, 64, 14, 14)),
                            ("encoder7", (3, 64, 7, 7)), ("attention7", (3, 64, 7, 7))):
            self.assertEqual(tuple(features[name].shape), shape)
        alpha = d.SCHEDULE.extract(times, 3)
        self.assertTrue(torch.equal(features["noise_pred"], (1 - alpha).sqrt() * noisy + alpha.sqrt() * features["v_pred"]))
        target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
        self.assertTrue(torch.allclose(d.predict_x0_from_v(noisy, times, target, clip=False), x0, atol=4e-7))
        F.mse_loss(features["v_pred"], target).backward()
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()))
        self.assertGreater(model.out_conv.weight.grad.abs().sum().item(), 0.)

    def test_attention_matches_explicit_four_head_formula_and_is_global(self):
        attention = w.GlobalAttention()
        generator = torch.Generator().manual_seed(303)
        with torch.no_grad():
            attention.projection.weight.copy_(torch.randn(attention.projection.weight.shape, generator=generator) * .02)
        x = torch.randn((2, 64, 7, 7), generator=generator, requires_grad=True)
        q, k, v = attention.qkv(attention.norm(x).flatten(2)).chunk(3, dim=1)
        heads = []
        for head in range(4):
            section = slice(head * 16, (head + 1) * 16)
            weights = torch.softmax(q[:, section].transpose(1, 2) @ k[:, section] / 4, dim=-1)
            heads.append(v[:, section] @ weights.transpose(1, 2))
        expected = x + attention.projection(torch.cat(heads, dim=1)).reshape_as(x)
        actual = attention(x)
        self.assertTrue(torch.allclose(actual, expected, atol=3e-7))
        actual[0, 0, 0, 0].backward()
        self.assertGreater(x.grad[0, :, -1, -1].abs().sum().item(), 0.)

    def test_parameter_ema_and_late_cosine(self):
        raw, averaged = w._new_model(), w._new_model()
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

    def test_frozen_ddim_unclipped_start_and_rng(self):
        model = w._new_model().train()
        noise = p.declared_noise()[:2]
        rng, state = torch.get_rng_state().clone(), d.clone_state(model)
        result = d.ddim_sample(model, noise, steps=4)
        self.assertTrue(torch.equal(result["trajectory"][0], noise))
        self.assertGreater(noise.abs().max().item(), 3.)
        self.assertTrue(bool(torch.isfinite(result["trajectory"]).all()))
        self.assertTrue(bool(((result["samples"] >= 0) & (result["samples"] <= 1)).all()))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in state.items()))

    def test_output_scope_and_single_run_guard(self):
        with patch.object(d, "load_mnist", side_effect=AssertionError("No data reads")):
            with self.assertRaises(ValueError):
                w.run(d.ROOT / d.EPISODE / "code/unauthorized")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    w.run(d.ROOT / d.EPISODE / "code/fours_wide_v1")


CACHE = d.ROOT / d.EPISODE / "code/fours_wide_v1/pilot.pt"


@unittest.skipUnless(CACHE.is_file(), "Single wide candidate is not frozen yet")
class RecordedWideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(CACHE, map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        cls.training_ids, cls.validation_ids = p.four_split_ids(labels)
        cls.training, cls.validation = clean[cls.training_ids], clean[cls.validation_ids]
        order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
        selected = labels[order] == 4
        times, noise = d.fixed_noise(6000, 44)
        cls.times, cls.corruption = times[selected], noise[selected]

    def test_actual_inputs_identical_to_B_and_sources_unchanged(self):
        recorded, report = self.recorded, self.recorded["report"]
        declared = torch.load(CACHE.parent / "declared_inputs.pt", map_location="cpu", weights_only=True)
        baseline = torch.load(CACHE.parent.parent / "fours_residual_v1/declared_inputs.pt", map_location="cpu", weights_only=True)
        expected = {"training_ids": self.training_ids, "validation_ids": self.validation_ids,
                    "generation_noise": p.declared_noise(), "validation_t": self.times,
                    "validation_noise": self.corruption, "batch_indices": p.batch_indices(5277)}
        for name, value in expected.items():
            self.assertTrue(torch.equal(declared[name], value), name)
            self.assertTrue(torch.equal(declared[name], baseline[name]), name)
            self.assertEqual(report[name + "_sha256"], d._tensor_sha256(value))
        self.assertTrue(torch.equal(recorded["training_ids"], self.training_ids))
        self.assertTrue(torch.equal(recorded["validation_ids"], self.validation_ids))
        self.assertTrue(torch.equal(recorded["generation_noise"], p.declared_noise()))
        self.assertEqual((len(self.training_ids), len(self.validation_ids)), (5277, 565))
        self.assertEqual(report["source_fingerprint"], w.fingerprints()["source_fingerprint"])
        self.assertEqual(report["sources_sha256"]["four_residual"], w.BASELINE_SOURCE_SHA256)
        self.assertTrue(report["width_only_change"])
        self.assertFalse(report["official_test_loaded"])
        self.assertFalse(report["unseen_audit_bank_used"])
        self.assertFalse(report["failed_reference_audit_used"])
        self.assertTrue(all(p.file_sha256(Path(path)) == value for path, value in report["protected_assets_unchanged"].items()))
        final = torch.load(CACHE.parent / "checkpoint_2400.pt", map_location="cpu", weights_only=True)
        baseline_final = torch.load(CACHE.parent.parent / "fours_residual_v1/checkpoint_2400.pt", map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(final["training_rng_state"], baseline_final["training_rng_state"]))
        self.assertEqual(final["optimizer"]["param_groups"][0]["lr"], baseline_final["optimizer"]["param_groups"][0]["lr"])
        self.assertTrue(all(value["step"].item() == 2400 for value in final["optimizer"]["state"].values()))

    def test_all_21_raw_and_ema_validation_records_recompute(self):
        model = w._new_model()
        for kind in ("raw", "ema"):
            checkpoints = self.recorded[kind + "_checkpoints"]
            self.assertEqual([entry["step"] for entry in checkpoints], list(range(0, 2401, 120)))
            for checkpoint, history in zip(checkpoints, self.recorded["report"]["history"]):
                self.assertEqual(checkpoint["state_sha256"], d._state_sha256(checkpoint["state"]))
                model.load_state_dict(checkpoint["state"], strict=True)
                self.assertEqual(p.evaluate_both(model, self.validation, self.times, self.corruption), history[kind])

    def test_all100_raw_and_ema_samples_reproduce_without_training(self):
        model = w._new_model()
        for kind in ("raw", "ema"):
            model.load_state_dict(self.recorded[kind + "_checkpoints"][-1]["state"], strict=True)
            with patch.object(d, "train_batch", side_effect=AssertionError("No additional training")):
                samples = p.generate(model, self.recorded["generation_noise"])
            self.assertTrue(torch.equal(samples, self.recorded[kind + "_samples"]))
            self.assertEqual(p.nearest_training(samples, self.training), self.recorded["report"][kind + "_diversity"])

    def test_checkpoint_storage_and_incremental_records(self):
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
