"""Preflight continuation contracts; actual-cache tests enable only after freeze."""
import copy
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_long as l


class LongPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)

    def test_schedule_endpoints_domain_and_shape(self):
        self.assertEqual(l.learning_rate(2400), 1e-5)
        self.assertAlmostEqual(l.learning_rate(2401), 1e-5 + (.0002 - 1e-5) / 120)
        self.assertEqual(l.learning_rate(2520), .0002)
        self.assertEqual(l.learning_rate(2521), .0002)
        self.assertEqual(l.learning_rate(9600), .0002)
        self.assertLess(l.learning_rate(9601), .0002)
        self.assertAlmostEqual(l.learning_rate(10800), .000105)
        self.assertEqual(l.learning_rate(12000), 1e-5)
        values = [l.learning_rate(step) for step in range(9600, 12001)]
        self.assertTrue(all(left >= right for left, right in zip(values, values[1:])))
        for invalid in (2399, 12001, True, 2400., "2400"):
            with self.assertRaises(ValueError):
                l.learning_rate(invalid)

    def test_import_and_factory_are_rng_and_filesystem_pure(self):
        state = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("No import/factory writes or reads")):
            importlib.reload(l)
            model = l._new_model()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(sum(value.numel() for value in model.parameters()), 157585)

    def test_frozen_dependencies_and_tamper_rejection(self):
        actual = l.verify_dependencies()
        self.assertEqual({name: actual["sources_sha256"][name] for name in l.PINNED_SOURCES}, l.PINNED_SOURCES)
        with patch.object(p, "file_sha256", return_value="wrong"):
            with self.assertRaises(ValueError):
                l.verify_dependencies()
            with self.assertRaises(ValueError):
                l.verify_hashes({"unchanged": "expected"})

    def test_exact_actual_restore_adam_rng_ema_and_independent_storage(self):
        base, _, _ = l.verified_base()
        before, rng = l.tree_sha256(base), torch.get_rng_state().clone()
        raw, ema, optimizer, generator = l.restore_state(base)
        self.assertEqual(l.tree_sha256(optimizer.state_dict()), l.tree_sha256(base["optimizer"]))
        self.assertTrue(torch.equal(generator.get_state(), base["training_rng_state"]))
        self.assertEqual(d._state_sha256(d.clone_state(raw)), d._state_sha256(base["raw_state"]))
        self.assertEqual(d._state_sha256(d.clone_state(ema)), d._state_sha256(base["ema_state"]))
        self.assertEqual(l.tree_sha256(base), before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(raw.training)
        self.assertFalse(ema.training)
        self.assertTrue(all(not value.requires_grad for value in ema.parameters()))
        for name, value in raw.state_dict().items():
            self.assertNotEqual(value.data_ptr(), ema.state_dict()[name].data_ptr())
            self.assertNotEqual(value.data_ptr(), base["raw_state"][name].data_ptr())
        for name, value in optimizer.state_dict()["state"].items():
            self.assertNotEqual(value["exp_avg"].data_ptr(), base["optimizer"]["state"][name]["exp_avg"].data_ptr())

    def test_extended_batches_keep_original_prefix(self):
        original = torch.load(l.BASE_FOLDER / "declared_inputs.pt", map_location="cpu", weights_only=True)
        batches = p.batch_indices(5277, updates=12000)
        self.assertEqual(tuple(batches.shape), (12000, 100))
        self.assertTrue(torch.equal(batches[:2400], original["batch_indices"]))
        self.assertFalse(torch.equal(batches[2400:4800], batches[:2400]))

    def test_tiny_synthetic_resume_exactly_matches_uninterrupted(self):
        # Four updates on two synthetic images, never MNIST; test serialization boundary.
        clean = torch.rand((2, 1, 28, 28), generator=torch.Generator().manual_seed(901))
        raw = l._new_model()
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(raw.parameters(), lr=1e-5)
        generator = torch.Generator().manual_seed(43)

        def update(parts, step):
            model, averaged, opt, noise = parts
            opt.param_groups[0]["lr"] = l.learning_rate(2400 + step)
            loss = d.train_batch(model, opt, clean, noise)
            o.update_ema(averaged, model)
            return loss

        parts = raw, ema, optimizer, generator
        update(parts, 1)
        update(parts, 2)
        saved = {"step": 2, "raw_state": d.clone_state(raw), "ema_state": d.clone_state(ema),
                 "optimizer": copy.deepcopy(optimizer.state_dict()), "training_rng_state": generator.get_state().clone()}
        resumed = l.restore_state(saved)
        for step in (3, 4):
            self.assertEqual(update(parts, step), update(resumed, step))
        self.assertEqual(d._state_sha256(d.clone_state(raw)), d._state_sha256(d.clone_state(resumed[0])))
        self.assertEqual(d._state_sha256(d.clone_state(ema)), d._state_sha256(d.clone_state(resumed[1])))
        self.assertEqual(l.tree_sha256(optimizer.state_dict()), l.tree_sha256(resumed[2].state_dict()))
        self.assertTrue(torch.equal(generator.get_state(), resumed[3].get_state()))

    def test_readonly_preflight_evaluates_actual_B_with_no_training(self):
        with patch.object(d, "train_batch", side_effect=AssertionError("Real training must await main")), patch.object(p, "generate", side_effect=AssertionError("No sampling in preflight")):
            ready = l.preflight()
        self.assertEqual(ready["real_updates_performed"], 0)
        self.assertEqual(ready["additional_updates"], 9600)
        self.assertEqual(ready["base_checkpoint_sha256"], l.BASE_CHECKPOINT_SHA256)
        self.assertEqual(ready["validation"]["raw"]["v_mse"], .1027719198333371)

    def test_output_scope_refuse_overwrite_and_loader_domain(self):
        with patch.object(l, "prepare", side_effect=AssertionError("No training/data access")):
            with self.assertRaises(ValueError):
                l.run(d.ROOT / d.EPISODE / "code/wrong")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    l.run()
        with self.assertRaises(ValueError):
            l.load_generator("best")


@unittest.skipUnless((l.OUTPUT / "freeze.json").is_file(), "Continuation has not been explicitly launched and frozen")
class RecordedLongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.cache = torch.load(l.OUTPUT / "pilot.pt", map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        cls.training_ids, cls.validation_ids = p.four_split_ids(labels)
        cls.training, cls.validation = clean[cls.training_ids], clean[cls.validation_ids]
        order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
        selected = labels[order] == 4
        times, noise = d.fixed_noise(6000, 44)
        cls.times, cls.noise = times[selected], noise[selected]

    def test_final_full_validation_and_all100_samples_recompute(self):
        self.assertEqual([entry["step"] for entry in self.cache["report"]["history"]], list(range(2400, 12001, 240)))
        for kind in ("raw", "ema"):
            rng = torch.get_rng_state().clone()
            with patch.object(torch.optim, "Adam", side_effect=AssertionError("Loader must not construct optimizer")), patch.object(d, "train_batch", side_effect=AssertionError("No extra training")):
                model = l.load_generator(kind)
                measured = p.evaluate_both(model, self.validation, self.times, self.noise)
                samples = p.generate(model, self.cache["generation_noise"])
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(model.training)
            self.assertEqual(measured, self.cache["report"]["history"][-1][kind])
            self.assertTrue(torch.equal(samples, self.cache[kind + "_samples"]))
            self.assertEqual(p.nearest_training(samples, self.training), self.cache["report"][kind + "_diversity"])

    def test_checkpoint_metrics_are_separate_and_exact_for_all17_states(self):
        model = l._new_model()
        for kind in ("raw", "ema"):
            checkpoints = self.cache[kind + "_checkpoints"]
            self.assertEqual([entry["step"] for entry in checkpoints], list(range(2400, 12001, 600)))
            for entry in checkpoints:
                self.assertEqual(d._state_sha256(entry["state"]), entry["state_sha256"])
                model.load_state_dict(entry["state"], strict=True)
                measured = p.evaluate_both(model, self.validation, self.times, self.noise)
                self.assertEqual(measured, entry["metrics"])
                saved = torch.load(l.OUTPUT / f"checkpoint_{entry['step']:05d}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(measured, saved["metrics"][kind])
                self.assertEqual(d._state_sha256(saved[kind + "_state"]), entry["state_sha256"])
                self.assertTrue(all(state["step"].item() == entry["step"] for state in saved["optimizer"]["state"].values()))

    def test_final_inputs_provenance_rng_and_adam_steps(self):
        report = self.cache["report"]
        self.assertEqual(report["config"], l.CONFIG)
        self.assertEqual(report["additional_updates"], 9600)
        self.assertFalse(report["official_test_loaded"])
        self.assertFalse(report["unseen_audit_bank_used"])
        l.verify_hashes(report["protected_assets_unchanged"])
        self.assertEqual(report["source_fingerprint"], l.fingerprints()["source_fingerprint"])
        inputs = torch.load(l.OUTPUT / "declared_inputs.pt", map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(inputs["batch_indices"], p.batch_indices(5277, updates=12000)))
        self.assertTrue(torch.equal(inputs["generation_noise"], p.declared_noise()))
        self.assertTrue(torch.equal(inputs["training_ids"], self.training_ids))
        self.assertTrue(torch.equal(inputs["validation_ids"], self.validation_ids))
        self.assertTrue(torch.equal(inputs["validation_t"], self.times))
        self.assertTrue(torch.equal(inputs["validation_noise"], self.noise))
        final = torch.load(l.OUTPUT / "checkpoint_12000.pt", map_location="cpu", weights_only=True)
        self.assertTrue(all(value["step"].item() == 12000 for value in final["optimizer"]["state"].values()))
        self.assertEqual(final["optimizer"]["param_groups"][0]["lr"], 1e-5)


if __name__ == "__main__":
    unittest.main()
