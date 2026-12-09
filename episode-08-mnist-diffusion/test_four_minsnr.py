"""Synthetic objective/preflight contracts; complete recorded QA after freeze.

Run with Python -B to avoid bytecode writes. Never launches real-data training.
"""
import copy
import importlib
import io
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_residual as r
import four_minsnr as m


class MinSNRPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)

    def test_weights_algebra_all_levels_and_endpoints(self):
        alpha = d.SCHEDULE.alpha_bar.double()
        snr = alpha / (1 - alpha)
        expected = torch.minimum(snr, torch.full_like(snr, 5)) / (snr + 1)
        self.assertTrue(torch.allclose(m.min_snr_weight(alpha), expected, atol=2e-16, rtol=1e-14))
        endpoints = m.min_snr_weight(torch.tensor([0., 1., 5 / 6], dtype=torch.float64))
        torch.testing.assert_close(endpoints, torch.tensor([0., 0., 5 / 6], dtype=torch.float64))
        self.assertTrue(bool((m.min_snr_weight(alpha) >= 0).all()))
        self.assertLess(m.min_snr_weight(alpha)[199].item(), 1e-7)
        self.assertLess(m.min_snr_weight(alpha)[0].item(), .003)

    def test_weight_domain_rejections(self):
        for value in (None, [0., 1.], torch.tensor(0.5), torch.empty(0), torch.ones(2, 1),
                      torch.tensor([1]), torch.tensor([True]), torch.tensor([-1e-6]),
                      torch.tensor([1.00001]), torch.tensor([float("nan")]), torch.tensor([float("inf")])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.min_snr_weight(value)

    def test_explicit_per_image_weighted_scalar_oracle_no_normalization(self):
        prediction = torch.linspace(-2., 3., 3 * 784).reshape(3, 1, 28, 28)
        target = prediction.cos() * .3
        times = torch.tensor([0, 63, 199])
        oracle = 0.
        for image in range(3):
            pixels = 0.
            for row in range(28):
                for column in range(28):
                    error = float(prediction[image, 0, row, column]) - float(target[image, 0, row, column])
                    pixels += error * error
            alpha = float(d.SCHEDULE.alpha_bar[times[image]])
            oracle += (pixels / 784) * min(alpha, 5 * (1 - alpha))
        actual = m.weighted_v_mse(prediction, target, times).item()
        self.assertAlmostEqual(actual, oracle / 3, places=7)
        ordinary = F.mse_loss(prediction, target).item()
        self.assertGreater(abs(actual - ordinary), .1)
        weights = m.min_snr_weight(d.SCHEDULE.alpha_bar[times])
        normalized = (((prediction - target).square().flatten(1).mean(1) * weights).sum() / weights.sum()).item()
        self.assertGreater(abs(actual - normalized), .1)
        for invalid in (torch.tensor([0, 1]), torch.tensor([0., 63., 199.]), torch.tensor([-1, 63, 199]), torch.tensor([0, 63, 200])):
            with self.assertRaises(ValueError):
                m.weighted_v_mse(prediction, target, invalid)
        with self.assertRaises(ValueError):
            m.weighted_v_mse(prediction, target[:2], times)

    def test_import_and_factory_are_pure_and_exact_B_init(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("No import/factory IO")), \
                patch.object(torch.optim, "Adam", side_effect=AssertionError("No optimizer")):
            importlib.reload(m)
            model = m._new_model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(type(model), r.ResidualUNet)
        self.assertEqual(sum(value.numel() for value in model.parameters()), 157585)
        self.assertEqual(d._state_sha256(d.clone_state(model)), m.BASE_INIT_SHA256)
        self.assertFalse(any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules()))
        original_fields = {key: value for key, value in m.CONFIG.items() if key in r.CONFIG}
        self.assertEqual({**original_fields, "experiment": r.CONFIG["experiment"], "loss": r.CONFIG["loss"]}, r.CONFIG)
        self.assertEqual(m.CONFIG["min_snr_gamma"], 5)

    def test_training_corruption_rng_and_optimizer_are_frozen_when_loss_is_unweighted(self):
        # Disposable synthetic models: replacing only the scalar must recover d.
        clean = torch.rand((3, 1, 28, 28), generator=torch.Generator().manual_seed(901))
        first, second = m._new_model(), r._new_model()
        left, right = torch.optim.Adam(first.parameters(), lr=.001), torch.optim.Adam(second.parameters(), lr=.001)
        g1, g2 = torch.Generator().manual_seed(43), torch.Generator().manual_seed(43)
        rng, clean_before = torch.get_rng_state().clone(), clean.clone()
        with patch.object(m, "weighted_v_mse", side_effect=lambda prediction, target, times: F.mse_loss(prediction, target)):
            observed = m.train_batch(first, left, clean, g1)
        expected = d.train_batch(second, right, clean, g2)
        self.assertEqual(observed, expected)
        self.assertEqual(d._state_sha256(d.clone_state(first)), d._state_sha256(d.clone_state(second)))
        self.assertTrue(torch.equal(g1.get_state(), g2.get_state()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(clean, clean_before))

    def test_weighted_gradients_finite_synthetic_update_and_ema(self):
        model = m._new_model()
        averaged = copy.deepcopy(model).eval().requires_grad_(False)
        before = d.clone_state(model)
        clean = torch.rand((3, 1, 28, 28), generator=torch.Generator().manual_seed(902))
        optimizer = torch.optim.Adam(model.parameters(), lr=o.learning_rate(1))
        loss = m.train_batch(model, optimizer, clean, torch.Generator().manual_seed(43))
        self.assertTrue(math.isfinite(loss) and loss > 0)
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()))
        self.assertGreater(model.out_conv.weight.grad.abs().sum().item(), 0.)
        o.update_ema(averaged, model)
        for name, value in averaged.state_dict().items():
            torch.testing.assert_close(value, before[name] * .995 + model.state_dict()[name] * .005, atol=2e-7, rtol=1e-5)
            self.assertNotEqual(value.data_ptr(), model.state_dict()[name].data_ptr())
        self.assertEqual(o.learning_rate(1200), .001)
        self.assertEqual(o.learning_rate(2400), 1e-5)

    def test_sampling_and_inference_math_are_frozen(self):
        model, control = m._new_model(), r._new_model()
        noise = p.declared_noise()[:2]
        before, rng = d.clone_state(model), torch.get_rng_state().clone()
        observed, expected = d.ddim_sample(model, noise, steps=32), d.ddim_sample(control, noise, steps=32)
        for name in observed:
            self.assertTrue(torch.equal(observed[name], expected[name]))
        self.assertTrue(torch.equal(observed["trajectory"][0], noise))
        self.assertEqual(observed["timesteps"].tolist(), torch.linspace(199, 0, 32, dtype=torch.float64).round().long().tolist() + [-1])
        times = torch.tensor([0, 199])
        features = model.forward_features(noise, times)
        alpha = d.SCHEDULE.extract(times, 2)
        self.assertTrue(torch.equal(features["noise_pred"], (1 - alpha).sqrt() * noise + alpha.sqrt() * features["v_pred"]))
        self.assertTrue(torch.equal(d.predict_x0_from_v(noise, times, features["v_pred"], clip=False), alpha.sqrt() * noise - (1 - alpha).sqrt() * features["v_pred"]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(d._state_sha256(before), d._state_sha256(d.clone_state(model)))
        self.assertTrue(model.training)

    def test_unweighted_metric_and_fixed_t199_oracle_synthetic(self):
        model = m._new_model().train()
        generator = torch.Generator().manual_seed(903)
        clean = torch.rand((3, 1, 28, 28), generator=generator)
        noise = torch.randn(clean.shape, generator=generator)
        times = torch.tensor([0, 100, 199])
        rng = torch.get_rng_state().clone()
        unweighted, weighted = m.evaluate(model, clean, times, noise)
        self.assertEqual(unweighted, p.evaluate_both(model, clean, times, noise))
        x0, alpha = 2 * clean - 1, d.SCHEDULE.extract(times, 3)
        target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
        expected = m.weighted_v_mse(torch.zeros_like(target), target, times).item()
        self.assertAlmostEqual(weighted["weighted_v_mse"], expected, places=7)
        terminal = m.evaluate_terminal(model, clean, noise)
        t199 = torch.full((3,), 199, dtype=torch.long)
        a199 = d.SCHEDULE.extract(t199, 3)
        noisy = a199.sqrt() * x0 + (1 - a199).sqrt() * noise
        target199 = a199.sqrt() * noise - (1 - a199).sqrt() * x0
        recovered = a199.sqrt() * noisy  # Initialized frozen B has zero v head.
        self.assertEqual(terminal["v_mse"], target199.square().sum().item() / target199.numel())
        self.assertEqual(terminal["normalized_x0_mse_unclipped"], (recovered - x0).square().sum().item() / x0.numel())
        self.assertEqual(terminal["normalized_x0_mse_clipped"], (recovered.clamp(-1, 1) - x0).square().sum().item() / x0.numel())
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_dependencies_inputs_and_tamper_refusal(self):
        sources = m.verify_dependencies()
        self.assertEqual({name: sources["sources_sha256"][name] for name in m.PINNED_SOURCES}, m.PINNED_SOURCES)
        inputs = torch.load(m.BASE / "declared_inputs.pt", map_location="cpu", weights_only=True)
        m.verify_inputs(inputs)
        self.assertTrue(torch.equal(inputs["generation_noise"], p.declared_noise()))
        self.assertTrue(torch.equal(inputs["batch_indices"], p.batch_indices(5277)))
        changed = dict(inputs)
        changed["batch_indices"] = inputs["batch_indices"].roll(1, 0)
        with self.assertRaises(ValueError):
            m.verify_inputs(changed)
        with patch.object(p, "file_sha256", return_value="wrong"), self.assertRaises(ValueError):
            m.verify_dependencies()

    def test_readonly_real_data_preflight_no_optimizer_training_sampling_or_writes(self):
        load = d.load_mnist
        rng = torch.get_rng_state().clone()
        output_existed = m.OUTPUT.exists()
        def training_only(root, split):
            self.assertEqual(split, "train")
            return load(root, split)
        def readonly_open(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError("Preflight cannot write: " + str(path))
            return original_open(path, mode, *args, **kwargs)
        original_open = Path.open
        with patch.object(torch.optim, "Adam", side_effect=AssertionError("No optimizer")), \
                patch.object(m, "train_batch", side_effect=AssertionError("No real-data training")), \
                patch.object(d, "train_batch", side_effect=AssertionError("No real-data training")), \
                patch.object(p, "generate", side_effect=AssertionError("No samples")), \
                patch.object(d, "load_mnist", side_effect=training_only), \
                patch.object(Path, "open", readonly_open):
            ready = m.preflight()
        self.assertEqual(ready["real_updates_performed"], 0)
        self.assertEqual(ready["parameter_count"], 157585)
        self.assertEqual((ready["training_count"], ready["validation_count"]), (5277, 565))
        self.assertEqual(ready["base_protected_count"], 14)
        self.assertGreaterEqual(ready["protected_hashes"], 109)
        self.assertGreater(ready["initial_terminal_t199_validation"]["v_mse"], 0.)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(m.OUTPUT.exists(), output_existed)

    def test_output_refusal_before_any_preparation(self):
        with patch.object(m, "prepare", side_effect=AssertionError("No data/model access")):
            with self.assertRaises(ValueError):
                m.run(m.FOLDER / "code/wrong")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    m.run()
        for kind in ("best", "RAW", None):
            with self.assertRaises(ValueError):
                m.load_generator(kind)

    def test_cli_defaults_readonly_train_requires_explicit_flag(self):
        with patch.object(m, "preflight", return_value={"ready": True}) as preflight, \
                patch.object(m, "run") as run, patch("sys.stdout", new_callable=io.StringIO):
            with patch("sys.argv", ["four_minsnr.py"]):
                m.main()
            preflight.assert_called_once_with()
            run.assert_not_called()
            with patch("sys.argv", ["four_minsnr.py", "--train"]):
                m.main()
            run.assert_called_once_with()

    def test_inference_loader_final2400_provenance_rejection_no_optimizer_or_rng(self):
        # In-memory frozen fixture tests the actual verifier before real training.
        current, model = m.fingerprints(), m._new_model()
        state = d.clone_state(model)
        inputs = torch.load(m.BASE / "declared_inputs.pt", map_location="cpu", weights_only=True)
        unweighted = {"v_mse": 0., "epsilon_mse": 0.}
        weighted = {"weighted_v_mse": 0.}
        terminal = {"v_mse": 0., "normalized_x0_mse_unclipped": 0., "normalized_x0_mse_clipped": 0.}
        history = [{"step": step, "raw": unweighted, "ema": unweighted,
                    "weighted_validation": {"raw": weighted, "ema": weighted},
                    "terminal_t199_validation": {"raw": terminal, "ema": terminal}} for step in m.STEPS]
        report = {**current, "config": copy.deepcopy(m.CONFIG), "final_candidate_step": 2400,
                  "updates": 2400, "parameter_count": 157585, "base_pilot_sha256": m.BASE_PILOT_SHA256,
                  "inputs_sha256": m.INPUT_SHA256, "protected_assets_unchanged": {},
                  "official_test_loaded": False, "unseen_audit_bank_used": False, "history": history}
        cache = {"report": report, **{name: inputs[name] for name in ("training_ids", "validation_ids", "generation_noise")}}
        freeze = {**current, "final_candidate_step": 2400, "protected_assets_unchanged": {},
                  "files_sha256": {name: "fixture" for name in ("pilot.pt", "metrics.json", "declaration.json", "declared_inputs.pt", "raw_all100.png", "ema_all100.png",
                                   *[f"checkpoint_{step:04d}.pt" for step in m.STEPS])}}
        for kind in ("raw", "ema"):
            cache[kind + "_checkpoints"] = [{"step": step, "state": state, "state_sha256": m.BASE_INIT_SHA256,
                                             "unweighted_validation": unweighted, "weighted_validation": weighted,
                                             "terminal_t199_validation": terminal} for step in m.STEPS]
            cache[kind + "_samples"] = torch.zeros((100, 1, 28, 28))
            freeze[kind + "_state_sha256"] = m.BASE_INIT_SHA256
            freeze[kind + "_samples_sha256"] = d._tensor_sha256(cache[kind + "_samples"])
        rng = torch.get_rng_state().clone()
        def inference_load(path, *args, **kwargs):
            self.assertEqual(Path(path).name, "pilot.pt")
            self.assertIs(kwargs["weights_only"], True)
            return cache
        with patch.object(m, "verify_dependencies", return_value=current), patch.object(m, "verify_hashes"), \
                patch.object(Path, "read_text", side_effect=lambda *args, **kwargs: json.dumps(freeze)), \
                patch.object(torch, "load", side_effect=inference_load), \
                patch.object(torch.optim, "Adam", side_effect=AssertionError("No optimizer construction")), \
                patch.object(m, "train_batch", side_effect=AssertionError("No training")), \
                patch.object(Path, "open", side_effect=AssertionError("No writes")):
            for kind in ("raw", "ema"):
                loaded = m.load_generator(kind)
                self.assertFalse(loaded.training)
                self.assertTrue(all(not value.requires_grad for value in loaded.parameters()))
                self.assertEqual(d._state_sha256(d.clone_state(loaded)), m.BASE_INIT_SHA256)
            for target, key, wrong in ((freeze, "config_sha256", "tampered"),
                                       (freeze, "final_candidate_step", 1200),
                                       (report["config"], "min_snr_gamma", 6),
                                       (cache["raw_checkpoints"][-1], "step", 2280),
                                       (cache["raw_checkpoints"][-1], "state_sha256", "tampered")):
                original = target[key]
                try:
                    target[key] = wrong
                    with self.assertRaises(ValueError):
                        m.load_generator()
                finally:
                    target[key] = original
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))


@unittest.skipUnless((m.OUTPUT / "freeze.json").is_file(), "Ablation has not been explicitly trained and frozen")
class RecordedMinSNRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        cls.cache = m.frozen_cache()
        cls.inputs = torch.load(m.OUTPUT / "declared_inputs.pt", map_location="cpu", weights_only=True)
        clean, labels = d.load_mnist(d.ROOT, "train")
        cls.train_ids, cls.val_ids = p.four_split_ids(labels)
        cls.training, cls.validation = clean[cls.train_ids].clone(), clean[cls.val_ids].clone()

    def test_every_raw_ema_checkpoint_and_all_three_validation_records_recompute(self):
        model = m._new_model()
        for kind in ("raw", "ema"):
            bank = self.cache[kind + "_checkpoints"]
            self.assertEqual([entry["step"] for entry in bank], list(m.STEPS))
            for entry, metric in zip(bank, self.cache["report"]["history"]):
                with self.subTest(kind=kind, step=entry["step"]):
                    model.load_state_dict(entry["state"], strict=True)
                    raw, weighted = m.evaluate(model, self.validation, self.inputs["validation_t"], self.inputs["validation_noise"])
                    terminal = m.evaluate_terminal(model, self.validation, self.inputs["validation_noise"])
                    self.assertEqual(raw, entry["unweighted_validation"])
                    self.assertEqual(weighted, entry["weighted_validation"])
                    self.assertEqual(terminal, entry["terminal_t199_validation"])
                    self.assertEqual(raw, metric[kind])
                    saved = torch.load(m.OUTPUT / f"checkpoint_{entry['step']:04d}.pt", map_location="cpu", weights_only=True)
                    self.assertEqual(saved["metrics"], metric)
                    self.assertEqual(d._state_sha256(saved[kind + "_state"]), entry["state_sha256"])
                    self.assertEqual(saved["step"], entry["step"])
                    self.assertEqual(saved["optimizer"]["param_groups"][0]["lr"], .001 if not entry["step"] else o.learning_rate(entry["step"]))
                    self.assertTrue(all(value["step"].item() == entry["step"] for value in saved["optimizer"]["state"].values()))
                    # Recreate all corruption RNG draws without model updates.
                    generator = torch.Generator().manual_seed(43)
                    for _ in range(entry["step"]):
                        torch.randint(0, 200, (100,), generator=generator)
                        torch.randn((100, 1, 28, 28), generator=generator)
                    self.assertTrue(torch.equal(generator.get_state(), saved["training_rng_state"]))

    def test_all100_raw_ema_regenerate_final_only_no_optimizer_rng_or_writes(self):
        for kind in ("raw", "ema"):
            rng = torch.get_rng_state().clone()
            original_load = torch.load
            def inference_load(path, *args, **kwargs):
                self.assertEqual(Path(path).name, "pilot.pt")
                return original_load(path, *args, **kwargs)
            with patch.object(torch.optim, "Adam", side_effect=AssertionError("No inference optimizer")), \
                    patch.object(m, "train_batch", side_effect=AssertionError("No training")), \
                    patch.object(torch, "load", side_effect=inference_load):
                model = m.load_generator(kind)
                samples = p.generate(model, self.inputs["generation_noise"])
            self.assertFalse(model.training)
            self.assertTrue(all(not value.requires_grad for value in model.parameters()))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(tuple(samples.shape), (100, 1, 28, 28))
            self.assertTrue(torch.equal(samples, self.cache[kind + "_samples"]))
            self.assertEqual(p.nearest_training(samples, self.training), self.cache["report"][kind + "_diversity"])

    def test_inputs_training_weighted_ema_every_record_and_freeze_consistency(self):
        report = self.cache["report"]
        m.verify_inputs(self.inputs)
        self.assertTrue(torch.equal(self.inputs["training_ids"], self.train_ids))
        self.assertTrue(torch.equal(self.inputs["validation_ids"], self.val_ids))
        self.assertEqual(report, json.loads((m.OUTPUT / "metrics.json").read_text(encoding="utf-8")))
        declaration = json.loads((m.OUTPUT / "declaration.json").read_text(encoding="utf-8"))
        self.assertTrue(all(report[name] == value for name, value in declaration.items()))
        losses = report["training_weighted_v_losses"]
        self.assertEqual(len(losses), 2400)
        self.assertIsNone(report["history"][0]["training_weighted_v_ema"])
        loss_ema = None
        metrics = {entry["step"]: entry for entry in report["history"]}
        for step, loss in enumerate(losses, 1):
            self.assertIs(type(loss), float)
            self.assertTrue(math.isfinite(loss) and loss >= 0.)
            loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
            if step % 120 == 0:
                self.assertEqual(loss_ema, metrics[step]["training_weighted_v_ema"])
        for kind in ("raw", "ema"):
            bank = self.cache[kind + "_checkpoints"]
            for previous, current in zip(bank, bank[1:]):
                self.assertNotEqual(previous["state_sha256"], current["state_sha256"])
        m.verify_hashes(report["protected_assets_unchanged"])
        self.assertEqual(report["quality_gate"], m.QUALITY_GATE)
        self.assertFalse(report["official_test_loaded"])
        self.assertFalse(report["unseen_audit_bank_used"])


if __name__ == "__main__":
    unittest.main()
