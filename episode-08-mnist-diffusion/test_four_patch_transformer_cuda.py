"""CPU preflight plus explicitly released GPU checks; synthetic updates only."""
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import diffusion as d
import four_patch_transformer_cuda as c


def synthetic_codes(batch=2):
    return torch.arange(batch * c.LENGTH).reshape(batch, c.LENGTH).remainder(16).long()


class PatchTransformerCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = c.cpu_runtime()
        cls.runtime.__enter__()
        cls.ready = c.prepare()

    @classmethod
    def tearDownClass(cls):
        cls.runtime.__exit__(None, None, None)

    def test_all16_bit_patterns_and_real_binary_roundtrip(self):
        codes = torch.arange(16)[:, None].expand(-1, 196).clone()
        images = c.codes_to_images(codes)
        for number in range(16):
            expected = torch.tensor([bool(number & weight) for weight in (1, 2, 4, 8)]).float().reshape(2, 2)
            self.assertTrue(torch.equal(images[number, 0, :2, :2], expected))
        self.assertTrue(torch.equal(c.images_to_codes(images), codes))
        for name in ("training_binary", "validation_binary"):
            real = self.ready["inputs"][name]
            self.assertTrue(torch.equal(c.codes_to_images(c.images_to_codes(real)), real))
        boundary = torch.full((1, 1, 28, 28), .5)
        boundary[0, 0, 0, 0] = torch.nextafter(torch.tensor(.5), torch.tensor(0.))
        self.assertEqual(c.images_to_codes(boundary)[0, 0].item(), 14)
        for invalid in (codes.float(), torch.full((1, 196), c.BOS), torch.zeros(1, 195, dtype=torch.long)):
            with self.assertRaises(ValueError):
                c.codes_to_images(invalid)

    def test_spatial_basis_and_cross_patch_boundaries_have_expected_codes(self):
        # Assert against image coordinates independently of either codec's inverse.
        basis = torch.zeros(4, 1, 28, 28)
        for index, (row, column) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            basis[index, 0, row, column] = 1.
        expected_basis = torch.zeros(4, 196, dtype=torch.long)
        expected_basis[:, 0] = torch.tensor([1, 2, 4, 8])
        self.assertTrue(torch.equal(c.images_to_codes(basis), expected_basis))
        self.assertTrue(torch.equal(c.codes_to_images(expected_basis), basis))
        image = torch.zeros(1, 1, 28, 28)
        for row, column in ((0, 1), (0, 2), (1, 1), (1, 2), (1, 27),
                            (2, 0), (2, 1), (2, 2), (2, 27), (27, 26), (27, 27)):
            image[0, 0, row, column] = 1.
        expected = torch.zeros(1, 196, dtype=torch.long)
        for position, value in ((0, 10), (1, 5), (13, 8), (14, 3), (15, 1), (27, 2), (195, 12)):
            expected[0, position] = value
        self.assertTrue(torch.equal(c.images_to_codes(image), expected))
        self.assertTrue(torch.equal(c.codes_to_images(expected), image))

    def test_teacher_prefix_alignment_causality_and_nontrivial_past(self):
        model = c.new_model().eval()
        codes = synthetic_codes()
        conditions = c.teacher_inputs(codes)
        self.assertTrue(torch.equal(conditions[:, 0], torch.full((2,), c.BOS)))
        self.assertTrue(torch.equal(conditions[:, 1:], codes[:, :-1]))
        with torch.inference_mode():
            base = model(codes)
            self.assertTrue(torch.equal(base, model.forward_inputs(conditions)))
            # Alter current target and every future target: prediction through73 cannot move.
            future = codes.clone()
            future[:, 73:] = (future[:, 73:] + 7) % 16
            self.assertTrue(torch.equal(base[:, :74], model(future)[:, :74]))
            past = codes.clone()
            past[:, 5] = (past[:, 5] + 3) % 16
            changed = model(past)
            self.assertTrue(torch.equal(base[:, :6], changed[:, :6]))
            self.assertGreater((base[:, 6:] - changed[:, 6:]).abs().max().item(), 1e-5)
            for prefix in (1, 2, 27, 74, 196):
                torch.testing.assert_close(model(codes[:, :prefix])[:, -1], base[:, prefix - 1], atol=8e-7, rtol=1e-5)

    def test_future_gradients_at_position_embedding_activations_are_zero(self):
        model = c.new_model().eval()
        activations = []

        def capture(module, arguments, output):
            # This is N x POSITION x width, not the shared vocabulary weight.
            activations.append(output)

        handle = model.token_embedding.register_forward_hook(capture)
        try:
            logits = model(synthetic_codes(1))
        finally:
            handle.remove()
        self.assertEqual(len(activations), 1)
        self.assertEqual(activations[0].shape, (1, 196, 128))
        for position in (0, 73, 194):
            with self.subTest(position=position):
                gradient, = torch.autograd.grad(logits[0, position, 5], activations[0],
                                                retain_graph=position != 194)
                self.assertEqual(torch.count_nonzero(gradient[:, position + 1:]).item(), 0)
                self.assertGreater(gradient[:, position].abs().max().item(), 1e-5)
                if position:
                    self.assertGreater(gradient[:, :position].abs().max().item(), 1e-6)

    def test_sdpa_full_causality_cache_prefix_and_explicit_eval_dropout(self):
        model = c.new_model().eval()
        calls = []
        sdpa = c.F.scaled_dot_product_attention

        def observe(query, key, value, **arguments):
            calls.append((query.shape[-2], key.shape[-2], value.shape[-2],
                          arguments["is_causal"], arguments["dropout_p"]))
            return sdpa(query, key, value, **arguments)

        codes = synthetic_codes(1)
        with patch.object(c.F, "scaled_dot_product_attention", side_effect=observe), torch.no_grad():
            full = model(codes)
            self.assertEqual(calls, [(196, 196, 196, True, 0.)] * 4)
            calls.clear()
            cache = c.KVCache(model, 1)
            conditions = c.teacher_inputs(codes)
            for position in range(3):
                actual = cache.step(conditions[:, position])
                self.assertEqual(calls[-4:], [(1, position + 1, position + 1, False, 0.)] * 4)
                torch.testing.assert_close(actual, full[:, position], atol=8e-7, rtol=1e-5)
            calls.clear()
            with c.isolated_rng(43):
                model.train()
                model(codes[:, :3])
            self.assertEqual(calls, [(3, 3, 3, True, .1)] * 4)

    def test_all196_incremental_logits_cache_reset_and_modes(self):
        model = c.new_model()
        model.blocks[1].feedforward[2].eval()  # Mixed mode must also survive.
        modes = [module.training for module in model.modules()]
        before_rng = torch.get_rng_state().clone()
        before_state = c.cpu_clone(model.state_dict())
        codes = synthetic_codes()
        incremental = c.cached_teacher_logits(model, codes)
        with c.evaluating(model):
            full = model(codes)
        torch.testing.assert_close(incremental, full, atol=8e-7, rtol=1e-5)
        self.assertEqual(incremental.shape, (2, 196, 16))
        self.assertTrue(torch.equal(incremental, c.cached_teacher_logits(model, codes)))
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in before_state.items()))
        with self.assertRaises(ValueError):
            c.KVCache(model, 2)
        with c.evaluating(model):
            cache = c.KVCache(model, 2)
            with self.assertRaises(ValueError):
                cache.step(torch.zeros(2, dtype=torch.long))
            conditions = c.teacher_inputs(codes)
            for index in range(196):
                cache.step(conditions[:, index])
                self.assertEqual(cache.layers[0][0].shape, (2, 4, index + 1, 32))
            with self.assertRaises(ValueError):
                cache.step(codes[:, -1])

    def test_categorical_bounds_zero_probabilities_and_no_bos(self):
        probabilities = torch.zeros(4, 16, dtype=torch.float64)
        probabilities[:, 3], probabilities[:, 8] = .25, .75
        uniforms = torch.tensor([0., .25, .999999999999, 1.], dtype=torch.float64)
        self.assertEqual(c.categorical_quantile(probabilities, uniforms).tolist(), [3, 8, 8, 8])
        almost_normalized = probabilities * (1 - 2e-16)
        self.assertEqual(c.categorical_quantile(almost_normalized, torch.ones(4, dtype=torch.float64)).tolist(), [8] * 4)
        last = torch.zeros(1, 16, dtype=torch.float64)
        last[:, -1] = 1
        self.assertEqual(c.categorical_quantile(last, torch.ones(1, dtype=torch.float64)).item(), 15)
        for bad_p, bad_u in ((probabilities * 0, uniforms), (probabilities.float(), uniforms),
                              (probabilities, uniforms + 2), (probabilities[:, :15], uniforms),
                              (probabilities, uniforms.float()), (probabilities * math.nan, uniforms)):
            with self.assertRaises(ValueError):
                c.categorical_quantile(bad_p, bad_u)
        noise = torch.zeros(2, 1, 28, 28)
        noise[0, 0, 0, 0], noise[1, 0, 0, 0] = -100., 100.
        uniforms = c.noise_to_uniforms(noise)
        self.assertEqual(uniforms.shape, (2, 196))
        self.assertEqual(uniforms[0, 0].item(), 0.)
        self.assertEqual(uniforms[1, 0].item(), torch.nextafter(torch.tensor(1., dtype=torch.float64), torch.tensor(0., dtype=torch.float64)).item())

    def test_known100_generation_full_replay_uses_only_first196_values(self):
        model = c.new_model()
        model.blocks[2].attention.eval()
        modes = [module.training for module in model.modules()]
        state, rng = c.cpu_clone(model.state_dict()), torch.get_rng_state().clone()
        noise = self.ready["inputs"]["generation_noise"]
        actual = model.generate(noise)
        self.assertEqual(actual["codes"].shape, (100, 196))
        self.assertEqual(actual["code_grids"].shape, (100, 14, 14))
        self.assertTrue(bool(((actual["codes"] >= 0) & (actual["codes"] < 16)).all()))
        self.assertTrue(torch.equal(c.codes_to_images(actual["codes"]), actual["samples"]))
        self.assertTrue(torch.equal(actual["uniforms"], .5 * (1 + torch.erf(noise.flatten(1)[:, :196].double() / math.sqrt(2)))))
        replay = c.verify_full_replay(model, actual)
        self.assertEqual(replay["differing_decisions"], 0)
        self.assertEqual(replay["decisions"], 19600)
        altered = noise[:2].clone()
        altered.flatten(1)[:, 196:] = 100.
        first = model.generate(noise[:2])
        second = model.generate(altered)
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in state.items()))

    def test_import_factory_initialization_independent_blocks_and_rng(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("Import/factory file I/O")), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("No CPU-build GPU query")):
            spec = importlib.util.spec_from_file_location("isolated_patch_import", c.__file__)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            first, second = module.new_model(), module.new_model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(first.training)
        self.assertTrue(all(param.device.type == "cpu" and param.dtype == torch.float32 for param in first.parameters()))
        self.assertTrue(all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items()))
        for index in range(1, 4):
            left = first.blocks[0].attention.qkv.weight
            right = first.blocks[index].attention.qkv.weight
            self.assertNotEqual(left.data_ptr(), right.data_ptr())
            self.assertFalse(torch.equal(left, right))
        self.assertEqual(len(first.blocks), 4)
        for module in first.modules():
            if isinstance(module, nn.Linear):
                self.assertTrue(torch.equal(module.bias, torch.zeros_like(module.bias)))
                self.assertAlmostEqual(module.weight.std().item(), .02, delta=.002)
            if isinstance(module, nn.LayerNorm):
                self.assertTrue(torch.equal(module.weight, torch.ones_like(module.weight)))
                self.assertTrue(torch.equal(module.bias, torch.zeros_like(module.bias)))

    def test_frozen_inputs_split_hashes_and_no_shuffle_or_noise_regeneration(self):
        rng = torch.get_rng_state().clone()
        load_mnist = d.load_mnist

        def train_only(root, split):
            self.assertEqual(split, "train")
            return load_mnist(root, split)

        with patch.object(torch, "randperm", side_effect=AssertionError("No reshuffle")), \
             patch.object(torch, "randn", side_effect=AssertionError("No new noise bank")), \
             patch.object(torch, "manual_seed", side_effect=AssertionError("No data regeneration")), \
             patch.object(d, "load_mnist", side_effect=train_only):
            ready = c.prepare()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(c.file_sha256(c.PARENT / "declared_inputs.pt"), c.PARENT_INPUT_SHA)
        self.assertEqual(c.file_sha256(c.PARENT / "pilot.pt"), c.PARENT_PILOT_SHA)
        self.assertEqual(len(c._parent_cache()["report"]["protected_assets_unchanged"]), 136)
        self.assertGreaterEqual(len(ready["protected"]), 140)
        for name in c.INPUT_NAMES:
            self.assertTrue(torch.equal(ready["inputs"][name], self.ready["inputs"][name]), name)
        self.assertEqual(ready["inputs"]["batch_indices"].shape, (2400, 100))
        self.assertEqual(ready["training_codes"].shape, (5277, 196))
        self.assertEqual(ready["validation_codes"].shape, (565, 196))
        with patch.object(c, "file_sha256", return_value="changed"):
            with self.assertRaises(ValueError):
                c.dependencies()
        clean, labels = load_mnist(d.ROOT, "train")
        corrupt = dict(ready["inputs"])
        corrupt["batch_indices"] = corrupt["batch_indices"].clone()
        corrupt["batch_indices"][0, 0] = (corrupt["batch_indices"][0, 0] + 1) % 5277
        with self.assertRaisesRegex(ValueError, "tensor hash"):
            c.validate_inputs(corrupt, c._parent_cache(), clean, labels)

    def test_synthetic_optimizer_ema_density_schedule_and_cpu_snapshots(self):
        with c.isolated_rng(43):
            model = c.new_model()
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer = c.new_optimizer(model)
            first = c.cpu_clone(model.state_dict())
            loss = c.train_batch(model, optimizer, synthetic_codes())
            self.assertTrue(math.isfinite(loss["nll_nats_per_patch"]))
            self.assertFalse(torch.equal(first["head.weight"], model.head.weight))
            c.update_ema(ema, model)
            torch.testing.assert_close(ema.head.weight, first["head.weight"] * .995 + model.head.weight * .005)
            for group in optimizer.param_groups:
                self.assertEqual(group["betas"], (.9, .95))
                self.assertEqual(group["eps"], 1e-8)
                for param in group["params"]:
                    self.assertEqual(group["weight_decay"], .01 if param.ndim >= 2 else 0.)
            checkpoint = c.snapshot(120, model, ema, optimizer, {"synthetic_only": True})
            saved = io.BytesIO()
            torch.save(checkpoint, saved)
            saved.seek(0)
            restored = torch.load(saved, map_location="cpu", weights_only=True)
            portable = c.new_model().eval()
            portable.load_state_dict(restored["raw_state"], strict=True)
            codes = synthetic_codes()
            torch.testing.assert_close(c.cached_teacher_logits(portable, codes),
                                       c.cached_teacher_logits(model, codes), atol=0, rtol=0)
            c.train_batch(model, optimizer, codes)
            self.assertFalse(torch.equal(checkpoint["raw_state"]["head.weight"], model.head.weight))

            def assert_cpu(value):
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device.type, "cpu")
                elif isinstance(value, dict):
                    for item in value.values():
                        assert_cpu(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        assert_cpu(item)

            assert_cpu(restored)
            self.assertTrue(restored["optimizer"]["state"])
            self.assertEqual(restored["rng"]["cuda"], [])
        for step, rate in ((1, 3e-6), (100, 3e-4), (1200, 3e-4), (2400, 3e-6)):
            self.assertAlmostEqual(c.learning_rate(step), rate, places=14)
        metric = c.density_metrics(math.log(16))
        self.assertAlmostEqual(metric["bits_per_image"], 784)
        self.assertAlmostEqual(metric["nll_nats_per_pixel"], math.log(2))
        for invalid in (0, 2401, 1.):
            with self.assertRaises(ValueError):
                c.learning_rate(invalid)

    def test_uniform16_way_cross_entropy_is_one_bit_per_pixel(self):
        model = c.new_model().eval()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
        codes = synthetic_codes()
        with torch.inference_mode():
            logits = model(codes)
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
        self.assertTrue(torch.equal(logits.softmax(-1), torch.full_like(logits, 1 / 16)))
        metrics = c.evaluate(model, codes)
        # evaluate intentionally accumulates float32 CE sums; allow reduction roundoff.
        self.assertAlmostEqual(metrics["nll_nats_per_patch"], math.log(16), delta=1e-6)
        self.assertAlmostEqual(metrics["nll_nats_per_pixel"] / math.log(2), 1., places=6)
        self.assertAlmostEqual(metrics["bits_per_image"], 784., places=3)

    def test_optimizer_covers_parameters_once_and_clip_step_ema_order(self):
        with c.isolated_rng(43):
            model = c.new_model()
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer = c.new_optimizer(model)
            all_parameters = list(model.parameters())
            grouped = [param for group in optimizer.param_groups for param in group["params"]]
            identities = [id(param) for param in grouped]
            self.assertEqual(len(identities), len(all_parameters))
            self.assertEqual(len(set(identities)), len(identities))
            self.assertEqual(set(identities), {id(param) for param in all_parameters})
            for group in optimizer.param_groups:
                for param in group["params"]:
                    self.assertEqual(group["weight_decay"], .01 if param.ndim >= 2 else 0.)
            first_ema = c.cpu_clone(ema.state_dict())
            events = []
            clip, step, update = nn.utils.clip_grad_norm_, optimizer.step, c.update_ema

            def observe_clip(parameters, max_norm, **arguments):
                parameters = list(parameters)
                self.assertEqual(events, [])
                self.assertEqual({id(param) for param in parameters}, set(identities))
                self.assertTrue(all(param.grad is not None for param in parameters))
                self.assertEqual(max_norm, 1.)
                self.assertTrue(arguments["error_if_nonfinite"])
                norm = clip(parameters, max_norm, **arguments)
                post_norm = torch.linalg.vector_norm(torch.stack([param.grad.norm() for param in parameters]))
                self.assertLessEqual(post_norm.item(), 1. + 1e-6)
                events.append("clip")
                return norm

            def observe_step(*arguments, **keywords):
                self.assertEqual(events, ["clip"])
                self.assertTrue(all(torch.equal(value, ema.state_dict()[name]) for name, value in first_ema.items()))
                result = step(*arguments, **keywords)
                events.append("step")
                return result

            def observe_ema(target, source):
                self.assertEqual(events, ["clip", "step"])
                self.assertIs(target, ema)
                self.assertIs(source, model)
                self.assertFalse(torch.equal(first_ema["head.weight"], source.head.weight))
                update(target, source)
                events.append("ema")

            with patch.object(nn.utils, "clip_grad_norm_", side_effect=observe_clip), \
                 patch.object(optimizer, "step", side_effect=observe_step), \
                 patch.object(c, "update_ema", side_effect=observe_ema):
                loss = c.train_update(model, ema, optimizer, synthetic_codes())
            self.assertTrue(math.isfinite(loss["nll_nats_per_patch"]))
            self.assertEqual(events, ["clip", "step", "ema"])
            for name, actual in ema.state_dict().items():
                torch.testing.assert_close(actual, .995 * first_ema[name] + .005 * model.state_dict()[name])

    def test_guards_run_before_data_cuda_queries_or_writes(self):
        with patch.object(c, "prepare", side_effect=AssertionError("No data")), \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("No GPU query")), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("No GPU query")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("No writes")):
            with self.assertRaises(ValueError):
                c.run(c.OUTPUT.parent / "wrong")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    c.run()
            with self.assertRaises(RuntimeError):
                c.run()
            with self.assertRaises(RuntimeError):
                c.run(train_authorized=True)
            with self.assertRaises(RuntimeError):
                c.benchmark_cuda()
            with patch.dict(c.os.environ, {"CUBLAS_WORKSPACE_CONFIG": "invalid"}):
                with self.assertRaises(RuntimeError):
                    c.benchmark_cuda(gpu_released=True)
            with patch.dict(c.os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
                with self.assertRaises(RuntimeError):
                    c.benchmark_cuda(gpu_released=True)  # CPU Torch cannot pass version guard.
        with self.assertRaises(ValueError):
            c.load_generator("best")

    def test_both_banks_retained_before_equivalence_failure_and_loader_rejects(self):
        import pilot_fours as p
        model = c.new_model()
        noise = self.ready["inputs"]["generation_noise"]
        codes = synthetic_codes(100)
        generated = {"samples": c.codes_to_images(codes), "codes": codes,
                     "code_grids": codes.reshape(100, 14, 14), "uniforms": c.noise_to_uniforms(noise),
                     "cached_logits": torch.zeros(100, 196, 16)}
        checkpoint = c.snapshot(2400, model, model, c.new_optimizer(model), {})
        checkpoints = [{**checkpoint, "step": step} for step in range(0, 2401, 120)]
        source, protected = self.ready["source"], self.ready["protected"]
        report = {"config": c.CONFIG, **source, "updates": 2400,
                  "protected_assets_unchanged": protected}
        with tempfile.TemporaryDirectory(prefix="patch-transformer-cpu-") as temporary:
            output = Path(temporary)

            def fail_after_both(portable, bank):
                for kind in ("raw", "ema"):
                    for suffix in ("_generation.pt", "_all100.png"):
                        self.assertTrue((output / (kind + suffix)).is_file())
                self.assertTrue((output / "generation_pending.json").is_file())
                return {"differing_decisions": 1, "decisions": 19600}

            with patch.object(c, "generate", return_value=generated), \
                 patch.object(c, "verify_full_replay", side_effect=fail_after_both):
                with self.assertRaises(c.SamplingEquivalenceError):
                    c.persist_final(output, {"raw": model, "ema": model}, noise, report, checkpoints)
            cache = torch.load(output / "pilot.pt", map_location="cpu", weights_only=True)
            self.assertEqual(cache["report"]["sampling_verification"], "FAILED")
            self.assertEqual(len(cache["report"]["sampling_failures"]), 2)
            for kind in ("raw", "ema"):
                self.assertTrue(torch.equal(cache[kind + "_codes"], codes))
                self.assertTrue(torch.equal(cache[kind + "_samples"], generated["samples"]))
                self.assertEqual(p.file_sha256(output / (kind + "_all100.png")), c.file_sha256(output / (kind + "_all100.png")))
            with patch.object(c, "OUTPUT", output), patch.object(c, "dependencies", return_value=(source, protected)):
                with self.assertRaisesRegex(ValueError, "failed or changed"):
                    c.load_generator("raw")
            with self.assertRaises(FileExistsError):
                c.persist_final(output, {"raw": model, "ema": model}, noise, report, checkpoints)

    def test_portable_loader_readonly_eval_no_optimizer_rng_or_writes(self):
        model = c.new_model().eval()
        noise = self.ready["inputs"]["generation_noise"]
        generated = c.generate(model, noise)
        checkpoint = c.snapshot(2400, model, model, c.new_optimizer(model), {})
        checkpoints = [{**checkpoint, "step": step} for step in range(0, 2401, 120)]
        source, protected = self.ready["source"], self.ready["protected"]
        report = {"config": c.CONFIG, **source, "updates": 2400,
                  "protected_assets_unchanged": protected}
        with tempfile.TemporaryDirectory(prefix="patch-transformer-portable-") as temporary:
            output = Path(temporary)
            with patch.object(c, "generate", return_value=generated):
                final = c.persist_final(output, {"raw": model, "ema": model}, noise, report, checkpoints)
            self.assertEqual(final["sampling_verification"], "VERIFIED")
            before = {path.name: c.file_sha256(path) for path in output.iterdir()}
            rng = torch.get_rng_state().clone()
            with patch.object(c, "OUTPUT", output), patch.object(c, "dependencies", return_value=(source, protected)), \
                 patch.object(torch.optim, "AdamW", side_effect=AssertionError("No optimizer")), \
                 patch.object(c, "train_batch", side_effect=AssertionError("No updates")), \
                 patch.object(c, "_write_pt", side_effect=AssertionError("No writes")), \
                 patch.object(c, "_write_json", side_effect=AssertionError("No writes")):
                for kind in ("raw", "ema"):
                    loaded = c.load_generator(kind)
                    self.assertFalse(loaded.training)
                    self.assertTrue(all(not param.requires_grad for param in loaded.parameters()))
                    actual = loaded.generate(noise)
                    for name in generated:
                        self.assertTrue(torch.equal(actual[name], generated[name]), name)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(before, {path.name: c.file_sha256(path) for path in output.iterdir()})


@unittest.skipUnless(torch.version.cuda is not None and c.os.environ.get("PATCH_TRANSFORMER_GPU_RELEASED") == "1",
                     "Requires explicit GPU release and the reserved CUDA interpreter")
class PatchTransformerCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c._require_cuda_release(True)  # Config/version guard precedes every GPU query.
        if not torch.cuda.is_available():
            raise AssertionError("Released GPU unavailable")

    def assert_same_rng(self, before, after):
        self.assertTrue(torch.equal(before["cpu"], after["cpu"]))
        self.assertEqual(len(before["cuda"]), len(after["cuda"]))
        for left, right in zip(before["cuda"], after["cuda"], strict=True):
            self.assertTrue(torch.equal(left, right))

    def test_runtime_factory_rng_float32_and_private_dropout(self):
        before = c.rng_snapshot(cuda=True)
        flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                 torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        with c.cuda_runtime(gpu_released=True):
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            factory_rng = c.rng_snapshot(cuda=True)
            model = c.new_model().cuda()
            self.assert_same_rng(factory_rng, c.rng_snapshot(cuda=True))
            self.assertTrue(all(param.dtype == torch.float32 for param in model.parameters()))
            codes = synthetic_codes().cuda()
            with torch.no_grad():
                torch.manual_seed(43)
                initial_dropout_rng = c.rng_snapshot(cuda=True)
                first = model(codes)
                after_dropout_rng = c.rng_snapshot(cuda=True)
                self.assertFalse(torch.equal(initial_dropout_rng["cuda"][0], after_dropout_rng["cuda"][0]))
                self.assertFalse(torch.equal(first, model(codes)))
                torch.manual_seed(43)
                self.assertTrue(torch.equal(first, model(codes)))
            self.assertEqual(first.dtype, torch.float32)
        self.assert_same_rng(before, c.rng_snapshot(cuda=True))
        self.assertEqual(flags, (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                                 torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic))

    def test_gpu_math_causality_activation_gradient_and_cpu_agreement(self):
        with c.cuda_runtime(gpu_released=True):
            cpu = c.new_model().eval()
            gpu = copy.deepcopy(cpu).cuda()
            codes = synthetic_codes(1)
            captured, arguments = [], []
            hook = gpu.token_embedding.register_forward_hook(lambda module, inputs, output: captured.append(output))
            sdpa = c.F.scaled_dot_product_attention

            def observe(query, key, value, **kwargs):
                arguments.append((query.dtype, kwargs["is_causal"], kwargs["dropout_p"]))
                return sdpa(query, key, value, **kwargs)

            try:
                with patch.object(c.F, "scaled_dot_product_attention", side_effect=observe):
                    logits = gpu(codes.cuda())
            finally:
                hook.remove()
            self.assertEqual(arguments, [(torch.float32, True, 0.)] * 4)
            gradient, = torch.autograd.grad(logits[0, 73, 5], captured[0])
            self.assertEqual(gradient.shape, (1, 196, 128))
            self.assertEqual(torch.count_nonzero(gradient[:, 74:]).item(), 0)
            self.assertGreater(gradient[:, :73].abs().max().item(), 1e-6)
            with torch.no_grad():
                changed = codes.clone()
                changed[:, 73:] = (changed[:, 73:] + 7) % 16
                self.assertTrue(torch.equal(logits[:, :74], gpu(changed.cuda())[:, :74]))
                torch.testing.assert_close(logits.cpu(), cpu(codes), atol=3e-6, rtol=2e-5)

    def test_synthetic_update_cpu_snapshot_and_portable_kv_replay(self):
        with c.cuda_runtime(gpu_released=True):
            ready = c.prepare()
            raw = c.new_model().cuda()
            ema = copy.deepcopy(raw).eval().requires_grad_(False)
            optimizer = c.new_optimizer(raw)
            torch.manual_seed(43)
            loss = c.train_update(raw, ema, optimizer, synthetic_codes().cuda())
            self.assertTrue(math.isfinite(loss["nll_nats_per_patch"]))
            checkpoint = c.snapshot(1, raw, ema, optimizer, loss, cuda=True)

            def assert_cpu(value):
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device.type, "cpu")
                elif isinstance(value, dict):
                    for item in value.values():
                        assert_cpu(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        assert_cpu(item)

            assert_cpu(checkpoint)
            self.assertTrue(checkpoint["optimizer"]["state"])
            self.assertEqual(len(checkpoint["rng"]["cuda"]), torch.cuda.device_count())
            saved = io.BytesIO()
            torch.save(checkpoint, saved)
            saved.seek(0)
            restored = torch.load(saved, map_location="cpu", weights_only=True)
            portable = c.new_model().eval().requires_grad_(False)
            portable.load_state_dict(restored["raw_state"], strict=True)
            rng = c.rng_snapshot(cuda=True)
            actual = portable.generate(ready["inputs"]["generation_noise"][:2])
            self.assertEqual(c.verify_full_replay(portable, actual)["differing_decisions"], 0)
            self.assert_same_rng(rng, c.rng_snapshot(cuda=True))
            with c.evaluating(portable):
                torch.testing.assert_close(c.cached_teacher_logits(portable, actual["codes"]),
                                           portable(actual["codes"]), atol=1e-6, rtol=1e-5)
            c.verify_hashes(ready["protected"])
            with patch.object(c, "prepare", side_effect=AssertionError("No real training")):
                with self.assertRaises(RuntimeError):
                    c.run(gpu_released=True)


if __name__ == "__main__":
    unittest.main()
