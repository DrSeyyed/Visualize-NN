"""Episode 08 fixtures, independent math, native previews and real-cache audit.

No training, downloading, film export or permanent QA assets. The real-cache
tests activate automatically once the training owner supplies verified_run.pt.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from rendering import adapters_diffusion as adapters
from rendering.native import SCALE, SIZE


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "episode-08-mnist-diffusion" / "diffusion.py"
CACHE_PATH = MODEL_PATH.parent / "code" / "verified_run.pt"
COUNTS = (144, 8192, 9216, 9216, 9216, 8192, 4608, 144)
FRAME_INDICES = (1, 24, 25, 1200, 2400)


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _alpha_bar():
    """Independent scalar cosine construction, including the capped final beta."""
    ideal = np.array([math.cos((i / 200 + .008) / 1.008 * math.pi / 2) ** 2 for i in range(201)])
    ideal /= ideal[0]
    beta = np.minimum(1 - ideal[1:] / ideal[:-1], .999)
    return torch.from_numpy(np.cumprod(1 - beta).astype(np.float32))


def _manual_features(state, pixels, timesteps):
    """Direct functional operations; no model forward or helper calls."""
    frequencies = torch.exp(-math.log(10000) * torch.arange(8, dtype=torch.float32) / 7)
    angles = timesteps.float()[:, None] * frequencies
    embedding = F.linear(F.silu(F.linear(torch.cat((angles.sin(), angles.cos()), 1),
                                         state["time_mlp.0.weight"], state["time_mlp.0.bias"])),
                         state["time_mlp.2.weight"], state["time_mlp.2.bias"])

    def block(x, name, norm, projection, *, stride=1, padding=1, dilation=1, transpose=False):
        operation = F.conv_transpose2d if transpose else F.conv2d
        x = operation(x, state[name + ".weight"], state[name + ".bias"], stride=stride,
                      padding=padding, dilation=dilation)
        x = F.group_norm(x, 4, state[norm + ".weight"], state[norm + ".bias"], eps=1e-5)
        time_signal = F.linear(embedding, state[projection + ".weight"], state[projection + ".bias"])
        return F.silu(x + time_signal[:, :, None, None])

    encoder = block(pixels, "in_conv", "norm_encoder", "time_encoder")
    down = block(encoder, "down", "norm_down", "time_down", stride=2)
    base = block(down, "mid", "norm_mid", "time_mid")
    branch1 = block(base, "mid_dilated", "norm_mid_dilated", "time_mid", padding=2, dilation=2)
    residual1 = base + branch1
    branch2 = block(residual1, "mid_global", "norm_mid_global", "time_mid", padding=4, dilation=4)
    mid = residual1 + branch2
    up = block(mid, "up", "norm_up", "time_up", stride=2, transpose=True)
    concat = torch.cat((up, encoder), 1)
    merged = block(concat, "merge", "norm_merged", "time_merged")
    velocity = F.conv2d(merged, state["out_conv.weight"], state["out_conv.bias"], padding=1)
    alpha = _alpha_bar()[timesteps, None, None, None]
    return dict(input=pixels, time_embedding=embedding, encoder=encoder, down=down,
                mid_base=base, mid_branch1=branch1, mid_residual1=residual1,
                mid_branch2=branch2, mid=mid, up=up, concat=concat, merged=merged,
                v_pred=velocity, noise_pred=(1 - alpha).sqrt() * pixels + alpha.sqrt() * velocity)


def _manual_ddim(state, start, steps=32):
    alpha = _alpha_bar()
    times = torch.linspace(199, 0, steps, dtype=torch.float64).round().long().tolist() + [-1]
    x, trajectory = start.clone(), [start.clone()]
    with torch.inference_mode():
        for current, previous in zip(times[:-1], times[1:]):
            velocity = _manual_features(state, x, torch.full((len(x),), current, dtype=torch.long))["v_pred"]
            clean = (alpha[current].sqrt() * x - (1 - alpha[current]).sqrt() * velocity).clamp(-1, 1)
            epsilon = (x - alpha[current].sqrt() * clean) / (1 - alpha[current]).sqrt()
            previous_alpha = alpha[previous] if previous >= 0 else torch.tensor(1.)
            x = previous_alpha.sqrt() * clean + (1 - previous_alpha).sqrt() * epsilon
            trajectory.append(x.clone())
    return (x + 1).div(2).clamp(0, 1), torch.stack(trajectory), times


def _fixture(root):
    """Use the current architecture with synthetic independent raw checkpoints."""
    folder = root / "episode-08-mnist-diffusion"
    (folder / "code").mkdir(parents=True)
    source = MODEL_PATH.read_text(encoding="utf-8")
    # The fixture loader intentionally has no training-run provenance claim.
    source += '\n\ndef load_run(path):\n    return torch.load(path, map_location="cpu", weights_only=True)\n'
    (folder / "diffusion.py").write_text(source, encoding="utf-8")
    (root / "film_standard.json").write_text(json.dumps(adapters.FILM_STANDARD), encoding="utf-8")
    module = adapters._model_module(folder / "diffusion.py")
    model = module._new_model()
    generator = torch.Generator().manual_seed(108)
    clean = torch.rand((256, 1, 28, 28), generator=generator)
    noise = torch.randn(clean.shape, generator=generator)
    t = torch.linspace(0, 199, 256).round().long()
    probe_clean, probe_noise, probe_t = clean[:20].clone(), noise[:20].clone(), t[::13][:20].clone()
    checkpoints, history = [], []
    for step in range(2401):
        state = {name: value.detach().clone() * (1 + step / 24000) for name, value in model.state_dict().items()}
        state["in_conv.weight"][0, 0, 0, :3] = torch.tensor([0., .2, -.2])
        state["out_conv.bias"] += step * 1e-5
        monitor = 1.2 - .9 * step / 2400 + (.02 if step % 19 == 0 else 0.)
        training = None if step == 0 else 1.3 - step / 2400
        validation = monitor + .005 if step % 120 == 0 else None
        checkpoints.append({"step": step, "batch_size": 100, "images_seen": 100 * step,
                            "monitor_mse": monitor, "training_loss": training, "batch_loss": training,
                            "full_val_mse": validation, "state": state})
        if validation is not None:
            history.append({"step": step, "validation_mse": validation, "training_loss": training})
    cached = {"config": module.CONFIG.copy(), "data_split": {}, "film_standard": dict(adapters.FILM_STANDARD),
              "source_fingerprint": module.source_fingerprint(root), "checkpoints": checkpoints, "history": history,
              "probe_clean": probe_clean, "probe_noise": probe_noise, "probe_t": probe_t,
              "probe_noisy": module.q_sample(2 * probe_clean - 1, probe_t, probe_noise),
              "monitor_clean": clean, "monitor_noise": noise, "monitor_t": t,
              "generation_noise": module.generation_noise(), "test_metrics": {"mse": .23456}}
    cache = folder / "code" / "verified_run.pt"
    torch.save(cached, cache)
    return cache


def _assert_frame(test, replay, index):
    values = replay.frame_values(index)
    start = ((index - 1) // 24) % 4
    probe = ((index - 1) // 24) % 20
    test.assertEqual((values["noise_index"], values["probe_index"]), (start, probe))
    state = replay.checkpoints[index]["state"]
    with torch.inference_mode():
        expected = _manual_features(state, replay.probe_noisy[probe:probe + 1], replay.probe_t[probe:probe + 1])
    for name, feature in expected.items():
        np.testing.assert_allclose(values["features"][name], feature[0].numpy(), atol=2e-6, rtol=2e-5)
    sample, trajectory, times = _manual_ddim(state, replay.generation_noise[start:start + 1])
    np.testing.assert_allclose(values["sample"], sample[0].numpy(), atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(values["trajectory"], trajectory[:, 0].numpy(), atol=4e-6, rtol=2e-5)
    np.testing.assert_array_equal(values["timesteps"], times)
    np.testing.assert_array_equal(values["initial_noise"], replay.generation_noise[start].numpy())
    test.assertEqual(values["monitor_mse"], replay.checkpoints[index]["monitor_mse"])
    test.assertEqual(values["best_monitor_mse"], min(c["monitor_mse"] for c in replay.checkpoints[:index + 1]))
    test.assertEqual(values["training_loss"], replay.checkpoints[index]["training_loss"])
    for name, parameter in replay.model.state_dict().items():
        test.assertTrue(torch.equal(parameter, state[name]), name)
    return values


def _previews(test, adapter, prefix):
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    captions, text_boxes = [], []
    original_text = adapters.text

    def checked_text(draw, xy, value, size=20, colour=adapters.INK, bold=False, anchor="la"):
        bounds = draw.textbbox(xy, str(value), font=adapters.font(size, bold), anchor=anchor)
        test.assertGreaterEqual(bounds[0], 0, str(value))
        test.assertLessEqual(bounds[2], SIZE[0] / SCALE, str(value))
        test.assertGreaterEqual(bounds[1], 0, str(value))
        test.assertLessEqual(bounds[3], SIZE[1] / SCALE, str(value))
        if 145 <= xy[1] <= 548:
            panel = (32, 145, 1164, 548) if xy[0] < 1184 else (1184, 145, 1888, 548)
        elif 568 <= xy[1] <= 1040:
            panel = (32, 568, 1438, 1040) if xy[0] < 1458 else (1458, 568, 1888, 1040)
        else:
            panel = (0, 0, SIZE[0] / SCALE, SIZE[1] / SCALE)
        test.assertGreaterEqual(bounds[0], panel[0], str(value))
        test.assertGreaterEqual(bounds[1], panel[1], str(value))
        test.assertLessEqual(bounds[2], panel[2], str(value))
        test.assertLessEqual(bounds[3], panel[3], str(value))
        for previous, previous_value in text_boxes:
            overlap_x = min(bounds[2], previous[2]) - max(bounds[0], previous[0])
            overlap_y = min(bounds[3], previous[3]) - max(bounds[1], previous[1])
            test.assertFalse(overlap_x > .5 and overlap_y > .5, f"Text overlap: {value!s} / {previous_value}")
        text_boxes.append((bounds, str(value)))
        captions.append(str(value))
        original_text(draw, xy, value, size, colour, bold, anchor)

    for index in FRAME_INDICES:
        captions.clear()
        text_boxes.clear()
        started = time.perf_counter()
        with patch.object(adapters, "text", side_effect=checked_text):
            image = adapter["render"](index)
        test.assertEqual((image.size, image.mode), (SIZE, "RGB"))
        test.assertTrue(any("diffusion t =" in caption for caption in captions))
        test.assertTrue(any("malformed" in caption for caption in captions))
        test.assertIn("DERIVED EPSILON MSE", captions)
        test.assertIn("TRAIN v-MSE / EMA", captions)
        test.assertEqual(any(caption.startswith("TEST ") for caption in captions), index == 2400)
        values = adapter["replay"].frame_values(index)
        # Native generation pixels are exactly the sampler's output, scaled
        # from its 28x28 grid rather than from a 1080p finished frame.
        expected = int(np.clip(np.rint(values["sample"].reshape(28, 28)[0, 0] * 255), 0, 255))
        test.assertEqual(image.getpixel((round(923 * SCALE), round(283 * SCALE))), (expected,) * 3)
        path = directory / f"frame_{index}.png"
        image.save(path)
        image.close()
        print(f"NATIVE QA batch={index} elapsed={time.perf_counter() - started:.3f}s {path}", flush=True)
    return directory


@unittest.skipUnless(MODEL_PATH.is_file(), "Episode 08 model source is pending")
class SyntheticReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.original_threads))
        cls.temporary = tempfile.TemporaryDirectory(prefix="diffusion-replay-fixture-")
        cls.root = Path(cls.temporary.name)
        _fixture(cls.root)
        cls.tree_before = tuple(sorted(str(p.relative_to(cls.root)) for p in cls.root.rglob("*")))
        cls.source_hashes = {p: _hash(p) for p in cls.root.rglob("*") if p.is_file()}
        rng = torch.get_rng_state().clone()
        with patch("torch.optim.Adam", side_effect=AssertionError("Training forbidden")):
            cls.adapter = adapters.load_renderer(cls.root, 8)
        cls.rng_unchanged = torch.equal(rng, torch.get_rng_state())
        cls.replay = cls.adapter["replay"]

    @classmethod
    def tearDownClass(cls):
        cls.adapter = cls.replay = None
        cls.temporary.cleanup()
        torch.set_num_threads(cls.original_threads)

    def test_complete_batch_schedule_and_actual_sampler_per_frame(self):
        report = self.adapter["verify"]()
        self.assertEqual((report["frame_count"], report["checkpoint_count"], report["intro_held_frames"]), (2400, 2401, 0))
        self.assertEqual((report["workers"], self.adapter["workers"], report["ddim_steps"], report["diffusion_steps"]), (1, 1, 32, 200))
        np.testing.assert_array_equal(self.replay.frame_schedule(), np.arange(1, 2401))
        self.assertEqual([report["noise_sequence"][i - 1] for i in FRAME_INDICES], [0, 0, 1, 1, 3])
        seen = []
        placeholder = Image.new("RGB", SIZE)
        with patch.object(self.replay, "film_frame", side_effect=lambda i, n: (seen.append((i, n)) or placeholder)):
            for index in range(1, 2401):
                self.adapter["render"](index)
        placeholder.close()
        self.assertEqual(seen, [(i, ((i - 1) // 24) % 4) for i in range(1, 2401)])
        with patch.object(self.replay.module, "ddim_sample", wraps=self.replay.module.ddim_sample) as sampler:
            for index in FRAME_INDICES:
                self.replay.frame_values(index)
        self.assertEqual(sampler.call_count, len(FRAME_INDICES))
        self.assertTrue(all(call.kwargs == {"steps": 32} for call in sampler.call_args_list))
        for invalid in (0, -1, 2401, True, np.bool_(True), 1., "1"):
            with self.subTest(invalid=invalid), self.assertRaises(IndexError):
                self.adapter["render"](invalid)
        for episode in (7, 9, True, 8.):
            with self.assertRaises(ValueError):
                adapters.load_renderer(self.root, episode)

    def test_independent_network_ddim_features_and_raw_states(self):
        rng = torch.get_rng_state().clone()
        starts = self.replay.generation_noise.clone()
        noisy = self.replay.probe_noisy.clone()
        timesteps = self.replay.probe_t.clone()
        for index in FRAME_INDICES:
            _assert_frame(self, self.replay, index)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(starts, self.replay.generation_noise))
        self.assertTrue(torch.equal(noisy, self.replay.probe_noisy))
        self.assertTrue(torch.equal(timesteps, self.replay.probe_t))
        self.assertFalse(self.replay.model.training)
        self.assertTrue(self.rng_unchanged)
        self.assertTrue(np.all(np.diff(self.replay.best_monitor_mse) <= 0))
        self.assertTrue(np.any(np.diff(self.replay.live_monitor_mse) > 0))
        values0 = self.replay.frame_values(0)
        self.assertIsNone(values0["training_loss"])
        self.assertGreater(float(np.abs(values0["initial_noise"]).max()), 1.)

    def test_cosine_noising_time_conditioning_and_inverse(self):
        module = self.replay.module
        alpha = _alpha_bar()
        np.testing.assert_allclose(module.SCHEDULE.alpha_bar, alpha, rtol=0, atol=6e-8)
        clean, noise, t = self.replay.probe_clean, self.replay.probe_noise, self.replay.probe_t
        a = alpha[t, None, None, None]
        noisy = a.sqrt() * (2 * clean - 1) + (1 - a).sqrt() * noise
        np.testing.assert_allclose(self.replay.probe_noisy, noisy, rtol=0, atol=1e-7)
        np.testing.assert_allclose(module.predict_x0(noisy, t, noise, clip=False), 2 * clean - 1, rtol=0, atol=2e-5)
        velocity = a.sqrt() * noise - (1 - a).sqrt() * (2 * clean - 1)
        np.testing.assert_allclose(module.predict_x0_from_v(noisy, t, velocity, clip=False), 2 * clean - 1,
                                   rtol=0, atol=5e-7)
        np.testing.assert_allclose((1 - a).sqrt() * noisy + a.sqrt() * velocity, noise, rtol=0, atol=5e-7)
        self.replay.model.load_state_dict(self.replay.checkpoints[1200]["state"])
        with torch.inference_mode():
            x = noisy[:1].repeat(2, 1, 1, 1)
            features = self.replay.model.forward_features(x, torch.tensor([0, 199]))
        self.assertFalse(torch.equal(features["time_embedding"][0], features["time_embedding"][1]))
        self.assertFalse(torch.equal(features["noise_pred"][0], features["noise_pred"][1]))
        np.testing.assert_array_equal(features["mid_residual1"], features["mid_base"] + features["mid_branch1"])
        np.testing.assert_array_equal(features["mid"], features["mid_residual1"] + features["mid_branch2"])
        mixed_alpha = alpha[torch.tensor([0, 199]), None, None, None]
        np.testing.assert_array_equal(features["noise_pred"],
                                      (1 - mixed_alpha).sqrt() * features["input"] + mixed_alpha.sqrt() * features["v_pred"])

    def test_every_parameter_and_raw_curve_sign_bend_motion(self):
        report = self.adapter["verify"]()
        self.assertEqual(self.replay.weight_counts, COUNTS)
        self.assertEqual((self.replay.parameter_count, self.replay.matrix_count, self.replay.affine_bias_count), (54753, 5120, 705))
        self.assertEqual((report["normalization_affine_count"], report["bias_count"]), (352, 353))
        self.assertEqual(sum(COUNTS) + 5120 + 705, self.replay.parameter_count)
        # The same time_mid matrix is shared across three activations, drawn once.
        self.assertEqual(sum(name == "time_mid.weight" for name, _ in self.replay.matrices), 1)
        for index in FRAME_INDICES:
            for gap, (name, count) in enumerate(zip(self.replay.weight_names, COUNTS)):
                paths, styles, alphas = self.replay.curve_data(index, gap)
                vertices = paths.reshape(count, 33, 2)
                raw = self.replay.checkpoints[index]["state"][name].numpy()
                indices = np.indices(raw.shape).reshape(4, -1).T
                np.testing.assert_array_equal(self.replay.coefficient_indices[gap], indices)
                source, output = (indices[:, 0], indices[:, 1]) if gap == 5 else (indices[:, 1], indices[:, 0])
                left, right = self.replay.connection_layers[gap]
                offsets = (indices[:, 2] * raw.shape[3] + indices[:, 3] - (raw.shape[2] * raw.shape[3] - 1) / 2) * .22
                for endpoint, layer, units in ((0, left, source), (-1, right, output)):
                    expected = self.replay.positions[layer][units].copy()
                    expected[:, 1] += offsets
                    np.testing.assert_array_equal(vertices[:, endpoint], np.rint(expected * SCALE).astype(np.int32))
                weights = raw.ravel()
                np.testing.assert_array_equal(styles, np.where(weights > 0, 1, np.where(weights < 0, 2, 0)))
                previous = self.replay.checkpoints[index - 1]["state"][name].numpy().ravel()
                magnitude = np.clip(np.abs(weights) / self.replay.weight_scales[gap], 0, 1)
                rate = np.abs(weights - previous) / self.replay.motion_scales[gap]
                np.testing.assert_array_equal(alphas, np.clip(12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate), 0, 255).astype(np.uint8))
                middle = self.replay.geometry[gap][:, 16, 1] - np.sign(weights) * self.replay.bends[gap] * magnitude ** .46
                np.testing.assert_array_equal(vertices[:, 16, 1], np.rint(middle.astype(np.float32) * SCALE).astype(np.int32))
                self.assertTrue(np.all(alphas > 0))
        # Merge source nodes are the actual 32-channel (up, encoder) concatenation.
        self.assertEqual(self.replay.connection_layers[6], (9, 10))
        self.assertEqual(len(self.replay.positions[9]), 32)

    def test_reject_invalid_contract_and_authoritative_loader_first(self):
        cache = self.root / "episode-08-mnist-diffusion" / "code" / "verified_run.pt"
        cached = torch.load(cache, map_location="cpu", weights_only=True)
        adapters._validate_contract(cached, self.replay.model)
        for field, value in (("images_seen", 1), ("training_loss", -1.), ("full_val_mse", .3)):
            original = cached["checkpoints"][1][field]
            try:
                cached["checkpoints"][1][field] = value
                with self.assertRaises(ValueError):
                    adapters._validate_contract(cached, self.replay.model)
            finally:
                cached["checkpoints"][1][field] = original
        state = cached["checkpoints"][1]["state"]
        original = state["in_conv.weight"]
        try:
            state["in_conv.weight"] = cached["checkpoints"][0]["state"]["in_conv.weight"]
            with self.assertRaisesRegex(ValueError, "alias"):
                adapters._validate_contract(cached, self.replay.model)
        finally:
            state["in_conv.weight"] = original
        cached["test_metrics"]["mse"] = float("nan")
        with self.assertRaises(ValueError):
            adapters._validate_contract(cached, self.replay.model)
        module = Mock()
        module.load_run.side_effect = ValueError("authoritative rejection")
        with patch.object(adapters, "_model_module", return_value=module), self.assertRaisesRegex(ValueError, "authoritative rejection"):
            adapters.load_renderer(self.root, 8)
        module._new_model.assert_not_called()

    def test_native_layout_previews_and_immutable_inputs(self):
        report = self.adapter["verify"]()
        _previews(self, self.adapter, "diffusion-synthetic-native4k-qa-")
        self.assertEqual(self.adapter["verify"]()["source_sha256"], report["source_sha256"])
        self.assertEqual({p: _hash(p) for p in self.source_hashes}, self.source_hashes)
        self.assertEqual(tuple(sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))), self.tree_before)
        path = self.root / "film_standard.json"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "changed"):
                self.adapter["verify"]()
        finally:
            path.write_bytes(original)


@unittest.skipUnless(CACHE_PATH.is_file(), "Actual Episode 08 cache is still pending")
class RealCacheSmokeTests(unittest.TestCase):
    def test_real_network_generation_noise_mse_and_immutable_native_frames(self):
        original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, original_threads))
        self.addCleanup(torch.set_num_threads, original_threads)
        input_paths = (MODEL_PATH, CACHE_PATH, ROOT / "rendering" / "native.py", ROOT / "rendering" / "curve_backend.py")
        hashes = {path: _hash(path) for path in input_paths}
        rng = torch.get_rng_state().clone()
        with patch("torch.optim.Adam", side_effect=AssertionError("Training forbidden")):
            adapter = adapters.load_renderer(ROOT, 8)
        replay = adapter["replay"]
        report = adapter["verify"]()
        self.assertEqual((report["parameter_count"], report["kernel_coefficient_count"], report["time_matrix_count"],
                          report["affine_bias_count"]), (54753, 48928, 5120, 705))
        starts = replay.generation_noise.clone()
        for index in FRAME_INDICES:
            started = time.perf_counter()
            values = _assert_frame(self, replay, index)
            with torch.inference_mode():
                predicted = _manual_features(replay.checkpoints[index]["state"], replay.monitor_noisy, replay.monitor_t)["noise_pred"]
                mse = F.mse_loss(predicted, replay.monitor_noise).item()
            self.assertAlmostEqual(mse, values["monitor_mse"], places=6)
            print(f"REAL batch={index} start={values['noise_index']} probe_t={values['probe_t']} "
                  f"epsilonMSE={mse:.8f} best={values['best_monitor_mse']:.8f} "
                  f"DDIM32+independentQA={time.perf_counter()-started:.3f}s", flush=True)
        self.assertTrue(torch.equal(starts, replay.generation_noise))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        _previews(self, adapter, "diffusion-real-native4k-qa-")
        self.assertEqual({path: _hash(path) for path in hashes}, hashes)
        self.assertEqual(adapter["verify"]()["source_sha256"], report["source_sha256"])
        self.assertEqual(report["test_metrics"], replay.test_metrics)
        print(f"REAL VERIFIED: official test epsilon MSE={replay.test_metrics['mse']:.8f}; cache/source/native unchanged", flush=True)


if __name__ == "__main__":
    unittest.main()
