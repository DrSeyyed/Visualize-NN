"""Episode 06 contract tests; no training or video encoding.

Synthetic contract fixtures exercise the adapter without a completed training
run. When the real cache exists, first/middle/final native PNGs are also saved
in a fresh OS temporary directory and the source/cache hashes are checked.
Run: python -m unittest rendering.test_adapters_autoencoder -v
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from rendering import adapters_autoencoder as adapters
from rendering.curve_backend import load_curve_rasterizer
from rendering.native import SIZE, SCALE


ROOT = Path(__file__).resolve().parents[1]
COUNTS = (25088, 512, 512, 25088)
MODEL_SOURCE = '''"""Temporary inference-only model implementing the Episode 06 contract."""
import torch
from torch import nn

class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in
                                    zip((784, 32, 16, 32), (32, 16, 32, 784))])

    def forward_features(self, x):
        values = [x.flatten(1)]
        for i, layer in enumerate(self.layers):
            x = layer(values[-1])
            values.append(torch.sigmoid(x) if i == 3 else torch.relu(x))
        return values

    def forward(self, x):
        return self.forward_features(x)[-1]

def load_run(cache_path):
    return torch.load(cache_path, map_location="cpu", weights_only=True)
'''


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fixture(root):
    """Small shared-tensor fixtures are test data, never purported training."""
    folder = root / "episode-06-mnist-autoencoder"
    (folder / "code").mkdir(parents=True)
    (folder / "autoencoder.py").write_text(MODEL_SOURCE, encoding="utf-8")
    (root / "film_standard.json").write_text(json.dumps(adapters.FILM_STANDARD), encoding="utf-8")
    namespace = {}
    exec(MODEL_SOURCE, namespace)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        model = namespace["DenoisingAutoencoder"]()
    base = {name: value.detach().clone() for name, value in model.state_dict().items()}
    states = [base]
    for factor in (1.1, 1.3, 1.6):
        state = {name: value.clone() * factor for name, value in base.items()}
        # A true zero remains a rendered edge in the neutral plane.
        state["layers.0.weight"][0, 0] = 0
        states.append(state)
    generator = torch.Generator().manual_seed(106)
    clean = torch.rand((20, 784), generator=generator)
    noisy = (clean + torch.randn((20, 784), generator=generator) * .25).clamp(0, 1)
    checkpoints = []
    for step in range(2401):
        phase = 0 if step == 0 else 1 if step < 1200 else 2 if step < 2400 else 3
        state = dict(states[phase])
        # Small synthetic bias changes make adjacent fixture batch states
        # distinct without allocating a duplicate 51,200-weight bank per step.
        state["layers.1.bias"] = state["layers.1.bias"] + step * 1e-5
        monitor = .2 - .15 * step / 2400 + (.012 if step % 17 == 0 else 0)
        checkpoints.append({"step": step, "batch_size": 100, "images_seen": step * 100,
                            "training_loss": None if step == 0 else .23 - .18 * step / 2400,
                            "batch_loss": None if step == 0 else .24 - .18 * step / 2400,
                            "monitor_mse": monitor, "state": state})
    history = []
    for step in range(0, 2401, 120):
        value = checkpoints[step]["monitor_mse"] + .003
        history.append({"step": step, "validation_mse": value,
                        "training_loss": checkpoints[step]["training_loss"]})
        checkpoints[step]["full_val_mse"] = value
    cached = {"checkpoints": checkpoints, "history": history,
              "probe_clean": clean, "probe_noisy": noisy,
              "probe_y": torch.arange(10).repeat_interleave(2),
              "monitor_clean": clean.repeat(13, 1)[:256],
              "monitor_noisy": noisy.repeat(13, 1)[:256],
              "test_metrics": {"mse": .031234, "noisy_mse": .076543, "psnr_db": 15.05},
              "film_standard": adapters.FILM_STANDARD, "config": {},
              "source_fingerprint": "synthetic-contract-fixture"}
    path = folder / "code" / "verified_run.pt"
    torch.save(cached, path)
    return cached, path


class CurveBackendTests(unittest.TestCase):
    def test_native_abi_sign_planes_clipping_and_max_alpha(self):
        rasterize = load_curve_rasterizer()
        masks = np.zeros((3, 8, 8), np.uint8)
        paths = np.array([[[-2, 2], [5, 2]], [[1, 0], [1, 7]],
                          [[0, 0], [7, 7]], [[0, 0], [7, 7]]], np.int32)
        rasterize(masks, 8, 8, paths.reshape(4, -1),
                  np.array([0, 1, 2, 2], np.uint8),
                  np.array([70, 90, 100, 50], np.uint8), 4, 2)
        np.testing.assert_array_equal(masks[0, 2, :6], np.full(6, 70))
        self.assertEqual(masks[0, :, 6:].max(), 0)
        np.testing.assert_array_equal(masks[1, :, 1], np.full(8, 90))
        np.testing.assert_array_equal(np.diag(masks[2]), np.full(8, 100))

    def test_invalid_buffers_are_rejected_before_c(self):
        rasterize = load_curve_rasterizer()
        args = (np.zeros((3, 8, 8), np.uint8), 8, 8,
                np.zeros((1, 4), np.int32), np.ones(1, np.uint8),
                np.ones(1, np.uint8), 1, 2)
        for index, bad in ((0, np.zeros((1, 8, 8), np.uint8)),
                           (3, np.zeros((1, 4), np.float32)),
                           (4, np.array([3], np.uint8)), (6, 2), (7, 1)):
            changed = list(args)
            changed[index] = bad
            with self.subTest(argument=index), self.assertRaises((ValueError, TypeError)):
                rasterize(*changed)


class AutoencoderContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="autoencoder-contract-")
        cls.root = Path(cls.temporary.name)
        cls.cached, cls.cache_path = _fixture(cls.root)
        cls.source_hashes = {path: _hash(path) for path in (
            cls.cache_path, cls.root / "film_standard.json",
            cls.root / "episode-06-mnist-autoencoder" / "autoencoder.py")}
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.original_threads))
        with patch("torch.optim.Adam", side_effect=AssertionError("Retraining forbidden")), patch(
            "torch.optim.AdamW", side_effect=AssertionError("Retraining forbidden")
        ):
            cls.adapter = adapters.load_renderer(cls.root, 6)
        cls.replay = cls.adapter["replay"]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)
        cls.temporary.cleanup()

    def test_full_frame_schedule_probe_order_and_index_guards(self):
        report = self.adapter["verify"]()
        self.assertEqual(report["frame_schedule"], tuple(range(1, 2401)))
        self.assertEqual(report["probe_sequence"], tuple(((i - 1) // 24) % 20 for i in range(1, 2401)))
        self.assertEqual(self.adapter["workers"], 1)
        self.assertEqual(self.adapter["cache_path"], self.cache_path)
        seen = []
        placeholder = Image.new("RGB", SIZE)
        with patch.object(self.replay, "film_frame", side_effect=lambda i, p: (
            seen.append((i, p)) or placeholder
        )):
            for index in range(1, 2401):
                self.adapter["render"](index)
        self.assertEqual(seen, [(i, ((i - 1) // 24) % 20) for i in range(1, 2401)])
        placeholder.close()
        for index in (0, 2401, -1, True, np.bool_(True), 1.0, "1"):
            with self.subTest(index=index), self.assertRaises(IndexError):
                self.adapter["render"](index)

    def test_all_weight_indices_signs_bends_and_motion_use_actual_state(self):
        self.assertEqual(self.replay.weight_counts, COUNTS)
        self.assertEqual(self.replay.parameter_count, 52064)
        self.assertEqual(self.replay.bias_count, 864)
        scales = self.replay.weight_scales.copy(), self.replay.motion_scales.copy()
        for index in (1, 1200, 2400):
            for gap, count in enumerate(COUNTS):
                paths, styles, alphas = self.replay.curve_data(index, gap)
                vertices = paths.reshape(count, -1, 2)
                left, right = self.replay.positions[gap:gap + 2]
                np.testing.assert_array_equal(vertices[:, 0], np.rint(
                    np.tile(left, (len(right), 1)) * SCALE).astype(np.int32))
                np.testing.assert_array_equal(vertices[:, -1], np.rint(
                    np.repeat(right, len(left), axis=0) * SCALE).astype(np.int32))
                name = f"layers.{gap}.weight"
                weights = self.cached["checkpoints"][index]["state"][name].numpy().ravel()
                np.testing.assert_array_equal(styles, np.where(weights > 0, 1,
                                                               np.where(weights < 0, 2, 0)))
                self.assertEqual(len(alphas), count)
                self.assertTrue(np.all(alphas > 0), "No weight may be pruned")
                middle = vertices[:, vertices.shape[1] // 2, 1] / SCALE
                straight = self.replay.geometry[gap][:, vertices.shape[1] // 2, 1]
                bend = middle - straight
                self.assertTrue(np.all(bend[weights > 0] <= .5))
                self.assertTrue(np.all(bend[weights < 0] >= -.5))
                magnitude = np.clip(np.abs(weights) / self.replay.weight_scales[gap], 0, 1)
                previous = self.cached["checkpoints"][index - 1]["state"][name].numpy().ravel()
                rate = np.abs(weights - previous) / self.replay.motion_scales[gap]
                expected = 12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate)
                np.testing.assert_array_equal(alphas, np.clip(expected, 0, 255).astype(np.uint8))
        np.testing.assert_array_equal(scales[0], self.replay.weight_scales)
        np.testing.assert_array_equal(scales[1], self.replay.motion_scales)

    def test_pixels_activations_biases_and_metrics_are_model_values(self):
        for index in (1, 1200, 2400):
            probe = ((index - 1) // 24) % 20
            values = self.replay.frame_values(index, probe)
            model = self.replay.model
            model.load_state_dict(self.cached["checkpoints"][index]["state"], strict=True)
            with torch.inference_mode():
                expected = model.forward_features(self.cached["probe_noisy"][probe:probe + 1])
                # Independently apply every stored weight and bias in order.
                manual = self.cached["probe_noisy"][probe:probe + 1]
                for gap in range(4):
                    state = self.cached["checkpoints"][index]["state"]
                    manual = torch.nn.functional.linear(manual, state[f"layers.{gap}.weight"],
                                                         state[f"layers.{gap}.bias"])
                    manual = torch.sigmoid(manual) if gap == 3 else torch.relu(manual)
                    np.testing.assert_array_equal(values["features"][gap + 1], manual[0].numpy())
            for size, actual, wanted in zip((784, 32, 16, 32, 784), values["features"], expected):
                self.assertEqual(actual.shape, (size,))
                np.testing.assert_allclose(actual, wanted[0].numpy(), atol=0, rtol=0)
            np.testing.assert_array_equal(values["features"][0], self.cached["probe_noisy"][probe])
            np.testing.assert_array_equal(values["clean"], self.cached["probe_clean"][probe])
            self.assertFalse(np.array_equal(values["clean"], values["features"][0]))
            target = self.cached["probe_clean"][probe].numpy()
            self.assertAlmostEqual(values["probe_mse"], float(np.mean((values["features"][-1] - target) ** 2)))
            self.assertAlmostEqual(values["noisy_mse"], float(np.mean((values["features"][0] - target) ** 2)))
            checkpoint = self.cached["checkpoints"][index]
            self.assertEqual(values["training_loss"], checkpoint["training_loss"])
            self.assertEqual(values["monitor_mse"], checkpoint["monitor_mse"])
            self.assertEqual(values["best_monitor_mse"], min(
                c["monitor_mse"] for c in self.cached["checkpoints"][:index + 1]))
        self.assertEqual(self.adapter["verify"]()["test_metrics"], self.cached["test_metrics"])
        self.assertTrue(np.all(np.diff(self.replay.best_monitor_mse) <= 0))
        self.assertEqual(self.replay.validation_points, tuple(
            (item["step"], item["validation_mse"]) for item in self.cached["history"]))

    def test_source_drift_is_detected_by_verify(self):
        path = self.root / "episode-06-mnist-autoencoder" / "autoencoder.py"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n# source changed after loading\n")
            with self.assertRaisesRegex(ValueError, "changed after replay loading"):
                self.adapter["verify"]()
        finally:
            path.write_bytes(original)

    def test_native_first_middle_final_frames_and_immutable_sources(self):
        directory = Path(tempfile.mkdtemp(prefix="autoencoder-fixture-4k-qa-"))
        _smoke_frames(self, self.adapter, directory)
        for path, digest in self.source_hashes.items():
            self.assertEqual(_hash(path), digest)

    def test_probe_hold_boundary_24_and_25_uses_distinct_batch_states(self):
        directory = Path(tempfile.mkdtemp(prefix="autoencoder-fixture-boundary-4k-qa-"))
        _probe_hold_boundary(self, self.adapter, directory)

    def test_invalid_episode_and_missing_training_run_do_not_fall_back(self):
        for episode in (1, True, "6", 6.0):
            with self.assertRaises(ValueError):
                adapters.load_renderer(self.root, episode)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            adapters.load_renderer(Path(folder), 6)

    def test_validation_is_delegated_to_training_module_before_rasterization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "episode-06-mnist-autoencoder"
            directory.mkdir()
            (directory / "autoencoder.py").write_text(
                "def load_run(cache_path):\n    raise ValueError('invalid source fingerprint')\n",
                encoding="utf-8")
            with patch.object(adapters, "load_curve_rasterizer") as compiler:
                with self.assertRaisesRegex(ValueError, "invalid source fingerprint"):
                    adapters.load_renderer(root, 6)
            compiler.assert_not_called()


def _smoke_frames(test, adapter, directory):
    replay = adapter["replay"]
    rasterize = replay.rasterize
    original_resize = Image.Image.resize
    original_text = adapters.text
    calls, resizes, labels = [], [], []

    def native(masks, width, height, paths, styles, alphas, count, vertices):
        test.assertEqual(masks.shape, (3, 2160, 3840))
        test.assertEqual((width, height), SIZE)
        test.assertEqual(count, COUNTS[len(calls) % 4])
        test.assertEqual(paths.shape, (count, vertices * 2))
        calls.append(count)
        return rasterize(masks, width, height, paths, styles, alphas, count, vertices)

    def resize(image, size, *args, **kwargs):
        test.assertEqual(image.size, (28, 28), "Only digit patches may be resized")
        test.assertEqual(args[0] if args else kwargs.get("resample"), Image.Resampling.NEAREST)
        resizes.append(size)
        return original_resize(image, size, *args, **kwargs)

    def text(draw, xy, value, *args, **kwargs):
        labels.append(str(value))
        return original_text(draw, xy, value, *args, **kwargs)

    with patch.object(replay, "rasterize", native), patch.object(
        Image.Image, "resize", resize
    ), patch.object(adapters, "text", text):
        for index in (1, 1200, 2400):
            image = adapter["render"](index)
            test.assertEqual(image.size, SIZE)
            test.assertEqual(image.mode, "RGB")
            test.assertGreater(float(np.asarray(image).std()), 10)
            values = replay.frame_values(index, ((index - 1) // 24) % 20)
            pixels = np.asarray(image)
            # Every one of the 784 pixels maps to the correct native patch,
            # including the clean target and the independent untrained inset.
            for source, x, y, logical_size in (
                (values["features"][0], 64, 815, 196),
                (values["clean"], 536, 815, 196),
                (values["features"][-1], 1008, 815, 196),
                (values["initial_reconstruction"], 1228, 854, 112),
            ):
                expected = np.clip(np.rint(source.reshape(28, 28) * 255), 0, 255).astype(np.uint8)
                factor = logical_size * SCALE // 28
                expected = np.repeat(np.repeat(expected, factor, axis=0), factor, axis=1)
                actual = pixels[y * SCALE:(y + logical_size) * SCALE,
                                x * SCALE:(x + logical_size) * SCALE]
                np.testing.assert_array_equal(actual, np.repeat(expected[:, :, None], 3, axis=2))
            # The graph's 784 input/output cells and all 80 hidden nodes use
            # the same feature vectors; the intro temporarily covers some nodes.
            for layer, (positions, features) in enumerate(zip(replay.positions, values["features"])):
                if index <= 72 and layer in (1, 2, 3):
                    continue
                for (x, y), value in zip(positions, features):
                    actual = pixels[round(float(y) * SCALE), round(float(x) * SCALE)]
                    expected = ((round(float(value) * 255),) * 3 if layer in (0, 4) else
                                adapters._activity_colour(value, replay.activation_scales[layer]))
                    np.testing.assert_array_equal(actual, expected)
            path = directory / f"frame_{index:04d}.png"
            image.save(path)
            image.close()
            print(f"QA PNG: {path}", flush=True)
    test.assertEqual(calls, list(COUNTS) * 3)
    test.assertEqual(sum(calls), 51200 * 3)
    test.assertEqual(len(resizes), 12)  # Three large patches + the true untrained reference.
    test.assertEqual(labels.count("VISUALIZE NN / EPISODE 06 / 4K"), 3)
    test.assertTrue(any("CLEAN TARGET" in value for value in labels))
    test.assertTrue(any("not the network input" in value for value in labels))
    test.assertTrue(any("Final test MSE" in value for value in labels))
    test.assertIn(f"Final test MSE  {replay.test_metrics['mse']:.5f}", labels)
    test.assertIn(f"Noisy baseline  {replay.test_metrics['noisy_mse']:.5f}", labels)
    test.assertFalse(any("accuracy" in value.lower() for value in labels))
    final = adapter["checkpoints"][-1]["state"]
    for name, value in replay.model.state_dict().items():
        test.assertTrue(torch.equal(value, final[name]))


def _probe_hold_boundary(test, adapter, directory):
    """Render the exact 24/25 switch; prove the model is never held with a probe."""
    replay = adapter["replay"]
    report = adapter["verify"]()
    test.assertEqual(report["probe_sequence"][:24], (0,) * 24)
    test.assertEqual(report["probe_sequence"][24:48], (1,) * 24)
    patches = []
    with patch.object(replay, "film_frame", wraps=replay.film_frame) as film:
        for index, probe in ((24, 0), (25, 1)):
            image = adapter["render"](index)
            film.assert_called_with(index, probe)
            test.assertEqual(image.size, SIZE)
            test.assertEqual(image.mode, "RGB")
            state = adapter["checkpoints"][index]["state"]
            for name, value in replay.model.state_dict().items():
                test.assertTrue(torch.equal(value, state[name]),
                                f"Frame {index} held a different batch state: {name}")
            pixels = np.asarray(image)
            for source, x in ((replay.probe_noisy[probe], 64), (replay.probe_clean[probe], 536)):
                expected = np.rint(source.numpy().reshape(28, 28) * 255).astype(np.uint8)
                expected = np.repeat(np.repeat(expected, 14, axis=0), 14, axis=1)
                patch_pixels = pixels[815 * SCALE:1011 * SCALE, x * SCALE:(x + 196) * SCALE]
                np.testing.assert_array_equal(patch_pixels, np.repeat(expected[:, :, None], 3, axis=2))
            patches.append(pixels[815 * SCALE:1011 * SCALE, 64 * SCALE:260 * SCALE].copy())
            path = directory / f"frame_{index:04d}.png"
            image.save(path)
            image.close()
            print(f"BOUNDARY frame={index} probe={probe} state={index} "
                  f"images_seen={adapter['checkpoints'][index]['images_seen']} PNG: {path}", flush=True)
        test.assertEqual(film.call_count, 2)
    test.assertFalse(np.array_equal(patches[0], patches[1]), "The probe must switch after frame 24")
    first = adapter["checkpoints"][24]["state"]
    second = adapter["checkpoints"][25]["state"]
    test.assertTrue(any(not torch.equal(first[name], second[name]) for name in first),
                    "The boundary must retain two distinct recorded model states")
    # Hold the input constant independently: reconstruction still changes with
    # the consecutive model states. The probe hold never freezes learning.
    first_values = replay.frame_values(24, 0)
    second_values = replay.frame_values(25, 0)
    np.testing.assert_array_equal(first_values["features"][0], second_values["features"][0])
    np.testing.assert_array_equal(first_values["clean"], second_values["clean"])
    test.assertFalse(np.array_equal(first_values["features"][-1], second_values["features"][-1]))


@unittest.skipUnless((ROOT / "episode-06-mnist-autoencoder/code/verified_run.pt").is_file(),
                     "Real Episode 06 cache is still being trained")
class RealCacheSmokeTests(unittest.TestCase):
    def test_first_middle_final_and_complete_mapping(self):
        original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, original_threads))
        self.addCleanup(torch.set_num_threads, original_threads)
        with patch("torch.optim.Adam", side_effect=AssertionError("Retraining forbidden")), patch(
            "torch.optim.AdamW", side_effect=AssertionError("Retraining forbidden")
        ):
            adapter = adapters.load_renderer(ROOT, 6)
        directory = Path(tempfile.mkdtemp(prefix="autoencoder-real-4k-qa-"))
        before = adapter["verify"]()
        self.assertEqual(before["weight_counts"], COUNTS)
        self.assertEqual(before["parameter_count"], 52064)
        self.assertEqual(before["bias_count"], 864)
        for index in (1, 1200, 2400):
            replay = adapter["replay"]
            probe = ((index - 1) // 24) % 20
            values = replay.frame_values(index, probe)
            with torch.inference_mode():
                expected = replay.model.forward_features(replay.probe_noisy[probe:probe + 1])
                state = adapter["checkpoints"][index]["state"]
                manual = replay.probe_noisy[probe:probe + 1]
                for gap in range(4):
                    manual = torch.nn.functional.linear(manual, state[f"layers.{gap}.weight"],
                                                         state[f"layers.{gap}.bias"])
                    manual = torch.sigmoid(manual) if gap == 3 else torch.relu(manual)
                    np.testing.assert_array_equal(values["features"][gap + 1], manual[0].numpy())
                cached = replay.checkpoints[index]
                # Recompute the fixed monitor metric, independent of its label.
                monitor_mse = torch.nn.functional.mse_loss(
                    replay.model(replay.monitor_noisy), replay.monitor_clean).item()
                self.assertAlmostEqual(monitor_mse, cached["monitor_mse"], places=7)
            for actual, wanted in zip(values["features"], expected):
                np.testing.assert_array_equal(actual, wanted[0].numpy())
            np.testing.assert_array_equal(values["clean"], replay.probe_clean[probe].numpy())
            np.testing.assert_array_equal(values["features"][0], replay.probe_noisy[probe].numpy())
            self.assertEqual(values["monitor_mse"], adapter["checkpoints"][index]["monitor_mse"])
            self.assertEqual(values["best_monitor_mse"], min(
                c["monitor_mse"] for c in adapter["checkpoints"][:index + 1]))
            print(f"REAL frame={index} probe={probe} probe_mse={values['probe_mse']:.8f} "
                  f"monitor={values['monitor_mse']:.8f} best={values['best_monitor_mse']:.8f} "
                  f"train={values['training_loss']:.8f}", flush=True)
        with torch.inference_mode():
            final = adapter["replay"].model(adapter["replay"].probe_noisy).numpy()
        clean = adapter["replay"].probe_clean.numpy()
        self.assertLess(float(np.mean((final - clean) ** 2)), float(np.mean(
            (adapter["replay"].initial_reconstructions - clean) ** 2)))
        _smoke_frames(self, adapter, directory)
        _probe_hold_boundary(self, adapter, directory)
        self.assertEqual(adapter["verify"]()["source_sha256"], before["source_sha256"])
        self.assertEqual(adapter["replay"].validation_points[-1],
                         (2400, adapter["checkpoints"][2400]["full_val_mse"]))
        print(f"REAL VERIFIED: {before['test_metrics']}; "
              f"final_validation_mse={adapter['checkpoints'][2400]['full_val_mse']:.8f}; "
              "sources/cache unchanged", flush=True)


if __name__ == "__main__":
    unittest.main()
