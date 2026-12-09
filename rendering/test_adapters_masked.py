"""Synthetic contract/integrity/native-pixel tests, then real-cache QA if ready.

Run with the original CPU environment: python -m unittest
rendering.test_adapters_masked. No inference, GPU, training, export or repository
assets are created. Native PNG previews live in a reported OS temp directory.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from rendering import adapters_masked as adapters
from rendering.native import SCALE, SIZE


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "episode-08-mnist-diffusion" / "code" / "masked_film_v1" / "recording.json"
REAL_FRAMES = (1, 24, 25, 1200, 2400)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _named_state_hash(row, layout):
    """Independent producer algorithm, deliberately not the flat-array SHA."""
    state = {entry["name"]: row[entry["start"]:entry["stop"]].reshape(entry["shape"])
             for entry in layout}
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].copy(order="C").tobytes())
    return digest.hexdigest()


def _write_manifest(folder, manifest):
    (folder / "recording.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _fixture(folder, count=26):
    """Small state count, full genuine layout; all values explicitly synthetic."""
    folder.mkdir(parents=True, exist_ok=True)
    layout = adapters._expected_layout()
    weights = np.lib.format.open_memmap(folder / "weights.npy", mode="w+", dtype=np.float32,
                                       shape=(count, adapters.PARAMETER_COUNT))
    base = np.linspace(-.2, .2, adapters.PARAMETER_COUNT, dtype=np.float32)
    head = next(entry for entry in layout if entry["name"] == "head.weight")
    hashes = []
    for index in range(count):
        weights[index] = base
        weights[index, 0] = index / 100
        weights[index, head["start"]:head["stop"]] = np.linspace(-.25, .25, 8192, dtype=np.float32)
        weights[index, head["start"]:head["start"] + 3] = (.25, -.25, 0)
        hashes.append(_named_state_hash(weights[index], layout))
    weights.flush()
    del weights
    batch = np.linspace(2.6, 1.3, count, dtype=np.float64)
    batch[0] = np.nan
    monitor = np.linspace(2.75, 1.5, count, dtype=np.float64)
    if count > 2:
        monitor[-1] = monitor[-2] + .2  # Best and live must be distinct.
    full = np.full(count, np.nan, dtype=np.float64)
    full[::120] = monitor[::120] + .03
    probes = np.maximum(0, (np.arange(count) - 1) // 24)
    np.savez(folder / "metrics.npz", batch_ce=batch, monitor_ce=monitor,
             full_validation_ce=full, probe_indices=probes)
    stages = np.full((count, 5, 28, 28), 16, dtype=np.uint8)
    yy, xx = np.indices((28, 28))
    four = ((xx >= 6) & (xx <= 9) & (yy >= 4) & (yy <= 16)) | (
        (yy >= 14) & (yy <= 17) & (xx >= 6) & (xx <= 23)) | (
        (xx >= 19) & (xx <= 22) & (yy >= 3) & (yy <= 25))
    for index in range(count):
        final = np.where(four, 15, 0).astype(np.uint8)
        final[0, 0] = index % 16
        reveal_time = (np.arange(784).reshape(28, 28) * 37 + int(probes[index]) * 13) % 64
        for slot, step in enumerate((0, 16, 32, 48, 64)):
            stages[index, slot] = np.where(reveal_time < step, final, 16)
    np.save(folder / "reveal_stages.npy", stages)
    source, protected = folder / "fixture-source.bin", folder / "fixture-protected.bin"
    source.write_bytes(b"Synthetic source provenance, not a training/model implementation.\n")
    protected.write_bytes(b"Protected synthetic reference.\n")
    manifest = {"version": 1, "layout": layout, "weights_shape": [count, adapters.PARAMETER_COUNT],
                "state_sha256": hashes, "sources": {str(source.resolve()): _hash(source)},
                "protected": {str(protected.resolve()): _hash(protected)},
                "artifacts": {name: _hash(folder / name) for name in ("weights.npy", "metrics.npz", "reveal_stages.npy")},
                "fixture": "SYNTHETIC: no measured-run or exact-sampler provenance claim"}
    _write_manifest(folder, manifest)
    return manifest


def _check_frame(test, replay, index, destination=None):
    bounds, captions = [], []
    original = adapters.text

    def measured_text(draw, xy, value, size=20, colour=adapters.INK, bold=False, anchor="la"):
        box = draw.textbbox(xy, str(value), font=adapters.font(size, bold), anchor=anchor)
        test.assertGreaterEqual(box[0], 0, str(value))
        test.assertGreaterEqual(box[1], 0, str(value))
        test.assertLessEqual(box[2], SIZE[0] / SCALE, str(value))
        test.assertLessEqual(box[3], SIZE[1] / SCALE, str(value))
        if str(value).startswith(("Curves:", "Atlas:")):
            # Use the actual loaded font's native bbox; descenders must clear
            # the native progress bar at y=2154, not merely the canvas edge.
            native_box = adapters.font(size, bold).getbbox(str(value), anchor=anchor)
            test.assertGreaterEqual(xy[0] * SCALE + native_box[0], 0)
            test.assertLessEqual(xy[0] * SCALE + native_box[2], SIZE[0])
            test.assertLess(xy[1] * SCALE + native_box[3], 2154)
        if 150 <= xy[1] < 536:
            panel = (32, 150, 930, 536) if xy[0] < 950 else (950, 150, 1888, 536)
        elif 556 <= xy[1] < 1035:
            panel = (32, 556, 1384, 1035) if xy[0] < 1404 else (1404, 556, 1888, 1035)
        else:
            panel = (0, 0, 1920, 1080)
        test.assertGreaterEqual(box[0], panel[0], str(value))
        test.assertGreaterEqual(box[1], panel[1], str(value))
        test.assertLessEqual(box[2], panel[2], str(value))
        test.assertLessEqual(box[3], panel[3], str(value))
        for previous, caption in bounds:
            horizontal = min(box[2], previous[2]) - max(box[0], previous[0])
            vertical = min(box[3], previous[3]) - max(box[1], previous[1])
            test.assertFalse(horizontal > .5 and vertical > .5, f"Text overlap: {value} / {caption}")
        bounds.append((box, str(value)))
        captions.append(str(value))
        original(draw, xy, value, size, colour, bold, anchor)

    started = time.perf_counter()
    with patch.object(adapters, "text", side_effect=measured_text):
        image = replay.frame(index)
    test.assertEqual((image.size, image.mode), (SIZE, "RGB"))
    test.assertIn("COMPLETE PARAMETER ATLAS", captions)
    test.assertIn("ACTUAL REVEAL SNAPSHOTS", captions)
    test.assertTrue(any("head.weight only" in value for value in captions))
    test.assertTrue(any("not accuracy or image quality" in value for value in captions))
    # Every atlas pixel, including padding, is compared at native resolution.
    x, y = adapters.ATLAS_ORIGIN
    actual_atlas = np.array(image.crop((x, y, x + 960, y + 901)))
    values = replay.frame_values(index)
    expected = adapters.signed_colours(values["weights"], adapters.ATLAS_SCALE)
    np.testing.assert_array_equal(actual_atlas.reshape(-1, 3)[:864480], expected)
    np.testing.assert_array_equal(actual_atlas.reshape(-1, 3)[864480:],
                                  np.tile(adapters._rgb(adapters.PADDING_COLOUR).astype(np.uint8), (480, 1)))
    # Check complete sample and four intermediate panels against recorded codes.
    for slot, (left, top, size) in enumerate(((324, 282, 126), (466, 282, 126),
                                             (608, 282, 126), (750, 282, 126), (56, 248, 240))):
        codes = values["reveal_stages"][slot]
        for row, col in ((0, 0), (14, 14), (27, 27), (8, 20)):
            px = round(left * SCALE) + int((col + .5) / 28 * size * SCALE)
            py = round(top * SCALE) + int((row + .5) / 28 * size * SCALE)
            code = int(codes[row, col])
            expected_pixel = tuple(adapters._rgb(adapters.MASK_COLOUR).astype(int)) if code == 16 else (17 * code,) * 3
            test.assertEqual(image.getpixel((px, py)), expected_pixel)
    if destination is not None:
        image.save(destination)
        print(f"MASKED NATIVE QA state={index} elapsed={time.perf_counter() - started:.3f}s {destination}", flush=True)
    image.close()


class SyntheticRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="masked-contract-fixture-")
        cls.folder = Path(cls.temporary.name) / "recording"
        cls.manifest = _fixture(cls.folder)
        cls.before = {str(path): _hash(path) for path in cls.folder.iterdir()}
        cls.recording = adapters._read_recording(cls.folder, expected_states=26)
        cls.replay = adapters.MaskedReplay(cls.recording)

    @classmethod
    def tearDownClass(cls):
        # Release Windows memmaps before deleting their fixture directory.
        cls.replay.weights._mmap.close()
        cls.replay.stages._mmap.close()
        cls.temporary.cleanup()

    def test_canonical_layout_and_named_state_hash(self):
        layout = adapters._expected_layout()
        self.assertEqual(len(layout), 60)
        self.assertEqual(layout[0], {"name": "position", "shape": [1, 196, 128], "start": 0, "stop": 25088})
        self.assertEqual(layout[-2], {"name": "head.weight", "shape": [64, 128], "start": 856224, "stop": 864416})
        self.assertEqual(layout[-1]["stop"], 864480)
        for first, second in zip(layout, layout[1:]):
            self.assertEqual(first["stop"], second["start"])
        row = self.recording.weights[2]
        self.assertEqual(adapters._state_sha256(row, layout), _named_state_hash(row, layout))
        self.assertEqual(adapters._state_sha256(row, layout), self.manifest["state_sha256"][2])
        self.assertNotEqual(adapters._state_sha256(row, layout), hashlib.sha256(row.tobytes()).hexdigest())
        renamed = deepcopy(layout)
        renamed[0]["name"] = "different_name"
        self.assertNotEqual(adapters._state_sha256(row, renamed), self.manifest["state_sha256"][2])

    def test_readonly_storage_and_exact_frame_values(self):
        self.assertIsInstance(self.replay.weights, np.memmap)
        self.assertEqual(self.replay.weights.dtype, np.float32)
        for index, probe in ((0, 0), (1, 0), (24, 0), (25, 1)):
            values = self.replay.frame_values(index, probe)
            self.assertEqual(values["probe_index"], probe)
            self.assertTrue(np.shares_memory(values["weights"], self.replay.weights))
            self.assertTrue(np.shares_memory(values["reveal_stages"], self.replay.stages))
            np.testing.assert_array_equal(values["sample"], self.replay.stages[index, 4])
            self.assertEqual(self.replay.checkpoints[index]["images_seen"], 100 * index)
        for array in (self.replay.weights, self.replay.stages, self.replay.metrics["monitor_ce"], self.replay.batch_ema):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.flat[0] = 0
        for index in (-1, 26, True, 1.5, "1"):
            with self.subTest(index=index), self.assertRaises(IndexError):
                self.replay.frame_values(index)
        with self.assertRaisesRegex(ValueError, "prescribed"):
            self.replay.frame_values(24, 1)
        with self.assertRaises(IndexError):
            self.replay.frame_values(25, True)

    def test_measured_metrics_ema_and_best_so_far(self):
        batch = self.replay.metrics["batch_ce"]
        value = float(batch[1])
        for index in range(2, 26):
            value = .96 * value + .04 * float(batch[index])
            self.assertAlmostEqual(self.replay.batch_ema[index], value)
        values = self.replay.frame_values(25)
        self.assertLess(values["best_monitor_ce"], values["monitor_ce"])
        self.assertEqual(values["best_monitor_ce"], min(self.replay.metrics["monitor_ce"]))
        self.assertEqual(values["full_validation_step"], 0)
        self.assertTrue(np.isnan(self.replay.metrics["full_validation_ce"][1:]).all())
        self.assertTrue(np.isnan(self.replay.metrics["batch_ce"][0]))

    def test_manifest_rejects_holes_reorders_duplicates_and_bad_hashes(self):
        cases = []
        changed = deepcopy(self.manifest)
        changed["layout"][1]["start"] += 1
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["layout"][0], changed["layout"][1] = changed["layout"][1], changed["layout"][0]
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["state_sha256"][25] = changed["state_sha256"][0]
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["state_sha256"][0] = "invalid"
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["weights_shape"][0] = 26.0
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["version"] = True
        cases.append(changed)
        changed = deepcopy(self.manifest)
        del changed["artifacts"]["reveal_stages.npy"]
        cases.append(changed)
        changed = deepcopy(self.manifest)
        changed["state_selection"] = "EMA"
        cases.append(changed)
        for index, changed in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                adapters._validate_manifest(changed, expected_states=26)
        with self.assertRaisesRegex(ValueError, "weights_shape"):
            adapters._validate_manifest(self.manifest)  # Production never permits fewer states.

    def test_artifact_paths_and_source_protection(self):
        for name in ("../escape.npy", str(self.folder / "absolute.npy")):
            changed = deepcopy(self.manifest)
            changed["artifacts"][name] = "0" * 64
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "relative filename"):
                adapters._recording_files(self.folder, changed)
        changed = deepcopy(self.manifest)
        changed["sources"] = {"relative.py": "0" * 64}
        with self.assertRaisesRegex(ValueError, "absolute"):
            adapters._validate_manifest(changed, expected_states=26)
        with tempfile.TemporaryDirectory(prefix="masked-protected-") as directory:
            reference = Path(directory) / "protected.txt"
            reference.write_bytes(b"before")
            files = {reference: _hash(reference)}
            adapters._verify_files(files)
            reference.write_bytes(b"after")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                adapters._verify_files(files)

    def test_rejects_interpolated_metrics_and_invalid_reveals(self):
        for key, index, value in (("full_validation_ce", 1, 1.5), ("batch_ce", 1, np.nan),
                                  ("monitor_ce", 3, np.inf), ("probe_indices", 24, 1)):
            changed = {key: value.copy() for key, value in self.replay.metrics.items()}
            changed[key][index] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapters._validate_metrics(changed, 26)
        stages = self.replay.stages.copy()
        stages[1, 4, 0, 0] = 16
        with self.assertRaisesRegex(ValueError, "completion"):
            adapters._validate_reveals(stages, self.replay.metrics["probe_indices"], 26)
        stages = self.replay.stages.copy()
        # A category revealed at 16 is changed at 32.
        row, col = np.argwhere(stages[1, 1] != 16)[0]
        stages[1, 2, row, col] = (int(stages[1, 1, row, col]) + 1) % 16
        with self.assertRaisesRegex(ValueError, "retain"):
            adapters._validate_reveals(stages, self.replay.metrics["probe_indices"], 26)

    def test_full_loader_checks_named_state_hash_after_artifact_hash(self):
        with tempfile.TemporaryDirectory(prefix="masked-tampered-state-") as directory:
            folder = Path(directory)
            manifest = _fixture(folder, count=2)
            weights = np.load(folder / "weights.npy", mmap_mode="r+")
            weights[1, 4] += .125
            weights.flush()
            weights._mmap.close()
            manifest["artifacts"]["weights.npy"] = _hash(folder / "weights.npy")
            _write_manifest(folder, manifest)
            with self.assertRaisesRegex(ValueError, "State SHA256 mismatch at 1"):
                adapters._read_recording(folder, expected_states=2)

    def test_every_head_curve_has_correct_endpoints_and_signed_bend(self):
        weights = self.replay.frame_values(1)["head_weight"]
        paths, colours, source, target = adapters.head_curve_geometry(weights)
        self.assertEqual(paths.shape, (8192, 33, 2))
        np.testing.assert_array_equal(source, np.tile(np.arange(128), 64))
        np.testing.assert_array_equal(target, np.repeat(np.arange(64), 128))
        self.assertEqual(len(set(zip(source.tolist(), target.tolist()))), 8192)
        np.testing.assert_array_equal(paths[:, 0, 0], 160)
        np.testing.assert_array_equal(paths[:, -1, 0], 2672)
        np.testing.assert_array_equal(paths[:, 0, 1], np.rint((810 + source * 148 / 127) * 2))
        np.testing.assert_array_equal(paths[:, -1, 1], np.rint((810 + target * 148 / 63) * 2))
        for edge, sign in ((0, -1), (1, 1), (2, 0)):
            linear = (paths[edge, 0, 1] + paths[edge, -1, 1]) / 2
            self.assertAlmostEqual(paths[edge, 16, 1] - linear, sign * 72, delta=1)
        np.testing.assert_array_equal(colours[0], adapters._rgb(adapters.CYAN))
        np.testing.assert_array_equal(colours[1], adapters._rgb(adapters.CORAL))
        np.testing.assert_array_equal(colours[2], adapters._rgb(adapters.ZERO_COLOUR))
        palette = adapters.signed_colours(np.array([0, .01, .1, .25, .5]), .25)
        self.assertTrue(np.all(np.diff(palette[:4].sum(axis=1).astype(int)) > 0))
        np.testing.assert_array_equal(palette[3], palette[4])

    def test_native_frame_text_samples_and_complete_atlas(self):
        directory = Path(tempfile.mkdtemp(prefix="masked-synthetic-native4k-qa-"))
        for index in (1, 24, 25):
            _check_frame(self, self.replay, index, directory / f"frame_{index}.png")

    def test_adapter_api_and_load_is_readonly(self):
        with patch.object(adapters, "_read_recording", return_value=self.recording) as reader:
            adapter = adapters.load_renderer(ROOT)
        reader.assert_called_once_with(ROOT / "episode-08-mnist-diffusion" / "code" / "masked_film_v1")
        self.assertEqual(set(adapter), {"render", "checkpoints", "cache_path", "cache_sha256", "workers", "replay", "verify"})
        self.assertEqual(adapter["workers"], 1)
        self.assertEqual(adapter["cache_sha256"], _hash(adapter["cache_path"]))
        for episode in (7, 9, True, 8.0):
            with self.subTest(episode=episode), self.assertRaises(ValueError):
                adapters.load_renderer(ROOT, episode)
        for index in (0, 2401, False, 1.1):
            with self.subTest(index=index), self.assertRaises(IndexError):
                adapter["render"](index)
        with tempfile.TemporaryDirectory(prefix="masked-no-recording-") as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Completed masked recording"):
                adapters.load_renderer(Path(directory))
        self.assertEqual({str(path): _hash(path) for path in self.folder.iterdir()}, self.before)


@unittest.skipUnless(RECORDING.is_file(), "Final producer recording.json is still pending")
class RealRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        started = time.perf_counter()
        cls.adapter = adapters.load_renderer(ROOT)
        cls.replay = cls.adapter["replay"]
        print(f"MASKED REAL LOAD all 2401 named-state hashes verified in {time.perf_counter() - started:.2f}s", flush=True)

    @classmethod
    def tearDownClass(cls):
        cls.replay.weights._mmap.close()
        cls.replay.stages._mmap.close()

    def test_all_exact_states_noise_schedule_and_native_previews(self):
        self.assertEqual(len(self.adapter["checkpoints"]), 2401)
        self.assertEqual(self.replay.weights.shape, (2401, 864480))
        self.assertEqual(len(set(self.replay.recording.manifest["state_sha256"])), 2401)
        for step, checkpoint in enumerate(self.adapter["checkpoints"]):
            self.assertEqual((checkpoint["step"], checkpoint["batch_size"], checkpoint["images_seen"]), (step, 100, step * 100))
            self.assertEqual(checkpoint["probe_index"], max(0, (step - 1) // 24))
        expected_full = np.arange(0, 2401, 120)
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(self.replay.metrics["full_validation_ce"])), expected_full)
        directory = Path(tempfile.mkdtemp(prefix="masked-real-native4k-qa-"))
        for index in REAL_FRAMES:
            _check_frame(self, self.replay, index, directory / f"frame_{index}.png")

    def test_verify_rehashes_artifacts_sources_protected_and_renderer(self):
        result = self.adapter["verify"]()
        self.assertEqual(result["curve_count"], 8192)
        self.assertEqual(result["atlas_coefficient_count"], 864480)
        self.assertEqual(result["atlas_padding_pixels"], 480)
        self.assertEqual(result["frame_schedule"], tuple(range(1, 2401)))
        self.assertEqual(result["noise_sequence"], tuple(np.repeat(np.arange(100), 24)))
        self.assertEqual(result["unique_state_count"], 2401)
        self.assertEqual(result["full_validation_steps"], tuple(range(0, 2401, 120)))
        self.assertEqual(result["cache_sha256"], _hash(RECORDING))


if __name__ == "__main__":
    unittest.main()
