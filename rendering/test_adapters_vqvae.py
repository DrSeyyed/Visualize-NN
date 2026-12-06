"""Episode 07 replay tests: synthetic states plus the actual cache when ready.

No training, movie encoding, package installation, or permanent preview output.
Run: python -m unittest rendering.test_adapters_vqvae -v
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from rendering import adapters_vqvae as adapters
from rendering.native import SCALE, SIZE


ROOT = Path(__file__).resolve().parents[1]
COUNTS = (256, 8192, 256, 2048, 256)
MODEL_SOURCE = '''"""Synthetic inference-only Episode 07 fixture, not a training run."""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,16,4,2,1)
        self.conv2 = nn.Conv2d(16,32,4,2,1)
        self.project = nn.Conv2d(32,8,1)
        self.codebook = nn.Embedding(32,8)
        nn.init.uniform_(self.codebook.weight,-.1,.1)
        self.deconv1 = nn.ConvTranspose2d(8,16,4,2,1)
        self.deconv2 = nn.ConvTranspose2d(16,1,4,2,1)

    def forward_features(self,x):
        x=x.reshape(-1,1,28,28)
        e1=F.relu(self.conv1(x))
        e2=F.relu(self.conv2(e1))
        z=self.project(e2)
        vectors=z.permute(0,2,3,1).reshape(-1,8)
        dictionary=self.codebook.weight
        distances=(vectors.square().sum(1,keepdim=True)
                   +dictionary.square().sum(1)[None]-2*vectors@dictionary.T)
        indices=distances.argmin(1).reshape(-1,7,7)
        q=self.codebook(indices).permute(0,3,1,2).contiguous()
        d1=F.relu(self.deconv1(z+(q-z).detach()))
        reconstruction=torch.sigmoid(self.deconv2(d1))
        return dict(input=x,encoder1=e1,encoder2=e2,encoded=z,quantized=q,
                    indices=indices,decoder1=d1,reconstruction=reconstruction)

    def forward(self,x):
        return self.forward_features(x)["reconstruction"]

def _new_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return VQVAE()

def source_fingerprint(root):
    return hashlib.sha256(Path(__file__).read_bytes()
                          +(Path(root)/"film_standard.json").read_bytes()).hexdigest()

def load_run(path):
    return torch.load(path,map_location="cpu",weights_only=True)
'''


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fixture(root):
    folder = root / "episode-07-mnist-vqvae"
    (folder / "code").mkdir(parents=True)
    model_path = folder / "vqvae.py"
    model_path.write_text(MODEL_SOURCE, encoding="utf-8")
    (root / "film_standard.json").write_text(json.dumps(adapters.FILM_STANDARD), encoding="utf-8")
    module = adapters._model_module(model_path)
    model = module._new_model()
    base = model.state_dict()
    generator = torch.Generator().manual_seed(107)
    clean = torch.rand((20, 1, 28, 28), generator=generator)
    counts = torch.arange(1, 33, dtype=torch.int64)
    counts[0] += 256 * 49 - int(counts.sum())
    perplexity, used = adapters.usage_statistics(counts.numpy())
    checkpoints, history = [], []
    for step in range(2401):
        state = {name: tensor.detach().clone() * (1 + step / 12000) for name, tensor in base.items()}
        # Explicit zero, positive and negative coefficients, all still drawn.
        state["conv1.weight"][0, 0, 0, :3] = torch.tensor([0., .2, -.2])
        state["project.bias"] += step * 1e-5
        monitor = .21 - .16 * step / 2400 + (.015 if step % 19 == 0 else 0)
        training = None if step == 0 else 1.3 - .7 * step / 2400
        validation = monitor + .003 if step % 120 == 0 else None
        checkpoints.append({"step": step, "batch_size": 100, "images_seen": step * 100,
                            "training_loss": training, "batch_loss": training,
                            "monitor_mse": monitor, "monitor_perplexity": perplexity,
                            "monitor_codes_used": used, "monitor_code_counts": counts.clone(),
                            "full_val_mse": validation, "state": state})
        if validation is not None:
            history.append({"step": step, "validation_mse": validation, "training_loss": training})
    cached = {"config": {}, "data_split": {}, "film_standard": dict(adapters.FILM_STANDARD),
              "source_fingerprint": module.source_fingerprint(root), "checkpoints": checkpoints,
              "history": history, "probe_clean": clean, "probe_y": torch.arange(10).repeat_interleave(2),
              "monitor_clean": clean.repeat(13, 1, 1, 1)[:256].clone(),
              "test_metrics": {"mse": .04321, "psnr_db": -10 * math.log10(.04321),
                               "code_counts": counts.clone(), "perplexity": perplexity, "codes_used": used}}
    path = folder / "code" / "verified_run.pt"
    torch.save(cached, path)
    return path


def _manual_features(state, pixels):
    """Independent ops and direct Euclidean nearest-neighbor distances."""
    x = pixels.reshape(-1, 1, 28, 28)
    e1 = F.relu(F.conv2d(x, state["conv1.weight"], state["conv1.bias"], stride=2, padding=1))
    e2 = F.relu(F.conv2d(e1, state["conv2.weight"], state["conv2.bias"], stride=2, padding=1))
    encoded = F.conv2d(e2, state["project.weight"], state["project.bias"])
    vectors = encoded.permute(0, 2, 3, 1).reshape(-1, 8)
    distances = (vectors[:, None, :] - state["codebook.weight"][None, :, :]).square().sum(-1)
    indices = distances.argmin(-1).reshape(-1, 7, 7)
    quantized = state["codebook.weight"][indices].permute(0, 3, 1, 2).contiguous()
    # Match the published straight-through expression's actual float32 value.
    straight_through = encoded + (quantized - encoded)
    decoder1 = F.relu(F.conv_transpose2d(straight_through, state["deconv1.weight"],
                                       state["deconv1.bias"], stride=2, padding=1))
    reconstruction = torch.sigmoid(F.conv_transpose2d(decoder1, state["deconv2.weight"],
                                                      state["deconv2.bias"], stride=2, padding=1))
    return dict(input=x, encoder1=e1, encoder2=e2, encoded=encoded, quantized=quantized,
                indices=indices, decoder1=decoder1, reconstruction=reconstruction)


def _assert_model_values(test, replay, index):
    probe = ((index - 1) // 24) % 20
    values = replay.frame_values(index, probe)
    with torch.inference_mode():
        manual = _manual_features(replay.checkpoints[index]["state"], replay.probe_clean[probe:probe + 1])
    for name, expected in manual.items():
        np.testing.assert_allclose(values["features"][name], expected[0].numpy(), atol=1e-7, rtol=1e-6)
    np.testing.assert_array_equal(values["indices"], manual["indices"][0].numpy())
    np.testing.assert_array_equal(values["code_colours"], np.array(adapters.CODE_COLOURS)[values["indices"]])
    np.testing.assert_array_equal(values["embedding"], replay.checkpoints[index]["state"]["codebook.weight"].numpy())
    target = replay.probe_clean[probe].numpy().reshape(-1)
    np.testing.assert_array_equal(values["clean"], target)
    test.assertAlmostEqual(values["probe_mse"], float(np.mean((values["features"]["reconstruction"].ravel() - target) ** 2)))
    test.assertEqual(values["monitor_mse"], replay.checkpoints[index]["monitor_mse"])
    test.assertEqual(values["best_monitor_mse"], min(c["monitor_mse"] for c in replay.checkpoints[:index + 1]))
    return values


def _previews(test, adapter, prefix):
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    for index in (1, 24, 25, 1200, 2400):
        image = adapter["render"](index)
        test.assertEqual(image.size, SIZE)
        test.assertEqual(image.mode, "RGB")
        if index > 72:
            values = adapter["replay"].frame_values(index, ((index - 1) // 24) % 20)
            # A native cell corner is exactly the persistent code identity colour.
            x, y = adapters.GRID_ORIGIN
            test.assertEqual(image.getpixel((round((x + 5) * SCALE), round((y + 5) * SCALE))),
                             tuple(values["code_colours"][0, 0]))
            x, y = adapters.HEATMAP_ORIGIN
            test.assertEqual(image.getpixel((round((x + 5) * SCALE), round((y + 4) * SCALE))),
                             adapters.signed_colour(values["embedding"][0, 0], adapter["replay"].embedding_scale))
        path = directory / f"frame_{index}.png"
        image.save(path)
        image.close()
        print(f"NATIVE QA: {path}", flush=True)
    return directory


class VQVAEContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.original_threads))
        cls.temporary = tempfile.TemporaryDirectory(prefix="vqvae-contract-")
        cls.root = Path(cls.temporary.name)
        cls.cache_path = _fixture(cls.root)
        cls.source_hashes = {path: _hash(path) for path in (
            cls.cache_path, cls.root / "film_standard.json", cls.root / "episode-07-mnist-vqvae" / "vqvae.py")}
        cls.tree_before = tuple(sorted(str(p.relative_to(cls.root)) for p in cls.root.rglob("*")))
        rng_before = torch.random.get_rng_state().clone()
        with patch("torch.optim.Adam", side_effect=AssertionError("Training forbidden")), patch(
            "torch.optim.AdamW", side_effect=AssertionError("Training forbidden")
        ):
            cls.adapter = adapters.load_renderer(cls.root, 7)
        cls.rng_unchanged = torch.equal(torch.random.get_rng_state(), rng_before)
        cls.replay = cls.adapter["replay"]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)
        cls.temporary.cleanup()

    def test_complete_schedule_and_probe_boundaries(self):
        report = self.adapter["verify"]()
        self.assertEqual(report["frame_schedule"], tuple(range(1, 2401)))
        self.assertEqual(report["probe_sequence"], tuple(((i - 1) // 24) % 20 for i in range(1, 2401)))
        np.testing.assert_array_equal(self.replay.frame_schedule(), np.arange(1, 2401))
        self.assertEqual((report["workers"], report["intro_held_frames"], self.adapter["workers"]), (1, 0, 1))
        self.assertEqual([report["probe_sequence"][i - 1] for i in (1, 24, 25, 1200, 2400)], [0, 0, 1, 9, 19])
        seen = []
        placeholder = Image.new("RGB", SIZE)
        with patch.object(self.replay, "film_frame", side_effect=lambda i, p: (seen.append((i, p)) or placeholder)):
            for index in range(1, 2401):
                self.adapter["render"](index)
        placeholder.close()
        self.assertEqual(seen, [(i, ((i - 1) // 24) % 20) for i in range(1, 2401)])
        for index in (0, -1, 2401, True, np.bool_(True), 1.0, "1"):
            with self.subTest(index=index), self.assertRaises(IndexError):
                self.adapter["render"](index)
        with self.assertRaises(ValueError):
            adapters.load_renderer(self.root, 6)

    def test_true_network_lookup_metrics_and_stable_palette(self):
        self.assertEqual(len(set(adapters.CODE_COLOURS)), 32)
        for index in (1, 24, 25, 1200, 2400):
            _assert_model_values(self, self.replay, index)
        # Reference is queryable, but excluded from every encoded frame schedule.
        values = self.replay.frame_values(0, 0)
        # Batch-20 calibration and batch-1 replay use CPU convolution reductions
        # with float32 differences below one 8-bit image quantization level.
        np.testing.assert_allclose(values["features"]["reconstruction"], self.replay.initial_reconstructions[0], atol=1e-7, rtol=0)
        self.assertGreater(self.replay.training_objective[1], 1, "TOTAL objective is not restricted to pixel MSE")
        self.assertTrue(np.all(np.diff(self.replay.best_monitor_mse) <= 0))
        self.assertTrue(np.any(np.diff(self.replay.live_monitor_mse) > 0), "Best must be running min, not live")
        self.assertEqual(self.replay.validation_points[-1], (2400, self.replay.checkpoints[-1]["full_val_mse"]))

    def test_every_raw_kernel_coefficient_sign_geometry_and_motion(self):
        self.assertEqual(self.replay.weight_counts, COUNTS)
        self.assertEqual((self.replay.parameter_count, self.replay.bias_count), (11337, 73))
        self.assertEqual(sum(COUNTS) + 256 + 73, 11337)
        scales = self.replay.weight_scales.copy(), self.replay.motion_scales.copy()
        for index in (1, 24, 25, 1200, 2400):
            for gap, (name, count) in enumerate(zip(adapters.WEIGHT_NAMES, COUNTS)):
                paths, styles, alphas = self.replay.curve_data(index, gap)
                vertices = paths.reshape(count, 33, 2)
                raw = self.replay.checkpoints[index]["state"][name].numpy()
                indices = np.indices(raw.shape).reshape(4, -1).T
                np.testing.assert_array_equal(self.replay.coefficient_indices[gap], indices)
                source, output = (indices[:, 0], indices[:, 1]) if gap >= 3 else (indices[:, 1], indices[:, 0])
                left = gap + (gap >= 3)
                tap_offsets = (indices[:, 2] * raw.shape[3] + indices[:, 3] - (raw.shape[2] * raw.shape[3] - 1) / 2) * .27
                for endpoint, layer, units in ((0, left, source), (-1, left + 1, output)):
                    expected = self.replay.positions[layer][units].copy()
                    expected[:, 1] += tap_offsets
                    np.testing.assert_array_equal(vertices[:, endpoint], np.rint(expected * SCALE).astype(np.int32))
                weights = raw.ravel()
                np.testing.assert_array_equal(styles, np.where(weights > 0, 1, np.where(weights < 0, 2, 0)))
                previous = self.replay.checkpoints[index - 1]["state"][name].numpy().ravel()
                magnitude = np.clip(np.abs(weights) / self.replay.weight_scales[gap], 0, 1)
                rate = np.abs(weights - previous) / self.replay.motion_scales[gap]
                expected_alphas = 12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate)
                np.testing.assert_array_equal(alphas, np.clip(expected_alphas, 0, 255).astype(np.uint8))
                expected_middle = (self.replay.geometry[gap][:, 16, 1]
                                   - np.sign(weights) * self.replay.bends[gap] * magnitude ** .46)
                np.testing.assert_array_equal(vertices[:, 16, 1], np.rint(expected_middle.astype(np.float32) * SCALE).astype(np.int32))
                self.assertTrue(np.all(alphas > 0), "No coefficient, including zero, may be pruned")
        np.testing.assert_array_equal(self.replay.weight_scales, scales[0])
        np.testing.assert_array_equal(self.replay.motion_scales, scales[1])
        # Exactly five learned connections, with an explicit unweighted VQ gap.
        self.assertEqual(len(self.replay.geometry), 5)
        self.assertEqual(set(adapters.WEIGHT_NAMES) & {"codebook.weight"}, set())

    def test_perplexity_is_entropy_of_usage_counts(self):
        self.assertEqual(adapters.usage_statistics([1] * 32)[1], 32)
        self.assertAlmostEqual(adapters.usage_statistics([1] * 32)[0], 32)
        self.assertEqual(adapters.usage_statistics([49] + [0] * 31), (1., 1))
        perplexity, used = adapters.usage_statistics([3, 1] + [0] * 30)
        self.assertAlmostEqual(perplexity, math.exp(-.75 * math.log(.75) - .25 * math.log(.25)))
        self.assertEqual(used, 2)
        for invalid in ([0] * 32, [-1] + [1] * 31, [1] * 31, [float("nan")] * 32):
            with self.assertRaises(ValueError):
                adapters.usage_statistics(invalid)

    def test_usage_labels_distinguish_rare_selections_from_zero(self):
        for fraction, expected in ((0., "0%"), (1 / 12544, "<1%"), (.0049, "<1%"),
                                   (.00999, "<1%"), (.01, "1%"), (.37, "37%"), (1., "100%")):
            with self.subTest(fraction=fraction):
                self.assertEqual(adapters.usage_label(fraction), expected)

    def test_contract_rejects_corruption_without_cache_mutation(self):
        cached = {"config": {}, "data_split": {}, "film_standard": adapters.FILM_STANDARD,
                  "source_fingerprint": "fixture", "checkpoints": self.replay.checkpoints,
                  "history": self.replay.history, "probe_clean": self.replay.probe_clean,
                  "probe_y": self.replay.probe_y, "monitor_clean": self.replay.monitor_clean,
                  "test_metrics": self.replay.test_metrics}
        adapters._validate_contract(cached, self.replay.model)
        for key, bad in (("images_seen", 1), ("monitor_perplexity", 99.), ("full_val_mse", .2),
                         ("training_loss", -1.)):
            original = self.replay.checkpoints[1][key]
            try:
                self.replay.checkpoints[1][key] = bad
                with self.subTest(key=key), self.assertRaises(ValueError):
                    adapters._validate_contract(cached, self.replay.model)
            finally:
                self.replay.checkpoints[1][key] = original
        state = self.replay.checkpoints[1]["state"]
        original = state["conv1.weight"]
        try:
            state["conv1.weight"] = self.replay.checkpoints[0]["state"]["conv1.weight"]
            with self.assertRaisesRegex(ValueError, "alias"):
                adapters._validate_contract(cached, self.replay.model)
        finally:
            state["conv1.weight"] = original

    def test_native_previews_and_cache_source_isolation(self):
        before = self.adapter["verify"]()
        _previews(self, self.adapter, "vqvae-synthetic-native4k-qa-")
        self.assertEqual(self.adapter["verify"]()["source_sha256"], before["source_sha256"])
        self.assertTrue(self.rng_unchanged)
        self.assertEqual({p: _hash(p) for p in self.source_hashes}, self.source_hashes)
        self.assertEqual(tuple(sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))), self.tree_before)
        self.assertEqual(before["embedding_component_count"], 256)
        self.assertEqual(before["kernel_coefficient_count"], 11008)


@unittest.skipUnless((ROOT / "episode-07-mnist-vqvae" / "code" / "verified_run.pt").is_file(),
                     "Actual Episode 07 cache is still being trained")
class RealCacheSmokeTests(unittest.TestCase):
    def test_actual_network_usage_native_frames_and_immutable_cache(self):
        original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, original_threads))
        self.addCleanup(torch.set_num_threads, original_threads)
        with patch("torch.optim.Adam", side_effect=AssertionError("Training forbidden")), patch(
            "torch.optim.AdamW", side_effect=AssertionError("Training forbidden")
        ):
            adapter = adapters.load_renderer(ROOT, 7)
        replay = adapter["replay"]
        before = adapter["verify"]()
        self.assertEqual((before["parameter_count"], before["bias_count"]), (11337, 73))
        for index in (1, 24, 25, 1200, 2400):
            values = _assert_model_values(self, replay, index)
            with torch.inference_mode():
                features = replay.model.forward_features(replay.monitor_clean)
                mse = F.mse_loss(features["reconstruction"], replay.monitor_clean).item()
                counts = torch.bincount(features["indices"].flatten(), minlength=32)
            np.testing.assert_array_equal(values["monitor_code_counts"], counts.numpy())
            self.assertAlmostEqual(mse, values["monitor_mse"], places=7)
            perplexity, used = adapters.usage_statistics(counts.numpy())
            self.assertAlmostEqual(perplexity, values["monitor_perplexity"], places=10)
            self.assertEqual(used, values["monitor_codes_used"])
            print(f"REAL batch={index} probe={values['probe_index']} MSE={mse:.8f} "
                  f"best={values['best_monitor_mse']:.8f} TOTALema={values['training_loss']:.8f} "
                  f"perplexity={perplexity:.5f} codes={used}", flush=True)
        with torch.inference_mode():
            final = replay.model(replay.probe_clean).numpy()
        target = replay.probe_clean.numpy().reshape(final.shape)
        self.assertLess(float(np.mean((final - target) ** 2)), float(np.mean((replay.initial_reconstructions - target) ** 2)))
        _previews(self, adapter, "vqvae-real-native4k-qa-")
        self.assertEqual(adapter["verify"]()["source_sha256"], before["source_sha256"])
        self.assertEqual(before["frame_schedule"], tuple(range(1, 2401)))
        print(f"REAL VERIFIED: test MSE={replay.test_metrics['mse']:.8f}; "
              f"codes={replay.test_metrics['codes_used']}; cache/source unchanged", flush=True)


if __name__ == "__main__":
    unittest.main()
