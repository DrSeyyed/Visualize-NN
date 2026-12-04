"""Focused integrity, schedule, and native-raster QA for the CNN/ResNet adapters.

Run with ``python -m unittest rendering.test_adapters_conv -v``. Six requested
smoke frames are saved in a fresh OS temporary directory, printed on completion.
No videos are encoded and no existing files are changed or deleted.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from rendering.adapters_conv import _EPISODES, _model_factory, load_renderer
from rendering.native import SIZE


ROOT = Path(__file__).resolve().parents[1]


class ModelExtractionTests(unittest.TestCase):
    def test_changed_cache_rejected_before_deserialization_or_transform(self):
        with patch("rendering.adapters_conv._file_hash", return_value="0" * 64), patch(
            "rendering.adapters_conv.torch.load"
        ) as deserialize, patch("rendering.adapters_conv._renderer_module") as transform:
            with self.assertRaisesRegex(ValueError, "cache SHA-256 changed"):
                load_renderer(ROOT, 2)
        deserialize.assert_not_called()
        transform.assert_not_called()

    def test_changed_legacy_fingerprint_rejected_before_transform(self):
        with patch("rendering.adapters_conv._file_hash", return_value=_EPISODES[2]["cache_sha256"]), patch(
            "rendering.adapters_conv.torch.load", return_value={"source_fingerprint": "0" * 64}
        ), patch("rendering.adapters_conv._renderer_module") as transform:
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                load_renderer(ROOT, 2)
        transform.assert_not_called()

    def test_only_original_model_definitions_execute(self):
        for episode, spec in _EPISODES.items():
            with self.subTest(episode=episode):
                path = ROOT / spec["folder"] / "training.ipynb"
                notebook = json.loads(path.read_text(encoding="utf-8"))
                # These top-level statements stand in for the notebook's data,
                # demo and training side effects and must all remain unexecuted.
                notebook["cells"].insert(0, {"cell_type": "code", "source": [
                    "raise RuntimeError('notebook side effect executed')\n",
                    "images = load_mnist('train')\n",
                    "trained = train_network()\n",
                ]})
                factory, _ = _model_factory(notebook, path, spec)
                self.assertEqual(sum(p.numel() for p in factory().parameters()), spec["parameters"])


class AdapterReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapters = {}
        cls.output = Path(tempfile.mkdtemp(prefix="visualize-nn-conv-4k-qa-"))
        # An accidentally executed training call must fail before it can train.
        with patch("torch.optim.Adam", side_effect=AssertionError("Retraining is forbidden")):
            for episode in (2, 3):
                cls.adapters[episode] = load_renderer(ROOT, episode)

    def test_exact_batch_and_original_probe_sequence(self):
        for episode, adapter in self.adapters.items():
            with self.subTest(episode=episode):
                replay = adapter["replay"]
                report = adapter["verify"]()
                self.assertEqual(report["frame_schedule"], tuple(range(1, 2401)))
                self.assertEqual(report["probe_sequence"], tuple((i - 1) % 20 for i in range(1, 2401)))
                placeholder = Image.new("RGB", SIZE)
                seen = []

                def capture(index, probe):
                    seen.append((index, probe))
                    return placeholder

                with patch.object(replay, "film_frame", side_effect=capture):
                    for index in range(1, 2401):
                        adapter["render"](index)
                self.assertEqual(seen, [(i, (i - 1) % len(replay.probe_y)) for i in range(1, 2401)])
                for invalid in (0, 2401, -1, True, 1.0, "1"):
                    with self.assertRaises(IndexError):
                        adapter["render"](invalid)
                placeholder.close()

    def test_graph_and_parameter_mapping_match_original(self):
        for episode, adapter in self.adapters.items():
            with self.subTest(episode=episode):
                spec = _EPISODES[episode]
                path = ROOT / spec["folder"] / "code" / (spec["module"] + ".py")
                name = "connection_slice" if episode == 2 else "residual_slice"
                tree = ast.parse(path.read_text(encoding="utf-8"))
                node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
                namespace = {"np": np, "lru_cache": lru_cache}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
                original = namespace[name](3, 3)
                native = adapter["replay"].render.__func__.__globals__[name](3, 3)
                self.assertEqual(original["positions"], native["positions"])
                for fixed in ("pooling", "identity", "addition"):
                    if fixed in original:
                        self.assertEqual(original[fixed], native[fixed])
                np.testing.assert_array_equal(original["profile"], native["profile"])
                for parameter, geometry in original["geometry"].items():
                    current = native["geometry"][parameter]
                    self.assertEqual(geometry["edges"], current["edges"])
                    np.testing.assert_array_equal(geometry["indices"], current["indices"])
                    np.testing.assert_array_equal(geometry["straight"], current["straight"])

    def test_native_first_middle_final_frames(self):
        for episode, adapter in self.adapters.items():
            replay = adapter["replay"]
            namespace = replay.render.__func__.__globals__
            original_resize = Image.Image.resize
            rasterize = namespace["NATIVE_RASTERIZER"]
            graph_name = "connection_slice" if episode == 2 else "residual_slice"
            geometries = list(namespace[graph_name](3, 3)["geometry"].values())
            draws, resizes, headers = [], [], []
            original_text = namespace["text"]

            def resize(image, size, *args, **kwargs):
                self.assertNotIn(image.size, ((1920, 1080), SIZE), "A rendered frame was resized")
                resizes.append((image.size, size))
                return original_resize(image, size, *args, **kwargs)

            def native(masks, width, height, paths, *args):
                self.assertEqual(masks.shape, (3, 2160, 3840))
                self.assertEqual((width, height), SIZE)
                self.assertEqual(paths.dtype, np.int32)
                geometry = geometries[len(draws) % len(geometries)]
                vertices = paths.reshape(len(paths), -1, 2)
                np.testing.assert_array_equal(vertices[:, (0, -1), :],
                                              np.rint(geometry["straight"][:, (0, -1), :] * 2).astype(np.int32))
                draws.append(paths.shape)
                return rasterize(masks, width, height, paths, *args)

            def text(draw, xy, value, *args, **kwargs):
                if str(value).startswith("VISUALIZE NN"):
                    headers.append(str(value))
                return original_text(draw, xy, value, *args, **kwargs)

            with patch.object(Image.Image, "resize", resize), patch.dict(
                namespace, NATIVE_RASTERIZER=native, text=text,
            ):
                for index in (1, 1200, 2400):
                    with self.subTest(episode=episode, frame=index):
                        image = adapter["render"](index)
                        self.assertEqual(image.size, SIZE)
                        self.assertEqual(image.mode, "RGB")
                        self.assertGreater(np.asarray(image).std(), 10)
                        path = self.output / f"episode-{episode:02d}-frame-{index:04d}.png"
                        image.save(path)
                        image.close()
                        print(f"QA PNG: {path}", flush=True)
            self.assertEqual(headers, [f"VISUALIZE NN / EPISODE {episode:02d} / 4K"] * 3)
            self.assertEqual(len(draws), (3 if episode == 2 else 4) * 3)
            self.assertEqual(len(resizes), 3)
            self.assertTrue(all(source == (28, 28) and target == (392, 392) for source, target in resizes))
            final = adapter["checkpoints"][-1]["state"]
            for name, value in replay.model.state_dict().items():
                self.assertTrue(torch.equal(value, final[name]))


if __name__ == "__main__":
    unittest.main()
