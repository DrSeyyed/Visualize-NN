"""Focused guard tests; opt-in six-frame QA uses the real local replay caches.

Run with NATIVE4K_EDGE_QA=1 to save first/middle/final PNGs in a new temp folder.
No video is encoded, and the PNGs are retained for review.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from rendering import adapters_edges as adapters


ROOT = Path(__file__).resolve().parents[1]


class AdapterGuardTests(unittest.TestCase):
    def test_extracts_model_definitions_without_running_cells(self):
        notebook = {"cells": [{"cell_type": "code", "id": "mixed", "source": [
            "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n"
            "raise RuntimeError('dataset/training cell executed')\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.linear = nn.Linear(2, 1)\n"
            "model = Model()\nmodel.train()\n",
        ]}]}
        factory = adapters._model_factory(notebook, Path("unused.ipynb"), ("Model",))
        self.assertEqual(tuple(factory().linear.weight.shape), (1, 2))

    def test_fingerprint_covers_code_and_film_but_not_outputs(self):
        notebook = {"cells": [{"cell_type": "code", "id": "model",
                               "source": ["class Model: pass\n"], "outputs": []}]}
        before = adapters._fingerprint(notebook, adapters._FILM)
        notebook["cells"][0]["outputs"] = ["display only"]
        self.assertEqual(before, adapters._fingerprint(notebook, adapters._FILM))
        notebook["cells"][0]["source"] = ["class DifferentModel: pass\n"]
        self.assertNotEqual(before, adapters._fingerprint(notebook, adapters._FILM))
        changed = dict(adapters._FILM, fps=30)
        self.assertNotEqual(adapters._fingerprint(notebook, adapters._FILM),
                            adapters._fingerprint(notebook, changed))

    def test_stale_cache_is_rejected_before_model_construction(self):
        def forbidden_factory():
            raise AssertionError("A stale cache reached model construction")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            adapters._validate_cache({"source_fingerprint": "stale"}, "current",
                                     adapters._FILM, forbidden_factory, 4)

    def test_source_drift_fails_closed(self):
        for episode, (folder, stem, _, _) in adapters._EPISODES.items():
            source = (ROOT / folder / "code" / f"{stem}.py").read_text(encoding="utf-8")
            transformed = adapters._native_source(source, episode)
            ast.parse(transformed)
            self.assertIn(f"VISUALIZE NN / EPISODE {episode:02d} / 4K", transformed)
            with self.assertRaisesRegex(ValueError, "Replay source changed"):
                adapters._native_source(source.replace("np.rint(paths)", "np.rint(paths.copy())"), episode)

    def test_invalid_episode_is_rejected(self):
        for episode in (1, 6, True, "4", 4.0):
            with self.assertRaises(ValueError):
                adapters.load_renderer(ROOT, episode)


@unittest.skipUnless(os.environ.get("NATIVE4K_EDGE_QA") == "1", "Real-cache six-frame QA is opt-in")
class RealCacheSmokeTests(unittest.TestCase):
    def test_first_middle_final_frames(self):
        directory = Path(tempfile.mkdtemp(prefix="visualize-nn-edge-4k-qa-"))
        original_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, original_threads))
        report = []
        try:
            for episode in (4, 5):
                adapter = adapters.load_renderer(ROOT, episode)
                replay = adapter["replay"]
                facts = adapter["verify"]()
                self.assertEqual(facts["frame_schedule"], tuple(range(1, 2401)))
                self.assertEqual(facts["probe_sequence"], tuple((i - 1) % 20 for i in range(1, 2401)))
                globals_ = replay.render.__func__.__globals__
                native = globals_["NATIVE_RASTERIZER"]
                original_text = globals_["text"]
                original_resize = Image.Image.resize
                original_paste = Image.Image.paste
                native_calls, labels, resizes, pastes = [], [], [], []

                def rasterize(masks, width, height, paths, styles, alphas, count, vertices):
                    self.assertEqual(masks.shape, (3, 2160, 3840))
                    self.assertEqual((width, height), (3840, 2160))
                    self.assertEqual(masks.dtype, np.uint8)
                    self.assertEqual(paths.dtype, np.int32)
                    self.assertTrue(paths.flags.c_contiguous)
                    self.assertEqual(vertices, 17)
                    native_calls.append((count, paths.reshape(count, vertices, 2).copy()))
                    return native(masks, width, height, paths, styles, alphas, count, vertices)

                def label(draw, xy, value, *args, **kwargs):
                    labels.append(str(value))
                    return original_text(draw, xy, value, *args, **kwargs)

                def resize(image, size, *args, **kwargs):
                    resizes.append((image.size, size))
                    self.assertEqual(image.size, (28, 28), "A rendered frame was resized")
                    return original_resize(image, size, *args, **kwargs)

                def paste(image, value, box=None, mask=None):
                    if isinstance(value, Image.Image) and value.mode == "RGB":
                        pastes.append((value.size, box))
                    return original_paste(image, value, box, mask)

                with (patch.dict(globals_, {"NATIVE_RASTERIZER": rasterize, "text": label}),
                      patch.object(Image.Image, "resize", resize),
                      patch.object(Image.Image, "paste", paste),
                      patch.dict(globals_, {"_thicken_masks": unittest.mock.Mock(wraps=adapters.thicken_masks)}) as patched):
                    for index in (1, 1200, 2400):
                        native_calls.clear()
                        labels.clear()
                        resizes.clear()
                        pastes.clear()
                        with patch.object(replay, "frame_values", wraps=replay.frame_values) as frame_values:
                            image = adapter["render"](index)
                            self.assertTrue(frame_values.call_args_list)
                            self.assertTrue(all(call.args == (index, (index - 1) % 20)
                                                for call in frame_values.call_args_list))
                        self.assertEqual(image.size, (3840, 2160))
                        self.assertEqual(image.mode, "RGB")
                        self.assertIn(f"VISUALIZE NN / EPISODE {episode:02d} / 4K", labels)
                        self.assertEqual(resizes, [((28, 28), (392, 392))])
                        self.assertEqual(pastes, [((392, 392), (128, 660))])
                        self.assertEqual([count for count, _ in native_calls],
                                         [3136, 160] if episode == 4 else [6272, 320])
                        for gap, (_, paths) in enumerate(native_calls):
                            np.testing.assert_array_equal(paths[:, (0, -1)],
                                np.rint(replay.geometry[gap][:, (0, -1)] * 2).astype(np.int32))
                        if episode == 4:
                            self.assertIn("LEARNED EDGE FUNCTIONS", labels)
                        else:
                            self.assertIn("SENSITIVE INTERNAL STATES", labels)
                            self.assertTrue(any("Lyapunov" in value for value in labels))
                            self.assertEqual(replay.diagnostic(index, (index - 1) % 20)[0].shape, (65, 32))
                        if index == 2400:
                            self.assertIn(f'Final official-test accuracy: {replay.test_metrics["accuracy"]:.2%}', labels)
                        path = directory / f"episode_{episode:02d}_frame_{index:04d}.png"
                        image.save(path)
                        print(f"QA PNG: {path}", flush=True)
                        image.close()
                    self.assertEqual(patched["_thicken_masks"].call_count, 3)
                for index in (0, 2401, -1):
                    with self.assertRaises(IndexError):
                        adapter["render"](index)
                for index in (True, 1.5):
                    with self.assertRaises(TypeError):
                        adapter["render"](index)
                after = adapter["verify"]()
                self.assertEqual(facts, after, "Source/cache provenance changed during rendering")
                report.append({key: value for key, value in facts.items()
                               if key not in ("frame_schedule", "probe_sequence")})
                del replay, adapter
        finally:
            torch.set_num_threads(original_threads)
        print("QA provenance: " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    unittest.main()
