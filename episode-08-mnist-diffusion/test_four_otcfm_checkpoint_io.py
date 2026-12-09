import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import four_otcfm_checkpoint_io as io


class PortableTests(unittest.TestCase):
    def test_scalar_bytes_and_plain_types(self):
        values = {"x": (np.float64(0.25), torch.tensor(-0.0), torch.tensor(2, dtype=torch.int64),
                        torch.tensor(True))}
        plain = io._plain(values)
        self.assertIs(type(plain["x"][0]), float)
        self.assertEqual(len(io._compare(plain, plain)), 3)
        changed = io._plain(values)
        changed["x"] = (0.25, torch.tensor(0.0), *changed["x"][2:])
        with self.assertRaises(ValueError):
            io._compare(plain, changed)
        for invalid in (np.float32(1), np.int64(2), np.float64(float("nan"))):
            with self.assertRaises(ValueError):
                io._plain(invalid)

    def test_restricted_allowlist_restored_on_success_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.pt"
            torch.save({"x": np.float64(0.5)}, path)
            with self.assertRaises(Exception):
                torch.load(path, map_location=io._cpu, weights_only=True)
            before = set(torch.serialization.get_safe_globals())
            result = io._restricted_load(path)
            self.assertIs(type(io._plain(result)["x"]), float)
            self.assertEqual(before, set(torch.serialization.get_safe_globals()))
            path.write_bytes(b"broken")
            with self.assertRaises(Exception):
                io._restricted_load(path)
            self.assertEqual(before, set(torch.serialization.get_safe_globals()))
            torch.save({"x": np.float64(0.5)}, path)
            with torch.serialization.safe_globals([np.dtype]):
                overlap = set(torch.serialization.get_safe_globals())
                with self.assertRaises(ValueError):
                    io._restricted_load(path)
                self.assertEqual(overlap, set(torch.serialization.get_safe_globals()))
                path.write_bytes(b"broken")
                with self.assertRaises(Exception):
                    io._restricted_load(path)
                self.assertEqual(overlap, set(torch.serialization.get_safe_globals()))

    def test_migration_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "original"
            output.mkdir()
            root = output / "portable_metadata_v1"
            fingerprint = io.f.fingerprint()
            with mock.patch.object(io.f, "OUTPUT", output), mock.patch.object(io, "ROOT", root), \
                 mock.patch.object(io, "_sources"), mock.patch.object(io.f.w.c, "verify_hashes"):
                for variant in io.f.VARIANTS:
                    (output / variant).mkdir()
                for path in io._files():
                    torch.save({"nested": (np.float64(0.25), torch.tensor(-0.0),
                                           torch.tensor(7, dtype=torch.int64), torch.tensor(True))}, path)
                (output / "declaration.json").write_text("{}")
                for variant in io.f.VARIANTS:
                    folder = output / variant
                    (folder / "metrics.json").write_text(json.dumps({"protected_assets_unchanged": {}}))
                    (folder / "freeze.json").write_text(json.dumps({**fingerprint, "variant": variant,
                        "pilot_sha256": io._sha(folder / "pilot.pt"),
                        "metrics_sha256": io._sha(folder / "metrics.json")}))
                    for name in ("final_raw_all100.png", "final_ema_all100.png"):
                        (folder / name).write_bytes(b"fixture")
                paths = list(output.rglob("*")) + [io.f.PLAN, io.f.MANIFEST] + [io.f.FOLDER / n for n in io.SOURCES]
                snapshot = {str(p.resolve()).replace("\\", "/"): io._sha(p) for p in paths if p.is_file()}
                bad = dict(snapshot)
                bad[next(iter(bad))] = "0" * 64
                with mock.patch.object(io, "_restricted_load", side_effect=AssertionError("load called")):
                    with self.assertRaises(ValueError):
                        io.prepare_portable(True, source_manifest=bad)
                self.assertFalse(root.exists())
                with mock.patch.object(io, "_sources", side_effect=ValueError("source mismatch")), \
                     mock.patch.object(io, "_restricted_load", side_effect=AssertionError("load called")):
                    with self.assertRaises(ValueError):
                        io.prepare_portable(True, source_manifest=snapshot)
                self.assertFalse(root.exists())
                rng = torch.get_rng_state().clone()
                with mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")):
                    result = io.prepare_portable(True, source_manifest=snapshot)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(result["files"], 45)
                original = io._files()[0]
                obj = io.load(original, manifest_sha256=result["manifest_sha256"])
                self.assertIs(type(obj["nested"][0]), float)
                target = root / original.relative_to(output)
                torch.load(target, map_location=io._cpu, weights_only=True)
                original_bytes = original.read_bytes()
                original.write_bytes(b"tamper")
                with self.assertRaises(ValueError):
                    io.load(original, manifest_sha256=result["manifest_sha256"])
                original.write_bytes(original_bytes)
                target_bytes = target.read_bytes()
                target.write_bytes(b"tamper")
                with self.assertRaises(ValueError):
                    io.load(original, manifest_sha256=result["manifest_sha256"])
                target.write_bytes(target_bytes)
                (root / "manifest.json").write_text("{}")
                with self.assertRaises(ValueError):
                    io.load(original, manifest_sha256=result["manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
