"""Explicit, snapshot-bound conversion of frozen CFM checkpoints to plain metadata.

Import is inert. Migration requires Main's independent snapshot and authorization.
Consumers must retain the returned manifest SHA256 in a trusted location.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import four_otcfm as f

ROOT = f.OUTPUT / "portable_metadata_v1"
PLAN_SHA = "9cbf38aa653c43941b3059b285eb05879e2c0e733b4dc2bdd989e2142afa521e"
SOURCES = {
    "four_otcfm.py": "f3288754ce27bf4857898b9d5ee4599d7b0edb81f3cb366d53a34384f15864a6",
    "test_four_otcfm.py": "17afd74ac8e990c4e64f090ecd7c1d1f2a5280c5db4a2afa241818d1c804e45b",
    "four_ot_assignment.py": "bb37d17a5ccaab41fc9ab1b32b3083ca2ef3976acc875b33e18258bf52cb8424",
    "test_four_ot_assignment.py": "53e881354639e008f29f4fda13d3e4656ad8e456fa002c1553d5de43e4843c1c",
}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sources():
    if f.fingerprint()["sources_sha256"] != SOURCES:
        raise ValueError("Frozen source pins differ")
    f.w.c.verify_hashes(f.PINS)
    f._verify_plan(PLAN_SHA)


def _files():
    return [f.OUTPUT / "declared_inputs.pt"] + [
        f.OUTPUT / variant / name for variant in f.VARIANTS
        for name in (["pilot.pt"] + [f"checkpoint_{step:04d}.pt" for step in range(0, 2401, 120)])
    ]


def _snapshot(snapshot):
    if not isinstance(snapshot, dict) or any(not isinstance(k, str) or not Path(k).is_absolute()
                                              or not isinstance(v, str) or len(v) != 64
                                              for k, v in snapshot.items()):
        raise ValueError("Main must provide an absolute-path SHA256 snapshot")
    normalized = {str(Path(k).resolve()): v for k, v in snapshot.items()}
    if len(normalized) != len(snapshot):
        raise ValueError("Duplicate snapshot paths")
    required = _files() + [f.OUTPUT / "declaration.json", f.PLAN, f.MANIFEST] + [f.FOLDER / name for name in SOURCES] + [
        f.OUTPUT / v / name for v in f.VARIANTS
        for name in ("freeze.json", "metrics.json", "final_raw_all100.png", "final_ema_all100.png")]
    if not {str(p.resolve()) for p in required}.issubset(normalized):
        raise ValueError("Snapshot omits original assets")
    # These are the only separately owned output locations; never exempt an
    # arbitrary subtree or an original asset by extension.
    separately_owned = {"portable_metadata_v1", "known730043_200", "fresh730044_200", "quality_gate.json"}
    original_files = {str(p.resolve()) for p in f.OUTPUT.rglob("*") if p.is_file()
                      and p.relative_to(f.OUTPUT).parts[0] not in separately_owned}
    if not original_files.issubset(normalized):
        raise ValueError("Snapshot omits files in original output")
    for path, digest in normalized.items():
        if _sha(path) != digest:
            raise ValueError("Snapshot mismatch: " + path)
    return normalized


def _cpu(storage, location):
    if location != "cpu" or storage.device.type != "cpu":
        raise ValueError("Non-CPU checkpoint storage")
    return storage


def _plain(value):
    # np.float64 is also isinstance(..., float) in some NumPy versions.
    if isinstance(value, np.generic):
        if type(value) is not np.float64 or not np.isfinite(value):
            raise ValueError("Unsupported NumPy metadata scalar")
        return float(value)
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError("Non-CPU tensor")
        return value
    if type(value) in (str, int, float, bool, bytes, type(None)):
        return value
    if type(value) in (dict, OrderedDict):
        if any(isinstance(k, np.generic) for k in value):
            raise ValueError("NumPy dictionary keys are unsupported")
        return type(value)((k, _plain(v)) for k, v in value.items())
    if type(value) is list:
        return [_plain(v) for v in value]
    if type(value) is tuple:
        return tuple(_plain(v) for v in value)
    raise ValueError("Unsupported checkpoint metadata: " + str(type(value)))


def _compare(a, b, path=()):
    """Compare structure and exact metadata; return path-bound tensor records."""
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise ValueError("Tensor mismatch at " + repr(path))
        def raw(t):
            return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        x, y = raw(a), raw(b)
        if x != y:
            raise ValueError("Tensor bytes mismatch at " + repr(path))
        return [(repr(path), str(a.dtype), list(a.shape), hashlib.sha256(x).hexdigest())]
    if type(a) is not type(b):
        raise ValueError("Metadata type mismatch at " + repr(path))
    if type(a) in (dict, OrderedDict):
        if list(a.keys()) != list(b.keys()):
            raise ValueError("Dictionary keys differ")
        return [r for k in a for r in _compare(a[k], b[k], path + (k,))]
    if type(a) in (list, tuple):
        if len(a) != len(b):
            raise ValueError("Sequence length differs")
        return [r for i, (x, y) in enumerate(zip(a, b)) for r in _compare(x, y, path + (i,))]
    if a != b or (type(a) is float and (not math.isfinite(a) or a.hex() != b.hex())):
        raise ValueError("Metadata differs at " + repr(path))
    return []


def _record(records):
    raw = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode()
    return {"tensor_count": len(records), "tensor_digest_sha256": hashlib.sha256(raw).hexdigest()}


def _restricted_load(path):
    # The context manager restores the prior allowlist even when loading raises.
    _check_globals()
    approved = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    existing = torch.serialization.get_safe_globals()
    missing = [value for value in approved if value not in existing]
    with torch.serialization.safe_globals(missing):
        return torch.load(path, map_location=_cpu, weights_only=True)


def _check_globals():
    # PyTorch ships these safe globals by default. Any user additions could
    # otherwise silently broaden both the migration and verification loads.
    permitted = {"torch.nested._internal.nested_tensor.NestedTensor",
                 "torch.nested._internal.nested_tensor._rebuild_njt",
                 "torch.distributed._mesh_layout._MeshLayout"}
    for value in torch.serialization.get_safe_globals():
        if isinstance(value, tuple):
            raise ValueError("Custom serialization allowlist is not permitted")
        name = getattr(value, "__module__", "") + "." + getattr(value, "__qualname__", "")
        if name not in permitted:
            raise ValueError("Custom serialization allowlist is not permitted")


def _default_load(path):
    _check_globals()
    return torch.load(path, map_location=_cpu, weights_only=True)


def prepare_portable(authorized=False, *, source_manifest=None):
    if authorized is not True:
        raise PermissionError("Main must explicitly authorize migration")
    _check_globals()
    _sources()
    source_manifest = _snapshot(source_manifest)  # Before the first restricted load.
    for variant in f.VARIANTS:
        folder = f.OUTPUT / variant
        freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if (any(freeze[k] != v for k, v in f.fingerprint().items()) or freeze["variant"] != variant
                or freeze["pilot_sha256"] != _sha(folder / "pilot.pt")
                or freeze["metrics_sha256"] != _sha(folder / "metrics.json")):
            raise ValueError("Frozen original provenance mismatch")
        f.w.c.verify_hashes(report["protected_assets_unchanged"])
    if len(_files()) != 45:
        raise ValueError("Unexpected checkpoint count")
    ROOT.mkdir(parents=False, exist_ok=False)
    entries = {}
    for original in _files():
        if _sha(original) != source_manifest[str(original.resolve())]:
            raise ValueError("Original changed before load")
        obj = _plain(_restricted_load(original))
        target = ROOT / original.relative_to(f.OUTPUT)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            torch.save(obj, stream)
        restored = _default_load(target)
        records = _compare(obj, restored)
        entries[str(original.resolve())] = {"original_sha256": _sha(original), "portable_sha256": _sha(target),
                                             "relative": target.relative_to(ROOT).as_posix(), **_record(records)}
    _sources()
    _snapshot(source_manifest)
    for variant in f.VARIANTS:
        report = json.loads((f.OUTPUT / variant / "metrics.json").read_text(encoding="utf-8"))
        f.w.c.verify_hashes(report["protected_assets_unchanged"])
    manifest = {"version": 1, "helper_sha256": _sha(__file__), "source": f.fingerprint(),
                "original_snapshot": source_manifest, "entries": entries}
    target = ROOT / "manifest.json"
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return {"manifest": str(target), "manifest_sha256": _sha(target), "files": len(entries)}


def _manifest(expected_manifest_sha256):
    path = ROOT / "manifest.json"
    if not isinstance(expected_manifest_sha256, str) or _sha(path) != expected_manifest_sha256:
        raise ValueError("Trusted manifest SHA256 required or mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    _sources()
    if data["version"] != 1 or data["helper_sha256"] != _sha(__file__) or data["source"] != f.fingerprint():
        raise ValueError("Manifest source mismatch")
    if set(data["entries"]) != {str(p.resolve()) for p in _files()}:
        raise ValueError("Manifest file set mismatch")
    _snapshot(data["original_snapshot"])
    return data


def load(path, *, manifest_sha256):
    data = _manifest(manifest_sha256)
    key = str(Path(path).resolve())
    entry = data["entries"][key]
    target = ROOT / entry["relative"]
    if target.resolve() != (ROOT / Path(key).relative_to(f.OUTPUT.resolve())).resolve():
        raise ValueError("Portable path mismatch")
    if _sha(key) != entry["original_sha256"] or _sha(target) != entry["portable_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    obj = _default_load(target)
    if _record(_compare(obj, obj)) != {k: entry[k] for k in ("tensor_count", "tensor_digest_sha256")}:
        raise ValueError("Portable tensor digest mismatch")
    return obj


def load_generator(variant="otcfm", state_kind="raw", *, manifest_sha256):
    f._variant(variant)
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema")
    folder = f.OUTPUT / variant
    freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    if (any(freeze[k] != v for k, v in f.fingerprint().items()) or freeze["variant"] != variant
            or _sha(folder / "pilot.pt") != freeze["pilot_sha256"]
            or _sha(folder / "metrics.json") != freeze["metrics_sha256"]):
        raise ValueError("Frozen source/cache changed")
    cache = load(folder / "pilot.pt", manifest_sha256=manifest_sha256)
    report = cache["report"]
    f.w.c.verify_hashes(report["protected_assets_unchanged"])
    if (report["config"] != f.CONFIG or report["variant"] != variant
            or [x["step"] for x in report["history"]] != list(range(0, 2401, 120))
            or report["experiment_plan"] != freeze["experiment_plan"]):
        raise ValueError("Frozen report differs")
    for name, digest in report["input_sha256"].items():
        if f.d._tensor_sha256(cache[name]) != digest:
            raise ValueError("Fixed input changed")
    for kind in ("raw", "ema"):
        bank = cache[kind + "_checkpoints"]
        if ([x["step"] for x in bank] != list(range(0, 2401, 120))
                or any(f.d._state_sha256(x["state"]) != x["state_sha256"] for x in bank)
                or bank[-1]["state_sha256"] != freeze["final_state_sha256"][kind]):
            raise ValueError("Checkpoint sequence changed")
        for suffix in ("samples", "terminal"):
            if f.d._tensor_sha256(cache[kind + "_" + suffix]) != report[kind + "_" + suffix + "_sha256"]:
                raise ValueError("Cached bank changed")
    return f._portable(cache[state_kind + "_checkpoints"][-1]["state"])
