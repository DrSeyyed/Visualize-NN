"""Read-only native 4K adapters for the recorded KAN and chaotic episodes.

Only model imports/classes are extracted from the public training notebooks.
The local replay sources are transformed in memory; no notebook, cache, replay
module, movie, or remote resource is written by this module.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from rendering.native import SIZE, install_scene_scale, thicken_masks


_EPISODES = {
    4: ("episode-04-mnist-kan", "kan_replay", "KANReplay", ("SplineKANLayer", "SmallKAN")),
    5: ("episode-05-mnist-chaotic", "chaotic_replay", "ChaoticReplay", ("SmallChaoticNet",)),
}
_FILM = {"batch_size": 100, "fps": 24, "seconds": 100,
         "updates": 2400, "checkpoint_every_updates": 1}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(notebook: dict, film: dict) -> str:
    # Exactly the fingerprint used by the original visualization notebooks.
    code = [(cell["id"], cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"]
    return hashlib.sha256(json.dumps({"code": code, "film": film},
                                     sort_keys=True).encode("utf-8")).hexdigest()


def _model_factory(notebook: dict, path: Path, class_names: tuple[str, ...]):
    """Compile only the original torch imports and required model classes.

    No cell is executed wholesale: dataset helpers, evaluation, diagnostics,
    model construction, optimizer creation, and training calls are excluded.
    These models need no top-level configuration beyond torch, nn, and F.
    """
    imports: dict[str, ast.stmt] = {}
    classes: dict[str, ast.ClassDef] = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" and alias.asname is None:
                        imports["torch"] = ast.Import(names=[alias])
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                for alias in node.names:
                    if node.module == "torch" and alias.name == "nn" and alias.asname is None:
                        imports["nn"] = ast.ImportFrom(module="torch", names=[alias], level=0)
                    elif (node.module == "torch.nn" and alias.name == "functional"
                          and alias.asname == "F"):
                        imports["F"] = ast.ImportFrom(module="torch.nn", names=[alias], level=0)
            elif isinstance(node, ast.ClassDef) and node.name in class_names:
                _require(node.name not in classes, f"Duplicate model class: {node.name}")
                classes[node.name] = node
    _require(set(imports) == {"torch", "nn", "F"}, "Missing original model imports.")
    _require(set(classes) == set(class_names), "Missing original model classes.")
    selected = ast.Module(body=[*imports.values(), *(classes[name] for name in class_names)],
                          type_ignores=[])
    namespace: dict[str, Any] = {"__name__": "__native4k_training_definitions__"}
    exec(compile(ast.fix_missing_locations(selected), str(path) + "#model-only", "exec"), namespace)
    return namespace[class_names[-1]]


def _finite(value: Any, name: str, *, lower: float = 0, upper: float = math.inf) -> None:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value) and lower <= value <= upper, f"Invalid {name}.")


def _validate_cache(cached: dict, fingerprint: str, film: dict, model_factory, episode: int) -> None:
    _require(isinstance(cached, dict), "Expected a recorded run dictionary.")
    _require(cached.get("source_fingerprint") == fingerprint,
             "Cache fingerprint does not match the public training notebook; refusing to retrain.")
    _require(cached.get("film_standard") == film == _FILM, "Cache film timing does not match 24 fps / 100 seconds.")
    required = {"checkpoints", "history", "probe_x", "probe_y", "test_metrics", "confusion"}
    _require(required <= cached.keys(), "Recorded run is missing required replay data.")
    checkpoints = cached["checkpoints"]
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401,
             "Expected an untrained reference and 2,400 completed batch states.")
    with torch.random.fork_rng(devices=[]):
        model = model_factory().cpu().eval()
    expected = model.state_dict()
    parameters = set(dict(model.named_parameters()))
    previous = None
    for index, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict), f"Invalid checkpoint {index}.")
        _require(type(checkpoint.get("step")) is int and checkpoint["step"] == index
                 and type(checkpoint.get("batch_size")) is int and checkpoint["batch_size"] == 100
                 and type(checkpoint.get("images_seen")) is int and checkpoint["images_seen"] == index * 100,
                 f"Checkpoint {index} has invalid batch metadata.")
        _finite(checkpoint.get("monitor_accuracy"), f"checkpoint {index} monitor accuracy", upper=1)
        if index == 0:
            _require(checkpoint.get("training_loss") is None, "Untrained reference has a training loss.")
        else:
            _finite(checkpoint.get("training_loss"), f"checkpoint {index} training loss")
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and state.keys() == expected.keys(),
                 f"Checkpoint {index} state keys do not match the original model.")
        for name, reference in expected.items():
            tensor = state[name]
            _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                     and tensor.shape == reference.shape and tensor.dtype == reference.dtype
                     and bool(torch.isfinite(tensor).all()),
                     f"Checkpoint {index} has an invalid tensor: {name}.")
            if name not in parameters:
                _require(torch.equal(tensor, reference), f"Checkpoint {index} changed fixed buffer {name}.")
        model.load_state_dict(state, strict=True)
        if previous is not None:
            _require(any(not torch.equal(state[name], previous[name]) for name in parameters),
                     f"Checkpoint {index} repeats the previous model state.")
        previous = state

    probes, labels = cached["probe_x"], cached["probe_y"]
    _require(isinstance(probes, torch.Tensor) and probes.dtype == torch.float32
             and probes.shape == (20, 1, 28, 28) and bool(torch.isfinite(probes).all())
             and bool(((probes >= 0) & (probes <= 1)).all()), "Invalid held-out digit images.")
    _require(isinstance(labels, torch.Tensor) and labels.dtype == torch.int64
             and torch.equal(labels, torch.arange(10).repeat_interleave(2)),
             "Expected the original two held-out probes per digit, in exporter order.")
    metrics, confusion = cached["test_metrics"], cached["confusion"]
    _require(isinstance(metrics, dict), "Missing held-out metrics.")
    _finite(metrics.get("accuracy"), "test accuracy", upper=1)
    _finite(metrics.get("loss"), "test cross-entropy")
    _require(isinstance(confusion, torch.Tensor) and confusion.shape == (10, 10)
             and confusion.dtype == torch.int64 and bool((confusion >= 0).all())
             and int(confusion.sum()) == 10_000, "Invalid official-test confusion matrix.")
    _require(math.isclose(int(confusion.diag().sum()) / 10_000, metrics["accuracy"], abs_tol=1e-12),
             "Official-test accuracy disagrees with the confusion matrix.")
    history = cached["history"]
    _require(isinstance(history, list) and [item.get("step") for item in history] == list(range(0, 2401, 120)),
             "Full-validation history does not cover the original evaluation schedule.")
    for item in history:
        checkpoint = checkpoints[item["step"]]
        validation = checkpoint.get("validation")
        _finite(item.get("validation_accuracy"), "full-validation accuracy", upper=1)
        _finite(item.get("validation_loss"), "full-validation loss")
        _require(isinstance(validation, dict)
                 and validation.get("accuracy") == item["validation_accuracy"]
                 and validation.get("loss") == item["validation_loss"]
                 and checkpoint["training_loss"] == item.get("training_loss"),
                 "Full-validation history disagrees with its recorded checkpoint.")
    if episode == 5:
        diagnostics = cached.get("chaos_diagnostics")
        _require(isinstance(diagnostics, dict), "Missing recorded chaos diagnostics.")
        for name, sign in (("largest_lyapunov", 1), ("stable_control", -1)):
            values = diagnostics.get(name)
            _require(isinstance(values, torch.Tensor) and values.shape == (20,)
                     and values.dtype == torch.float64 and bool(torch.isfinite(values).all())
                     and bool((values * sign > 0).all()), f"Invalid recorded {name} diagnostics.")
        _require(all(diagnostics.get(key) == value for key, value in
                     {"r": 3.9, "epsilon": .05, "burn_in": 256, "steps": 2048,
                      "precision": "float64"}.items()), "Chaos diagnostic settings changed.")


def _replace(source: str, before: str, after: str, *, count: int = 1) -> str:
    _require(source.count(before) == count,
             f"Replay source changed; expected {count} occurrences of {before!r}.")
    return source.replace(before, after)


def _native_source(source: str, episode: int) -> str:
    """Keep logical geometry for Draw4K; scale only direct raster operations."""
    title = "MNIST KAN" if episode == 4 else "MNIST CHAOTIC"
    source = _replace(source, f"VISUALIZE NN  /  EPISODE {episode:02d}  /  {title}",
                      f"VISUALIZE NN / EPISODE {episode:02d} / 4K", count=2)
    source = _replace(source, "np.zeros((3, 1080, 1920), dtype=np.uint8)",
                      "np.zeros((3, FRAME_SIZE[1], FRAME_SIZE[0]), dtype=np.uint8)")
    source = _replace(source, "native(masks, 1920, 1080, np.rint(paths)",
                      "native(masks, FRAME_SIZE[0], FRAME_SIZE[1], np.rint(paths * 2)")
    source = _replace(source, "        for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):",
                      "        if native is not None:\n"
                      "            masks = _thicken_masks(masks)\n"
                      "        for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):")
    source = _replace(source,
                      '.resize((196, 196), Image.Resampling.NEAREST), (64, 330))',
                      '.resize((392, 392), Image.Resampling.NEAREST), (128, 660))')
    # A small lift for dense edges, preserving sign, magnitude, motion and order.
    if episode == 4:
        source = _replace(source, "opacity = 12 + 54 * magnitude ** 0.65 + 155 * rate / (1 + rate)",
                          "opacity = 16 + 60 * magnitude ** 0.65 + 155 * rate / (1 + rate)")
    else:
        source = _replace(source, "opacity = 14+44*magnitude**.65+155*rate/(1+rate)",
                          "opacity = 18+50*magnitude**.65+155*rate/(1+rate)")
    return source


def _export_probe_sequence(replay, replay_source: str) -> tuple[int, ...]:
    """Evaluate the original exporter's probe expression for every frame.

    Accept only the known arithmetic expression; never execute export itself.
    """
    tree = ast.parse(replay_source)
    replay_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == type(replay).__name__)
    exporter = next(node for node in replay_class.body
                    if isinstance(node, ast.FunctionDef) and node.name == "export")
    assignments = [node for node in ast.walk(exporter) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "probe_index"
                           for target in node.targets)]
    expected = ast.parse("(int(checkpoint_index) - 1) % len(self.probe_y)", mode="eval")
    _require(len(assignments) == 1 and ast.dump(assignments[0].value) == ast.dump(expected.body),
             "Original exporter probe sequence changed; refusing to substitute a new sequence.")
    expression = compile(expected, "original-export-probe", "eval")
    original = tuple(eval(expression, {"__builtins__": {"int": int, "len": len}},
                          {"checkpoint_index": index, "self": replay}) for index in range(1, 2401))
    _require(original == tuple((index - 1) % len(replay.probe_y) for index in range(1, 2401)),
             "Probe sequence does not match the original exporter.")
    return original


def load_renderer(root: Path, episode: int) -> dict:
    """Load a verified run; render(index) takes completed batch indices 1..2400.

    This performs no training, dataset loading, encoding, upload, or deletion.
    ``verify()`` returns schedule/provenance facts without rendering more frames.
    The replay object retains all original inspection and diagnostic methods.
    """
    if type(episode) is not int or episode not in _EPISODES:
        raise ValueError("The edge adapters support episodes 4 (KAN) and 5 (chaotic).")
    root = Path(root).resolve()
    folder, module_name, replay_name, class_names = _EPISODES[episode]
    directory = root / folder
    training_path = directory / "training.ipynb"
    cache_path = directory / "code" / "verified_run.pt"
    replay_path = directory / "code" / f"{module_name}.py"
    film_path = root / "film_standard.json"
    source_paths = (training_path, replay_path, film_path, cache_path)
    source_hashes = {str(path): _sha256(path) for path in source_paths}
    film = json.loads(film_path.read_text(encoding="utf-8"))
    _require(film == _FILM and all(type(value) is int for value in film.values()),
             "Expected the approved 2,400-batch / 24 fps / 100-second film standard.")
    notebook = json.loads(training_path.read_text(encoding="utf-8"))
    fingerprint = _fingerprint(notebook, film)
    cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    _require(isinstance(cached, dict) and cached.get("source_fingerprint") == fingerprint,
             "Cache fingerprint does not match the public training notebook; refusing to retrain.")
    factory = _model_factory(notebook, training_path, class_names)
    _validate_cache(cached, fingerprint, film, factory, episode)

    replay_source = replay_path.read_text(encoding="utf-8")
    _require(all(_sha256(path) == source_hashes[str(path)] for path in source_paths),
             "A replay source or cache changed while validating the run.")
    module = ModuleType(f"rendering._native4k_{module_name}")
    module.__file__ = str(replay_path)
    module.__dict__["_thicken_masks"] = thicken_masks
    exec(compile(_native_source(replay_source, episode), str(replay_path) + "#native4k", "exec"),
         module.__dict__)
    install_scene_scale(module)
    if module.NATIVE_RASTERIZER is None:
        raise RuntimeError("Native curve rasterizer unavailable; a C compiler is required for this replay.")
    arguments = [factory, *(cached[name] for name in
                           ("checkpoints", "history", "probe_x", "probe_y", "test_metrics", "confusion"))]
    if episode == 5:
        arguments.append(cached["chaos_diagnostics"])
    with torch.random.fork_rng(devices=[]):
        replay = getattr(module, replay_name)(*arguments)
    schedule = np.asarray(replay.frame_schedule())
    _require(np.array_equal(schedule, np.arange(1, 2401)),
             "Frame schedule must cover completed batches 1..2400 exactly once.")
    probes = _export_probe_sequence(replay, replay_source)

    def render(index: int):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Frame index must be an integer completed batch, 1..2400.")
        index = operator.index(index)
        if not 1 <= index <= 2400:
            raise IndexError("Frame index must be a completed batch, 1..2400.")
        image = replay.film_frame(index, probes[index - 1], view="connections", class_index=None,
                                  spatial_position=(6, 6), focus="all", filter_index=0)
        if image.size != SIZE or image.mode != "RGB":
            raise RuntimeError("Replay did not render a native 3840x2160 RGB frame.")
        return image

    def verify() -> dict:
        _require(np.array_equal(replay.frame_schedule(), np.arange(1, 2401)),
                 "Frame schedule changed after adapter loading.")
        _require(all(_sha256(path) == source_hashes[str(path)] for path in source_paths),
                 "A replay source or cache changed after adapter loading.")
        return {"episode": episode, "size": SIZE, "fps": 24, "seconds": 100,
                "frame_count": 2400, "checkpoint_count": len(replay.checkpoints),
                "source_fingerprint": fingerprint, "frame_schedule": tuple(map(int, schedule)),
                "probe_sequence": probes, "test_metrics": dict(replay.test_metrics),
                "native_rasterizer": True, "cache_sha256": source_hashes[str(cache_path)],
                "source_sha256": dict(source_hashes)}

    return {"render": render, "checkpoints": cached["checkpoints"], "cache_path": cache_path,
            "cache_sha256": source_hashes[str(cache_path)], "replay": replay, "verify": verify}
