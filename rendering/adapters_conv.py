"""Native 4K adapters for the trusted Episode 02/03 checkpoint replays.

Only model classes and their PyTorch imports are executed from the public
notebooks. Dataset cells and training functions are never executed. The cache
hashes, legacy fingerprint fields, and notebook code hashes below pin the local
verified runs supplied for this job; the legacy fingerprint algorithm is not
guessed. No notebook, replay source, cache, or finished frame is rewritten.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from rendering.native import SIZE, install_scene_scale, thicken_masks


_STANDARD = {
    "batch_size": 100, "fps": 24, "seconds": 100,
    "updates": 2400, "checkpoint_every_updates": 1,
}
_EPISODES = {
    2: {
        "folder": "episode-02-mnist-cnn", "module": "cnn_replay",
        "replay": "CNNReplay", "classes": ("SmallCNN",),
        "parameters": 9098, "pastes": 9, "headers": 3,
        "cache_sha256": "0aafe69fcb6b017984a396bf6c962ce6545dd44088ad3b231785fb969bd76cde",
        "source_fingerprint": "e3702499d697e7ef063a110c499d63c314f59ea1da9359dbd8954450bc98259c",
        "notebook_code_sha256": "604b15ee05f2f8b247c9d0148994f3d6870c034d4a502fe2eb71b7fb9c98186a",
    },
    3: {
        "folder": "episode-03-mnist-resnet", "module": "resnet_replay",
        "replay": "ResNetReplay", "classes": ("ResidualBlock", "SmallResNet"),
        "parameters": 5178, "pastes": 7, "headers": 2,
        "cache_sha256": "6281497f420f4fe5ec96f57bcd5d9c63037147d97ae2ef613815967642108916",
        "source_fingerprint": "627ead4280283b9de8f36c30bc3328028cb62951f74a7bbd4822015011cae464",
        "notebook_code_sha256": "4fca4e3cc668918359c262ed2c9f5153f8e30d79ce8b98bc64bb9adc4466578c",
    },
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_factory(notebook, notebook_path, spec):
    """Extract an allowlist, without executing even the model-cell demo calls."""
    body, classes, config = [], [], {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Import):
                if len(node.names) == 1 and node.names[0].name == "torch":
                    body.append(node)
            elif isinstance(node, ast.ImportFrom):
                allowed = {"torch": ("nn",), "torch.nn": ("functional",)}
                if node.level == 0 and node.module in allowed and all(
                    alias.name in allowed[node.module] for alias in node.names
                ):
                    body.append(node)
            elif isinstance(node, ast.ClassDef) and node.name in spec["classes"]:
                classes.append(node.name)
                body.append(node)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in (
                    "SEED", "MONITOR_SIZE", "VALIDATION_SIZE", "VALIDATE_EVERY_UPDATES",
                ):
                    config[target.id] = ast.literal_eval(node.value)
    _require(tuple(classes) == spec["classes"], "Unexpected notebook model definitions.")
    _require(config == {"SEED": 42, "MONITOR_SIZE": 256, "VALIDATION_SIZE": 6000,
                        "VALIDATE_EVERY_UPDATES": 120}, "Notebook configuration changed.")
    namespace = {"__name__": "_native4k_model"}
    tree = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(tree, str(notebook_path) + "#model-only", "exec"), namespace)
    return namespace[spec["classes"][-1]], config


def _finite(value, name, low=0.0, high=None):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value) and value >= low
             and (high is None or value <= high), f"Invalid {name}.")


def _validate_cache(cached, model_factory, config, spec):
    """Check every state before the original replay calibrates its fixed scales."""
    _require(cached.get("source_fingerprint") == spec["source_fingerprint"],
             "Trusted training-cache fingerprint changed.")
    _require(cached.get("film_standard") == _STANDARD, "Cache film timing changed.")
    checkpoints = cached["checkpoints"]
    _require(len(checkpoints) == 2401, "Expected an untrained state and 2400 batch states.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["SEED"])
        model = model_factory().cpu().eval()
    reference = model.state_dict()
    _require(sum(p.numel() for p in model.parameters()) == spec["parameters"],
             "Notebook model parameter count changed.")
    previous = None
    for index, checkpoint in enumerate(checkpoints):
        _require(type(checkpoint.get("step")) is int and checkpoint["step"] == index,
                 f"Invalid checkpoint step at {index}.")
        _require(type(checkpoint.get("batch_size")) is int and checkpoint["batch_size"] == 100
                 and type(checkpoint.get("images_seen")) is int
                 and checkpoint["images_seen"] == index * 100, f"Invalid batch metadata at {index}.")
        _finite(checkpoint["monitor_accuracy"], "monitor accuracy", high=1.0)
        _require(math.isclose(checkpoint["epoch"], index * 100 / 54000, abs_tol=1e-12),
                 f"Invalid epoch metadata at {index}.")
        if index == 0:
            _require(checkpoint["training_loss"] is None, "Untrained state has a training loss.")
        else:
            _finite(checkpoint["training_loss"], "training loss")
        state = checkpoint["state"]
        _require(state.keys() == reference.keys(), f"Model state keys changed at {index}.")
        for name, expected in reference.items():
            value = state[name]
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                     and value.shape == expected.shape and value.dtype == expected.dtype
                     and not value.requires_grad and bool(torch.isfinite(value).all()),
                     f"Invalid tensor {name} at checkpoint {index}.")
            if index == 0:
                _require(torch.equal(value, expected), f"Untrained {name} differs from the notebook seed.")
        model.load_state_dict(state, strict=True)
        if previous is not None:
            _require(any(not torch.equal(state[name], previous[name]) for name in state),
                     f"Duplicate adjacent model states at {index}.")
        previous = state

    probe_x, probe_y = cached["probe_x"], cached["probe_y"]
    _require(isinstance(probe_x, torch.Tensor) and probe_x.shape == (20, 1, 28, 28)
             and probe_x.dtype == torch.float32 and bool(torch.isfinite(probe_x).all())
             and bool(((probe_x >= 0) & (probe_x <= 1)).all()), "Invalid fixed probe images.")
    _require(isinstance(probe_y, torch.Tensor) and probe_y.dtype == torch.int64
             and torch.equal(probe_y, torch.arange(10).repeat_interleave(2)),
             "Fixed probe labels/order changed.")
    history = cached["history"]
    _require([item["step"] for item in history] == list(range(0, 2401, 120)),
             "Validation history schedule changed.")
    for item in history:
        checkpoint = checkpoints[item["step"]]
        _finite(item["validation_accuracy"], "validation accuracy", high=1.0)
        _finite(item["validation_loss"], "validation loss")
        _require(checkpoint["validation"] == {"accuracy": item["validation_accuracy"],
                                               "loss": item["validation_loss"]}
                 and checkpoint["training_loss"] == item["training_loss"],
                 "Validation history differs from its checkpoint.")
    metrics, confusion = cached["test_metrics"], cached["confusion"]
    _finite(metrics["accuracy"], "official test accuracy", high=1.0)
    _finite(metrics["loss"], "official test loss")
    _require(isinstance(confusion, torch.Tensor) and confusion.shape == (10, 10)
             and confusion.dtype == torch.int64 and bool((confusion >= 0).all())
             and int(confusion.sum()) == 10000
             and math.isclose(float(confusion.trace()) / 10000, metrics["accuracy"], abs_tol=1e-12),
             "Official test confusion matrix/accuracy mismatch.")


def _physical_box(box):
    """Image.paste/resize bypass Draw4K, so convert their logical pixels here."""
    return tuple(round(2 * value) for value in box)


class _NativeScene(ast.NodeTransformer):
    """Change rasterization sites; leave graph, metrics, and parameter math alone."""

    def __init__(self, episode):
        self.episode = episode
        self.counts = {"headers": 0, "pastes": 0, "resizes": 0, "native": 0, "masks": 0}

    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value.startswith("VISUALIZE NN  /  EPISODE"):
            self.counts["headers"] += 1
            return ast.copy_location(ast.Constant(f"VISUALIZE NN / EPISODE {self.episode:02d} / 4K"), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "paste":
            _require(isinstance(node.func.value, ast.Name) and node.func.value.id == "image"
                     and len(node.args) >= 2, "Unexpected image paste site.")
            self.counts["pastes"] += 1
            node.args[1] = ast.Call(func=ast.Name(id="_physical_box", ctx=ast.Load()),
                                    args=[node.args[1]], keywords=[])
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "resize":
            self.counts["resizes"] += 1
            node.args[0] = ast.Call(func=ast.Name(id="_physical_box", ctx=ast.Load()),
                                    args=[node.args[0]], keywords=[])
        elif isinstance(node.func, ast.Name) and node.func.id == "native":
            self.counts["native"] += 1
            _require(len(node.args) == 8, "Unexpected native rasterizer signature.")
            node.args[1:3] = [ast.parse("FRAME_SIZE[0]", mode="eval").body,
                              ast.parse("FRAME_SIZE[1]", mode="eval").body]
            rounded = [item for item in ast.walk(node.args[3]) if isinstance(item, ast.Call)
                       and isinstance(item.func, ast.Attribute) and item.func.attr == "rint"]
            _require(len(rounded) == 1 and len(rounded[0].args) == 1
                     and isinstance(rounded[0].args[0], ast.Name)
                     and rounded[0].args[0].id == "paths", "Unexpected native curve coordinates.")
            # Scale before rounding. Geometry/parameter indices stay in their original space.
            rounded[0].args[0] = ast.BinOp(left=rounded[0].args[0], op=ast.Mult(), right=ast.Constant(2))
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "zeros" and node.args:
            if isinstance(node.args[0], ast.Tuple) and ast.dump(node.args[0]) == ast.dump(
                ast.parse("(3, 1080, 1920)", mode="eval").body
            ):
                node.args[0] = ast.parse("(3, FRAME_SIZE[1], FRAME_SIZE[0])", mode="eval").body
        return node

    def visit_For(self, node):
        self.generic_visit(node)
        if isinstance(node.target, ast.Tuple) and [getattr(n, "id", None) for n in node.target.elts] == ["mask", "colour"]:
            self.counts["masks"] += 1
            growth = ast.parse("if native is not None:\n    masks = _thicken_masks(masks)").body[0]
            return [ast.copy_location(growth, node), node]
        return node


def _renderer_module(path, episode, spec):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    replay_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == spec["replay"])
    exporter = next(node for node in replay_class.body if isinstance(node, ast.FunctionDef)
                    and node.name == "export")
    probe_assignments = [node.value for node in ast.walk(exporter) if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "probe_index"
                                 for target in node.targets)]
    expected_probe = ast.parse("(int(checkpoint_index) - 1) % len(self.probe_y)", mode="eval").body
    _require(len(probe_assignments) == 1
             and ast.dump(probe_assignments[0]) == ast.dump(expected_probe),
             "Original exporter probe sequence changed.")
    transform = _NativeScene(episode)
    tree = transform.visit(tree)
    _require(transform.counts == {"headers": spec["headers"], "pastes": spec["pastes"],
                                  "resizes": 3, "native": 1, "masks": 1},
             f"Original replay rasterization sites changed: {transform.counts}.")
    module = ModuleType(f"_native4k_{spec['module']}")
    module.__file__ = str(path)
    module._physical_box = _physical_box
    module._thicken_masks = thicken_masks
    exec(compile(ast.fix_missing_locations(tree), str(path) + "#native4k", "exec"), module.__dict__)
    _require(module.NATIVE_RASTERIZER is not None, "Native C curve rasterizer is unavailable.")
    install_scene_scale(module)
    _require(module.FRAME_SIZE == SIZE == (3840, 2160), "Unexpected native 4K canvas.")
    return module


def load_renderer(root: Path, episode: int) -> dict:
    """Return the original film scene at native 4K for batch indices 1..2400.

    ``verify()`` reports the validated inputs and exact frame/probe schedules.
    Loading calibrates activations using the original replay code, without an
    optimizer or training calls. No encoding, upload, or permanent output occurs.
    """
    if type(episode) is not int or episode not in _EPISODES:
        raise ValueError("This adapter supports only Episode 02 (CNN) and 03 (ResNet).")
    root = Path(root).resolve()
    spec = _EPISODES[episode]
    folder = root / spec["folder"]
    notebook_path = folder / "training.ipynb"
    cache_path = folder / "code" / "verified_run.pt"
    standard = json.loads((root / "film_standard.json").read_text(encoding="utf-8"))
    _require(standard == _STANDARD and all(type(value) is int for value in standard.values()),
             "Use the approved 2400 batches / 24 fps / 100 seconds film standard.")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    notebook_hash = hashlib.sha256("\n\n".join(sources).encode("utf-8")).hexdigest()
    _require(notebook_hash == spec["notebook_code_sha256"], "Public training notebook code changed.")
    # Pin the trusted file *before* deserialization, as well as checking its legacy field.
    cache_hash = _file_hash(cache_path)
    _require(cache_hash == spec["cache_sha256"], "Trusted checkpoint cache SHA-256 changed.")
    cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    _require(isinstance(cached, dict), "Expected a checkpoint-cache dictionary.")
    _require(cached.get("source_fingerprint") == spec["source_fingerprint"],
             "Trusted training-cache fingerprint changed.")
    factory, config = _model_factory(notebook, notebook_path, spec)
    # Match the public notebook CPU setting, including during scale calibration.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    _validate_cache(cached, factory, config, spec)
    # No renderer transformation or compiler invocation precedes input validation.
    module = _renderer_module(folder / "code" / (spec["module"] + ".py"), episode, spec)
    with torch.random.fork_rng(devices=[]):
        replay = getattr(module, spec["replay"])(factory, **{
            key: cached[key] for key in ("checkpoints", "history", "probe_x", "probe_y", "test_metrics", "confusion")
        })
    schedule = tuple(int(index) for index in replay.frame_schedule())
    _require(schedule == tuple(range(1, 2401)), "Original frame schedule must cover batches 1..2400 exactly once.")
    probes = tuple((index - 1) % len(replay.probe_y) for index in schedule)

    def render(index):
        if isinstance(index, bool):
            raise IndexError("Choose a post-batch frame from 1 through 2400.")
        try:
            index = operator.index(index)
        except TypeError as error:
            raise IndexError("Choose an integer frame from 1 through 2400.") from error
        if not 1 <= index <= 2400:
            raise IndexError("Choose a post-batch frame from 1 through 2400.")
        # This is the original exporter's sequence, including probe 0 on frame 1.
        image = replay.film_frame(index, probes[index - 1])
        _require(image.size == SIZE and image.mode == "RGB", "Renderer did not produce a native 4K RGB frame.")
        return image

    def verify():
        _require(tuple(int(i) for i in replay.frame_schedule()) == schedule, "Replay schedule changed.")
        _require(torch.equal(replay.probe_y, cached["probe_y"])
                 and torch.equal(replay.probe_x, cached["probe_x"]), "Replay probes changed.")
        return {"episode": episode, "size": SIZE, "fps": 24, "seconds": 100,
                "cache_sha256": cache_hash, "source_fingerprint": cached["source_fingerprint"],
                "notebook_code_sha256": notebook_hash, "frame_schedule": schedule,
                "probe_sequence": probes, "native_rasterizer": True}

    return {"render": render, "checkpoints": cached["checkpoints"], "cache_path": cache_path,
            "replay": replay, "verify": verify}
