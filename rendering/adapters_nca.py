"""CPU-only replay of the completed Episode 09 persistent NCA pilot."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import operator
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .native import Draw4K, SCALE, SIZE, thicken_masks
from .curve_backend import load_curve_rasterizer
from .adapters_diffusion import font, text

BG, PANEL, BORDER = '#0b101b', '#131c2c', '#29364b'
INK, MUTED, CYAN, CORAL, GOLD = '#f0f4ff', '#a9b9d5', '#5eead4', '#ff827b', '#ffc77e'
MODEL_SHA = 'e7e117a99f22fc4e03ca0efea58aaf453bd87df2c3d6d3a8af5b9eb8468c3a08'
SOURCE_NAMES = ('nca.py', 'pilot.py', 'test_nca.py', 'persistent.py', 'persistent_pilot.py', 'test_persistent.py')
SOURCE_PINS = ('e7e117a99f22fc4e03ca0efea58aaf453bd87df2c3d6d3a8af5b9eb8468c3a08',
               '6555463ce5d7021d8359ac87387effc54c738bc0e6d238373ad1cc42d3ac9787',
               'a0c77158d671f776cdb26dbd33dc99bc4c811b3c4c7c5e8ccd3f29ac7a4b6227',
               'ae54ba64f00da3cc6ab130e254c995a915184f0d52ea5e856e3ddb6cbec18f0f',
               'c797ba158d8e9b76371b15eb15f89bbc50a31717dc9c8ece96922bb631962084',
               '6cfe92df5611b6b95171477d32dbec4d77ee42a606f1810cd47799771012c973')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module


def _index(value, upper=2400):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        value = operator.index(value)
    except TypeError as error:
        raise IndexError('A recorded integer step is required.') from error
    if not 1 <= value <= upper:
        raise IndexError('Step is outside the recorded frames.')
    return value


def _layout(model, layout):
    expected = model.state_dict()
    learned = set(dict(model.named_parameters()))
    _require(isinstance(layout, list) and len(layout) == len(expected), 'Invalid state layout.')
    offset = 0
    for entry, (name, tensor) in zip(layout, expected.items()):
        end = offset + tensor.numel()
        _require(entry == {'name': name, 'shape': list(tensor.shape), 'start': offset,
                           'stop': end, 'trainable': name in learned}, 'State layout differs from model.')
        offset = end
    _require(offset == 9590 and sum(p.numel() for p in model.parameters()) == 9104,
             'Unexpected model size.')
    weights = [e for e in layout if e['trainable'] and len(e['shape']) == 4]
    biases = [e for e in layout if e['trainable'] and len(e['shape']) == 1]
    _require([e['shape'] for e in weights] == [[128, 54, 1, 1], [16, 128, 1, 1]]
             and sum(e['stop'] - e['start'] for e in biases) == 144, 'Unexpected learned rule.')
    return weights, biases


def _state_hash(row, layout):
    digest = hashlib.sha256()
    for e in sorted(layout, key=lambda item: item['name']):
        digest.update(e['name'].encode())
        digest.update(row[e['start']:e['stop']].tobytes())
    return digest.hexdigest()


def _validate_rows(rows, layout, expected_hashes, model):
    _require(rows.dtype == np.float32 and rows.ndim == 2 and rows.shape[1] == 9590
             and len(rows) == len(expected_hashes), 'Invalid recorded weights.')
    _require(len(set(expected_hashes)) == len(expected_hashes), 'Duplicate named state hashes.')
    fixed = {e['name']: model.state_dict()[e['name']].numpy().reshape(-1)
             for e in layout if not e['trainable']}
    for i, row in enumerate(rows):
        _require(np.isfinite(row).all() and _state_hash(row, layout) == expected_hashes[i],
                 f'Invalid named state hash at {i}.')
        for e in layout:
            if not e['trainable']:
                _require(np.array_equal(row[e['start']:e['stop']], fixed[e['name']]),
                         f'Fixed perception buffer changed at {i}.')


def _tensor(value, shape, dtype, name):
    _require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
             and value.dtype == dtype and tuple(value.shape) == shape, f'Invalid {name}.')
    if dtype == torch.float32:
        _require(bool(torch.isfinite(value).all()), f'Nonfinite {name}.')


def _inputs(data):
    for name in ('probe_observed', 'probe_known', 'probe_clean'):
        _tensor(data.get(name), (100, 1, 28, 28), torch.float32, name)
        _require(bool(((data[name] >= 0) & (data[name] <= 1)).all()), f'Invalid {name} range.')
    _tensor(data.get('probe_updates'), (64, 100, 1, 28, 28), torch.bool, 'probe_updates')
    for name, shape in (('probe_indices', (100,)), ('probe_labels', (100,)),
                        ('training_ids', (54000,)), ('validation_ids', (6000,)),
                        ('batch_indices', (2400, 100))):
        _tensor(data.get(name), shape, torch.int64, name)
    known, obs = data['probe_known'], data['probe_observed']
    _require(bool(((known == 0) | (known == 1)).all()) and bool((obs[known == 0] == 0).all())
             and torch.equal(obs, data['probe_clean'] * known), 'Invalid observed/known relationship.')
    ids, train, val, schedule, labels = (data[k] for k in
        ('probe_indices', 'training_ids', 'validation_ids', 'batch_indices', 'probe_labels'))
    _require(torch.unique(ids).numel() == 100 and bool(((ids >= 512) & (ids < 6000)).all())
             and bool(((labels >= 0) & (labels <= 9)).all()) and torch.unique(labels).numel() == 10
             and torch.equal(torch.sort(torch.cat((train, val))).values, torch.arange(60000))
             and bool(((schedule >= 0) & (schedule < 54000)).all()), 'Invalid split, labels or schedule.')
    _tensor(data.get('validation_labels'), (6000,), torch.int64, 'validation_labels')
    _require(torch.equal(labels, data['validation_labels'][ids]), 'Inspection labels differ from split.')
    tasks = data.get('tasks')
    _require(isinstance(tasks, list) and len(tasks) == 2, 'Missing fixed scoring tasks.')
    for task in tasks:
        for name in ('clean', 'observed', 'known'):
            _tensor(task.get(name), (512, 1, 28, 28), torch.float32, 'task ' + name)
        _tensor(task.get('updates'), (64, 512, 1, 28, 28), torch.bool, 'task updates')


def _metrics(path, count=2401):
    with np.load(path, allow_pickle=False) as data:
        _require(set(data.files) == {'batch_loss', 'monitor_mse', 'validation_mse'}, 'Invalid metrics keys.')
        loss, monitor, validation = (np.array(data[k], dtype=np.float64) for k in
                                      ('batch_loss', 'monitor_mse', 'validation_mse'))
    _require(all(a.shape == (count,) for a in (loss, monitor, validation))
             and np.isnan(loss[0]) and np.isfinite(loss[1:]).all() and np.isfinite(monitor).all()
             and (loss[1:] >= 0).all() and (monitor >= 0).all(), 'Invalid measured metrics.')
    mask = np.arange(count) % 120 == 0
    _require(np.isfinite(validation[mask]).all() and (validation[mask] >= 0).all()
             and np.isnan(validation[~mask]).all(), 'Invalid validation cadence.')
    ema = np.full(count, np.nan)
    for i in range(1, count):
        ema[i] = loss[i] if i == 1 else .98 * ema[i - 1] + .02 * loss[i]
    return loss, monitor, validation, ema


def _paste(image, values, xy, size, signed=False):
    values = np.asarray(values).reshape(28, 28)
    values = (values + 2) / 4 if signed else values
    patch = Image.fromarray(np.uint8(np.clip(np.rint(values * 255), 0, 255)), 'L')
    patch = patch.resize((int(size * SCALE), int(size * SCALE)), Image.Resampling.NEAREST).convert('RGB')
    image.paste(patch, tuple(int(v * SCALE) for v in xy))


def _bias_colour(value, scale):
    strength = min(1., abs(float(value)) / scale)
    base = np.array((30, 45, 62), dtype=float)
    colour = CYAN if value >= 0 else CORAL
    target = np.array([int(colour[i:i+2], 16) for i in (1, 3, 5)])
    return tuple(np.rint(base + strength * (target - base)).astype(int))


class NCAReplay:
    def __init__(self, module, model, rows, layout, inputs, metrics, rasterize):
        self.module, self.model, self.rows, self.layout = module, model.eval(), rows, layout
        self.inputs, self.rasterize = inputs, rasterize
        self.weights, self.biases = _layout(model, layout)
        self.loss, self.monitor, self.validation, self.ema = metrics
        self.best = np.minimum.accumulate(self.monitor)
        self.checkpoints = [{'step': i, 'batch_size': 100, 'images_seen': 100 * i} for i in range(len(rows))]
        self.scales = [max(float(np.max(np.abs(rows[:, e['start']:e['stop']]))), 1e-12) for e in self.weights]
        self.bias_scale = max(max(float(np.max(np.abs(rows[:, e['start']:e['stop']]))) for e in self.biases), 1e-12)
        self.t = np.linspace(0, 1, 17, dtype=np.float32)

    def state(self, index):
        row = self.rows[index]
        return {e['name']: torch.from_numpy(row[e['start']:e['stop']].copy().reshape(e['shape']))
                for e in self.layout}

    def frame_values(self, step):
        step = _index(step, len(self.rows) - 1)
        probe = (step - 1) // 24
        _require(probe < 100, 'Inspection schedule exceeds available probes.')
        self.model.load_state_dict(self.state(step), strict=True)
        with torch.inference_mode():
            result = self.module.rollout(self.model, self.inputs['probe_observed'][probe:probe+1],
                self.inputs['probe_known'][probe:probe+1], self.inputs['probe_updates'][:32, probe:probe+1],
                record=(0, 8, 16, 24, 32))
        return {'step': step, 'probe_index': probe, 'label': int(self.inputs['probe_labels'][probe]),
                'observed': self.inputs['probe_observed'][probe, 0].numpy(),
                'known': self.inputs['probe_known'][probe, 0].numpy(),
                'target': self.inputs['probe_clean'][probe, 0].numpy(),
                'output': result['output'][0, 0].numpy(), 'state': result['state'][0].numpy(),
                'snapshots': {k: v[0, 0].numpy() for k, v in result['snapshots'].items()}}

    def curve_data(self, step, gap):
        step = _index(step, len(self.rows)-1)
        e = self.weights[gap]
        out, ins = e['shape'][:2]
        v = self.rows[step, e['start']:e['stop']]
        prev = self.rows[step-1, e['start']:e['stop']]
        dst, src = np.indices((out, ins)).reshape(2, -1)
        x0, x1 = ((75, 410), (460, 780))[gap]
        y0 = 620 + src / max(ins - 1, 1) * 215
        y1 = 620 + dst / max(out - 1, 1) * 215
        mag = np.clip(np.abs(v) / self.scales[gap], 0, 1)
        x = x0 + (x1-x0)*self.t[None, :] + np.zeros((len(v), 1))
        y = y0[:, None] + (y1-y0)[:, None]*self.t - np.sign(v[:, None])*22*np.sqrt(mag[:, None])*4*self.t*(1-self.t)
        paths = np.rint(np.stack((x, y), axis=-1)*SCALE).astype(np.int32).reshape(len(v), -1)
        styles = np.where(v > 0, 1, np.where(v < 0, 2, 0)).astype(np.uint8)
        change = np.abs(v-prev) / self.scales[gap]
        alpha = np.uint8(np.clip(20 + 160*np.sqrt(mag) + 500*change, 0, 255))
        return paths, styles, alpha

    def film_frame(self, step):
        values = self.frame_values(step)
        image = Image.new('RGB', SIZE, BG)
        d = Draw4K(image)
        def panel(box): d.rounded_rectangle(box, radius=14, fill=PANEL, outline=BORDER, width=1)
        text(d, (40, 20), 'EPISODE 09  /  NEURAL CELLULAR AUTOMATA  /  MNIST REPAIR', 27, INK, True)
        text(d, (1880, 23), f'BATCH {step:,} / 2,400    •    {step*100:,} TRAINING IMAGES SEEN', 17, MUTED, anchor='ra')
        panel((30, 65, 1890, 415))
        text(d, (52, 78), f'HELD-OUT INSPECTION  {values["probe_index"]+1:03d}/100   •   DIGIT {values["label"]} (LABEL FOR INSPECTION ONLY)', 18, GOLD, True)
        for name, data, x in (('OBSERVED', values['observed'], 64), ('NCA  /  STEP 32', values['output'], 314), ('TARGET  /  REFERENCE ONLY', values['target'], 564)):
            text(d, (x, 112), name, 16, INK, True)
            _paste(image, data, (x, 142), 224)
        for j, s in enumerate((8, 16, 24)):
            x = 865 + j*220
            text(d, (x, 128), f'ACTUAL STEP {s}', 15, MUTED, True)
            _paste(image, values['snapshots'][s], (x, 158), 168)
        text(d, (1550, 112), 'KNOWN / MISSING MASK', 15, INK, True)
        _paste(image, values['known'], (1550, 158), 168)
        text(d, (1550, 335), '1 known / 0 missing', 14, MUTED)
        text(d, (865, 350), 'Same fixed damage and update masks for 24 consecutive batches', 16, MUTED)
        panel((30, 430, 820, 930))
        text(d, (52, 447), 'SHARED LOCAL RULE  /  8,960 LEARNED WEIGHT CURVES', 18, INK, True)
        text(d, (52, 477), '54 perception → 128 ReLU → 16 updates  •  shared by all 784 cells', 15, MUTED)
        text(d, (52, 506), 'Cyan + bends up / coral − bends down  •  magnitude sets bend', 15, MUTED)
        text(d, (52, 533), 'Brightness: magnitude + update change  •  fixed scales across run', 15, MUTED)
        masks = np.zeros((3, SIZE[1], SIZE[0]), np.uint8)
        for gap in range(2):
            paths, styles, alphas = self.curve_data(step, gap)
            self.rasterize(masks, SIZE[0], SIZE[1], paths, styles, alphas, len(styles), len(self.t))
        for mask, colour in zip(thicken_masks(masks), (MUTED, CYAN, CORAL)):
            image.paste(colour, (0, 0), Image.fromarray(mask))
        text(d, (75, 854), '54 inputs', 14, MUTED)
        text(d, (415, 854), '128 hidden', 14, MUTED)
        text(d, (720, 854), '16 outputs', 14, MUTED)
        text(d, (52, 885), 'Fixed identity + Sobel X/Y perception: 486 buffer values, NOT learned', 14, GOLD)
        panel((840, 430, 1370, 930))
        text(d, (860, 447), 'CELL STATE  /  AFTER 32 UPDATES', 18, INK, True)
        text(d, (860, 477), 'Intensity 0..1  •  hidden maps fixed display −2..2', 15, MUTED)
        for i in range(16):
            x, y = 862+(i%4)*125, 525+(i//4)*90
            _paste(image, values['state'][i], (x, y), 62, signed=i != 0)
            text(d, (x+68, y+12), 'I' if i == 0 else f'H{i:02}', 13, GOLD if i == 0 else MUTED)
        panel((1390, 430, 1890, 930))
        text(d, (1410, 447), 'MISSING-REGION MSE', 18, INK, True)
        text(d, (1410, 480), f'Live monitor 64    {self.monitor[step]:.5f}', 16, CYAN)
        text(d, (1410, 510), f'Best monitor 64    {self.best[step]:.5f}', 16, CORAL)
        text(d, (1410, 540), f'Training objective EMA    {self.ema[step]:.5f}', 15, MUTED)
        text(d, (1410, 566), 'EMA 0.98 / multistage objective, not MSE', 13, MUTED)
        self._plot(d, step, (1410, 608, 1862, 850))
        text(d, (1410, 870), 'Gold dots: held-out 512 every 120 batches', 14, GOLD)
        panel((30, 945, 1890, 1018))
        text(d, (50, 953), '144 BIASES', 15, INK, True)
        text(d, (50, 980), 'cyan + / coral − • fixed scale', 12, MUTED)
        biases = np.concatenate([self.rows[step, e['start']:e['stop']] for e in self.biases])
        for i, value in enumerate(biases):
            c = _bias_colour(value, self.bias_scale)
            x = 260 + i*11
            d.rectangle((x, 960, x+8, 998), fill=c)
        text(d, (40, 1030), '54,000 training  /  6,000 held out  •  512 scored + 100 disjoint inspection  •  batch 100', 14, MUTED)
        text(d, (1880, 1030), '24 FPS  /  100 S  /  NATIVE 4K  •  ONE BATCH PER FRAME', 14, MUTED, anchor='ra')
        d.rounded_rectangle((40, 1061, 1880, 1070), radius=4, fill=BORDER)
        d.rounded_rectangle((40, 1061, 40+1840*step/2400, 1070), radius=4, fill=CYAN)
        return image

    def _plot(self, d, step, box):
        x0, y0, x1, y1 = box
        d.rectangle(box, outline=BORDER, width=1)
        maximum = max(float(np.max(self.monitor)), float(np.nanmax(self.validation)), float(np.nanmax(self.ema)), 1e-8)*1.08
        def xy(i, v): return (x0+(x1-x0)*i/(len(self.rows)-1), y1-(y1-y0)*float(v)/maximum)
        for series, colour, start in ((self.monitor, CYAN, 0), (self.best, CORAL, 0), (self.ema, MUTED, 1)):
            points = [xy(i, series[i]) for i in range(start, step+1)]
            if len(points) > 1: d.line(points, fill=colour, width=1)
        for i in range(0, step+1, 120):
            x, y = xy(i, self.validation[i]); d.ellipse((x-3,y-3,x+3,y+3), fill=GOLD)
        text(d, (x0, y0-20), f'{maximum:.3f}', 12, MUTED)
        text(d, (x0, y1+5), '0', 12, MUTED)
        text(d, (x1, y1+5), '2,400', 12, MUTED, anchor='ra')


def load_renderer(root: Path, episode: int = 9) -> dict:
    _require(type(episode) is int and episode == 9, 'This adapter only supports Episode 09.')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = Path(root).resolve()
    folder = root / 'episode-09-mnist-nca'
    cache = folder / 'code' / 'persistent_v1'
    report_path = cache / 'report.json'
    _require(report_path.is_file(), 'The persistent pilot has not completed its report.')
    report_sha = _sha(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    _require(report.get('all_2401_states_recorded') is True and report.get('weights_interpolated') is False
             and report.get('recorded_updates_this_run') == 2400, 'Incomplete persistent recording.')
    _require(report.get('quantitative_gate') is True, 'Persistent pilot failed its quantitative quality gate.')
    source_map = report.get('source_sha256', {})
    _require({Path(p).resolve() for p in source_map} == {(folder / name).resolve() for name in SOURCE_NAMES},
             'Unexpected source manifest.')
    _require(all(source_map.get(str(folder / name), '').lower() == pin
                 for name, pin in zip(SOURCE_NAMES, SOURCE_PINS)), 'Frozen source fingerprint differs.')
    archives = report.get('archive_sha256', {})
    _require({Path(p).resolve() for p in archives} == {(root / 'mnist_data' / name).resolve() for name in
             ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz')}, 'Unexpected training archives.')
    first = report.get('first_pilot_sha256', {})
    first_dir = folder / 'code' / 'pilot_v1'
    _require({Path(p).resolve() for p in first} == {p.resolve() for p in first_dir.iterdir() if p.is_file()},
             'First pilot manifest is incomplete.')
    artifacts = report.get('artifacts', {})
    required = {'inputs.pt', 'weights.npy', 'metrics.npz', 'final.pt', 'all100_heldout_comparison.png',
                'first20_repair_trajectories.png'} | {f'checkpoint_{i:04d}.pt' for i in range(0, 2401, 120)}
    _require(isinstance(artifacts, dict) and required <= set(artifacts)
             and all(Path(name).name == name for name in artifacts), 'Incomplete persistent artifact manifest.')
    fingerprints = {Path(p): h for mapping in (source_map, archives, first) for p, h in mapping.items()}
    fingerprints.update({cache / name: h for name, h in artifacts.items()})
    fingerprints[report_path] = report_sha
    for path, digest in fingerprints.items():
        _require(path.is_file() and _sha(path) == digest, f'Fingerprint mismatch: {path}')
    module = _module(folder / 'nca.py', '_episode09_nca')
    previous = sys.modules.get('nca')
    try:
        sys.modules['nca'] = module
        persistent = _module(folder / 'persistent.py', '_episode09_persistent')
    finally:
        if previous is None:
            sys.modules.pop('nca', None)
        else:
            sys.modules['nca'] = previous
    _require(report.get('config') == persistent.CONFIG, 'Recorded training configuration differs.')
    model = module.new_model().eval()
    _require(isinstance(model, module.NeuralCA), 'Unexpected model factory.')
    layout = report.get('layout')
    _layout(model, layout)
    rows = np.load(cache / 'weights.npy', mmap_mode='r', allow_pickle=False)
    _require(rows.shape == (2401, 9590) and not rows.flags.writeable, 'Invalid weight cache dimensions.')
    hashes = report.get('state_sha256')
    _require(isinstance(hashes, list) and len(hashes) == 2401, 'Missing named-state hashes.')
    _validate_rows(rows, layout, hashes, model)
    inputs = torch.load(cache / 'inputs.pt', map_location='cpu', weights_only=True)
    _inputs(inputs)
    metrics = _metrics(cache / 'metrics.npz')
    history = report.get('history', [])
    _require(len(history) == 21 and [h.get('step') for h in history] == list(range(0, 2401, 120)),
             'Invalid 512-image validation history.')
    for item in history:
        i = item['step']
        _require(item['monitor64_mse'] == metrics[1][i]
                 and item['validation512']['missing_mse'] == metrics[2][i], 'Metric history mismatch.')
    renderer_files = (Path(__file__).resolve(), Path(__file__).with_name('native.py').resolve(),
                      Path(__file__).with_name('curve_backend.py').resolve(),
                      Path(__file__).with_name('adapters_diffusion.py').resolve(), root / 'film_standard.json')
    _require(json.loads((root / 'film_standard.json').read_text(encoding='utf-8')) ==
             {'batch_size': 100, 'fps': 24, 'seconds': 100, 'updates': 2400,
              'checkpoint_every_updates': 1}, 'Film standard differs.')
    fingerprints.update({path: _sha(path) for path in renderer_files})
    replay = NCAReplay(module, model, rows, layout, inputs, metrics, load_curve_rasterizer())
    def verify():
        for path, digest in fingerprints.items():
            _require(path.is_file() and _sha(path) == digest, f'Fingerprint changed: {path}')
        _validate_rows(rows, layout, hashes, model)
        return {'episode': 9, 'size': SIZE, 'fps': 24, 'seconds': 100, 'frame_count': 2400,
                'checkpoint_count': 2401, 'workers': 1, 'batch_size': 100,
                'frame_schedule': tuple(range(1, 2401)), 'probe_hold_frames': 24,
                'probe_sequence': tuple((i-1)//24 for i in range(1, 2401)),
                'learned_weight_count': 8960, 'learned_bias_count': 144,
                'fixed_buffer_count': 486, 'state_hashes_verified': 2401,
                'cache_sha256': report_sha, 'fingerprints': {str(k): v for k, v in fingerprints.items()}}
    verify()
    return {'render': replay.film_frame, 'checkpoints': replay.checkpoints, 'cache_path': report_path,
            'cache_sha256': report_sha, 'workers': 1, 'replay': replay, 'verify': verify}

