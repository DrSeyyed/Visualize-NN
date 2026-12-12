"""Episode 09 original sample-free ambient master; no film rendering."""
from pathlib import Path
import importlib.util
import json
import re
import subprocess
import tempfile

import imageio_ffmpeg

CORE_PATH = Path(__file__).resolve().with_name('ambient_soundtrack.py')
CORE_SHA256 = 'd63f50579fcb8c227784a43c35ccd5a0dcce60bc5e093878fdb33a94d6c1aa15'
spec = importlib.util.spec_from_file_location('_episode09_frozen_core', CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

PROFILE = {
    'title': 'Where Light Returns', 'character': 'tender, restorative and slowly reopening',
    'seed': 909, 'chord_seconds': 12.5,
    # A fragile suspended opening grows through new voicings toward a settled return.
    'chords': ((46, 53, 58, 60, 65), (42, 49, 54, 58, 61),
               (39, 46, 53, 55, 58), (44, 51, 56, 60, 63),
               (41, 48, 53, 58, 62), (48, 55, 60, 62, 65),
               (43, 50, 55, 58, 62), (46, 53, 57, 60, 65)),
    'bell_pattern': (3, 1, 4, 2, 0, 3, 4, 1, 2, 3, 0),
    'bell_rhythm': (2.75, 4., 1.25, 3.25, 2.25, 3.75, 1.75, 2.5),
    'bell_duration': 5.1, 'bell_decay': 2.15, 'bell_release': 1.2,
    'bell_partials': (.07, .009), 'bell_gain': .033,
    'bell_delays': (.64, 1.28), 'pulse_period': 2.85,
    'pad_partials': (.08, .015), 'pad_gain': .017,
    'pad_attack': 4., 'pad_release': 5., 'detune_cents': 2.4,
    'bass_gain': .024,
}
SCORE_PROFILES = {**core.SCORE_PROFILES, 9: PROFILE}
core.SCORE_PROFILES = SCORE_PROFILES
core.score_profile = lambda episode: SCORE_PROFILES[episode]
FORMAT = {'revision': 3, 'duration_seconds': 100, 'sample_rate': 48000,
          'channels': 2, 'codec': 'AAC-LC', 'target_kbps': 256}


def default_master_path():
    return Path(__file__).resolve().parent / 'generated' / 'episode_09_ambient_v3_100s.m4a'


def _identity():
    core_hash = core.file_hash(CORE_PATH)
    if core_hash != CORE_SHA256:
        raise ValueError('Frozen synthesis core bytes differ from the required version.')
    return {'core_sha256': core_hash, 'generator_sha256': core.file_hash(Path(__file__).resolve()),
            'score_profiles': json.loads(json.dumps(SCORE_PROFILES)), 'format': FORMAT}


def _check_format(path):
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-i', str(path)],
                            capture_output=True, text=True)
    streams = [line for line in result.stderr.splitlines() if re.search(r'Stream #.*: (Audio|Video|Subtitle|Data):', line)]
    if len(streams) != 1 or not re.search(r'Audio: aac \(LC\).*?, 48000 Hz, stereo', streams[0]):
        raise ValueError('Expected exactly one 48 kHz stereo AAC-LC stream.')
    core.presentation_timing(path)


def verify_master(path):
    path = Path(path).resolve()
    manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    expected = _identity()
    expected.update({'episode': 9, 'title': PROFILE['title'], 'audio_sha256': core.file_hash(path)})
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError('Master provenance, composition, format or audio hash differs.')
    _check_format(path)
    metrics = core.verify_audio(path)
    loudness = core.measure_loudness(path)
    if not (-21 <= loudness['integrated_lufs'] <= -19 and loudness['true_peak_dbtp'] < -2):
        raise ValueError('Master loudness or true peak is outside the required range.')
    return metrics


def create_master_audio(destination=None):
    destination = Path(destination or default_master_path()).resolve()
    manifest_path = destination.with_suffix('.json')
    identity = _identity()
    if destination.exists():
        verify_master(destination)
        return destination
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    score = core.synthesize_score(episode=9)
    source_metrics = core.waveform_metrics(score)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.episode09-', dir=destination.parent) as folder:
        candidate = Path(folder) / 'master.m4a'
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-nostdin',
                   '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
                   '-af', 'loudnorm=I=-20:TP=-2:LRA=8', '-ar', '48000', '-ac', '2',
                   '-c:a', 'aac', '-b:a', '256k', '-t', '100', '-movflags', '+faststart',
                   '-metadata', f"title={PROFILE['title']} - Episode 09 Original Ambient Score",
                   '-metadata', 'comment=Original additive synthesis; no samples or borrowed recordings.', str(candidate)]
        subprocess.run(command, input=score.astype('<f4', copy=False).tobytes(), capture_output=True, check=True)
        del score
        _check_format(candidate)
        metrics = core.verify_audio(candidate)
        timing = core.presentation_timing(candidate)
        loudness = core.measure_loudness(candidate)
        if not (-21 <= loudness['integrated_lufs'] <= -19 and loudness['true_peak_dbtp'] < -2):
            raise ValueError('Encoded master fails loudness or true peak checks.')
        if _identity() != identity:
            raise RuntimeError('Source or profiles changed during generation.')
        if destination.exists() or manifest_path.exists():
            raise FileExistsError('Destination appeared during generation.')
        manifest = {**identity, 'episode': 9, 'title': PROFILE['title'],
                    'audio_sha256': core.file_hash(candidate),
                    'provenance': 'Original additive synthesis; no third-party samples or recordings.',
                    'source_metrics': source_metrics, 'decoded_metrics': metrics,
                    'presentation': timing, 'loudness': loudness}
        candidate.rename(destination)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return destination


if __name__ == '__main__':
    print(create_master_audio())
