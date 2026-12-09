"""Render production 4K films from verified local checkpoints, without retraining."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time

import imageio_ffmpeg

from .native import SIZE

ROOT = Path(__file__).resolve().parents[1]
EPISODES = {
    1: ('episode-01-mnist-from-scratch', 'mnist_learning_100s'),
    2: ('episode-02-mnist-cnn', 'mnist_cnn_connections_100s'),
    3: ('episode-03-mnist-resnet', 'mnist_resnet_connections_100s'),
    4: ('episode-04-mnist-kan', 'mnist_kan_connections_100s'),
    5: ('episode-05-mnist-chaotic', 'mnist_chaotic_connections_100s'),
    6: ('episode-06-mnist-autoencoder', 'mnist_autoencoder_connections_100s'),
    7: ('episode-07-mnist-vqvae', 'mnist_vqvae_connections_100s'),
    8: ('episode-08-mnist-diffusion', 'mnist_diffusion_connections_100s'),
}
COLOR_FILTER = (
    'format=gbrp,'
    'zscale=matrixin=gbr:primariesin=bt709:transferin=iec61966-2-1:rangein=full:'
    'matrix=bt709:primaries=bt709:transfer=bt709:range=limited:dither=error_diffusion,'
    'format=yuv420p'
)


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_renderer(episode):
    if episode != 1:
        import torch
        # The public training notebooks cap these small CPU models at four threads.
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if episode == 1:
        from .adapters_dense import load_renderer as loader
    elif episode in (2, 3):
        from .adapters_conv import load_renderer as loader
    elif episode == 6:
        from .adapters_autoencoder import load_renderer as loader
    elif episode == 7:
        from .adapters_vqvae import load_renderer as loader
    elif episode == 8:
        from .adapters_diffusion import load_renderer as loader
    else:
        from .adapters_edges import load_renderer as loader
    renderer = loader(ROOT, episode)
    assert len(renderer['checkpoints']) == 2401
    for index, checkpoint in enumerate(renderer['checkpoints']):
        assert checkpoint['step'] == index and checkpoint['batch_size'] == 100
        assert checkpoint['images_seen'] == index * 100
    return renderer


def audio_module():
    spec = importlib.util.spec_from_file_location('ambient_verification', ROOT / 'audio' / 'ambient_soundtrack.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(episode, renderer):
    folder, stem = EPISODES[episode]
    folder = ROOT / folder
    destination = folder / 'video' / (stem + '_4k_ambient_unique.mp4')
    report_path = folder / 'code' / '4k_production_verification.json'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache_hash = file_hash(renderer['cache_path'])
    originals = {str(path): file_hash(path) for path in (
        folder / 'video' / (stem + '.mp4'),
        folder / 'video' / (stem + '_ambient_unique.mp4')) if path.exists()}
    master = ROOT / 'audio' / 'generated' / f'episode_{episode:02d}_ambient_v3_100s.m4a'
    if not master.is_file():
        raise FileNotFoundError(master)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.mnist-video-4k-', dir=destination.parent) as directory:
        candidate, log = Path(directory) / 'native4k.mp4', Path(directory) / 'ffmpeg.log'
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '3840x2160',
                   '-framerate', '24', '-i', 'pipe:0', '-i', str(master), '-map', '0:v:0', '-map', '1:a:0',
                   '-vf', COLOR_FILTER, '-c:v', 'libx264', '-preset', 'medium', '-threads', '8',
                   '-profile:v', 'high', '-b:v', '40M', '-maxrate', '45M', '-bufsize', '80M', '-g', '48',
                   '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                   '-color_trc', 'bt709', '-color_range', 'tv', '-c:a', 'copy', '-t', '100',
                   '-movflags', '+faststart', '-metadata', f'title=Episode {episode:02d} - 4K', str(candidate)]

        def frame(index):
            image = renderer['render'](index)
            assert image.size == SIZE and image.mode == 'RGB'
            return index, image.tobytes()

        written = []
        workers = renderer.get('workers', 1)
        with log.open('wb') as errors, subprocess.Popen(command, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=errors) as process:
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for start in range(1, 2401, workers * 2):
                        for index, data in pool.map(frame, range(start, min(start + workers * 2, 2401))):
                            process.stdin.write(data)
                            written.append(index)
                            if len(written) % 120 == 0:
                                print(f'EPISODE {episode}: {len(written):,}/2,400 4K frames '
                                      f'({time.perf_counter() - started:.0f}s)', flush=True)
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(log.read_text(encoding='utf-8', errors='replace'))
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
        assert written == list(range(1, 2401))
        frames, duration = imageio_ffmpeg.count_frames_and_secs(str(candidate))
        assert frames == 2400 and abs(duration - 100) < .01
        reader = imageio_ffmpeg.read_frames(str(candidate))
        metadata = next(reader)
        reader.close()
        assert metadata['size'] == SIZE and metadata['fps'] == 24.
        details = subprocess.run([ffmpeg, '-hide_banner', '-i', str(candidate)], capture_output=True, text=True)
        assert 'yuv420p(tv, bt709' in details.stderr and '3840x2160' in details.stderr
        audio = audio_module()
        audio_hash = audio.stream_hash(ffmpeg, master, '0:a:0')
        assert audio.stream_hash(ffmpeg, candidate, '0:a:0') == audio_hash
        audio_metrics = audio.verify_audio(candidate)
        assert file_hash(renderer['cache_path']) == cache_hash
        for original, fingerprint in originals.items():
            assert file_hash(original) == fingerprint
        report = {'episode': episode, 'video': str(destination), 'native_resolution': SIZE,
                  'frames': frames, 'seconds': duration, 'fps': 24, 'batch_size': 100,
                  'cache_sha256': cache_hash, 'originals_unchanged': originals,
                  'audio_stream_sha256': audio_hash, 'same_audio_bitstream': True,
                  'audio_metrics': audio_metrics, 'color': 'BT.709 limited / yuv420p',
                  'all_checkpoints_used_once': True, 'video_sha256': file_hash(candidate)}
        candidate.rename(destination)
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'VERIFIED EPISODE {episode}: {destination} ({destination.stat().st_size:,} bytes)', flush=True)
    return destination


def create_silent_master(episode, sound_path):
    """Copy the encoded 4K video, without another encode or touching the sound film."""
    folder, stem = EPISODES[episode]
    destination = ROOT / folder / 'video' / (stem + '_4k.mp4')
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    original_hash = file_hash(sound_path)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix='.mnist-video-silent-', dir=destination.parent) as directory:
        candidate = Path(directory) / 'silent.mp4'
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
                        '-i', str(sound_path), '-map', '0:v:0', '-c:v', 'copy', '-an',
                        '-movflags', '+faststart', str(candidate)], check=True)
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(candidate))
        assert frames == 2400 and abs(seconds - 100) < .01
        audio = audio_module()
        assert audio.stream_hash(ffmpeg, sound_path, '0:v:0') == audio.stream_hash(ffmpeg, candidate, '0:v:0')
        assert file_hash(sound_path) == original_hash
        candidate.rename(destination)
    print(f'VERIFIED SILENT EPISODE {episode}: {destination}', flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', nargs='+', type=int, choices=EPISODES, default=list(EPISODES))
    parser.add_argument('--preview', action='store_true', help='Only draw first/middle/final native4K frames.')
    parser.add_argument('--silent-master', action='store_true', help='Also copy a silent 4K master after each export.')
    args = parser.parse_args()
    for episode in args.episodes:
        renderer = load_renderer(episode)
        if args.preview:
            directory = Path(tempfile.mkdtemp(prefix=f'mnist-episode-{episode:02d}-4k-qa-'))
            for index in (1, 1200, 2400):
                frame = renderer['render'](index)
                assert frame.size == SIZE
                path = directory / f'frame_{index}.png'
                frame.save(path)
                print(f'PREVIEW: {path}', flush=True)
        else:
            sound_path = export(episode, renderer)
            if args.silent_master:
                create_silent_master(episode, sound_path)
        del renderer
        gc.collect()


if __name__ == '__main__':
    main()
