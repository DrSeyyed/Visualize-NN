"""Episode08 masked film export, leaving the legacy Gaussian renderer intact.

Run from repository root: python -m rendering.render_masked_4k --preview
or --export. Both native sound and stream-identical silent masters are local.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time

import imageio_ffmpeg

from .native import SIZE
from .render_4k import COLOR_FILTER, ROOT, audio_module, file_hash

FOLDER = ROOT / 'episode-08-mnist-diffusion'
STEM = 'mnist_masked_diffusion_connections_100s_4k'


def encode_command(ffmpeg, master, candidate):
    return [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '3840x2160',
        '-framerate', '24', '-i', 'pipe:0', '-i', str(master), '-map', '0:v:0', '-map', '1:a:0',
        '-vf', COLOR_FILTER, '-c:v', 'libx264', '-preset', 'medium', '-threads', '8',
        '-profile:v', 'high', '-b:v', '40M', '-maxrate', '45M', '-bufsize', '80M', '-g', '48',
        '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-color_range', 'tv', '-c:a', 'copy', '-t', '100',
        '-movflags', '+faststart', '-metadata',
        'title=Episode 08 - A Transformer Learns Handwritten 4s - 4K', str(candidate)]


def export(renderer):
    destination = FOLDER / 'video' / (STEM + '_ambient_unique.mp4')
    silent = FOLDER / 'video' / (STEM + '.mp4')
    report_path = FOLDER / 'code/masked_4k_production_verification.json'
    if any(p.exists() for p in (destination, silent, report_path)):
        raise FileExistsError('Refusing to overwrite a masked film or its verification.')
    checkpoints = renderer['checkpoints']
    if len(checkpoints) != 2401 or any(c['step'] != i or c['batch_size'] != 100
            or c['images_seen'] != i * 100 for i, c in enumerate(checkpoints)):
        raise ValueError('Require all 2401 exact recorded states.')
    renderer['verify']()
    destination.parent.mkdir(exist_ok=True, parents=True)
    originals = {str(p): file_hash(p) for p in destination.parent.glob('*.mp4')}
    cache_sha = file_hash(renderer['cache_path'])
    source_paths = [Path(__file__), *(ROOT / 'rendering' / name for name in
                    ('adapters_masked.py', 'native.py', 'curve_backend.py', 'render_4k.py'))]
    source_sha = {str(p): file_hash(p) for p in source_paths}
    master = ROOT / 'audio/generated/episode_08_ambient_v3_100s.m4a'
    audio_manifest = master.with_suffix('.json')
    protected_audio = {str(p): file_hash(p) for p in (master, audio_manifest, ROOT / 'audio/ambient_soundtrack.py')}
    ffmpeg, started = imageio_ffmpeg.get_ffmpeg_exe(), time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.masked-film-', dir=destination.parent) as directory:
        candidate, silent_candidate = Path(directory) / 'masked.mp4', Path(directory) / 'silent.mp4'
        log = Path(directory) / 'ffmpeg.log'
        def frame(index):
            image = renderer['render'](index)
            if image.mode != 'RGB' or image.size != SIZE:
                raise ValueError('Frame is not native RGB3840x2160.')
            return index, image.tobytes()
        written = []
        with log.open('wb') as errors, subprocess.Popen(encode_command(ffmpeg, master, candidate),
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors) as process:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    for start in range(1, 2401, 2):
                        for index, data in pool.map(frame, range(start, min(start + 2, 2401))):
                            process.stdin.write(data)
                            written.append(index)
                            if index % 120 == 0:
                                print(f'MASKED FILM {index}/2400 native4K / {time.perf_counter()-started:.0f}s', flush=True)
                process.stdin.close()
                if process.wait():
                    raise RuntimeError(log.read_text(encoding='utf-8', errors='replace'))
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
        if written != list(range(1, 2401)):
            raise ValueError('Film frame sequence differs from 1..2400.')
        frames, duration = imageio_ffmpeg.count_frames_and_secs(str(candidate))
        reader = imageio_ffmpeg.read_frames(str(candidate))
        metadata = next(reader)
        reader.close()
        details = subprocess.run([ffmpeg, '-hide_banner', '-i', str(candidate)], capture_output=True, text=True)
        if (frames != 2400 or abs(duration - 100) >= .01 or metadata['size'] != SIZE
                or metadata['fps'] != 24. or 'yuv420p(tv, bt709' not in details.stderr):
            raise ValueError('Encoded frame count, duration, resolution, fps or BT709 color mismatch.')
        # Decode every video/audio packet with fatal decoding errors enabled.
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-xerror', '-i', str(candidate),
                        '-f', 'null', '-'], check=True, stdout=subprocess.DEVNULL)
        audio = audio_module()
        audio_hash = audio.stream_hash(ffmpeg, master, '0:a:0')
        if audio.stream_hash(ffmpeg, candidate, '0:a:0') != audio_hash:
            raise ValueError('Ambient AAC bitstream changed.')
        audio_metrics = audio.verify_audio(candidate)
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(candidate),
                        '-map', '0:v:0', '-c:v', 'copy', '-an', '-movflags', '+faststart',
                        str(silent_candidate)], check=True)
        if audio.stream_hash(ffmpeg, candidate, '0:v:0') != audio.stream_hash(ffmpeg, silent_candidate, '0:v:0'):
            raise ValueError('Silent master video bitstream changed.')
        silent_reader = imageio_ffmpeg.read_frames(str(silent_candidate))
        silent_meta = next(silent_reader)
        silent_reader.close()
        silent_details = subprocess.run([ffmpeg, '-hide_banner', '-i', str(silent_candidate)],
                                        capture_output=True, text=True)
        if (silent_meta['size'] != SIZE or silent_meta['fps'] != 24.
                or abs(silent_meta['duration'] - 100) >= .01 or 'Audio:' in silent_details.stderr):
            raise ValueError('Silent container duration, video format or audio absence differs.')
        for path, digest in {**originals, **protected_audio, **source_sha}.items():
            if file_hash(path) != digest:
                raise ValueError(f'Protected asset changed: {path}')
        renderer['verify']()
        if file_hash(renderer['cache_path']) != cache_sha:
            raise ValueError('Recording manifest changed.')
        report = {'episode': 8, 'technique': 'masked categorical diffusion Transformer, RAW',
            'video': str(destination), 'silent_video': str(silent), 'native_resolution': list(SIZE),
            'frames': frames, 'seconds': duration, 'fps': 24, 'batch_size': 100,
            'all_checkpoints_used_once': True, 'held_intro_or_final_frames': 0,
            'cache_sha256': cache_sha, 'sources': source_sha, 'old_movies_unchanged': originals,
            'audio_assets_unchanged': protected_audio, 'audio_stream_sha256': audio_hash,
            'same_audio_bitstream': True, 'audio_metrics': audio_metrics,
            'color': 'BT709 limited / yuv420p / native canvas, no upscaling',
            'video_sha256': file_hash(candidate), 'silent_sha256': file_hash(silent_candidate),
            'all_packets_decoded_without_error': True, 'export_seconds': time.perf_counter() - started}
        candidate.rename(destination)
        silent_candidate.rename(silent)
        with report_path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    print(f'VERIFIED SOUND FILM: {destination}', flush=True)
    print(f'VERIFIED SILENT FILM: {silent}', flush=True)
    return destination


def main():
    from .adapters_masked import load_renderer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    if args.preview == args.export:
        parser.error('Choose --preview or --export.')
    renderer = load_renderer(ROOT, 8)
    if args.preview:
        directory = Path(tempfile.mkdtemp(prefix='mnist-masked-native4k-qa-'))
        for index in (1, 24, 25, 1200, 2400):
            path = directory / f'frame_{index}.png'
            renderer['render'](index).save(path)
            print(f'PREVIEW: {path}', flush=True)
    else:
        export(renderer)


if __name__ == '__main__':
    main()
