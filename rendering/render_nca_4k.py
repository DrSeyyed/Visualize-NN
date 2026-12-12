"""Native Episode09 export, gated on numerical AND whole-gallery visual review."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time

import imageio_ffmpeg

from .native import SIZE
from .render_4k import COLOR_FILTER, ROOT, audio_module, file_hash

FOLDER = ROOT / 'episode-09-mnist-nca'
STEM = 'mnist_nca_repair_100s_4k'


def check_gate(cache_path):
    report = json.loads(Path(cache_path).read_text(encoding='utf-8'))
    review_path = FOLDER / 'code/persistent_v1_visual_review.json'
    review = json.loads(review_path.read_text(encoding='utf-8'))
    if (report.get('quantitative_gate') is not True or review.get('approved') is not True
            or review.get('all100_reviewed') is not True or review.get('all20_trajectories_reviewed') is not True
            or review.get('report_sha256') != file_hash(cache_path)):
        raise ValueError('A passed numerical gate and matching complete visual review are required.')
    return review_path


def command(ffmpeg, master, candidate):
    return [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '3840x2160', '-framerate', '24',
        '-i', 'pipe:0', '-i', str(master), '-map', '0:v:0', '-map', '1:a:0', '-vf', COLOR_FILTER,
        '-c:v', 'libx264', '-preset', 'medium', '-threads', '8', '-profile:v', 'high',
        '-b:v', '40M', '-maxrate', '45M', '-bufsize', '80M', '-g', '48', '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
        '-c:a', 'copy', '-t', '100', '-movflags', '+faststart', '-metadata',
        'title=Episode 09 - A Neural Cellular Automaton Repairs Digits - 4K', str(candidate)]


def export(renderer):
    destination, silent = (FOLDER / 'video' / (STEM + suffix) for suffix in ('_ambient_unique.mp4', '.mp4'))
    report_path = FOLDER / 'code/4k_production_verification.json'
    if any(p.exists() for p in (destination, silent, report_path)):
        raise FileExistsError('Never overwrite a film, silent master or verification report.')
    review_path = check_gate(renderer['cache_path'])
    checkpoints = renderer['checkpoints']
    if len(checkpoints) != 2401 or any(c['step'] != i or c['batch_size'] != 100
            or c['images_seen'] != i * 100 for i, c in enumerate(checkpoints)):
        raise ValueError('Require every exact real batch state0..2400.')
    renderer['verify']()
    spec = importlib.util.spec_from_file_location('nca_episode09_soundtrack', ROOT / 'audio/episode09_soundtrack.py')
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    master = score.default_master_path()
    score.verify_master(master)
    sources = [Path(__file__), ROOT / 'rendering/adapters_nca.py', ROOT / 'rendering/native.py',
               ROOT / 'rendering/curve_backend.py', ROOT / 'rendering/render_4k.py',
               ROOT / 'audio/episode09_soundtrack.py', ROOT / 'audio/ambient_soundtrack.py',
               Path(renderer['cache_path']), review_path, master, master.with_suffix('.json')]
    protected = {str(p): file_hash(p) for p in sources}
    old_audio = {str(p): file_hash(p) for p in (ROOT / 'audio/generated').iterdir()
                 if p.is_file() and p.name.startswith('episode_') and not p.name.startswith('episode_09_')}
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg, start = imageio_ffmpeg.get_ffmpeg_exe(), time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.nca-native4k-', dir=destination.parent) as directory:
        candidate, quiet = Path(directory) / 'nca.mp4', Path(directory) / 'silent.mp4'
        log = Path(directory) / 'ffmpeg.log'

        def frame(index):
            image = renderer['render'](index)
            if image.size != SIZE or image.mode != 'RGB':
                raise ValueError('Non-native4K RGB frame.')
            return index, image.tobytes()

        written = []
        with log.open('wb') as errors, subprocess.Popen(command(ffmpeg, master, candidate), stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=errors) as process:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    for begin in range(1, 2401, 2):
                        for index, pixels in pool.map(frame, range(begin, min(begin + 2, 2401))):
                            process.stdin.write(pixels)
                            written.append(index)
                            if index % 120 == 0:
                                print(f'EPISODE09 {index}/2400 / {time.perf_counter()-start:.0f}s', flush=True)
                process.stdin.close()
                if process.wait():
                    raise RuntimeError(log.read_text(encoding='utf-8', errors='replace'))
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
        if written != list(range(1, 2401)):
            raise ValueError('Frame sequence differs.')
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(candidate))
        reader = imageio_ffmpeg.read_frames(str(candidate))
        metadata = next(reader)
        reader.close()
        details = subprocess.run([ffmpeg, '-hide_banner', '-i', str(candidate)], capture_output=True, text=True)
        if (frames != 2400 or abs(seconds - 100) >= .01 or metadata['size'] != SIZE or metadata['fps'] != 24.
                or 'yuv420p(tv, bt709' not in details.stderr):
            raise ValueError('Frame count, timing, size, fps or color verification failed.')
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-xerror', '-i', str(candidate),
                        '-f', 'null', '-'], check=True, stdout=subprocess.DEVNULL)
        audio = audio_module()
        audio_sha = audio.stream_hash(ffmpeg, master, '0:a:0')
        if audio.stream_hash(ffmpeg, candidate, '0:a:0') != audio_sha:
            raise ValueError('Original AAC stream changed.')
        audio_metrics = audio.verify_audio(candidate)
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(candidate),
                        '-map', '0:v:0', '-c:v', 'copy', '-an', '-movflags', '+faststart', str(quiet)], check=True)
        if audio.stream_hash(ffmpeg, quiet, '0:v:0') != audio.stream_hash(ffmpeg, candidate, '0:v:0'):
            raise ValueError('Silent video stream changed.')
        silent_reader = imageio_ffmpeg.read_frames(str(quiet))
        quiet_meta = next(silent_reader)
        silent_reader.close()
        quiet_details = subprocess.run([ffmpeg, '-hide_banner', '-i', str(quiet)], capture_output=True, text=True)
        if (quiet_meta['size'] != SIZE or quiet_meta['fps'] != 24. or abs(quiet_meta['duration'] - 100) >= .01
                or 'Audio:' in quiet_details.stderr):
            raise ValueError('Silent container timing, shape or audio absence differs.')
        renderer['verify']()
        for path, digest in {**protected, **old_audio}.items():
            if file_hash(path) != digest:
                raise ValueError(f'A protected source, cache, review or master changed: {path}')
        result = {'episode': 9, 'video': str(destination), 'silent_video': str(silent), 'frames': frames,
                  'seconds': seconds, 'fps': 24, 'native_size': list(SIZE), 'batch_size': 100,
                  'every_post_update_state_once': True, 'held_intro_or_final_frames': 0,
                  'color': 'sRGB full -> BT709 limited / yuv420p', 'audio_stream_sha256': audio_sha,
                  'same_audio_bitstream': True, 'audio_metrics': audio_metrics,
                  'all_packets_decoded_without_error': True, 'sources_cache_review_audio': protected,
                  'all_previous_audio_files_unchanged': old_audio, 'video_sha256': file_hash(candidate),
                  'silent_sha256': file_hash(quiet), 'export_seconds': time.perf_counter() - start}
        candidate.rename(destination)
        quiet.rename(silent)
        with report_path.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(f'VERIFIED SOUND: {destination}', flush=True)
    print(f'VERIFIED SILENT: {silent}', flush=True)
    return destination


if __name__ == '__main__':
    from .adapters_nca import load_renderer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    if args.preview == args.export:
        parser.error('Choose --preview or --export.')
    renderer = load_renderer(ROOT, 9)
    if args.preview:
        directory = Path(tempfile.mkdtemp(prefix='mnist-nca-native4k-qa-'))
        for index in (1, 24, 25, 1200, 2400):
            path = directory / f'frame_{index}.png'
            renderer['render'](index).save(path)
            print(f'PREVIEW: {path}', flush=True)
    else:
        export(renderer)
