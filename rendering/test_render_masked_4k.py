"""Focused export guards; no existing film, audio or cache is modified."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from rendering import render_masked_4k as film


class MaskedExportTests(unittest.TestCase):
    def test_native_format_and_audio_copy(self):
        command = film.encode_command('ffmpeg', Path('original.m4a'), Path('candidate.mp4'))
        options = {key: command[command.index(key) + 1] for key in
                   ('-video_size', '-framerate', '-c:a', '-c:v', '-t', '-b:v', '-pix_fmt', '-color_range')}
        self.assertEqual(options, {'-video_size': '3840x2160', '-framerate': '24', '-c:a': 'copy',
            '-c:v': 'libx264', '-t': '100', '-b:v': '40M', '-pix_fmt': 'yuv420p', '-color_range': 'tv'})
        self.assertFalse(any(part.startswith('scale=')
                             for part in command[command.index('-vf') + 1].split(',')))

    def test_existing_files_rejected_before_any_renderer_work(self):
        for relative in (f'video/{film.STEM}_ambient_unique.mp4', f'video/{film.STEM}.mp4',
                         'code/masked_4k_production_verification.json'):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                path = folder / relative
                path.parent.mkdir(parents=True)
                path.write_bytes(b'preserve existing')
                renderer = {'verify': Mock()}
                with patch.object(film, 'FOLDER', folder), patch.object(film.subprocess, 'Popen') as process:
                    with self.assertRaises(FileExistsError):
                        film.export(renderer)
                renderer['verify'].assert_not_called()
                process.assert_not_called()
                self.assertEqual(path.read_bytes(), b'preserve existing')

    def test_missing_or_repeated_state_rejected_before_launch(self):
        for checkpoints in ([], [{'step': 0, 'batch_size': 100, 'images_seen': 0}] * 2401):
            with tempfile.TemporaryDirectory() as directory:
                renderer = {'checkpoints': checkpoints, 'verify': Mock()}
                with patch.object(film, 'FOLDER', Path(directory)), patch.object(film.subprocess, 'Popen') as process:
                    with self.assertRaises(ValueError):
                        film.export(renderer)
                renderer['verify'].assert_not_called()
                process.assert_not_called()

    def test_output_stem_does_not_replace_legacy_movie(self):
        self.assertEqual(film.STEM, 'mnist_masked_diffusion_connections_100s_4k')
        self.assertNotEqual(film.STEM, 'mnist_diffusion_connections_100s_4k')


if __name__ == '__main__':
    unittest.main()
