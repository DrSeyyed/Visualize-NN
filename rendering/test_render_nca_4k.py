"""Offline NCA export gates; no real films, masters or caches are changed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from rendering import render_nca_4k as movie


class ExportTests(unittest.TestCase):
    def test_native_command_copies_aac_without_upscaling(self):
        command = movie.command('ffmpeg', 'master.m4a', 'candidate.mp4')
        for key, value in (('-video_size', '3840x2160'), ('-framerate', '24'), ('-c:v', 'libx264'),
                           ('-c:a', 'copy'), ('-t', '100'), ('-b:v', '40M'), ('-color_range', 'tv')):
            self.assertEqual(command[command.index(key) + 1], value)
        self.assertFalse(any(part.startswith('scale=') for part in command[command.index('-vf') + 1].split(',')))

    def test_review_and_numerical_gate_both_required_and_bound_to_current_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'code').mkdir()
            report = root / 'report.json'
            review = root / 'code/persistent_v1_visual_review.json'
            report.write_text(json.dumps({'quantitative_gate': True}))
            valid = {'approved': True, 'all100_reviewed': True, 'all20_trajectories_reviewed': True,
                     'report_sha256': movie.file_hash(report)}
            with patch.object(movie, 'FOLDER', root):
                review.write_text(json.dumps(valid))
                self.assertEqual(movie.check_gate(report), review)
                for key, value in (('approved', False), ('all100_reviewed', False),
                                   ('all20_trajectories_reviewed', False), ('report_sha256', '0' * 64)):
                    review.write_text(json.dumps({**valid, key: value}))
                    with self.assertRaises(ValueError):
                        movie.check_gate(report)
                report.write_text(json.dumps({'quantitative_gate': False}))
                review.write_text(json.dumps({**valid, 'report_sha256': movie.file_hash(report)}))
                with self.assertRaises(ValueError):
                    movie.check_gate(report)

    def test_existing_media_or_verification_is_never_overwritten(self):
        for name in (f'video/{movie.STEM}_ambient_unique.mp4', f'video/{movie.STEM}.mp4',
                     'code/4k_production_verification.json'):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target = root / name
                target.parent.mkdir(parents=True)
                target.write_bytes(b'preserve')
                with patch.object(movie, 'FOLDER', root), patch.object(movie, 'check_gate') as check:
                    with self.assertRaises(FileExistsError):
                        movie.export({})
                check.assert_not_called()
                self.assertEqual(target.read_bytes(), b'preserve')

    def test_incomplete_frame_schedule_fails_before_media_work(self):
        with tempfile.TemporaryDirectory() as directory:
            renderer = {'checkpoints': [], 'cache_path': Path('not-read'), 'verify': Mock()}
            with patch.object(movie, 'FOLDER', Path(directory)), patch.object(movie, 'check_gate', return_value=Path('review')):
                with self.assertRaises(ValueError):
                    movie.export(renderer)
            renderer['verify'].assert_not_called()


if __name__ == '__main__':
    unittest.main()
