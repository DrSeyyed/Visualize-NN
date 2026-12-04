"""Focused checks for silent-master copying; no real movies are touched."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from rendering import render_4k


class SilentMasterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='mnist-silent-copy-test-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / 'episode06' / 'video'
        self.directory.mkdir(parents=True)
        self.sound = self.directory / 'sound.mp4'
        self.sound.write_bytes(b'preserve the original sound movie')
        self.destination = self.directory / 'demo_4k.mp4'

    def scope(self):
        return patch.multiple(render_4k, ROOT=self.root, EPISODES={6: ('episode06', 'demo')})

    @staticmethod
    def copy_fixture(command, **kwargs):
        Path(command[-1]).write_bytes(b'copied encoded video packets')

    def test_silent_copy_is_packet_copy_not_reencoding(self):
        audio = SimpleNamespace(stream_hash=lambda *args: 'same packet fingerprint')
        before = self.sound.read_bytes()
        with self.scope(), patch.object(render_4k.subprocess, 'run', side_effect=self.copy_fixture) as run, \
                patch.object(render_4k.imageio_ffmpeg, 'count_frames_and_secs', return_value=(2400, 100)), \
                patch.object(render_4k, 'audio_module', return_value=audio):
            output = render_4k.create_silent_master(6, self.sound)
        self.assertEqual(output, self.destination)
        self.assertEqual(output.read_bytes(), b'copied encoded video packets')
        self.assertEqual(self.sound.read_bytes(), before)
        command = run.call_args.args[0]
        self.assertIn('-an', command)
        self.assertEqual(command[command.index('-c:v') + 1], 'copy')
        self.assertNotIn('libx264', command)

    def test_existing_silent_file_is_never_overwritten(self):
        self.destination.write_bytes(b'keep this movie')
        with self.scope(), patch.object(render_4k.subprocess, 'run') as run:
            with self.assertRaises(FileExistsError):
                render_4k.create_silent_master(6, self.sound)
        run.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b'keep this movie')

    def test_wrong_frame_count_never_publishes_a_candidate(self):
        before = self.sound.read_bytes()
        with self.scope(), patch.object(render_4k.subprocess, 'run', side_effect=self.copy_fixture), \
                patch.object(render_4k.imageio_ffmpeg, 'count_frames_and_secs', return_value=(2399, 100)):
            with self.assertRaises(AssertionError):
                render_4k.create_silent_master(6, self.sound)
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.sound.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
