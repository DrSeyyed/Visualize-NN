"""Focused checks for silent-master copying; no real movies are touched."""
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from rendering import render_4k


class EpisodeSelectionTests(unittest.TestCase):
    def test_episode_eight_uses_its_diffusion_adapter_and_exact_frame_schedule(self):
        checkpoints = [
            {'step': step, 'batch_size': 100, 'images_seen': step * 100}
            for step in range(2401)
        ]
        expected = {'checkpoints': checkpoints, 'workers': 1}
        loader = Mock(return_value=expected)
        with patch.dict(sys.modules, {'rendering.adapters_diffusion': SimpleNamespace(load_renderer=loader)}):
            actual = render_4k.load_renderer(8)
        self.assertIs(actual, expected)
        loader.assert_called_once_with(render_4k.ROOT, 8)
        self.assertEqual(render_4k.EPISODES[8],
                         ('episode-08-mnist-diffusion', 'mnist_diffusion_connections_100s'))

    def test_episode_eight_rejects_an_incomplete_adapter_schedule(self):
        loader = Mock(return_value={'checkpoints': []})
        with patch.dict(sys.modules, {'rendering.adapters_diffusion': SimpleNamespace(load_renderer=loader)}):
            with self.assertRaises(AssertionError):
                render_4k.load_renderer(8)

    def test_episode_seven_uses_its_vqvae_adapter_and_exact_frame_schedule(self):
        checkpoints = [
            {'step': step, 'batch_size': 100, 'images_seen': step * 100}
            for step in range(2401)
        ]
        expected = {'checkpoints': checkpoints}
        loader = Mock(return_value=expected)
        module = SimpleNamespace(load_renderer=loader)
        with patch.dict(sys.modules, {'rendering.adapters_vqvae': module}):
            actual = render_4k.load_renderer(7)
        self.assertIs(actual, expected)
        loader.assert_called_once_with(render_4k.ROOT, 7)
        self.assertEqual(render_4k.EPISODES[7],
                         ('episode-07-mnist-vqvae', 'mnist_vqvae_connections_100s'))

    def test_episode_seven_rejects_an_incomplete_adapter_schedule(self):
        loader = Mock(return_value={'checkpoints': []})
        with patch.dict(sys.modules, {'rendering.adapters_vqvae': SimpleNamespace(load_renderer=loader)}):
            with self.assertRaises(AssertionError):
                render_4k.load_renderer(7)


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
