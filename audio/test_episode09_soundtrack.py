import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import episode09_soundtrack as episode


class Episode09Tests(unittest.TestCase):
    def test_profile_is_structurally_distinct(self):
        p = episode.PROFILE
        for old in list(episode.SCORE_PROFILES.values())[:8]:
            self.assertNotEqual(p['bell_pattern'], old['bell_pattern'])
            self.assertNotEqual(p['bell_rhythm'], old['bell_rhythm'])
            # Interval sequences expose a simple transposition.
            intervals = lambda chords: tuple(tuple(n - chords[0][0] for n in c) for c in chords)
            self.assertNotEqual(intervals(p['chords']), intervals(old['chords']))

    def test_actual_score_fingerprints_differ(self):
        fingerprints = []
        for number in (8, 9):
            score = episode.core.synthesize_score(episode=number)
            fingerprints.append(hashlib.sha256(score.tobytes()).hexdigest())
            del score
        self.assertNotEqual(*fingerprints)

    def test_reuse_and_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.m4a'
            path.write_bytes(b'fixture audio')
            identity = episode._identity()
            manifest = {**identity, 'episode': 9, 'title': episode.PROFILE['title'],
                        'audio_sha256': episode.core.file_hash(path)}
            sidecar = path.with_suffix('.json')
            def save(value):
                sidecar.write_text(json.dumps(value), encoding='utf-8')
            save(manifest)
            with mock.patch.object(episode, '_check_format'), \
                 mock.patch.object(episode.core, 'verify_audio', return_value={}), \
                 mock.patch.object(episode.core, 'measure_loudness', return_value={'integrated_lufs': -20, 'true_peak_dbtp': -3}), \
                 mock.patch.object(episode.core, 'synthesize_score', side_effect=AssertionError('reuse synthesized')):
                self.assertEqual(episode.create_master_audio(path), path)
                for key in ('core_sha256', 'generator_sha256', 'audio_sha256', 'score_profiles', 'format'):
                    bad = copy.deepcopy(manifest)
                    bad[key] = 'tampered'
                    save(bad)
                    with self.assertRaises(ValueError, msg=key):
                        episode.verify_master(path)
                save(manifest)
                path.write_bytes(b'changed audio')
                with self.assertRaises(ValueError):
                    episode.verify_master(path)

    def test_reject_orphan_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.m4a'
            path.with_suffix('.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                episode.create_master_audio(path)


if __name__ == '__main__':
    unittest.main()
