"""Regressions for original compositions, clean synthesis and master provenance."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import ambient_soundtrack as ambient


class EnvelopeTests(unittest.TestCase):
    def test_pulse_is_continuous_at_previous_reset_boundary(self):
        boundary, epsilon = 5 / 3, 1e-10
        times = np.array([boundary - epsilon, boundary + epsilon])
        old = .65 + .35 * np.exp(-np.mod(times, boundary) / .35)
        self.assertGreater(float(np.diff(old)[0]), .3)  # Original reproducer.
        repaired = ambient.pulse_envelope(times)
        self.assertLess(abs(float(np.diff(repaired)[0])), 1e-8)
        self.assertTrue(np.all((repaired >= .65) & (repaired <= 1)))

    def test_pulse_is_periodic_and_smooth(self):
        times = np.linspace(0, 10, 1000)
        np.testing.assert_allclose(ambient.pulse_envelope(times),
                                   ambient.pulse_envelope(times + 5 / 3), atol=1e-13)
        epsilon = 1e-6
        slope = np.diff(ambient.pulse_envelope(np.array([5 / 3 - epsilon, 5 / 3 + epsilon])))
        self.assertLess(abs(float(slope[0])), 1e-10)

    def test_bell_tail_reaches_zero_before_cut(self):
        values = ambient.bell_release(np.array([0., 3., 4 - 1 / 48000, 4., 5.]))
        self.assertEqual(values[0], 1)
        self.assertEqual(values[1], 1)
        self.assertLess(values[2], 2e-9)
        self.assertEqual(values[3], 0)
        self.assertEqual(values[4], 0)


class CompositionTests(unittest.TestCase):
    def test_original_five_profiles_are_unchanged(self):
        expected = {
            1: "af093382230f47c43c46ba1dcf20452f8aea39fc6fe4dedc8ac31ebd55396d7a",
            2: "2e4b22c0d85b002d9eb2c90372eb6051e5d0c9f17288396f6db7dfefff7049ea",
            3: "79bb07e60242dd62555b04ebcd90fe5b170385bfce00c25eed84002a88116bcc",
            4: "ebad9f54b4cb2e114f7a3e716d9ded5e6b476b36b299ab493592db169ca74cce",
            5: "945873100838f9ee3d3a5eba04e861fd478bff5ea81efc3016c1629a35fe5f9e",
        }
        for episode, fingerprint in expected.items():
            with self.subTest(episode=episode):
                data = json.dumps(ambient.score_profile(episode), sort_keys=True,
                                  separators=(",", ":"), allow_nan=False).encode()
                self.assertEqual(hashlib.sha256(data).hexdigest(), fingerprint)

    def test_sixth_profile_and_film_mapping(self):
        self.assertEqual(set(ambient.SCORE_PROFILES), set(range(1, 7)))
        self.assertEqual(ambient.score_profile(6)["title"], "Clearing Skies")
        self.assertEqual(ambient.default_master_path(6).name, "episode_06_ambient_v3_100s.m4a")
        self.assertEqual(ambient.EPISODE_FILMS, (
            ("episode-01-mnist-from-scratch", "mnist_learning_100s.mp4"),
            ("episode-02-mnist-cnn", "mnist_cnn_connections_100s.mp4"),
            ("episode-03-mnist-resnet", "mnist_resnet_connections_100s.mp4"),
            ("episode-04-mnist-kan", "mnist_kan_connections_100s.mp4"),
            ("episode-05-mnist-chaotic", "mnist_chaotic_connections_100s.mp4"),
            ("episode-06-mnist-autoencoder", "mnist_autoencoder_connections_100s_4k.mp4"),
        ))

    def test_harmonies_are_not_just_transpositions(self):
        signatures = []
        for profile in ambient.SCORE_PROFILES.values():
            tonic = profile["chords"][0][0]
            signatures.append(tuple(tuple(note - tonic for note in chord)
                                    for chord in profile["chords"]))
        self.assertEqual(len(set(signatures)), 6)

    def test_melodies_and_rhythms_are_different(self):
        profiles = list(ambient.SCORE_PROFILES.values())
        self.assertEqual(len({p["bell_pattern"] for p in profiles}), 6)
        self.assertEqual(len({p["bell_rhythm"] for p in profiles}), 6)
        self.assertEqual(len({p["pulse_period"] for p in profiles}), 6)
        self.assertEqual(len({p["title"] for p in profiles}), 6)

    def test_actual_bell_melodies_are_not_transpositions(self):
        signatures = []
        for profile in ambient.SCORE_PROFILES.values():
            notes = []
            for event, onset in ambient.bell_events(profile):
                chord = profile["chords"][min(int(onset // profile["chord_seconds"]),
                                             len(profile["chords"]) - 1)]
                notes.append(chord[profile["bell_pattern"][event % len(profile["bell_pattern"])]] + 12)
            signatures.append(tuple(note - notes[0] for note in notes))
        self.assertEqual(len(set(signatures)), 6)

    def test_all_profiles_retain_continuous_envelopes(self):
        for profile in ambient.SCORE_PROFILES.values():
            period = profile["pulse_period"]
            boundary = ambient.pulse_envelope(np.array([period - 1e-10, period + 1e-10]), period)
            self.assertLess(abs(float(np.diff(boundary)[0])), 1e-8)
            end = profile["bell_duration"]
            release = ambient.bell_release(np.array([end - 1 / ambient.RATE, end]),
                                           duration=end, fade=profile["bell_release"])
            self.assertLess(float(release[0]), 3e-9)
            self.assertEqual(release[1], 0)
            events = list(ambient.bell_events(profile))
            self.assertGreater(len(events), 20)
            self.assertEqual(events[0][1], 4.)
            self.assertLess(events[-1][1], 94.)
            self.assertTrue(all(b[1] > a[1] for a, b in zip(events, events[1:])))

    def test_invalid_episode_is_rejected(self):
        for value in (0, 7, True, 1.0, "1", None):
            with self.assertRaises(ValueError):
                ambient.score_profile(value)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="ambient-provenance-test-")
        self.addCleanup(self.folder.cleanup)
        self.master = Path(self.folder.name) / "master.m4a"
        self.manifest_path = self.master.with_suffix(".json")
        self.master.write_bytes(b"master fixture, never re-encode")
        self.synthesis = self.enterContext(mock.patch.object(
            ambient, "synthesize_score", side_effect=AssertionError("Must not regenerate an existing master")))
        self.verify = self.enterContext(mock.patch.object(ambient, "verify_audio", return_value={}))

    def write_manifest(self, episode=1, legacy=False):
        profile = ambient.score_profile(episode)
        self.manifest = {
            "episode": episode, "title": profile["title"], "character": profile["character"],
            "composition": profile, "revision": 3, "duration_seconds": 100,
            "sample_rate": 48_000, "channels": 2, "codec": "AAC", "target_kbps": 256,
            "generator_sha256": (ambient.LEGACY_V3_GENERATOR_SHA256 if legacy else
                                 ambient.file_hash(Path(ambient.__file__).resolve())),
            "audio_sha256": ambient.file_hash(self.master),
        }
        self.save_manifest()
        if legacy and episode <= 5:
            # Synthetic fixture: trust only its exact initial bytes, then test
            # rejection after tampering. Real pinned files are checked below.
            self.enterContext(mock.patch.dict(ambient.LEGACY_V3_MANIFEST_SHA256,
                                             {episode: ambient.file_hash(self.manifest_path)}))

    def save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def assert_rejected_without_writes(self, episode=1):
        before = self.master.read_bytes(), self.manifest_path.read_bytes()
        with self.assertRaises(FileExistsError):
            ambient.create_master_audio(self.master, episode=episode)
        self.assertEqual((self.master.read_bytes(), self.manifest_path.read_bytes()), before)
        self.synthesis.assert_not_called()
        self.verify.assert_not_called()

    def test_current_generator_reuses_sixth_master_without_writes(self):
        self.write_manifest(episode=6)
        before = self.master.read_bytes(), self.manifest_path.read_bytes()
        self.assertEqual(ambient.create_master_audio(self.master, episode=6), self.master)
        self.assertEqual((self.master.read_bytes(), self.manifest_path.read_bytes()), before)
        self.synthesis.assert_not_called()
        self.verify.assert_called_once_with(self.master)

    def test_exact_legacy_provenance_reuses_each_old_profile(self):
        for episode in range(1, 6):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=True)
                before = self.master.read_bytes(), self.manifest_path.read_bytes()
                self.assertEqual(ambient.create_master_audio(self.master, episode=episode), self.master)
                self.assertEqual((self.master.read_bytes(), self.manifest_path.read_bytes()), before)
        self.synthesis.assert_not_called()

    def test_legacy_generator_does_not_authorize_sixth_profile(self):
        self.write_manifest(episode=6, legacy=True)
        self.assert_rejected_without_writes(episode=6)

    def test_unknown_generator_is_rejected(self):
        self.write_manifest()
        self.manifest["generator_sha256"] = "0" * 64
        self.save_manifest()
        self.assert_rejected_without_writes()

    def test_modified_legacy_manifest_is_rejected(self):
        self.write_manifest(legacy=True)
        self.manifest["extra"] = "Even an unrelated edit invalidates the pinned legacy manifest"
        self.save_manifest()
        self.assert_rejected_without_writes()

    def test_changed_audio_is_rejected_for_current_and_legacy_generators(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                self.write_manifest(legacy=legacy)
                self.master.write_bytes(self.master.read_bytes() + b"tampering")
                self.assert_rejected_without_writes()

    def test_changed_legacy_audio_and_self_updated_hash_are_rejected(self):
        self.write_manifest(legacy=True)
        self.master.write_bytes(b"different audio")
        self.manifest["audio_sha256"] = ambient.file_hash(self.master)
        self.save_manifest()
        self.assert_rejected_without_writes()

    def test_legacy_reuse_rejects_changed_current_profile(self):
        self.write_manifest(legacy=True)
        with mock.patch.dict(ambient.score_profile(1), {"bell_gain": .099}):
            self.assert_rejected_without_writes()

    def test_current_reuse_checks_composition_and_all_format_fields(self):
        for key, value in (("episode", 2), ("title", "Changed"), ("character", "Changed"),
                           ("composition", {}), ("revision", 2), ("duration_seconds", 99),
                           ("sample_rate", 44_100), ("channels", 1),
                           ("codec", "MP3"), ("target_kbps", 128)):
            with self.subTest(field=key):
                self.write_manifest()
                self.manifest[key] = value
                self.save_manifest()
                self.assert_rejected_without_writes()

    def test_missing_or_orphan_manifest_is_rejected(self):
        original = self.master.read_bytes()
        with self.assertRaises(FileExistsError):
            ambient.create_master_audio(self.master)
        self.assertEqual(self.master.read_bytes(), original)
        self.write_manifest()
        self.master.unlink()
        before = self.manifest_path.read_bytes()
        with self.assertRaises(FileExistsError):
            ambient.create_master_audio(self.master)
        self.assertFalse(self.master.exists())
        self.assertEqual(self.manifest_path.read_bytes(), before)
        self.synthesis.assert_not_called()

    def test_all_preflights_existing_films_before_creating_masters(self):
        with mock.patch.object(sys, "argv", ["ambient_soundtrack.py", "--all"]), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.object(Path, "exists", return_value=True), \
                mock.patch.object(ambient, "create_master_audio") as create_master, \
                mock.patch.object(ambient, "create_audio_version") as mux:
            with self.assertRaises(FileExistsError):
                ambient.main()
            create_master.assert_not_called()
            mux.assert_not_called()


class SynthesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = ambient.synthesize_score()

    def test_exact_length_stereo_and_headroom(self):
        self.assertEqual(self.score.shape, (4_800_000, 2))
        self.assertTrue(np.isfinite(self.score).all())
        self.assertLess(float(np.abs(self.score).max()), .8)
        self.assertGreater(float(np.sqrt(np.mean(self.score ** 2))), .02)
        self.assertFalse(np.allclose(self.score[:, 0], self.score[:, 1]))

    def test_no_large_click_like_second_differences(self):
        values = self.score.astype(np.float64)
        second = np.abs(values[2:] - 2 * values[1:-1] + values[:-2])
        # Original maximum was 0.02258; repaired run is approximately 0.00201.
        self.assertLess(float(second.max()), .004)

    def test_both_ends_fade_to_silence(self):
        self.assertLess(float(np.abs(self.score[:100]).max()), .001)
        self.assertLess(float(np.abs(self.score[-100:]).max()), .001)

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="ambient-safety-test-") as folder:
            source, destination = Path(folder) / "source.mp4", Path(folder) / "existing.mp4"
            source.write_bytes(b"source fixture")
            destination.write_bytes(b"preserve this fixture")
            with self.assertRaises(FileExistsError):
                ambient.create_audio_version(source, destination)
            self.assertEqual(destination.read_bytes(), b"preserve this fixture")
            self.assertEqual(source.read_bytes(), b"source fixture")

    def test_all_six_full_scores_are_distinct_and_safe(self):
        fingerprints = {hashlib.sha256(self.score.tobytes()).hexdigest()}
        for episode in range(2, 7):
            with self.subTest(episode=episode):
                score = ambient.synthesize_score(episode=episode)
                self.assertEqual(score.shape, (4_800_000, 2))
                self.assertTrue(np.isfinite(score).all())
                self.assertLess(float(np.abs(score).max()), .8)
                self.assertGreater(float(np.sqrt(np.mean(score ** 2))), .02)
                self.assertFalse(np.allclose(score[:, 0], score[:, 1]))
                self.assertLess(float(np.abs(score[:100]).max()), .001)
                self.assertLess(float(np.abs(score[-100:]).max()), .001)
                fingerprints.add(hashlib.sha256(score.tobytes()).hexdigest())
                values = score.astype(np.float64)
                second = np.abs(values[2:] - 2 * values[1:-1] + values[:-2])
                self.assertLess(float(second.max()), .008)
        self.assertEqual(len(fingerprints), 6)


@unittest.skipUnless(all(ambient.default_master_path(episode).is_file() and
                         ambient.default_master_path(episode).with_suffix(".json").is_file()
                         for episode in range(1, 7)), "Local ignored masters are not present")
class LocalMasterTests(unittest.TestCase):
    def test_six_actual_masters_are_reusable_distinct_and_unchanged(self):
        ffmpeg = ambient.imageio_ffmpeg.get_ffmpeg_exe()
        fingerprints = set()
        with mock.patch.object(ambient, "synthesize_score", side_effect=AssertionError("Do not regenerate")):
            for episode in range(1, 7):
                with self.subTest(episode=episode):
                    master = ambient.default_master_path(episode)
                    manifest = master.with_suffix(".json")
                    before = ambient.file_hash(master), ambient.file_hash(manifest)
                    if episode <= 5:
                        self.assertEqual(before[1], ambient.LEGACY_V3_MANIFEST_SHA256[episode])
                    self.assertEqual(ambient.create_master_audio(master, episode=episode), master)
                    self.assertEqual((ambient.file_hash(master), ambient.file_hash(manifest)), before)
                    fingerprints.add(ambient.stream_hash(ffmpeg, master, "0:a:0"))
        self.assertEqual(len(fingerprints), 6)


if __name__ == "__main__":
    unittest.main()
