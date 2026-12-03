"""Focused regressions for the two observed click sources and safe synthesis."""
import tempfile
import unittest
from pathlib import Path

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
    def test_harmonies_are_not_just_transpositions(self):
        signatures = []
        for profile in ambient.SCORE_PROFILES.values():
            tonic = profile["chords"][0][0]
            signatures.append(tuple(tuple(note - tonic for note in chord)
                                    for chord in profile["chords"]))
        self.assertEqual(len(set(signatures)), 5)

    def test_melodies_and_rhythms_are_different(self):
        profiles = list(ambient.SCORE_PROFILES.values())
        self.assertEqual(len({p["bell_pattern"] for p in profiles}), 5)
        self.assertEqual(len({p["bell_rhythm"] for p in profiles}), 5)
        self.assertEqual(len({p["pulse_period"] for p in profiles}), 5)
        self.assertEqual(len({p["title"] for p in profiles}), 5)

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
        for value in (0, 6, True, 1.0, "1", None):
            with self.assertRaises(ValueError):
                ambient.score_profile(value)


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

    def test_all_five_full_scores_are_distinct_and_safe(self):
        import hashlib

        fingerprints = {hashlib.sha256(self.score.tobytes()).hexdigest()}
        for episode in range(2, 6):
            with self.subTest(episode=episode):
                score = ambient.synthesize_score(episode=episode)
                self.assertEqual(score.shape, (4_800_000, 2))
                self.assertTrue(np.isfinite(score).all())
                self.assertLess(float(np.abs(score).max()), .8)
                self.assertGreater(float(np.sqrt(np.mean(score ** 2))), .02)
                self.assertLess(float(np.abs(score[:100]).max()), .001)
                self.assertLess(float(np.abs(score[-100:]).max()), .001)
                fingerprints.add(hashlib.sha256(score.tobytes()).hexdigest())
                values = score.astype(np.float64)
                second = np.abs(values[2:] - 2 * values[1:-1] + values[:-2])
                self.assertLess(float(second.max()), .008)
        self.assertEqual(len(fingerprints), 5)


if __name__ == "__main__":
    unittest.main()
