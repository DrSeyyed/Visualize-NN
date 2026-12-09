"""Regressions for original compositions, clean synthesis and master provenance."""
import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import ambient_soundtrack as ambient


class PreservationTests(unittest.TestCase):
    def test_shared_synthesis_and_original_profile_asts_are_unchanged(self):
        tree = ast.parse(Path(ambient.__file__).read_text(encoding="utf-8"))
        functions = {
    "bell_events": "1826d52a18111d05b359a6e8bcab5fc371ecf9f342ead6a9e4b06274bc7c92c2",
    "frequency": "b780e68219e72d96450d85226eeaf357eb1542e2a5f6992f41d0ae50288b1042",
    "pulse_envelope": "d61fd58a7387dbe26aae3d374eff1399bf340186f9b8adf9e677c5e3cf617f7f",
    "bell_release": "69209758bf5931c1de8eb655cf14ecae6df4140e01aebc5c92bbc93268c8beb7",
    "synthesize_score": "f308a7aa6dc4af53cca507e9cff70d3eef57bf9f4619f53f2841228caff89d63",
    "default_master_path": "ec45c071c992bcedba2741fa451f018dfc4432adc47b8e9757236c627772c76e",
    "create_audio_version": "0ef7ca9982c3f60cc45e708aa5826b90bdff5d69e5e312ed6132cdbb0b090476"
}
        nodes = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        for name, fingerprint in functions.items():
            with self.subTest(function=name):
                actual = hashlib.sha256(ast.dump(nodes[name], include_attributes=False).encode()).hexdigest()
                self.assertEqual(actual, fingerprint)
        expected = {
    "1": "932cf977a13835ff637907ed86faaf0e5415e0ef44eda7d819b337a345e33b5c",
    "2": "3cff78cf5b18bc06b861a591eac440ecbb98963caa67158740926e098d7ff3a1",
    "3": "a8a51fdfaefa2dc4be35d2e1456b2e3f8422efaa98f65a630438e349421d32b5",
    "4": "04bdaddcfaa2460ef5e9695953b58e04e02c4cae1158070900aba3da61698ca0",
    "5": "65d5430308a883b8b92e3d15f450c278299737677dd7d16433939069ece1dd3c",
    "6": "9c7e412d59e4ad634fdb15c0e83ac284f6da3e320cc96505cac79d9b05a767bb",
    "7": "a1c2939cb308e8bb9c5e4c4276d915727fddc5f23609140c9e1431c8bfd7febc"
}
        profiles = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "SCORE_PROFILES"
                                for target in node.targets))
        for key, value in zip(profiles.keys, profiles.values):
            if str(key.value) in expected:
                self.assertEqual(hashlib.sha256(ast.dump(value, include_attributes=False).encode()).hexdigest(),
                                 expected[str(key.value)])


# Captured before editing the Episode 08 generator: includes the v2 historical pair.
HISTORICAL_GENERATED_SHA256 = {
    "ambient_clean_v2_100s.json": "d720751e6c0b1c0e5c158a87e7a3a0c637dae67ea96778073f67db90e015a772",
    "ambient_clean_v2_100s.m4a": "0d8f7b91fc395337696fc825ac7ba2437ee1d479994ac911ebf2ad7c340197f6",
    "episode_01_ambient_v3_100s.json": "d67dd27c1f8454651baafe691ede6c9136e15543a9e27d667d0b3a8781b82dc7",
    "episode_01_ambient_v3_100s.m4a": "b4a7cf7db8c52602a03b07fbd0a2fd9cdb782233380801366299d5d58c1d4dbe",
    "episode_02_ambient_v3_100s.json": "1645f5ea4d67ec21845b0f10a14063b86432a1597ff338413d378eda3aea891d",
    "episode_02_ambient_v3_100s.m4a": "976c35e7fe16934f31988055045a5f17e31ecdeda54c3bc9680b42787be95d78",
    "episode_03_ambient_v3_100s.json": "7a8de2c58a2c9f8a6788869dac584d3c23bc2f7a035c9b5403eeff8796da53e8",
    "episode_03_ambient_v3_100s.m4a": "b1c09f7278fbfa56c099e0f929a1865372b43a6c41ad2e68b85f56ff6f70ac20",
    "episode_04_ambient_v3_100s.json": "299402078123fd31ea60411a3d642ecae44545a429dcb5f1871f61881383e5ca",
    "episode_04_ambient_v3_100s.m4a": "6645bf3466a7f6efd0987268a5cdcdb856dffde86de9e31e891f7e839794f78e",
    "episode_05_ambient_v3_100s.json": "ea033d923ccdd71c44a6fe131ec6439956482b1e03d34580c1c5bc50b6cc8a06",
    "episode_05_ambient_v3_100s.m4a": "e4e82781aabeddb38977852122a689282d7a0545d5d79594f07f6f4207e3fa75",
    "episode_06_ambient_v3_100s.json": "503aeab42f15c066fb547347dfa691eda2c2cbfcc6395bae4353e897e9cc7080",
    "episode_06_ambient_v3_100s.m4a": "301a65381b2cf28e6960e29aa6e1266cc0e4d9ba44f585f2e5c152df30077713",
    "episode_07_ambient_v3_100s.json": "842a25b21363aba3687e9a1f2223dbec981e06f5fd6089d134cecc68dc1cd46d",
    "episode_07_ambient_v3_100s.m4a": "f52828d8a6dbe853d6ecb330d53f923656898b121a1aa0bf19240ed00dad1608",
}
HISTORICAL_GENERATED_BYTES = {
    "ambient_clean_v2_100s.json": 1024,
    "ambient_clean_v2_100s.m4a": 3078934,
    "episode_01_ambient_v3_100s.json": 2352,
    "episode_01_ambient_v3_100s.m4a": 3078945,
    "episode_02_ambient_v3_100s.json": 2498,
    "episode_02_ambient_v3_100s.m4a": 3044316,
    "episode_03_ambient_v3_100s.json": 2397,
    "episode_03_ambient_v3_100s.m4a": 3000613,
    "episode_04_ambient_v3_100s.json": 2459,
    "episode_04_ambient_v3_100s.m4a": 3164352,
    "episode_05_ambient_v3_100s.json": 2429,
    "episode_05_ambient_v3_100s.m4a": 3052929,
    "episode_06_ambient_v3_100s.json": 2532,
    "episode_06_ambient_v3_100s.m4a": 3097597,
    "episode_07_ambient_v3_100s.json": 3366,
    "episode_07_ambient_v3_100s.m4a": 3131876,
}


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
    def test_original_seven_profiles_are_unchanged(self):
        expected = {
            1: "af093382230f47c43c46ba1dcf20452f8aea39fc6fe4dedc8ac31ebd55396d7a",
            2: "2e4b22c0d85b002d9eb2c90372eb6051e5d0c9f17288396f6db7dfefff7049ea",
            3: "79bb07e60242dd62555b04ebcd90fe5b170385bfce00c25eed84002a88116bcc",
            4: "ebad9f54b4cb2e114f7a3e716d9ded5e6b476b36b299ab493592db169ca74cce",
            5: "945873100838f9ee3d3a5eba04e861fd478bff5ea81efc3016c1629a35fe5f9e",
            6: "d6253c56a342951cd7c6edb010fad07782411eb5f3ea75c9d795acf06ed848a4",
            7: "6c1054079c2c0df3d5d47884ccad7b82927dcc1de1fa8d07392d9447c8c723a1",
        }
        for episode, fingerprint in expected.items():
            with self.subTest(episode=episode):
                data = json.dumps(ambient.score_profile(episode), sort_keys=True,
                                  separators=(",", ":"), allow_nan=False).encode()
                self.assertEqual(hashlib.sha256(data).hexdigest(), fingerprint)

    def test_eighth_profile_and_film_mapping(self):
        self.assertEqual(set(ambient.SCORE_PROFILES), set(range(1, 9)))
        self.assertEqual(ambient.score_profile(6)["title"], "Clearing Skies")
        self.assertEqual(ambient.score_profile(7)["title"], "Prismatic Letters")
        self.assertEqual(ambient.score_profile(8)["title"], "Shapes in the Mist")
        self.assertEqual(ambient.default_master_path(8).name, "episode_08_ambient_v3_100s.m4a")
        self.assertEqual(ambient.EPISODE_FILMS, (
            ("episode-01-mnist-from-scratch", "mnist_learning_100s.mp4"),
            ("episode-02-mnist-cnn", "mnist_cnn_connections_100s.mp4"),
            ("episode-03-mnist-resnet", "mnist_resnet_connections_100s.mp4"),
            ("episode-04-mnist-kan", "mnist_kan_connections_100s.mp4"),
            ("episode-05-mnist-chaotic", "mnist_chaotic_connections_100s.mp4"),
            ("episode-06-mnist-autoencoder", "mnist_autoencoder_connections_100s_4k.mp4"),
            ("episode-07-mnist-vqvae", "mnist_vqvae_connections_100s_4k.mp4"),
            ("episode-08-mnist-diffusion", "mnist_diffusion_connections_100s_4k.mp4"),
        ))

    def test_harmonies_are_not_just_transpositions(self):
        signatures = []
        for profile in ambient.SCORE_PROFILES.values():
            tonic = profile["chords"][0][0]
            signatures.append(tuple(tuple(note - tonic for note in chord)
                                    for chord in profile["chords"]))
        self.assertEqual(len(set(signatures)), 8)

    def test_melodies_and_rhythms_are_different(self):
        profiles = list(ambient.SCORE_PROFILES.values())
        self.assertEqual(len({p["bell_pattern"] for p in profiles}), 8)
        self.assertEqual(len({p["bell_rhythm"] for p in profiles}), 8)
        self.assertEqual(len({p["pulse_period"] for p in profiles}), 8)
        self.assertEqual(len({p["title"] for p in profiles}), 8)

    def test_actual_bell_melodies_are_not_transpositions(self):
        signatures = []
        for profile in ambient.SCORE_PROFILES.values():
            notes = []
            for event, onset in ambient.bell_events(profile):
                chord = profile["chords"][min(int(onset // profile["chord_seconds"]),
                                             len(profile["chords"]) - 1)]
                notes.append(chord[profile["bell_pattern"][event % len(profile["bell_pattern"])]] + 12)
            signatures.append(tuple(note - notes[0] for note in notes))
        self.assertEqual(len(set(signatures)), 8)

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
        for value in (0, 9, True, 1.0, "1", None):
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
        self.master.write_bytes(b"master fixture, never re-encode")
        profile = ambient.score_profile(episode)
        self.manifest = {
            "episode": episode, "title": profile["title"], "character": profile["character"],
            "composition": profile, "revision": 3, "duration_seconds": 100,
            "sample_rate": 48_000, "channels": 2, "codec": "AAC", "target_kbps": 256,
            "generator_sha256": (ambient.HISTORICAL_V3_GENERATOR_SHA256[episode] if legacy else
                                 ambient.file_hash(Path(ambient.__file__).resolve())),
            "audio_sha256": ambient.file_hash(self.master),
        }
        self.save_manifest()
        if legacy:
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

    def test_current_generator_reuses_eighth_master_without_writes(self):
        self.write_manifest(episode=8)
        before = self.master.read_bytes(), self.manifest_path.read_bytes()
        self.assertEqual(ambient.create_master_audio(self.master, episode=8), self.master)
        self.assertEqual((self.master.read_bytes(), self.manifest_path.read_bytes()), before)
        self.synthesis.assert_not_called()
        self.verify.assert_called_once_with(self.master)

    def test_exact_legacy_provenance_reuses_each_old_profile(self):
        for episode in range(1, 8):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=True)
                before = self.master.read_bytes(), self.manifest_path.read_bytes()
                self.assertEqual(ambient.create_master_audio(self.master, episode=episode), self.master)
                self.assertEqual((self.master.read_bytes(), self.manifest_path.read_bytes()), before)
        self.synthesis.assert_not_called()

    def test_old_five_generator_does_not_authorize_sixth_profile(self):
        self.write_manifest(episode=6)
        self.manifest["generator_sha256"] = ambient.LEGACY_V3_GENERATOR_SHA256
        self.save_manifest()
        self.assert_rejected_without_writes(episode=6)

    def test_historical_generators_do_not_authorize_eighth_profile(self):
        for generator in set(ambient.HISTORICAL_V3_GENERATOR_SHA256.values()):
            with self.subTest(generator=generator):
                self.write_manifest(episode=8)
                self.manifest["generator_sha256"] = generator
                self.save_manifest()
                self.assert_rejected_without_writes(episode=8)

    def test_historical_generator_and_manifest_pins_are_episode_specific(self):
        self.assertEqual(set(ambient.HISTORICAL_V3_GENERATOR_SHA256), set(range(1, 8)))
        self.assertEqual(set(ambient.LEGACY_V3_MANIFEST_SHA256), set(range(1, 8)))
        self.assertEqual(ambient.HISTORICAL_V3_GENERATOR_SHA256[7],
                         "ddd349ad63420323037237efac3b466a0776c637ce17ae1c0c2c28c12e855f96")
        self.assertEqual(ambient.LEGACY_V3_MANIFEST_SHA256[7],
                         "842a25b21363aba3687e9a1f2223dbec981e06f5fd6089d134cecc68dc1cd46d")
        for episode in range(1, 8):
            for generator in set(ambient.HISTORICAL_V3_GENERATOR_SHA256.values()):
                if generator == ambient.HISTORICAL_V3_GENERATOR_SHA256[episode]:
                    continue
                with self.subTest(episode=episode, generator=generator):
                    self.write_manifest(episode=episode, legacy=True)
                    self.manifest["generator_sha256"] = generator
                    self.save_manifest()
                    # Even a matching manifest pin cannot bypass generator identity.
                    with mock.patch.dict(ambient.LEGACY_V3_MANIFEST_SHA256,
                                         {episode: ambient.file_hash(self.manifest_path)}):
                        self.assert_rejected_without_writes(episode=episode)

    def test_unknown_generator_is_rejected(self):
        self.write_manifest()
        self.manifest["generator_sha256"] = "0" * 64
        self.save_manifest()
        self.assert_rejected_without_writes()

    def test_modified_legacy_manifest_is_rejected(self):
        for episode in range(1, 8):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=True)
                self.manifest["extra"] = "Even an unrelated edit invalidates the pinned legacy manifest"
                self.save_manifest()
                self.assert_rejected_without_writes(episode=episode)

    def test_changed_audio_is_rejected_for_current_and_legacy_generators(self):
        for episode in range(1, 9):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=episode <= 7)
                self.master.write_bytes(self.master.read_bytes() + b"tampering")
                self.assert_rejected_without_writes(episode=episode)

    def test_changed_legacy_audio_and_self_updated_hash_are_rejected(self):
        for episode in range(1, 8):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=True)
                self.master.write_bytes(b"different audio")
                self.manifest["audio_sha256"] = ambient.file_hash(self.master)
                self.save_manifest()
                self.assert_rejected_without_writes(episode=episode)

    def test_legacy_reuse_rejects_changed_current_profile(self):
        for episode in range(1, 8):
            with self.subTest(episode=episode):
                self.write_manifest(episode=episode, legacy=True)
                with mock.patch.dict(ambient.score_profile(episode), {"bell_gain": .099}):
                    self.assert_rejected_without_writes(episode=episode)

    def test_current_reuse_checks_composition_and_all_format_fields(self):
        for key, value in (("episode", 2), ("title", "Changed"), ("character", "Changed"),
                           ("composition", {}), ("revision", 2), ("duration_seconds", 99),
                           ("sample_rate", 44_100), ("channels", 1),
                           ("codec", "MP3"), ("target_kbps", 128)):
            with self.subTest(field=key):
                self.write_manifest(episode=8)
                self.manifest[key] = value
                self.save_manifest()
                self.assert_rejected_without_writes(episode=8)

    def test_historical_reuse_checks_every_format_field_even_with_a_pinned_fixture(self):
        fields = (("episode", 8), ("title", "Changed"), ("character", "Changed"),
                  ("composition", {}), ("revision", 2), ("duration_seconds", 99),
                  ("sample_rate", 44_100), ("channels", 1), ("codec", "MP3"), ("target_kbps", 128))
        for episode in range(1, 8):
            for key, value in fields:
                with self.subTest(episode=episode, field=key):
                    self.write_manifest(episode=episode, legacy=True)
                    self.manifest[key] = value
                    self.save_manifest()
                    # Prove the complete current-profile/format comparison is
                    # independent of the exact-manifest-hash check.
                    with mock.patch.dict(ambient.LEGACY_V3_MANIFEST_SHA256,
                                         {episode: ambient.file_hash(self.manifest_path)}):
                        self.assert_rejected_without_writes(episode=episode)

    def test_current_master_rejects_any_whole_generator_hash_change(self):
        self.write_manifest(episode=8)
        actual_hash = ambient.file_hash

        def changed_generator(path):
            return "f" * 64 if path == Path(ambient.__file__).resolve() else actual_hash(path)

        with mock.patch.object(ambient, "file_hash", side_effect=changed_generator):
            self.assert_rejected_without_writes(episode=8)

    def test_generator_change_during_encoding_prevents_publishing(self):
        destination = Path(self.folder.name) / "new.m4a"
        with mock.patch.object(ambient, "synthesize_score", return_value=np.zeros((10, 2), np.float32)), \
                mock.patch.object(ambient, "waveform_metrics", return_value={}), \
                mock.patch.object(ambient.subprocess, "run"), \
                mock.patch.object(ambient, "presentation_timing", return_value={}), \
                mock.patch.object(ambient, "measure_loudness",
                                  return_value={"integrated_lufs": -20., "true_peak_dbtp": -8.}), \
                mock.patch.object(ambient, "file_hash", side_effect=["a" * 64, "b" * 64]):
            with self.assertRaisesRegex(RuntimeError, "Generator changed during encoding"):
                ambient.create_master_audio(destination, episode=8)
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_suffix(".json").exists())

    def test_cli_accepts_episode_eight_without_running_a_mux(self):
        arguments = ["ambient_soundtrack.py", "--episode", "8",
                     "--source", "source.mp4", "--output", "new.mp4"]
        with mock.patch.object(sys, "argv", arguments), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.object(Path, "exists", return_value=False), \
                mock.patch.object(ambient, "create_master_audio", return_value=self.master) as create_master, \
                mock.patch.object(ambient, "stream_hash", return_value="fixture"), \
                mock.patch.object(ambient, "create_audio_version") as mux:
            ambient.main()
        create_master.assert_called_once_with(ambient.default_master_path(8), episode=8)
        self.assertEqual(mux.call_args.kwargs, {"episode": 8})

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
        self.assertLess(float(np.abs(np.diff(values, axis=0)).max()), .06)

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

    def test_all_eight_full_scores_are_distinct_and_safe(self):
        fingerprints = {hashlib.sha256(self.score.tobytes()).hexdigest()}
        for episode in range(2, 9):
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
                self.assertLess(float(np.abs(np.diff(values, axis=0)).max()), .06)
        self.assertEqual(len(fingerprints), 8)


@unittest.skipUnless(all(ambient.default_master_path(episode).is_file() and
                         ambient.default_master_path(episode).with_suffix(".json").is_file()
                         for episode in range(1, 9)), "Local ignored masters are not present")
class LocalMasterTests(unittest.TestCase):
    def test_every_historical_generated_file_still_matches_the_pre_edit_baseline(self):
        folder = ambient.default_master_path(1).parent
        for name, fingerprint in HISTORICAL_GENERATED_SHA256.items():
            with self.subTest(file=name):
                self.assertEqual(ambient.file_hash(folder / name), fingerprint)
                self.assertEqual((folder / name).stat().st_size, HISTORICAL_GENERATED_BYTES[name])

    def test_eight_actual_masters_are_reusable_distinct_and_unchanged(self):
        ffmpeg = ambient.imageio_ffmpeg.get_ffmpeg_exe()
        fingerprints = set()
        with mock.patch.object(ambient, "synthesize_score", side_effect=AssertionError("Do not regenerate")):
            for episode in range(1, 9):
                with self.subTest(episode=episode):
                    master = ambient.default_master_path(episode)
                    manifest = master.with_suffix(".json")
                    before = ambient.file_hash(master), ambient.file_hash(manifest)
                    if episode <= 7:
                        self.assertEqual(before[1], ambient.LEGACY_V3_MANIFEST_SHA256[episode])
                    self.assertEqual(ambient.create_master_audio(master, episode=episode), master)
                    self.assertEqual((ambient.file_hash(master), ambient.file_hash(manifest)), before)
                    fingerprints.add(ambient.stream_hash(ffmpeg, master, "0:a:0"))
                    metrics = ambient.verify_audio(master)
                    self.assertLess(metrics["peak_dbfs"], -2)
                    self.assertLess(metrics["max_second_difference"], .008)
                    self.assertLess(metrics["max_first_difference"], .06)
                    self.assertLess(metrics["start_edge_peak"], .001)
                    self.assertLess(metrics["end_edge_peak"], .001)
                    self.assertEqual(ambient.presentation_timing(master)["seconds"], 100.)
        self.assertEqual(len(fingerprints), 8)

    def test_real_pinned_manifests_and_audio_reject_tampering_for_all_seven(self):
        with tempfile.TemporaryDirectory(prefix="ambient-real-provenance-") as folder, \
                mock.patch.object(ambient, "synthesize_score", side_effect=AssertionError("Do not regenerate")), \
                mock.patch.object(ambient, "verify_audio") as verify:
            master = Path(folder) / "master.m4a"
            manifest_path = master.with_suffix(".json")
            for episode in range(1, 8):
                original = ambient.default_master_path(episode)
                audio = original.read_bytes()
                recorded = original.with_suffix(".json").read_bytes()
                self.assertEqual(hashlib.sha256(recorded).hexdigest(),
                                 ambient.LEGACY_V3_MANIFEST_SHA256[episode])
                for change in ("manifest", "audio", "audio_and_hash", "generator", "format", "profile"):
                    with self.subTest(episode=episode, change=change):
                        master.write_bytes(audio)
                        manifest_path.write_bytes(recorded)
                        manifest = json.loads(recorded)
                        if change in ("audio", "audio_and_hash"):
                            master.write_bytes(audio + b"tampering")
                        if change == "audio_and_hash":
                            manifest["audio_sha256"] = ambient.file_hash(master)
                        elif change == "manifest":
                            manifest["unrelated_edit"] = True
                        elif change == "generator":
                            manifest["generator_sha256"] = "0" * 64
                        elif change == "format":
                            manifest["sample_rate"] = 44_100
                        elif change == "profile":
                            manifest["composition"]["bell_pattern"][0] = 4
                        if change != "audio":
                            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                        before = master.read_bytes(), manifest_path.read_bytes()
                        with self.assertRaises(FileExistsError):
                            ambient.create_master_audio(master, episode=episode)
                        self.assertEqual((master.read_bytes(), manifest_path.read_bytes()), before)
            verify.assert_not_called()

    def test_episode_eight_format_loudness_and_frozen_generator_provenance(self):
        master = ambient.default_master_path(8)
        manifest = json.loads(master.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["generator_sha256"], ambient.file_hash(Path(ambient.__file__).resolve()))
        self.assertEqual(manifest["audio_sha256"], ambient.file_hash(master))
        self.assertEqual(manifest["composition"], json.loads(json.dumps(ambient.score_profile(8))))
        self.assertEqual(manifest["presentation"], ambient.presentation_timing(master))
        self.assertEqual(manifest["presentation"]["duration_ticks"], 100 * manifest["presentation"]["timescale"])
        self.assertEqual(manifest["source_metrics"]["seconds"], 100.)
        self.assertEqual(manifest["decoded_metrics"], ambient.verify_audio(master))
        padded_samples = round(manifest["decoded_metrics"]["decoded_seconds"] * ambient.RATE)
        self.assertGreaterEqual(padded_samples, ambient.DURATION * ambient.RATE)
        self.assertLess(padded_samples - ambient.DURATION * ambient.RATE, 1024)
        loudness = ambient.measure_loudness(master)
        self.assertEqual(manifest["loudness"], loudness)
        self.assertTrue(-21 <= loudness["integrated_lufs"] <= -19)
        self.assertLess(loudness["true_peak_dbtp"], -2)
        for kind in ("source_metrics", "decoded_metrics"):
            metrics = manifest[kind]
            self.assertLess(metrics["peak_dbfs"], -2)
            self.assertGreater(metrics["rms"], .02)
            self.assertLess(metrics["start_rms"], metrics["middle_rms"] * .2)
            self.assertLess(metrics["end_rms"], metrics["middle_rms"] * .1)
            self.assertLess(metrics["start_edge_peak"], .001)
            self.assertLess(metrics["end_edge_peak"], .001)
            self.assertLess(metrics["max_second_difference"], .008)
            self.assertLess(metrics["max_first_difference"], .06)
        # Read native stream metadata without resampling it through the verifier.
        header = ambient.run([ambient.imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin",
                              "-i", str(master), "-t", "0", "-f", "null", "-"]).stderr
        self.assertIn("Audio: aac (LC)", header)
        self.assertIn("48000 Hz, stereo", header)


if __name__ == "__main__":
    unittest.main()
