"""Create distinct original ambient scores and losslessly mux episode sound versions.

No recordings, commercial melodies, or downloaded assets are used. The score
is generated here with additive synthesis. Requires numpy and imageio-ffmpeg.
The original video is never overwritten; its compressed video stream is copied.
"""

from pathlib import Path
import argparse
import json
import hashlib
import math
import re
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np


RATE = 48_000
DURATION = 100

# Separate compositions, not transpositions or seed-only variations of one tune.
# Shared synthesis keeps the family resemblance; harmony and phrasing differ.
SCORE_PROFILES = {
    1: {
        "title": "Quiet Signals", "character": "warm, spacious and unhurried",
        "seed": 42, "chord_seconds": 16.,
        "chords": ((45, 52, 57, 59, 64), (41, 48, 52, 57, 60),
                   (48, 55, 59, 62, 64), (43, 50, 55, 57, 62),
                   (38, 45, 53, 57, 60), (45, 52, 57, 59, 64)),
        "bell_pattern": (0, 3, 2, 1, 4, 2, 3, 1), "bell_rhythm": (2.,),
        "bell_duration": 4., "bell_decay": 1.65, "bell_release": .8,
        "bell_partials": (.23, .035), "bell_gain": .048,
        "bell_delays": (.375, .750), "pulse_period": 5 / 3,
        "pad_partials": (.13, .035), "pad_gain": .017,
        "pad_attack": 3., "pad_release": 4., "detune_cents": 3.5,
        "bass_gain": .035,
    },
    2: {
        "title": "Pattern Lights", "character": "brighter, chiming and lightly rhythmic",
        "seed": 1729, "chord_seconds": 14.,
        "chords": ((48, 55, 59, 62, 64), (43, 50, 55, 59, 64),
                   (45, 52, 55, 59, 64), (41, 48, 52, 57, 60),
                   (38, 45, 53, 57, 60), (43, 50, 57, 59, 62),
                   (48, 55, 59, 62, 67)),
        "bell_pattern": (2, 4, 1, 3, 0, 2, 3, 4), "bell_rhythm": (1.5, 1.5, 2., 1.),
        "bell_duration": 3.6, "bell_decay": 1.25, "bell_release": .75,
        "bell_partials": (.30, .045), "bell_gain": .041,
        "bell_delays": (.30, .60), "pulse_period": 1.5,
        "pad_partials": (.11, .025), "pad_gain": .017,
        "pad_attack": 2.8, "pad_release": 3.8, "detune_cents": 3.,
        "bass_gain": .029,
    },
    3: {
        "title": "Rising Layers", "character": "deeper, layered and steadily unfolding",
        "seed": 303, "chord_seconds": 18.,
        "chords": ((50, 57, 60, 64, 69), (43, 50, 53, 58, 62),
                   (46, 53, 57, 60, 65), (53, 60, 64, 67, 69),
                   (45, 52, 55, 62, 64), (50, 57, 60, 64, 67)),
        "bell_pattern": (0, 1, 3, 4, 2, 1, 4, 3), "bell_rhythm": (2.25, 1.5, 2.25),
        "bell_duration": 4.4, "bell_decay": 1.9, "bell_release": .9,
        "bell_partials": (.16, .02), "bell_gain": .039,
        "bell_delays": (.45, .90), "pulse_period": 1.8,
        "pad_partials": (.17, .04), "pad_gain": .018,
        "pad_attack": 3.8, "pad_release": 4.5, "detune_cents": 4.,
        "bass_gain": .034,
    },
    4: {
        "title": "Spline Currents", "character": "airy, sparse and flowing",
        "seed": 404, "chord_seconds": 15.,
        "chords": ((41, 48, 52, 57, 60), (45, 52, 55, 59, 64),
                   (40, 47, 50, 55, 59), (43, 50, 57, 59, 62),
                   (38, 45, 53, 57, 64), (48, 55, 59, 62, 67),
                   (41, 48, 52, 57, 64)),
        "bell_pattern": (4, 2, 3, 1, 2, 0, 3), "bell_rhythm": (2.5, 3., 2., 2.5),
        "bell_duration": 4.8, "bell_decay": 2.1, "bell_release": 1.,
        "bell_partials": (.12, .018), "bell_gain": .039,
        "bell_delays": (.50, 1.), "pulse_period": 2.4,
        "pad_partials": (.08, .02), "pad_gain": .017,
        "pad_attack": 4., "pad_release": 4.8, "detune_cents": 4.8,
        "bass_gain": .024,
    },
    5: {
        "title": "Orbit Drift", "character": "darker, gently irregular and drifting",
        "seed": 505, "chord_seconds": 17.,
        "chords": ((40, 47, 55, 59, 62), (48, 55, 59, 62, 64),
                   (50, 57, 60, 64, 67), (47, 54, 57, 61, 66),
                   (43, 50, 55, 59, 64), (40, 47, 55, 59, 64)),
        "bell_pattern": (3, 0, 4, 1, 3, 2, 4, 2, 1), "bell_rhythm": (1.75, 2.25, 1.5, 2.5, 2.),
        "bell_duration": 3.8, "bell_decay": 1.5, "bell_release": .85,
        "bell_partials": (.19, .025), "bell_gain": .043,
        "bell_delays": (.31, .83), "pulse_period": 1.92,
        "pad_partials": (.10, .045), "pad_gain": .017,
        "pad_attack": 3.4, "pad_release": 4.2, "detune_cents": 4.3,
        "bass_gain": .032,
    },
    6: {
        "title": "Clearing Skies", "character": "warm, gently resolving with soft bells",
        "seed": 606, "chord_seconds": 14.5,
        # Suspended G opens into Em9 / Cmaj9 / Am9, then D9sus resolves
        # through G6/9 to a settled G6: a gradual clearing, rather than a loop.
        "chords": ((43, 50, 55, 57, 60), (40, 47, 54, 55, 62),
                   (48, 55, 59, 62, 64), (45, 52, 55, 59, 60),
                   (50, 57, 60, 64, 67), (43, 50, 57, 59, 64),
                   (43, 50, 55, 59, 64)),
        "bell_pattern": (1, 3, 4, 2, 4, 3, 1, 2, 0, 3),
        "bell_rhythm": (3., 2., 2.75, 3.25, 2.5),
        "bell_duration": 5.2, "bell_decay": 2.3, "bell_release": 1.2,
        "bell_partials": (.105, .012), "bell_gain": .036,
        "bell_delays": (.56, 1.12), "pulse_period": 2.2,
        "pad_partials": (.09, .018), "pad_gain": .017,
        "pad_attack": 4.2, "pad_release": 5.2, "detune_cents": 2.8,
        "bass_gain": .026,
    },
    7: {
        "title": "Prismatic Letters", "character": "clear, intimate and softly tessellated",
        "seed": 707, "chord_seconds": 12.5,
        # A small alphabet of bell cells passes across eight different tiles:
        # Dmaj9 / Bm11 / Gmaj9#11 / F#m11 / Em9 / A6/9 / Gmaj13 / D6/9.
        "chords": ((50, 57, 61, 64, 66), (47, 54, 57, 61, 64),
                   (43, 50, 57, 61, 66), (42, 49, 57, 59, 64),
                   (40, 47, 54, 55, 62), (45, 52, 59, 61, 66),
                   (43, 50, 54, 59, 64), (50, 57, 59, 64, 66)),
        "bell_pattern": (2, 3, 1, 2, 4, 3, 2, 0, 1, 4, 2, 1),
        "bell_rhythm": (1.25, 1.75, 3.5, 1.25, 2.25, 4.),
        "bell_duration": 4.6, "bell_decay": 1.95, "bell_release": 1.1,
        "bell_partials": (.075, .008), "bell_gain": .033,
        "bell_delays": (.625, 1.25), "pulse_period": 2.625,
        "pad_partials": (.075, .012), "pad_gain": .017,
        "pad_attack": 3.6, "pad_release": 4.6, "detune_cents": 2.1,
        "bass_gain": .024,
    },
    8: {
        "title": "Shapes in the Mist", "character": "soft, patient and gradually taking form",
        "seed": 808, "chord_seconds": 10.,
        # Noise Into Form: ten harmonic windows gather around E-flat.
        # Ebmaj9 / Cm9 / Abmaj9 / Fm9 / Bb9sus / Gm11 / Ab6/9 /
        # Bb13sus / Ebmaj9 / Eb6/9. The mist is a metaphor, not a noise layer.
        "chords": ((51, 58, 62, 65, 67), (48, 55, 58, 62, 63),
                   (44, 51, 55, 58, 60), (41, 48, 55, 56, 63),
                   (46, 53, 56, 60, 63), (43, 50, 53, 57, 60),
                   (44, 51, 53, 58, 60), (46, 53, 56, 63, 67),
                   (51, 58, 62, 65, 67), (51, 58, 60, 65, 67)),
        "bell_pattern": (1, 2, 4, 3, 2, 1, 0, 2, 3, 4, 1, 3, 2, 4),
        "bell_rhythm": (3.25, 1.75, 2.75, 4.25, 2., 3.5, 1.5),
        "bell_duration": 5., "bell_decay": 2.2, "bell_release": 1.25,
        "bell_partials": (.065, .006), "bell_gain": .032,
        "bell_delays": (.70, 1.40), "pulse_period": 3.125,
        "pad_partials": (.065, .010), "pad_gain": .017,
        "pad_attack": 4.4, "pad_release": 5., "detune_cents": 1.8,
        "bass_gain": .023,
    },
}

# Exact historical provenance, not a blanket exemption for old generators.
# These seven manifests bind the original profiles, generators and audio hashes.
# Reuse also compares the recorded profile with the CURRENT selected profile.
# Never rewrite these manifests or regenerate their masters during migration.
LEGACY_V3_GENERATOR_SHA256 = "4e156f8260ad59d3d77d63fbe8cc4594c0bd1d384d3e6da77e57226a409504fc"
LEGACY_V3_MANIFEST_SHA256 = {
    1: "d67dd27c1f8454651baafe691ede6c9136e15543a9e27d667d0b3a8781b82dc7",
    2: "1645f5ea4d67ec21845b0f10a14063b86432a1597ff338413d378eda3aea891d",
    3: "7a8de2c58a2c9f8a6788869dac584d3c23bc2f7a035c9b5403eeff8796da53e8",
    4: "299402078123fd31ea60411a3d642ecae44545a429dcb5f1871f61881383e5ca",
    5: "ea033d923ccdd71c44a6fe131ec6439956482b1e03d34580c1c5bc50b6cc8a06",
    6: "503aeab42f15c066fb547347dfa691eda2c2cbfcc6395bae4353e897e9cc7080",
    7: "842a25b21363aba3687e9a1f2223dbec981e06f5fd6089d134cecc68dc1cd46d",
}
HISTORICAL_V3_GENERATOR_SHA256 = {
    **dict.fromkeys(range(1, 6), LEGACY_V3_GENERATOR_SHA256),
    6: "9ba702efd23add3330ac3dc6d0cd20d4cc2c1380e39c934a8fefc8a77f951845",
    7: "ddd349ad63420323037237efac3b466a0776c637ce17ae1c0c2c28c12e855f96",
}


def score_profile(episode):
    if not isinstance(episode, int) or isinstance(episode, bool) or episode not in SCORE_PROFILES:
        raise ValueError("Choose an episode number from 1 through 8.")
    return SCORE_PROFILES[episode]


def default_master_path(episode):
    score_profile(episode)
    return (Path(__file__).resolve().parent / "generated" /
            f"episode_{episode:02d}_ambient_v3_100s.m4a")


def bell_events(profile):
    onset, event = 4., 0
    while onset < 94.:
        yield event, onset
        onset += profile["bell_rhythm"][event % len(profile["bell_rhythm"])]
        event += 1


def frequency(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def pulse_envelope(times, period=5 / 3):
    """Smooth periodic pulse: value and slope agree on either side of a wrap."""
    phase = 2 * math.pi * np.asarray(times) / period
    return .65 + .35 * np.exp(2.5 * (np.cos(phase) - 1))


def bell_release(times, duration=4.0, fade=.8):
    """Raised-cosine tail reaches zero with zero slope before a note is cut."""
    remaining = np.clip((duration - np.asarray(times)) / fade, 0, 1)
    return np.sin(remaining * math.pi / 2) ** 2


def synthesize_score(seed=None, episode=1):
    """A slow, original sequence of pads, soft bells and a low pulse, in stereo."""
    profile = score_profile(episode)
    rng = np.random.default_rng(profile["seed"] if seed is None else seed)
    count = RATE * DURATION
    score = np.zeros((count, 2), dtype=np.float32)
    # Generic chord vocabulary, not a transcription of a soundtrack.
    chords = profile["chords"]
    chord_seconds = profile["chord_seconds"]

    def add(signal, start, pan, gain):
        first = max(0, int(round(start * RATE)))
        length = min(len(signal), count - first)
        if length <= 0:
            return
        angle = (pan + 1) * math.pi / 4
        score[first:first + length, 0] += signal[:length] * (gain * math.cos(angle))
        score[first:first + length, 1] += signal[:length] * (gain * math.sin(angle))

    for block, chord in enumerate(chords):
        start = max(0.0, chord_seconds * block - 2.0)
        end = min(DURATION, chord_seconds * (block + 1) + 2.0)
        if start >= end:
            break
        t = np.arange(round((end - start) * RATE), dtype=np.float64) / RATE
        attack = np.sin(np.minimum(t / profile["pad_attack"], 1) * math.pi / 2) ** 2
        release = np.sin(np.minimum((end - start - t) / profile["pad_release"], 1) * math.pi / 2) ** 2
        envelope = attack * release
        for voice, midi in enumerate(chord):
            base = frequency(midi)
            phase = rng.uniform(0, 2 * math.pi)
            vibrato = 0.025 * np.sin(2 * math.pi * (0.07 + voice * 0.009) * t)
            for side in (-1, 1):
                detuned = base * 2 ** (side * profile["detune_cents"] / 1200)
                theta = 2 * math.pi * detuned * t + phase + vibrato
                second, third = profile["pad_partials"]
                pad = (np.sin(theta) + second * np.sin(2 * theta) + third * np.sin(3 * theta))
                pad *= envelope
                pan = np.clip((voice - 2) * .23 + side * .22, -.9, .9)
                add(pad.astype(np.float32), start, float(pan), profile["pad_gain"])
        bass = np.sin(2 * math.pi * frequency(chord[0] - 12) * t)
        pulse = pulse_envelope(t + start, period=profile["pulse_period"])
        add((bass * envelope * pulse).astype(np.float32), start, 0, profile["bass_gain"])

    # A sparse, self-contained bell pattern. Delays add space without audio samples.
    pattern = profile["bell_pattern"]
    for event, onset in bell_events(profile):
        chord = chords[min(int(onset // chord_seconds), len(chords) - 1)]
        midi = chord[pattern[event % len(pattern)]] + 12
        t = np.arange(round(profile["bell_duration"] * RATE), dtype=np.float64) / RATE
        theta = 2 * math.pi * frequency(midi) * t
        second, third = profile["bell_partials"]
        bell = ((1 - np.exp(-t / .025)) *
                (np.sin(theta) * np.exp(-t / profile["bell_decay"]) +
                 second * np.sin(2.002 * theta) * np.exp(-t / .8) +
                 third * np.sin(3.99 * theta) * np.exp(-t / .35)))
        bell *= bell_release(t, duration=profile["bell_duration"], fade=profile["bell_release"])
        bell = bell.astype(np.float32)
        pan = float(rng.uniform(-.65, .65))
        gain = profile["bell_gain"]
        delay1, delay2 = profile["bell_delays"]
        add(bell, float(onset), pan, gain)
        add(bell, float(onset + delay1), -pan, gain / 4)
        add(bell, float(onset + delay2), pan * .5, gain / 8)

    # Diffuse cross-channel echoes of the full arrangement.
    dry = score.copy()
    for delay, gain in ((.19, .12), (.43, .085), (.71, .055), (1.13, .035)):
        offset = round(delay * RATE)
        score[offset:] += dry[:-offset, ::-1] * gain
    del dry
    times = np.arange(count, dtype=np.float64) / RATE
    fade = (np.sin(np.minimum(times / 3.0, 1) * math.pi / 2) ** 2 *
            np.sin(np.minimum((DURATION - times) / 6.0, 1) * math.pi / 2) ** 2)
    score *= fade[:, None].astype(np.float32)
    rms = float(np.sqrt(np.mean(score.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(score)))
    if not np.isfinite(score).all() or rms <= 0 or peak <= 0:
        raise ArithmeticError("Synthesis must produce finite, non-silent stereo audio.")
    score *= min(10 ** (-21 / 20) / rms, .78 / peak)
    assert score.shape == (4_800_000, 2)
    assert np.max(np.abs(score)) < 1
    assert np.max(np.abs(score[:100])) < .001 and np.max(np.abs(score[-100:])) < .001
    return score


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True)


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def video_hash(ffmpeg, path):
    return run([ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-c:v", "copy",
                "-f", "hash", "-hash", "sha256", "-"]).stdout.strip()


def stream_hash(ffmpeg, path, stream):
    return run([ffmpeg, "-v", "error", "-i", str(path), "-map", stream, "-c", "copy",
                "-f", "hash", "-hash", "sha256", "-"]).stdout.strip()


def verify_audio(path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", str(RATE),
         "-ac", "2", "-f", "f32le", "pipe:1"], check=True, capture_output=True,
    )
    samples = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, 2)
    if not 99.99 <= len(samples) / RATE <= 100.03:
        raise ValueError("Audio must cover 100 seconds.")
    if not np.isfinite(samples).all() or np.abs(samples).max() >= .95:
        raise ArithmeticError("Audio is non-finite or too close to clipping.")
    rms = lambda values: float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
    middle = rms(samples[45 * RATE:55 * RATE])
    first, last = rms(samples[:RATE // 4]), rms(samples[-RATE // 4:])
    if middle <= .01 or first >= middle * .2 or last >= middle * .1:
        raise ArithmeticError("The audio must be audible in the middle and fade at both ends.")
    if np.allclose(samples[:, 0], samples[:, 1]):
        raise ArithmeticError("Expected a stereo score.")
    values = samples.astype(np.float64)
    curvature = np.abs(values[2:] - 2 * values[1:-1] + values[:-2]).max(axis=1)
    return {
        "decoded_seconds": len(samples) / RATE,
        "peak_dbfs": float(20 * np.log10(np.max(np.abs(samples)))),
        "rms": rms(samples),
        "middle_rms": middle, "start_rms": first, "end_rms": last,
        "start_edge_peak": float(np.abs(samples[:100]).max()),
        "end_edge_peak": float(np.abs(samples[-100:]).max()),
        "max_first_difference": float(np.abs(np.diff(values, axis=0)).max()),
        "max_second_difference": float(curvature.max()),
        "p99_second_difference": float(np.quantile(curvature, .99)),
    }


def waveform_metrics(samples):
    """Measure the actual waveform, including quiet edges and sharp changes."""
    values = samples.astype(np.float64)
    rms = lambda part: float(np.sqrt(np.mean(part ** 2)))
    curvature = np.abs(values[2:] - 2 * values[1:-1] + values[:-2]).max(axis=1)
    return {
        "seconds": len(samples) / RATE,
        "peak_dbfs": float(20 * np.log10(np.abs(values).max())),
        "rms": rms(values), "middle_rms": rms(values[45 * RATE:55 * RATE]),
        "start_rms": rms(values[:RATE // 4]), "end_rms": rms(values[-RATE // 4:]),
        "start_edge_peak": float(np.abs(values[:100]).max()),
        "end_edge_peak": float(np.abs(values[-100:]).max()),
        "max_first_difference": float(np.abs(np.diff(values, axis=0)).max()),
        "max_second_difference": float(curvature.max()),
        "p99_second_difference": float(np.quantile(curvature, .99)),
    }


def presentation_timing(path):
    """Read exact MP4 movie ticks; decoded AAC padding is not presentation time."""
    data = Path(path).read_bytes()

    def boxes(first, end):
        while first + 8 <= end:
            size = int.from_bytes(data[first:first + 4], "big")
            kind = data[first + 4:first + 8]
            header = 8
            if size == 1:
                header = 16
                size = int.from_bytes(data[first + 8:first + 16], "big")
            elif size == 0:
                size = end - first
            if size < header or first + size > end:
                raise ValueError("Invalid MP4 box bounds.")
            yield kind, first + header, first + size
            first += size

    for kind, first, end in boxes(0, len(data)):
        if kind != b"moov":
            continue
        for child, start, _ in boxes(first, end):
            if child == b"mvhd":
                version = data[start]
                if version not in (0, 1):
                    raise ValueError("Unsupported MP4 movie-header version.")
                offset = start + (20 if version == 1 else 12)
                scale = int.from_bytes(data[offset:offset + 4], "big")
                ticks = int.from_bytes(data[offset + 4:offset + (12 if version == 1 else 8)], "big")
                if scale <= 0 or ticks != DURATION * scale:
                    raise ValueError("MP4 presentation must be exactly 100 seconds.")
                return {"timescale": scale, "duration_ticks": ticks, "seconds": ticks / scale}
    raise ValueError("Missing MP4 movie header.")


def measure_loudness(path):
    """EBU R128 integrated loudness and oversampled true peak from decoded AAC."""
    result = run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-af", "loudnorm=I=-20:TP=-2:LRA=8:print_format=json",
        "-f", "null", "-",
    ])
    report = json.loads(result.stderr[result.stderr.rfind("{"):result.stderr.rfind("}") + 1])
    return {"integrated_lufs": float(report["input_i"]),
            "true_peak_dbtp": float(report["input_tp"]),
            "range_lu": float(report["input_lra"])}


def create_master_audio(destination, episode=1):
    destination = Path(destination).resolve()
    profile = score_profile(episode)
    fingerprint = file_hash(Path(__file__).resolve())
    manifest_path = destination.with_suffix(".json")
    if destination.exists():
        if not manifest_path.is_file():
            raise FileExistsError("Existing master has no provenance manifest; choose another path.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        legacy_match = (
            episode in LEGACY_V3_MANIFEST_SHA256 and
            manifest.get("generator_sha256") == HISTORICAL_V3_GENERATOR_SHA256[episode] and
            file_hash(manifest_path) == LEGACY_V3_MANIFEST_SHA256[episode]
        )
        expected = {
            "episode": episode, "title": profile["title"], "character": profile["character"],
            "composition": json.loads(json.dumps(profile)), "revision": 3,
            "duration_seconds": DURATION, "sample_rate": RATE,
            "channels": 2, "codec": "AAC", "target_kbps": 256,
        }
        if (any(manifest.get(key) != value for key, value in expected.items()) or
                not (manifest.get("generator_sha256") == fingerprint or legacy_match) or
                manifest.get("audio_sha256") != file_hash(destination)):
            raise FileExistsError("Existing master differs from the generator; choose another master path.")
        verify_audio(destination)
        print(f"Reusing verified clean master: {destination}", flush=True)
        return destination
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    score = synthesize_score(episode=episode)
    source_metrics = waveform_metrics(score)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix=".ambient-master-", dir=destination.parent) as folder:
        candidate = Path(folder) / "ambient.m4a"
        # Float32 PCM input avoids the previous intermediate 16-bit quantization.
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "f32le",
            "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
            "-af", "loudnorm=I=-20:TP=-2:LRA=8", "-ar", str(RATE), "-ac", "2",
            "-c:a", "aac", "-b:a", "256k", "-t", str(DURATION), "-movflags", "+faststart",
            "-metadata", f'title={profile["title"]} - Episode {episode:02d} Original Ambient Score',
            "-metadata", "comment=Original additive synthesis; no samples or borrowed recordings; smooth pulse and tapered bell tails.",
            str(candidate),
        ]
        subprocess.run(command, input=score.astype("<f4", copy=False).tobytes(),
                       capture_output=True, check=True)
        del score
        metrics = verify_audio(candidate)
        timing = presentation_timing(candidate)
        loudness = measure_loudness(candidate)
        if not (-21 <= loudness["integrated_lufs"] <= -19 and loudness["true_peak_dbtp"] < -2):
            raise ArithmeticError("Encoded master must meet loudness and true-peak headroom targets.")
        if file_hash(Path(__file__).resolve()) != fingerprint:
            raise RuntimeError("Generator changed during encoding; freeze the source before generating.")
        if destination.exists():
            raise FileExistsError(destination)
        candidate.rename(destination)
    manifest = {
        "title": profile["title"], "episode": episode, "character": profile["character"],
        "composition": profile, "revision": 3, "duration_seconds": DURATION,
        "sample_rate": RATE, "channels": 2, "codec": "AAC", "target_kbps": 256,
        "generator_sha256": fingerprint, "audio_sha256": file_hash(destination),
        "provenance": f'Original additive synthesis, seed {profile["seed"]}. No third-party audio samples or recordings.',
        "repairs": ["Smooth periodic bass envelope", "Cosine-tapered bell releases", "Float32 encoder input"],
        "source_metrics": source_metrics, "decoded_metrics": metrics,
        "presentation": timing, "loudness": loudness,
    }
    # Generated provenance data, not source code.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Created clean master: {destination}\nAudio checks: {metrics}", flush=True)
    return destination


def create_audio_version(source, destination, master_audio=None, episode=1):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == destination or destination.exists():
        raise FileExistsError("Choose a new output path; existing videos will not be overwritten.")
    reader = imageio_ffmpeg.read_frames(str(source))
    metadata = next(reader)
    reader.close()
    if metadata["fps"] != 24 or abs(metadata["duration"] - DURATION) > .01:
        raise ValueError("Expected the standard 24-fps, 100-second episode film.")
    if master_audio is None:
        master_audio = create_master_audio(default_master_path(episode), episode=episode)
    master_audio = Path(master_audio).resolve()
    before = file_hash(source)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".audio-render-", dir=destination.parent) as folder:
        candidate = Path(folder) / "episode_with_sound.mp4"
        run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source),
            "-i", str(master_audio), "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy", "-t", str(DURATION), "-movflags", "+faststart",
            "-metadata", f"title={source.parent.parent.name} - Original Ambient Soundtrack",
            "-metadata", "comment=Original sample-free ambient score; cleaned pulse and bell releases; video stream unchanged.",
            str(candidate),
        ])
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(candidate))
        assert frames == 2400 and abs(seconds - 100) < .01, (frames, seconds)
        assert video_hash(ffmpeg, source) == video_hash(ffmpeg, candidate), "Video packets changed."
        assert stream_hash(ffmpeg, master_audio, "0:a:0") == stream_hash(ffmpeg, candidate, "0:a:0"), "Audio packets changed."
        assert file_hash(source) == before, "The silent source changed."
        verify_audio(candidate)
        if destination.exists():
            raise FileExistsError(destination)
        candidate.rename(destination)
    print(f"VERIFIED {destination}: 2,400 unchanged frames; 100 seconds; clean audio copied without re-encoding.", flush=True)
    return destination


EPISODE_FILMS = (
    ("episode-01-mnist-from-scratch", "mnist_learning_100s.mp4"),
    ("episode-02-mnist-cnn", "mnist_cnn_connections_100s.mp4"),
    ("episode-03-mnist-resnet", "mnist_resnet_connections_100s.mp4"),
    ("episode-04-mnist-kan", "mnist_kan_connections_100s.mp4"),
    ("episode-05-mnist-chaotic", "mnist_chaotic_connections_100s.mp4"),
    ("episode-06-mnist-autoencoder", "mnist_autoencoder_connections_100s_4k.mp4"),
    ("episode-07-mnist-vqvae", "mnist_vqvae_connections_100s_4k.mp4"),
    ("episode-08-mnist-diffusion", "mnist_diffusion_connections_100s_4k.mp4"),
)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Create a different original soundtrack for each episode.")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episode", type=int, choices=range(1, 9), help="Composition for a single film (default: 1).")
    parser.add_argument("--master", type=Path, help="Optional master path for single-film use only.")
    args = parser.parse_args()
    if args.all and (args.source or args.output or args.master or args.episode is not None):
        parser.error("--all selects a separate composition per episode; do not combine it with single-film options.")
    if not args.all and not (args.source and args.output):
        parser.error("Use --all or provide both --source and --output.")
    if args.all:
        jobs = [(index, root / folder / "video" / name,
                 root / folder / "video" / (Path(name).stem + "_ambient_unique.mp4"))
                for index, (folder, name) in enumerate(EPISODE_FILMS, start=1)]
    else:
        jobs = [(args.episode or 1, args.source.resolve(), args.output.resolve())]
    for episode, source, destination in jobs:
        if not source.is_file():
            raise FileNotFoundError(source)
        if destination.exists():
            raise FileExistsError(f"Refusing to replace an existing video: {destination}")
    audio_hashes = []
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for episode, source, destination in jobs:
        master = create_master_audio(args.master or default_master_path(episode), episode=episode)
        audio_hashes.append(stream_hash(ffmpeg, master, "0:a:0"))
        create_audio_version(source, destination, master, episode=episode)
    if args.all:
        assert len(set(audio_hashes)) == len(EPISODE_FILMS), "Each episode must have a distinct audio stream."
        print("VERIFIED: eight different original soundtrack streams; all silent and previous sound versions preserved.", flush=True)


if __name__ == "__main__":
    main()
