# Original ambient soundtracks

The series uses original 100-second stereo scores made with additive synthesis: slow pads, sparse bell notes and soft bass pulses. They use no downloaded audio, recordings or third-party samples, and are not transcriptions of commercial soundtracks.

Each of the six episodes has its own composition, with different harmony, bell melodies, phrasing, pulse speed and timbre. They share an ambient style. Episode 01 retains the familiar cleaned arrangement; Episodes 02--06 have separate arrangements, not just transpositions or new random seeds. The original five profiles and their generated masters are preserved.

| Episode | Track | Character |
| --- | --- | --- |
| 01: Dense network | Quiet Signals | Warm, spacious and unhurried |
| 02: CNN | Pattern Lights | Brighter, chiming and lightly rhythmic |
| 03: ResNet | Rising Layers | Deeper, layered and steadily unfolding |
| 04: KAN | Spline Currents | Airy, sparse and flowing |
| 05: Chaotic network | Orbit Drift | Darker, gently irregular and drifting |
| 06: Denoising autoencoder | Clearing Skies | Warm, gently resolving with soft bells |

“Clearing Skies” follows the denoising metaphor: an open G suspended chord moves through Em9, Cmaj9, Am9 and D9sus, then settles into G6/9 and G6. Its ten-note bell figure uses a separate five-step rhythm over 14.5-second harmonic phrases, a slower 2.2-second bass pulse, restrained upper partials and long, tapered bell tails. All instruments use the same sample-free additive synthesis as the series.

Silent production films remain untouched. The new versions use `_ambient_unique.mp4` in each local video folder. The older `_ambient.mp4` versions still contain the same shared track and are preserved for comparison; use the `_ambient_unique.mp4` files to hear the separate compositions.

## Generate sound versions

Use the repository's Python environment with `numpy` and `imageio-ffmpeg` installed:

~~~powershell
& '.\.venv\Scripts\python.exe' -c "from audio.ambient_soundtrack import create_master_audio, default_master_path; create_master_audio(default_master_path(6), episode=6)"
~~~

This generates or verifies only [the episode 06 audio master](./generated/episode_06_ambient_v3_100s.m4a) and [its provenance manifest](./generated/episode_06_ambient_v3_100s.json). It does not render or mux a film. `score_profile(6)["title"]` returns `Clearing Skies`.

To process a single silent film separately:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\audio\ambient_soundtrack.py' --episode 2 --source 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s.mp4' --output 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s_ambient_unique.mp4'
~~~

The helper refuses to overwrite existing videos. It expects the shared 24-fps, 100-second film standard. For a single film, `--episode` chooses a composition from 1--6 (default 1), and `--master` optionally changes where its encoded audio is stored. If sound versions already exist, choose a new output path for a fresh trial. Notebook film exporters still produce the silent master; run this helper afterwards to add sound without re-rendering training.

`--all` selects all six scores and preflights every source and destination before creating audio. It cannot be combined with single-film options and will refuse a batch if any destination already exists. Its episode 06 default is `episode-06-mnist-autoencoder/video/mnist_autoencoder_connections_100s_4k.mp4`; the five earlier source defaults retain their original filenames. Use the audio-only command above for the new master in an existing series; running the batch is unnecessary.

Generated audio and its provenance/verification manifests stay in the ignored [generated folder](./generated/). Each composition is encoded once as stereo AAC at 48 kHz / 256 kbps with exactly 100 seconds of presentation time. AAC decoding can expose a final padded frame (100.010667 seconds); that padding does not lengthen the container's presentation. The synthesis targets -20 LUFS with headroom and retains the three-second opening and six-second closing fades. Episode copies use the encoded audio stream and existing video stream without re-encoding.

Reuse requires a matching episode, complete musical profile, revision, audio format, generator and audio SHA-256. New masters require the current generator hash. The original five revision-3 masters have a narrow compatibility path: their recorded generator must equal the known original generator SHA-256, and each original manifest must match its pinned, episode-specific SHA-256 exactly. That manifest binds the original profile and audio hash; the profile must also equal the current selected profile. Changing the audio, manifest, profile or generator outside those checks prevents reuse. Compatibility never regenerates or rewrites the historical files. Older revision-2 masters remain historical assets.

Film mux checks confirm exactly 2,400 frames and 100 seconds, matching compressed video-packet hashes, matching audio-packet hashes, an unchanged silent source file, stereo audio, non-silent middle sections, headroom and fades. The batch command also verifies six different audio-stream hashes. The original Episode 01 `_ambient_test.mp4` is preserved for comparison, not used as a clean master.

## Click investigation and repair

The initial trial had two actual signal discontinuities: an exponential bass-pulse envelope jumped at each modulo reset, and bell notes were cut at four seconds before their exponential tails reached zero. Such discontinuities can produce faint clicks even when audio never clips. The maximum adjacent-sample jump in the synthesized trial was near 13.33 seconds; no clipped samples were found in its decoded AAC track.

Revision 2 replaces the pulse with a smooth periodic envelope and applies a raised-cosine release before each bell's cutoff. Float32 PCM is sent directly to the AAC encoder, removing the former intermediate 16-bit conversion. The tune, instrumentation, timing, stereo placement and overall ambient character are retained.

In the synthesis-level check, the maximum second sample difference fell from 0.02258 to 0.00201 (about 91% lower), while the normal 99th-percentile level stayed around 0.00077. This is a regression measure for sharp signal changes, not a perceptual guarantee that every speaker will sound noise-free. Hardware, player settings and playback conditions were not tested.

Run the focused regressions:

~~~powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s audio -p 'test_ambient_soundtrack.py' -v
~~~

They cover the old pulse reset, periodic continuity and bell releases for every profile, full-length waveform checks for all six scores, distinct normalized harmonies and actual bell melodies (not just transpositions), different rhythms, stereo/headroom, end fades, sharp sample changes, invalid episode selections and overwrite protection. They pin the unchanged original five musical profiles and exercise current and legacy provenance reuse, including rejection of tampered files, self-updated hashes, changed profiles, unknown generators and missing/orphan manifests. When all six ignored masters are present, a local integration regression verifies reuse without synthesis, six distinct AAC stream hashes and unchanged master/manifest bytes.
