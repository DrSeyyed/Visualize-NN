# Original ambient soundtracks

The series uses original 100-second stereo scores made with additive synthesis: slow pads, sparse bell notes and soft bass pulses. They use no downloaded audio, recordings or third-party samples, and are not transcriptions of commercial soundtracks.

Each of the eight episodes has its own composition, with different harmony, bell melodies, phrasing, pulse speed and timbre. They share an ambient style. Episode 01 retains the familiar cleaned arrangement; Episodes 02--08 have separate arrangements, not just transpositions or new random seeds. The original seven profiles and shared synthesis functions retain their original ASTs. All 16 historical generated files remain byte-for-byte unchanged: seven revision-3 master/manifest pairs and the historical v2 pair.

| Episode | Track | Character |
| --- | --- | --- |
| 01: Dense network | Quiet Signals | Warm, spacious and unhurried |
| 02: CNN | Pattern Lights | Brighter, chiming and lightly rhythmic |
| 03: ResNet | Rising Layers | Deeper, layered and steadily unfolding |
| 04: KAN | Spline Currents | Airy, sparse and flowing |
| 05: Chaotic network | Orbit Drift | Darker, gently irregular and drifting |
| 06: Denoising autoencoder | Clearing Skies | Warm, gently resolving with soft bells |
| 07: VQ-VAE | Prismatic Letters | Clear, intimate and softly tessellated |
| 08: Unconditional diffusion | Shapes in the Mist | Soft, patient and gradually taking form |

“Clearing Skies” follows the denoising metaphor: an open G suspended chord moves through Em9, Cmaj9, Am9 and D9sus, then settles into G6/9 and G6. Its ten-note bell figure uses a separate five-step rhythm over 14.5-second harmonic phrases, a slower 2.2-second bass pulse, restrained upper partials and long, tapered bell tails. All instruments use the same sample-free additive synthesis as the series.

“Prismatic Letters” uses the idea of a small visual alphabet: compact bell cells recur over eight 12.5-second harmonic tiles, Dmaj9 / Bm11 / Gmaj9#11 / F#m11 / Em9 / A6/9 / Gmaj13 / D6/9. Its twelve-note figure and six-step rhythm (1.25, 1.75, 3.5, 1.25, 2.25, 4 seconds) move independently of a 2.625-second bass pulse. Soft upper partials, narrow pad detuning and 4.6-second tapered bells keep it calm and clear. The harmony, sounding melody and rhythm differ from every preceding episode. No noise layer, samples, borrowed melody or imitation of *Interstellar* is used.

“Shapes in the Mist” follows Episode 08's **Noise Into Form** theme. Ten 10-second phrases gather around E-flat: Ebmaj9 / Cm9 / Abmaj9 / Fm9 / Bb9sus / Gm11 / Ab6/9 / Bb13sus / Ebmaj9 / Eb6/9. A new fourteen-note bell figure crosses a seven-step rhythm (3.25, 1.75, 2.75, 4.25, 2, 3.5, 1.5 seconds) over a 3.125-second bass pulse. Five-second bell tails, restrained upper partials and 1.8-cent pad detuning give it a patient, rounded sound. Its normalized harmony, actual sounding bell melody and rhythm differ from all seven earlier scores. The mist is a visual metaphor; the score adds no noise layer, samples, commercial melody or imitation of *Interstellar*.

Silent production films remain untouched. The new versions use `_ambient_unique.mp4` in each local video folder. The older `_ambient.mp4` versions still contain the same shared track and are preserved for comparison; use the `_ambient_unique.mp4` files to hear the separate compositions.

## Generate sound versions

Use the repository's Python environment with `numpy` and `imageio-ffmpeg` installed:

~~~powershell
& '.\.venv\Scripts\python.exe' -c "from audio.ambient_soundtrack import create_master_audio, default_master_path; create_master_audio(default_master_path(8), episode=8)"
~~~

This generates or verifies only [the episode 08 audio master](./generated/episode_08_ambient_v3_100s.m4a) and [its provenance manifest](./generated/episode_08_ambient_v3_100s.json). It does not render or mux a film. `score_profile(8)["title"]` returns `Shapes in the Mist`. The entire [generator](./ambient_soundtrack.py) was frozen before encoding, at SHA-256 `d63f50579fcb8c227784a43c35ccd5a0dcce60bc5e093878fdb33a94d6c1aa15`. Its manifest binds the whole file's exact SHA-256, including comments and line endings. Generation also checks that the source did not change during encoding. Do not edit or normalize line endings in the generator after creating the master without planning a separate provenance migration; never rewrite historical manifests to claim a new generator.

To process a single silent film separately:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\audio\ambient_soundtrack.py' --episode 2 --source 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s.mp4' --output 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s_ambient_unique.mp4'
~~~

The helper refuses to overwrite existing videos. It expects the shared 24-fps, 100-second film standard. For a single film, `--episode` chooses a composition from 1--8 (default 1), and `--master` optionally changes where its encoded audio is stored. If sound versions already exist, choose a new output path for a fresh trial. Notebook film exporters still produce the silent master; run this helper afterwards to add sound without re-rendering training.

`--all` selects all eight scores and preflights every source and destination before creating audio. It cannot be combined with single-film options and will refuse a batch if any destination already exists. Its episode 08 default is `episode-08-mnist-diffusion/video/mnist_diffusion_connections_100s_4k.mp4`; all seven earlier source defaults retain their original filenames. Use the audio-only command above for the new master in an existing series. **Do not run the batch for this Episode 08 audio task.**

Generated audio and its provenance/verification manifests stay in the ignored [generated folder](./generated/). Each composition is encoded once as stereo AAC at 48 kHz / 256 kbps with exactly 100 seconds of presentation time. AAC decoding can expose a final padded frame (100.010667 seconds); that padding does not lengthen the container's presentation. The synthesis targets -20 LUFS with headroom and retains the three-second opening and six-second closing fades. Episode copies use the encoded audio stream and existing video stream without re-encoding.

Reuse requires a matching episode, complete musical profile, revision, audio format, generator and audio SHA-256. New masters require the current whole-file generator hash. The original seven revision-3 masters have a narrow compatibility path: their recorded generator must equal the known original generator for that episode, and each original manifest must match its pinned, episode-specific SHA-256 exactly. Episodes 01--05 retain generator `4e156f8260ad59d3d77d63fbe8cc4594c0bd1d384d3e6da77e57226a409504fc`. Episode 06 retains generator `9ba702efd23add3330ac3dc6d0cd20d4cc2c1380e39c934a8fefc8a77f951845` and manifest `503aeab42f15c066fb547347dfa691eda2c2cbfcc6395bae4353e897e9cc7080`. Episode 07 retains generator `ddd349ad63420323037237efac3b466a0776c637ce17ae1c0c2c28c12e855f96`, manifest `842a25b21363aba3687e9a1f2223dbec981e06f5fd6089d134cecc68dc1cd46d` and audio `f52828d8a6dbe853d6ecb330d53f923656898b121a1aa0bf19240ed00dad1608`. The complete recorded profile and format must independently match the current selected profile and format, and the actual audio SHA must match its recording. There is no generator-hash exemption. Changing audio, even with a self-updated manifest hash, or changing any historical manifest bytes prevents historical reuse. Compatibility never regenerates or rewrites the historical files. Older revision-2 masters remain historical assets.

Film mux checks confirm exactly 2,400 frames and 100 seconds, matching compressed video-packet hashes, matching audio-packet hashes, an unchanged silent source file, stereo audio, non-silent middle sections, headroom and fades. The batch command also verifies eight different audio-stream hashes. This Episode 08 audio task performs no film mux, render, commit, push or upload. The original Episode 01 `_ambient_test.mp4` is preserved for comparison, not used as a clean master.

## Click investigation and repair

The initial trial had two actual signal discontinuities: an exponential bass-pulse envelope jumped at each modulo reset, and bell notes were cut at four seconds before their exponential tails reached zero. Such discontinuities can produce faint clicks even when audio never clips. The maximum adjacent-sample jump in the synthesized trial was near 13.33 seconds; no clipped samples were found in its decoded AAC track.

Revision 2 replaces the pulse with a smooth periodic envelope and applies a raised-cosine release before each bell's cutoff. Float32 PCM is sent directly to the AAC encoder, removing the former intermediate 16-bit conversion. The tune, instrumentation, timing, stereo placement and overall ambient character are retained.

In the synthesis-level check, the maximum second sample difference fell from 0.02258 to 0.00201 (about 91% lower), while the normal 99th-percentile level stayed around 0.00077. This is a regression measure for sharp signal changes, not a perceptual guarantee that every speaker will sound noise-free. Hardware, player settings and playback conditions were not tested.

Run the focused regressions:

~~~powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s audio -p 'test_ambient_soundtrack.py' -v
~~~

They cover the old pulse reset, periodic continuity and bell releases for every profile, full-length waveform checks for all eight scores, distinct normalized harmonies and actual bell melodies (not just transpositions), different rhythms, stereo/headroom, end fades, sharp sample changes, invalid episode selections and overwrite protection. They pin the unchanged original seven musical profiles, their ASTs and the shared synthesis ASTs. Current and historical provenance tests reject tampered files, self-updated hashes, changed profiles, wrong format fields, unknown or wrong episode generators, changed whole-source hashes and missing/orphan manifests. A source change during encoding must prevent publication. When all eight ignored masters are present, integration tests verify reuse with synthesis blocked, eight distinct AAC stream hashes, unchanged master/manifest bytes, all 16 pre-edit historical file hashes and byte counts (including v2), and tampering rejection using copies of all seven real pinned manifests. Episode 08 checks also verify native AAC-LC/48 kHz/stereo metadata, exact MP4 movie ticks, AAC padding, EBU R128 integrated loudness and oversampled true peak, source/decoded headroom, edge RMS, fades and sample continuity. The adjacent manifest records these measured results.

## Episode 08 local master verification

The final local run passed all **37 tests with no skips** in 60.392 seconds. Both Python files have no editor diagnostics, and `git diff --check` passes for the three audio source/documentation files. All eight real masters were reused with synthesis blocked; their audio and manifest bytes stayed unchanged. Every one of the 16 historical generated files matches its pre-edit SHA-256 and byte count, including v2 and Episode 07. The eight full PCM scores and eight AAC streams have distinct fingerprints. All seven real historical manifests reject tampering, including self-updated audio hashes. The original seven profile ASTs and shared synthesis ASTs are unchanged. Tests used mocked mux calls only; this task generated no film, regenerated no older audio, and made no commit, push or upload.

Delivered [Shapes in the Mist](./generated/episode_08_ambient_v3_100s.m4a) with its [adjacent manifest](./generated/episode_08_ambient_v3_100s.json). Only Episode 08 was encoded. The whole generator was frozen before generation and remains frozen at the hash below. The audio file is 3,098,074 bytes and its manifest is 3,565 bytes; both remain local and ignored.

Its MP4 presentation is exactly **100.000 seconds**, verified as 100,000 movie ticks at a 1,000 Hz timescale. Native audio is **AAC-LC, 48,000 Hz, stereo**, with a **256 kbps encoder target**. Decoding exposes 4,800,512 samples per channel: 100.010667 seconds, including 512 samples (10.667 ms) of final AAC padding. That padding does not extend presentation time. Decoded EBU R128 measurements are **-19.92 LUFS**, **-8.43 dBTP**, and **3.3 LU** loudness range.

| Measured quantity | Source float32 PCM | Decoded AAC |
| --- | ---: | ---: |
| Sample peak, dBFS | -7.4501 | -8.4303 |
| Whole-track RMS | 0.08912510 | 0.08012095 |
| Middle 45--55 s RMS | 0.09602897 | 0.08531689 |
| First 250 ms RMS | 0.0000053919 | 0.0000129993 |
| Last 250 ms RMS | 0.0000016320 | 0.0000014991 |
| First 100 samples, maximum absolute amplitude | 5.974e-14 | 0 |
| Last 100 samples, maximum absolute amplitude | 2.322e-10 | 0 |
| Maximum first sample difference | 0.01941140 | 0.01707291 |
| Maximum second sample difference | 0.00151050 | 0.00140007 |
| 99th-percentile second sample difference | 0.00075881 | 0.00068171 |

Exact SHA-256 values (whole-file bytes):

| File | SHA-256 |
| --- | --- |
| [Frozen generator](./ambient_soundtrack.py) | `d63f50579fcb8c227784a43c35ccd5a0dcce60bc5e093878fdb33a94d6c1aa15` |
| [Episode 08 audio](./generated/episode_08_ambient_v3_100s.m4a) | `acf182563b1956681eb5f1ef2200dd9b987ee6b7640f309675e2f98a0e7d99d1` |
| [Episode 08 manifest](./generated/episode_08_ambient_v3_100s.json) | `e0d4328cffc5d7e050077cfdf0ce3243a8b87977d783d0b44d24a9a37dbcd8d0` |

## Episode 07 historical master verification

Before the Episode 08 extension, the local run passed all **34 tests with no skips**. Both Python files had no editor diagnostics, and `git diff --check` passed. All seven real masters were reused with synthesis blocked; their audio and manifest bytes stayed unchanged. Every one of the then-14 historical generated files matched its pre-edit SHA-256 and byte count, including v2. The seven full PCM scores and seven AAC streams had distinct fingerprints. All six real historical manifests rejected tampering, including Episode 06.

Delivered [Prismatic Letters](./generated/episode_07_ambient_v3_100s.m4a) with its [adjacent manifest](./generated/episode_07_ambient_v3_100s.json). Only this new master was encoded. Its MP4 presentation is exactly **100.000 seconds**, verified as 100,000 movie ticks at a 1,000 Hz timescale. Native audio is AAC-LC, 48,000 Hz, stereo, with a 256 kbps encoder target. Decoding exposes 100.010667 seconds including the final AAC padding. Decoded EBU R128 measurements are **-19.99 LUFS**, **-8.28 dBTP**, and **2.5 LU** loudness range.

| Measured quantity | Source float32 PCM | Decoded AAC |
| --- | ---: | ---: |
| Sample peak, dBFS | -7.2900 | -8.2752 |
| Whole-track RMS | 0.08912509 | 0.07996994 |
| Middle 45--55 s RMS | 0.09036642 | 0.08071805 |
| First 250 ms RMS | 0.0000077614 | 0.0000149899 |
| Last 250 ms RMS | 0.0000020446 | 0.0000017586 |
| First 100 samples, maximum absolute amplitude | 5.648e-14 | 0 |
| Last 100 samples, maximum absolute amplitude | 8.414e-11 | 0 |
| Maximum first sample difference | 0.01680212 | 0.01512965 |
| Maximum second sample difference | 0.00135666 | 0.00121346 |
| 99th-percentile second sample difference | 0.00062056 | 0.00055424 |

Exact SHA-256 values (whole-file bytes):

| File | SHA-256 |
| --- | --- |
| Historical generator used for Episode 07 | `ddd349ad63420323037237efac3b466a0776c637ce17ae1c0c2c28c12e855f96` |
| [Episode 07 audio](./generated/episode_07_ambient_v3_100s.m4a) | `f52828d8a6dbe853d6ecb330d53f923656898b121a1aa0bf19240ed00dad1608` |
| [Episode 07 manifest](./generated/episode_07_ambient_v3_100s.json) | `842a25b21363aba3687e9a1f2223dbec981e06f5fd6089d134cecc68dc1cd46d` |
