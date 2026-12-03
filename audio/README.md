# Original ambient soundtracks

The series uses original 100-second stereo scores made with additive synthesis: slow pads, sparse bell notes and soft bass pulses. They use no downloaded audio, recordings or third-party samples, and are not transcriptions of commercial soundtracks.

Each episode now has its own composition, with different harmony, bell melodies, phrasing, pulse speed and timbre. They share an ambient style rather than sharing one audio track. Episode 01 retains the familiar cleaned arrangement; Episodes 02--05 have new arrangements, not just transpositions or new random seeds.

| Episode | Track | Character |
| --- | --- | --- |
| 01: Dense network | Quiet Signals | Warm, spacious and unhurried |
| 02: CNN | Pattern Lights | Brighter, chiming and lightly rhythmic |
| 03: ResNet | Rising Layers | Deeper, layered and steadily unfolding |
| 04: KAN | Spline Currents | Airy, sparse and flowing |
| 05: Chaotic network | Orbit Drift | Darker, gently irregular and drifting |

Silent production films remain untouched. The new versions use `_ambient_unique.mp4` in each local video folder. The older `_ambient.mp4` versions still contain the same shared track and are preserved for comparison; use the `_ambient_unique.mp4` files to hear the separate compositions.

## Generate sound versions

Use the repository's Python environment with `numpy` and `imageio-ffmpeg` installed:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\audio\ambient_soundtrack.py' --all
~~~

Or process a single silent film:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\audio\ambient_soundtrack.py' --episode 2 --source 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s.mp4' --output 'episode-02-mnist-cnn/video/mnist_cnn_connections_100s_ambient_unique.mp4'
~~~

The helper refuses to overwrite existing videos. It expects the shared 24-fps, 100-second film standard. `--all` selects a separate score for each episode; it cannot be combined with a single `--master` or `--episode` selection. For a single film, `--episode` chooses a composition from 1--5 (default 1), and `--master` optionally changes where its encoded audio is stored. If sound versions already exist, choose a new output path for a fresh trial. Notebook film exporters still produce the silent master; run this helper afterwards to add sound without re-rendering training.

Generated audio and its provenance/verification manifests stay in the ignored generated/ folder. Each composition is encoded once as stereo AAC at 48 kHz / 256 kbps; its episode copies that audio stream and its existing video stream without re-encoding. The synthesis targets -20 LUFS with headroom and retains the original fades. Reuse requires matching episode, generator and audio hashes. Revision-3 manifests record the full musical profile and seed for reproducibility; older revision-2 masters are preserved as historical assets, not overwritten.

Checks confirm exactly 2,400 frames and 100 seconds, matching compressed video-packet hashes, matching audio-packet hashes, an unchanged silent source file, stereo audio, non-silent middle sections, headroom and fades. The batch command also verifies five different audio-stream hashes. The original Episode 01 `_ambient_test.mp4` is preserved for comparison, not used as a clean master.

## Click investigation and repair

The initial trial had two actual signal discontinuities: an exponential bass-pulse envelope jumped at each modulo reset, and bell notes were cut at four seconds before their exponential tails reached zero. Such discontinuities can produce faint clicks even when audio never clips. The maximum adjacent-sample jump in the synthesized trial was near 13.33 seconds; no clipped samples were found in its decoded AAC track.

Revision 2 replaces the pulse with a smooth periodic envelope and applies a raised-cosine release before each bell's cutoff. Float32 PCM is sent directly to the AAC encoder, removing the former intermediate 16-bit conversion. The tune, instrumentation, timing, stereo placement and overall ambient character are retained.

In the synthesis-level check, the maximum second sample difference fell from 0.02258 to 0.00201 (about 91% lower), while the normal 99th-percentile level stayed around 0.00077. This is a regression measure for sharp signal changes, not a perceptual guarantee that every speaker will sound noise-free. Hardware, player settings and playback conditions were not tested.

Run the focused regressions:

~~~powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s audio -p 'test_ambient_soundtrack.py' -v
~~~

They cover the old pulse reset, periodic continuity and bell releases for every profile, full-length waveform checks for all five scores, distinct normalized harmonies (not just transpositions), different melodies/rhythms, stereo/headroom, end fades, sharp sample changes, invalid episode selections and overwrite protection.
