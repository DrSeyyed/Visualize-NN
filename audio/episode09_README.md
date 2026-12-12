# Episode 09: Where Light Returns

Original, sample-free additive ambient music for the theme **Repair and Renewal**. A suspended opening, gently changing voicings and a distinct irregular bell phrase settle into a warmer closing chord. Pads, bass pulse, bells and echoes are synthesized; no recordings or borrowed samples are used.

The frozen [Episode 09 generator](episode09_soundtrack.py) imports [the unchanged eight-profile synthesis core](ambient_soundtrack.py) in a separate namespace and extends it with the ninth profile. Its manifest records the complete nine-profile dictionary, the format, both whole-file source hashes and the actual encoded audio hash. Use `create_master_audio(destination=None)` to create or reuse a verified master; `verify_master(path)` checks provenance, audio bytes, stream format, duration, decoded audio and loudness. The default is `generated/episode_09_ambient_v3_100s.m4a`.

- Presentation: 100.000 seconds; AAC-LC, 48 kHz stereo, 256 kb/s target.
- Integrated loudness: -19.91 LUFS; true peak: -8.17 dBTP; loudness range: 2.8 LU.
- Decoded sample peak: -8.17 dBFS; RMS: 0.08137; decoded length: 100.010667 seconds including AAC padding.
- SHA-256, audio: `f8b57ebe6e5a08402705f0f1c716b1341810e23b96452badafedd76f286f6302`.
- SHA-256, complete Episode 09 generator: `9fc72d854925386fc7ac65cc9298aa89ad021919a4e5c6b53804512c2bf84bfa`.
- SHA-256, frozen synthesis core: `d63f50579fcb8c227784a43c35ccd5a0dcce60bc5e093878fdb33a94d6c1aa15`.

Run the four focused CPU tests with `.venv/Scripts/python.exe -m unittest discover -s audio -p test_episode09_soundtrack.py -v` from the project root. They cover actual score fingerprints, distinct harmony and rhythm, provenance tampering, verified reuse with synthesis blocked and orphan manifests. Film muxing and rendering remain subject to the separate pilot quality gate.
