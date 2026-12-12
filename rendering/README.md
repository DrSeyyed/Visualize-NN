# Native 4K production

## Episode 09 neural cellular automata

The [NCA replay](./adapters_nca.py) reads the approved persistent run and its
2,401 actual float32 states. The [exporter](./render_nca_4k.py) requires both the
quantitative gate and a matching all100/all20 visual review before encoding.
It never trains, uploads or edits earlier episode sources. The first rejected
pilot is retained separately for provenance; see the [episode protocol](../episode-09-mnist-nca/README.md).

~~~powershell
& '.\.venv\Scripts\python.exe' -B -m rendering.render_nca_4k --preview
& '.\.venv\Scripts\python.exe' -B -m rendering.render_nca_4k --export
~~~

Both `mnist_nca_repair_100s_4k_ambient_unique.mp4` and its silent counterpart
are verified locally: 2,400 frames, 100 seconds, 24fps, native3840x2160,
H.264 40Mbps target / BT709 limited. The original Episode09 AAC is copied
unchanged; silent and sound films share the same video stream. Full-file
decoding, artifact/source fingerprints and prior-master preservation are checked.
The new [soundtrack module](../audio/episode09_soundtrack.py) extends the
immutable eight-episode synthesis core in an isolated namespace; no old
generator or master bytes are changed.

## Active Episode 08 masked film

The user-approved [masked categorical model](../episode-08-mnist-diffusion/four_masked_diffusion.py)
has its own [adapter](./adapters_masked.py) and [exporter](./render_masked_4k.py),
leaving the historical Gaussian-diffusion adapter, film and caches untouched.
The [full recording](../episode-08-mnist-diffusion/masked_film.py) preserves every
real float32 RAW update and requires bit-exact replay of all 21 prototype RAW,
EMA, Adam and private43 boundaries. Sampling stages are CPU-inference-only.

~~~powershell
& '.\.venv\Scripts\python.exe' -B -m rendering.render_masked_4k --preview
& '.\.venv\Scripts\python.exe' -B -m rendering.render_masked_4k --export
~~~

This exports `mnist_masked_diffusion_connections_100s_4k_ambient_unique.mp4`
and a stream-identical silent master: 2,400 frames, batch100, 24fps, 100 seconds,
native3840x2160, H.264 40Mbps target, BT709 limited, original Episode08 AAC copied.
The exporter decodes the complete film for errors and verifies artifact, old
movie, source and audio hashes. The historical general Episode08 route below
still deliberately targets the old film; use this new command for masked video.

## Established episode renderers

These adapters replay the existing trusted local training caches. They do not
download data, train a new model or upscale an existing video. Episodes 01--05
use their local `code/` replay modules, notebooks and `verified_run` caches.
Episode 06 uses its public [autoencoder implementation](../episode-06-mnist-autoencoder/autoencoder.py)
and an ignored local run cache.
Episode 07 follows the same protocol with its public [VQ-VAE implementation](../episode-07-mnist-vqvae/vqvae.py)
and a separately verified local run.
Episode 08 uses its public [diffusion implementation](../episode-08-mnist-diffusion/diffusion.py)
and its own verified local training states.

Every film uses 2,400 different post-batch checkpoints, 100 images per batch,
24 fps and 100 seconds. Fonts and vectors are rasterized on a 3840 x 2160
canvas. Curves use native-resolution masks and slightly thicker strokes. The
original per-episode ambient AAC stream is copied without re-encoding.

Preview first, middle and last frames in a temporary QA directory:

~~~powershell
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 1 2 3 4 5 --preview
~~~

Render all five production movies:

~~~powershell
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 1 2 3 4 5
~~~

Exports use H.264 High, a 40 Mbps target, 4:2:0 BT.709 limited-range video and
fast-start MP4. Existing movies are never overwritten. The output name ends
in `_4k_ambient_unique.mp4`; no test wording is drawn into production frames.
Each episode's ignored code folder receives a verification report with frame,
audio, cache and output hashes. Old local movies stay unchanged.

For [Episode 06](../episode-06-mnist-autoencoder/README.md), train/reuse its saved
run and generate its audio master first. Then preview with `--episodes 6 --preview`
and render with `--episodes 6 --silent-master`. The latter also copies a silent
4K master without re-encoding the video. Episode 06 shows reconstruction error
and its running minimum, never a fabricated classification accuracy.

For [Episode 07](../episode-07-mnist-vqvae/README.md), train/reuse the VQ-VAE run
and generate its separate soundtrack first. Preview using `--episodes 7 --preview`,
then export using `--episodes 7 --silent-master`. The code-grid colors stay tied
to fixed dictionary indices, not digit labels; codebook vectors are shown as
learned components rather than fabricated image patches. Code usage and perplexity
describe utilization, not reconstruction quality or classification accuracy.

For [Episode 08](../episode-08-mnist-diffusion/README.md), train/reuse the diffusion
run and prepare its distinct audio master first. Preview with `--episodes 8 --preview`
and export with `--episodes 8 --silent-master`. Reverse diffusion is inference,
not another training batch. The generator starts from fixed Gaussian noise;
training v-MSE is labeled separately from held-out derived-noise MSE and visual
sample quality. Learned output curves end at the v head; the timestep-dependent
conversion to a noise prediction is fixed, not another learned connection.

The [YouTube plan](../youtube/upload_plan.json) selects these 4K versions and
the normal episode title/description files. Uploads remain Private; rendering
does not upload, publish, delete or modify existing YouTube videos.

Run focused checks:

~~~powershell
& '.\.venv\Scripts\python.exe' -m unittest rendering.test_native -v
~~~
