# Image slimming: what each image may drop, and the facts the build lanes need

Status: research snapshot, read on 2026-11-30 against `int/ch10` at `8061fa097` (lane RS of chapter S). No hardware, no
Docker, no GPU, no install and no image was used: every statement comes from package metadata (PyPI JSON of the pinned
release), the projects' own pages and source at the pinned version, and `rg` over this tree. Where those do not settle a
question, the question says so and names the measurement the coordinator runs at W0 or W1. Numbers are file sizes from
PyPI or the PyTorch wheel index (compressed wheels) unless a line says "installed"; no installed size was measured here.
Two numbers in question 11 are quoted from chapter 10's lane L-ML and are labelled so.

Pages are cited with the version they were read at. A docs site that shows only its latest release (Ultralytics, ModelOpt,
TensorRT) is cited as "latest, read 2026-11-30" next to the pin it is read for.

## Answers in one line each

1. Keep or drop: the table at the end has a row for every line of `requirements.txt` and `requirements-export.txt`. Drop:
   `seaborn`, `tabulate`, `hdbscan`, `cupy-cuda13x`. Move to ML: `torch`, `torchvision`, `ultralytics`, `onnxruntime-gpu`,
   `opencv-python` (as the headless wheel), `matplotlib`, `pandas`. Move to export: `open-clip-torch`, `timm`, `einops`,
   `perception_models`. `scripts/curation/seed_docs_run_results.py` does run in an image (the API container, by `docker exec`) and
   needs `matplotlib`: a gap no card owns (finding F1).
2. The PE tokenizer imports torch at module level (`import torch`, line 16). Transformers 5.24.1 `CLIPTokenizer` does not need
   torch and is already in the tree for MobileCLIP (`src/utils/cache.py:236-250`); the PE BPE merges are byte-identical to that
   tokenizer's `merges.txt`. Use that one tokenizer with context length 32; the only difference is PE's text cleaning
   (`ftfy` and `html.unescape`), which the proof corpus decides.
3. No export step needs CUDA torch (the one `torch.cuda` gate is `export/preflight.py:38-45`, a check to replace; the PE trace
   falls back to CPU by itself; detector export is already `device='cpu'`). So B1's stated condition for CPU torch holds, but
   torch's CUDA wheel is also what installs the CUDA libraries TensorRT, ONNX Runtime and CuPy load; CPU torch removes them. The
   W1 build of every engine on a CPU-torch export image decides (finding F2).
4. SAM 3 at the pinned commit and at the newest upstream commit declares `numpy>=1.26,<2` (identical pyproject), no torch
   requirement (README: PyTorch 2.7+, Python 3.12+); numpy 1.26 has no Python 3.13 wheel. By metadata the ML layer's numpy 2.5.5 is
   refused, so P3's rule gives: do not merge onto `ml-base` unless the coordinator accepts a `--no-deps` install proven at W1.
5. Beat This! 1.1.0 imports `torchaudio` at module level and uses `torchaudio.transforms.MelSpectrogram`. No torchaudio 2.15 exists:
   the newest is 2.11.1 (a pure-Python `py3-none` wheel on PyPI and on the cu132 index, `Requires-Dist: torch>=2.11`) and the
   project README says 2.11 works with every later torch. By that evidence render may reuse the ML layer.
6. Yes by source: every filter, encoder and option the render and video code use is built into the jellyfin-ffmpeg 8.1.3-2
   portable GPL build (GPL, version 3, libx264, native `aac`, `h264_nvenc`; all filters are core filters). Runtime equality of the
   output is not settled by reading; the W1 golden render settles it.
7. No CUDA 13 FAISS wheel exists (not from the Di-Is wheels, not from the official `faiss-gpu` 1.16.0, whose pip wheel needs
   `nvidia-cuda-runtime-cu12<13`). `faiss-gpu-cu12==1.14.1.post1` needs numpy>=2, `nvidia-cuda-runtime-cu12` and `nvidia-cublas-cu12`
   (581 MB compressed). By the card's rule: keep. Evidence for the owner: no caller in `src/` reaches the GPU index (F3).
8. Code uses `tritonclient.grpc` (and `.aio`) and `tritonclient.utils` only. `[all]` adds `aiohttp`, `cuda-python`,
   `geventhttpclient`, `greenlet` and `perf-analyzer` over `[grpc]`.
9. albumentations 2.0.8: Python 3.13 classified. MLflow 3.18.0: `requires_python >=3.10`, no ceiling, and the evaluator image
   already installs it on 3.13. Ultralytics 8.4.220: 3.13 classified. No trainer file uses 3.14-only syntax or library names. The
   PyPI `torch==2.15.0` and the cu132 index wheel carry identical `Requires-Dist` (CUDA toolkit 13.2.2, cuDNN 9.26.0.51).
10. For T1 (PE engines): both reproduce `_ms_pe_trtexec`. Recommended: Polygraphy 0.53.6's Python API,
    `EngineBytesFromNetwork(NetworkFromOnnxPath(onnx), config=CreateConfig(profiles=[Profile().add('images', min=(1,3,S,S),
    opt=(8,3,S,S), max=(B,3,S,S))], memory_pool_limits={trt.MemoryPoolType.WORKSPACE: gb << 30}))`, then
    `export/trt_utils.atomic_write_plan(bytes, plan)`; its CLI form is `polygraphy convert X.onnx --convert-to trt
    --trt-min-shapes images:[1,3,S,S] --trt-opt-shapes images:[8,3,S,S] --trt-max-shapes images:[B,3,S,S] --pool-limit
    workspace:<n>G -o model.plan`. The stamp reads `python -c "import tensorrt; print(tensorrt.__version__)"` (11.5.0.63);
    the legacy stamp text is `v` plus major, minor, patch as 6 digits (`v110100`), so the dotted form changes every existing stamp
    once (F4).
11. Lingua 2.2.0 documents no smaller install: the only memory knobs are run-time (`from_languages`, low accuracy mode, lazy
    loading). Wheel 170.33 MB; installed about 292 MB and 22 MB per process (L-ML's read), so 176 MB across the 8 default `api-py`
    workers; py3langid 0.4.0: wheel 4.6 MB, installed 4.5 MB, 93 MB per process, 744 MB across 8 (L-ML's read). Rule stands: stay
    on Lingua unless W1 shows the api image over 3.0 GB.
12. Ultralytics 8.4.220 requires `matplotlib`, `opencv-python` (the GUI wheel), `polars`, `nvidia-ml-py`, `ultralytics-thop`,
    `ultralytics-platform` besides torch. Ultralytics publishes the same release as `ultralytics-opencv-headless==8.4.220`, which
    requires `opencv-python-headless` instead, and its quickstart documents it for containers. The trainer today very probably
    installs both OpenCV wheels. `matplotlib` and `pandas` are "move to ML", not "drop" (MLflow 3.18.0 requires both).
13. Accident packages the API-image closure reaches: `grpc` (`grpcio`, by `tritonclient`) and `pynvml` (`nvidia-ml-py`, by
    Ultralytics, once A1 imports it in the API process). Everything else the closure imports is named in `requirements.txt`. Four
    entries of the manifest test allowlist are stale.

## 1. Keep or drop, per package (question 1)

Method. The pinned set was read from `requirements.txt` and `requirements-export.txt` at the base commit. For every line the
modules that import it were found with an `ast` walk of `src/` and the shipped script folders plus `rg`, and the packages that
require it from `requires_dist` of every pinned release (`https://pypi.org/pypi/<name>/<version>/json`, extras that the pin asks
for included). A package is dropped only when no shipped module imports it and no kept package requires it.

Findings the table rests on:

- Imports that the API and its workers reach with no torch stack: `src/routers/health.py:21` (`import torch`, A1),
  `src/services/models/model_export.py:52-53` (torch, Ultralytics; A1), `src/services/curation/probe_models.py:74,116,285,376`
  (Ultralytics, torch, `onnxruntime`; A2). Nothing else in `src/` imports torch, Ultralytics, `onnxruntime`, `cv2`, `pandas`,
  `seaborn`, `matplotlib`, `hdbscan`, `timm`, `open_clip` or `einops`.
- `cupy` is imported only after `import cuml` succeeds (`src/services/curation/clustering/backend.py:53-59`); `cuml` is not installed.
- `hdbscan` has no importer outside `scripts/research/baselines.py`. The comment in `requirements.txt` that names
  `src/services/curation/clustering/methods/hdbscan.py` points at a file that does not exist.
- `tabulate` and `seaborn` have no importer anywhere in the tree and no pinned package requires them.
- `onnx` is imported by `src/utils/uint8_input.py:39` and `src/services/training/onnx_head.py:15`, both reached from
  `src/services/training/triton_promote.py:38,55` (the promote path), so it stays in the runtime set. The comment that names
  `scripts/curation/seed_class_registry.py` points at a file that does not exist.
- `scripts/curation/bakeoff/*` imports `cv2`, `onnxruntime`, `torch`, `ultralytics`, `mlflow`; it is shipped in the api image
  (`Dockerfile` copies `scripts/curation/`) but only the stdlib-only `profile` module is reached from the API
  (`src/routers/curation/bakeoff.py`). B1's closure guard lists the other modules as ML-image modules, queue `gpu_eval`.
- `scripts/curation/seed_docs_run_results.py` imports `matplotlib` inside `render_matrix` (lines 82-85). Its docstring says to
  run it in the API container, and `frontend/scripts/docs_screenshots/seed.py:352-360` does exactly that
  (`docker exec <container> python scripts/curation/seed_docs_run_results.py`). It is a docs-screenshot tool, not a product path,
  but it runs in an image today and fails there once `matplotlib` leaves the api image (F1).
- The trainer files and the bake-off installs name `mlflow==3.18.0` (full, not skinny). It requires `pandas<4`, `matplotlib<4`,
  `scikit-learn<2`, `scipy<2`, `pyarrow`, `Flask`, `gunicorn`, `alembic`, `cryptography<51` and others
  (https://pypi.org/pypi/mlflow/3.18.0/json). So `pandas` and `matplotlib` are required wherever MLflow is installed: ML layer.
- `perception_models` (top-level package `core`) is imported in `src/` only at `src/clients/pe_encoder.py:215` (A1 replaces it).

## 2. Tokenizers without torch (question 2)

**PE's tokenizer imports torch.** `core/vision_encoder/tokenizer.py` of `perception_models` at
`3e352cca660658d4b5c90f42a7808b11469e4c66`
(https://raw.githubusercontent.com/facebookresearch/perception_models/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder/tokenizer.py)
has `import ftfy`, `import regex as re`, `import torch` at module level (lines 14-16), and `SimpleTokenizer.__call__` builds a
`torch.LongTensor` (line 269 onward). It is the OpenAI CLIP tokenizer: `clean='lower'` runs `ftfy.fix_text`, two `html.unescape`
passes, whitespace collapse and lower case; ids are `[sot] + bpe + [eot]`, truncated to the context with the last id forced to
`eot`, zero padded. The PE text context length is 32 (`src/clients/pe_text_backends.py:29`).

**The tree already has the maintained torch-free tokenizer.** `src/utils/cache.py:206-250` loads Transformers' `CLIPTokenizer` from
the snapshot of `Dockerfile:145` and `clip_text_tokens` makes `[1, 77]` ids for MobileCLIP, padded with zero and truncated with
the end id kept; its docstring records that MobileCLIP was trained on open_clip's tokenizer, which is this same BPE.

- `CLIPTokenizer` of Transformers 5.24.1
  (https://raw.githubusercontent.com/huggingface/transformers/v5.24.1/src/transformers/models/clip/tokenization_clip.py) is a thin
  class over the `tokenizers` package (`Tokenizer(BPE(..., end_of_word_suffix="</w>"))`, normalizers NFC, whitespace, lowercase,
  the CLIP split pattern and `ByteLevel`, `RobertaProcessing`). It imports no torch. Its `requires_dist`
  (https://pypi.org/pypi/transformers/5.24.1/json) has torch only under the `torch` extra; the hard dependencies are
  `huggingface-hub`, `numpy`, `packaging`, `pyyaml`, `regex`, `tokenizers`, `typer`, `safetensors`, `tqdm`. So it keeps working in an
  image with no torch.
- `tokenizers` alone could load `vocab.json` and `merges.txt`, but only by re-writing the normalizer, pre-tokenizer and post-processor
  chain above by hand: a second copy of what `CLIPTokenizer` already is. Not recommended.
- The data is the same. The PE file `bpe_simple_vocab_16e6.txt.gz` at the pinned commit, read with PE's own slice
  (`merges[1 : 49152 - 256 - 2 + 1]`), gives 48,894 merges; the `merges.txt` of the snapshot revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
  (https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/merges.txt) has the same
  48,894 and the two lists compare equal. That snapshot's `vocab.json` has 49,408 entries with `<|startoftext|>` 49406 and
  `<|endoftext|>` 49407, PE's `sot` and `eot` ids (vocab length 49,408 less the two specials). Checked with the standard library
  only; no tokenizer was run.

**What is not settled by reading.** PE cleans text with `ftfy.fix_text` and `html.unescape`; the Transformers 5 tokenizer does not
(its normalizer is NFC, whitespace, lowercase). Ids can differ for text with mojibake, HTML entities, curly quotes, full-width or
ligature characters. The test A1 writes:

- A corpus fixture `tests/fixtures/pe_text_ids.json` generated once from the pinned `SimpleTokenizer(context_length=32)` (run in
  the export image or a venv that has torch; the test itself runs with torch blocked) and compared id for id with the new function:
  plain lower case; mixed case; leading, trailing, repeated and tab or newline whitespace; contractions (`don't`, `'S`); digits;
  punctuation runs; curly quotes and dashes; full-width Latin; a ligature (`ﬁ`); decomposed accents; mojibake (`Ã©`); a double
  escaped entity (`&amp;amp;`); emoji; CJK; Arabic; the empty string; a text of more than 30 tokens (truncation puts `eot` at
  position 31); and 10,000 COCO caption sentences (public data).
- If the cleaning cases differ, apply `ftfy.fix_text` and two `html.unescape` calls before the tokenizer (both maintained
  libraries: `ftfy` stays a direct runtime pin) and re-run. Do not copy PE's function. `src/utils/cache.py`'s `clip_text_tokens` takes
  a context length parameter instead of a second tokenizer being added (one copy).

`ftfy` decision for B1: `keep (runtime)` if the fixture needs the cleaning (likely), else `move to export`.

## 3. Export on CPU torch (question 3)

Which steps the installer runs: `scripts/lib/model_setup.sh:405-455` (groups `yolo`, `mobileclip`, `faces`, `ocr`,
`identity_text`, `pe`), plus the engine builders in `export/`.

| Step | Needs CUDA torch? | Evidence |
|---|---|---|
| Detector ONNX trace (`ultralytics_export.py`) | no | `export/yolo_export_settings.py:1-10`: `DEVICE = 'cpu'`, comment: "the CPU-only torch of the former second environment"; Ultralytics export docs list `device=cpu` (https://docs.ultralytics.com/modes/export/, latest, read 2026-11-30) and say "TensorRT exports automatically use GPU" |
| Detector FP16 bake | no | ModelOpt AutoCast runs ONNX Runtime; `--providers` default is `['cpu']` (https://nvidia.github.io/Model-Optimizer/guides/8_autocast.html, latest, read 2026-11-30, for `nvidia-modelopt==0.48.0`); CUDA is an opt-in `cuda:x` |
| MobileCLIP, ArcFace, SCRFD, OCR exports | no | `rg 'cuda\|\.cuda\('` over `export/` finds only `CUDAExecutionProvider` lists with a CPU fallback (ONNX Runtime parity checks) and `preflight.py` |
| PE image ONNX trace | no | `export/pe_image_onnx_export.py:88-92`: `device = 'cuda' if torch.cuda.is_available() else 'cpu'`; the CPU form exists |
| PE text export and parity | no | no device or `cuda` string in `pe_text_*` |
| Engine builds (TensorRT) | no torch; needs a GPU | `export/yolo_trt_build.py:20-38` and `export/trt_utils.py:39-53` ("the export venvs ship CPU-only torch while the engine build targets the GPU through TensorRT itself") |
| Preflight | **yes, one check** | `export/preflight.py:38-45` `check_cuda_available` calls `torch.cuda.is_available()`: under CPU torch it fails; replace it with a TensorRT builder or NVML check. No card owns `export/preflight.py` (F2) |

**The condition of B1's rule is met** (no step needs CUDA torch), with one preflight check to rewrite.

**What the rule does not see.** `torch==2.15.0` requires `cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2`
and `nvidia-cudnn-cu13==9.26.0.51` (https://pypi.org/pypi/torch/2.15.0/json). Those packages are the CUDA user-space libraries that
TensorRT, ONNX Runtime's CUDA provider and CuPy also load in the export image today. With CPU torch they are not installed. The
TensorRT page names the prerequisite: pip wheels need a CUDA 12.x or 13.x toolkit matching the wheel suffix
(https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/prerequisites.html, TensorRT 11.5.0, read 2026-11-30); the
`tensorrt-cu13-libs` 11.5.0.63 sdist on PyPI is a stub (no `requires_dist`), so whether the NVIDIA-index wheel pulls `nvidia-cuda-runtime`
is not visible from metadata. `onnxruntime-gpu` 1.30.0 lists the CUDA libraries only under its `cuda` and `cudnn` extras
(`nvidia-cuda-nvrtc~=13.0`, `nvidia-cuda-runtime~=13.0`, `nvidia-cufft~=12.0`, `nvidia-curand~=10.0`, `nvidia-cudnn-cu13~=9.0`), and
`cupy-cuda13x` 14.2.0 only under its `ctk` extra (https://pypi.org/pypi/onnxruntime-gpu/1.30.0/json,
https://pypi.org/pypi/cupy-cuda13x/14.2.0/json). Compressed sizes today on PyPI: `nvidia-cudnn-cu13` 517 MB, `nvidia-cublas` 444 MB,
`nvidia-cusolver` 260 MB, `nvidia-cusparse` 230 MB, `nvidia-cufft` 165 MB: adding the libraries back by hand gives back part of
what CPU torch saves.

Measurement (W1, GPU 0): on the CPU-torch export image, `python -c "import tensorrt as t; t.Builder(t.Logger())"`, build every
engine and compare plan input and output contracts and one fixed batch of outputs with W0's; if the libraries must be added, compare
the image's size with the ML-layer parent before choosing.

## 4. SAM 3 and numpy (question 4)

- Pinned `f1647e8d0c1d280991f4d1b7d974c2704537fe66` and the newest upstream `main`, `31cb7e624e4fe95301b1be1d4e809111593d2e45`
  (committed 2026-11-17, three commits ahead, touching only `sam3/agent`, `sam3/model/encoder.py`, `sam3_multiplex_base.py`,
  `sam3_video_base.py`, `sam3/train`): the two `pyproject.toml` files are identical. Dependencies:
  `timm>=1.0.17`, `numpy>=1.26,<2`, `tqdm`, `ftfy==6.1.1`, `regex`, `iopath>=0.1.10`, `typing_extensions`, `huggingface_hub`.
  No torch requirement. `requires-python >=3.8`, classifiers up to 3.12
  (https://raw.githubusercontent.com/facebookresearch/sam3/31cb7e624e4fe95301b1be1d4e809111593d2e45/pyproject.toml). README
  at that commit: "Python 3.12 or higher", "PyTorch 2.7 or higher", "CUDA 12.6 or higher".
- numpy 1.26.4 has wheels for cp39 to cp312 only (https://pypi.org/pypi/numpy/1.26.4/json); numpy 2.5.5 has cp312 to cp315. So SAM 3's own
  declared numpy cannot be installed from wheels on Python 3.13, and cannot be installed beside the ML layer's 2.5.5 (pip refuses).
  `ftfy==6.1.1` is an exact pin; if the runtime keeps `ftfy` at 6.3.1 (question 2) a normal install conflicts again.
- A static scan of the SAM 3 source at `31cb7e6` found none of the NumPy 2 removed names (`np.float_`, `np.Inf`, `np.product`,
  `np.in1d`, `np.row_stack`, ... , `rg` result empty over `sam3/`), and no `copy=False` array creation. That is a scan, not a run.

**P3's rule gives no merge**: neither commit accepts numpy 2.5.5 by metadata. The alternatives, with what each needs:

1. Merge anyway with `pip install --no-deps /opt/sam3` plus explicit pins for `iopath`, `regex`, `typing_extensions`, `ftfy==6.1.1` (kept
   out of the runtime resolution), knowingly overriding upstream's `numpy<2`. Evidence for it: the scan above. W1 proof: the segmenter
   smoke on the same public inputs as W0, boxes compared with W0's.
2. Own slim chain on Python 3.12 (numpy 1.26.4 has a cp312 wheel), which breaks "one Python for every image".

Newer release noticed, not applied: none for SAM 3 (no releases; commit pins only).

## 5. Beat This! and torchaudio (question 5)

- `beat-this==1.1.0` (https://pypi.org/pypi/beat-this/1.1.0/json; tag `v1.1.0` of https://github.com/CPJKU/beat_this):
  `requires_dist` is `numpy>=1.20`, `torch>=2`, `torchaudio`, `einops`, `rotary-embedding-torch`, `soxr`. `beat_this/preprocessing.py`
  has `import torchaudio` at module level; `LogMelSpect` uses `torchaudio.transforms.MelSpectrogram` (line 43); `torchaudio.load` is
  only in `load_audio`, which this repo does not call (`src/services/library/render/beats.py:7-9,133-135`: `Audio2Beats` takes a
  signal). `inference.py` imports `soxr` and `torch`. So `torchaudio` must import and `MelSpectrogram` must run.
- Wheels: no torchaudio 2.15 exists. PyPI's newest is `2.11.1` (uploaded 2026-10-28; `py3-none` manylinux x86_64, 1.8 MB, `Requires-Dist:
  torch>=2.11`: https://pypi.org/pypi/torchaudio/json). The cu132 index lists `torchaudio-2.11.1+cu132-py3-none-manylinux_2_28_x86_64.whl`
  (1.77 MB, `Requires-Dist: torch>=2.11`, from its `.metadata`); torch 2.15.0 is on both the cu132 and the CPU index
  (https://download.pytorch.org/whl/cu132/torchaudio/, https://download.pytorch.org/whl/cu132/torch/,
  https://download.pytorch.org/whl/cpu/torch/). The CPU index stops at `2.11.0+cpu` for torchaudio, which is what `docker/library-render/Dockerfile:10-12` means.
- The project's own statement (https://github.com/pytorch/audio README at `main`, release 2.11): "TorchAudio 2.11 works with `torch`
  2.11 and with every future `torch` release (2.12, 2.13, etc.) ... installing TorchAudio does not pin `torch` to a specific version";
  torchaudio is in a maintenance phase and its audio decoding moved to TorchCodec (https://docs.pytorch.org/audio/stable/index.html,
  latest, read 2026-11-30).

**P2's rule** ("reuse the ML layer only if a matching wheel exists"): no same-release wheel exists, and by metadata and the project's
statement a wheel that works with 2.15.0 does (`torchaudio==2.11.1`, pure Python, no ABI tie to torch). So render may reuse the ML
layer and add `beat-this==1.1.0` and `torchaudio==2.11.1` over it. `tests/docker/test_render_image_licence.py:71-73` asserts that torch and
torchaudio are the same release and `+cpu`; P2 owns that test and changes it with the pins.

Measurement (W1, GPU 0 or CPU): the beat analysis of one public music file on the ML-layer torch with torchaudio 2.11.1 gives the same
beats and downbeats as W0's CPU 2.11.0 set (within the tracker's own tolerance; record both lists).

## 6. One ffmpeg (question 6)

What the product runs (read by `rg` over `src/services/library/render/` and `src/services/library/video/`):

- Render (`ffmpeg_graph.py:5-8,52-56,285-381`): filters `zoompan`, `xfade`, `concat`, `overlay`, `gblur`, `pad`, `scale`, `crop`, `fps`,
  `format`, `setsar`, `atrim`, `asetpts`, `volume`, `afade`; encoders `libx264` (`-preset veryfast -crf 20`), `h264_nvenc`, native `aac`;
  muxer options `-movflags +faststart`, `-pix_fmt yuv420p`, `-stream_loop`, `-/filter_complex <file>` (FFmpeg 7.0 and later).
- Beats (`beats.py:85-92`): mono 32-bit float PCM decode of any music file (`.mp3 .m4a .aac .wav .flac .ogg .opus`,
  `src/services/library/music_tracks.py:48`).
- Remux and transcode (media image today, not render): `h264_nvenc`, `aac`, `-hwaccel cuda`, `tonemap_cuda`, `scale_cuda`,
  `transpose_cuda`, `hwupload_cuda`, `-f hls` (`transcode.py:83-175`, `remux.py`).

The jellyfin-ffmpeg 8.1.3-2 portable GPL build (the tarball of `Dockerfile:295-311`; tag
https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2, FFmpeg 8.1.3 per its `RELEASE` file):

- Base configure flags, `builder/variants/defaults-gpl.sh`: `--enable-gpl --enable-version3 --disable-unstable --disable-ffplay
  --disable-debug --disable-doc --disable-sdl2` (+ on Linux `--disable-libxcb --disable-xlib --enable-lto=auto`).
- Library flags added by `builder/scripts.d/` for a non-LGPL variant: `--enable-libx264` (`50-x264.sh`), `--enable-libx265`,
  `--enable-libopus`, `--enable-libmp3lame`, `--enable-libfdk-aac`, `--enable-libzimg`, `--enable-libass`, `--enable-libfreetype`, and
  `--enable-ffnvcodec --enable-cuda --enable-cuda-llvm --enable-cuvid --enable-nvdec --enable-nvenc` (`50-ffnvcodec.sh`).
- `libavfilter/allfilters.c` at the tag lists each filter above unconditionally (no `CONFIG_UNSTABLE` guard in `allfilters.c` or
  `allcodecs.c`), and `allcodecs.c` has `ff_libx264_encoder`, `ff_h264_nvenc_encoder`, `ff_aac_encoder`. Audio decoding of the listed
  music formats uses FFmpeg's native decoders.
- It is a separate program run as a child process; the licence statement of the media image already covers GPL-3.0.

So every encoder, filter and option the render uses exists in that build. **Not settled by reading:** that the output is equivalent to
the Debian trixie 7.1 build the render image uses today (different FFmpeg major, different x264). Measurement (W1): render the golden
slideshow and one beat analysis with both binaries; compare streams, duration, frame count and per-frame SSIM (not bytes). P2 owns the
licence test and the `ATTRIBUTION.md` line. ffprobe is not needed (`Dockerfile:300-301`).

## 7. FAISS (question 7)

- `faiss-gpu-cu12==1.14.1.post1` (https://pypi.org/pypi/faiss-gpu-cu12/1.14.1.post1/json, uploaded 2026-03-07, MIT): `requires_python
  >=3.10,<3.14`; `requires_dist`: `numpy<3,>=2`, `packaging`, `nvidia-cuda-runtime-cu12>=12.1.105`, `nvidia-cublas-cu12>=12.1.3.1`. The
  wheel is 48.4 MB. pip takes the newest of the two CUDA libraries today: `nvidia-cublas-cu12` 12.9.3.13 is 581.2 MB and
  `nvidia-cuda-runtime-cu12` 12.9.79 is 3.5 MB (compressed). These are different distributions from torch's CUDA 13 `nvidia-cublas`, so
  both sets install side by side; the ML layer, built on the runtime layer, carries both.
- No CUDA 13 wheel exists: `faiss-gpu-cu13` is not on PyPI (404); the Di-Is project's newest is `faiss-gpu-cu12` 1.14.1.post1
  (and `-cu11`). The official project now publishes pip wheels: `faiss-gpu` 1.16.0 (uploaded 2026-11-10, MIT,
  https://pypi.org/pypi/faiss-gpu/json, wheel 137.0 MB) requires `nvidia-cuda-runtime-cu12<13,>=12.6`, `nvidia-cublas-cu12<13,>=12.6`,
  `nvidia-curand-cu12<11,>=10.3.7`: still CUDA 12. FAISS's `INSTALL.md` at v1.16.0
  (https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.0/INSTALL.md) offers CUDA 13.2 only as the conda package
  `faiss-gpu-cuvs`. `faiss-cpu` 1.16.0 has a 19.5 MB wheel and requires only `numpy` and `packaging`. Newer than our pin; not applied
  here (LANE_RULES section 3).
- **The card's rule gives: keep `faiss-gpu-cu12`** (no same-release CUDA 13 wheel).
- **Evidence for the owner (F3).** The only code that can take the GPU index is `src/services/near_duplicates/candidates.py:41-46`
  (`use_gpu and hasattr(faiss, 'StandardGpuResources')`); its parameter defaults to `False` and both callers
  (`src/services/near_duplicates/build.py:33,63`) omit it. The five other FAISS users call CPU classes only (`IndexFlatIP`,
  `IndexFlatL2`, `IndexIVFFlat`, `Kmeans`, `serialize_index`). The GPU clustering of the 0.6.0 decision is cuML (not installed). Nothing
  here changes the rule; the numbers show why the api image may miss bar B1 and where the W1 per-package list will point.

Measurement (W0/W1): installed sizes of `nvidia/cublas`, `nvidia/cuda_runtime` and `faiss` in the api image, from `du -sk` of its
site-packages.

## 8. tritonclient extras (question 8)

`rg 'tritonclient[.a-z_]*'` over `src/`, `scripts/curation`, `scripts/db`, `scripts/library`, `scripts/healthcheck`, `export/`, `docker/`:
`tritonclient.grpc` (10 modules), `tritonclient.grpc.aio` (6), `tritonclient.utils` (9), and the bare package. No `tritonclient.http`,
no shared-memory or CUDA shared-memory module. (`scripts/bench/` and `tests/` use more; they are not shipped in the api image.)

`tritonclient` 2.75.0 (https://pypi.org/pypi/tritonclient/2.75.0/json): base `ml-dtypes<=0.5.4`, `numpy`, `python-rapidjson`,
`urllib3>=2.0.7`. `[grpc]`: `grpcio>=1.81.1`, `numpy`, `packaging`, `protobuf<7,>=6.30.0`, `python-rapidjson`. `[all]` adds, over
`[grpc]`: `aiohttp` (also a direct pin, `scripts/curation/worker/runner.py` imports it), `cuda-python` (13.5.0, requires `cuda-bindings`,
`cuda-core`, `cuda-pathfinder`), `geventhttpclient`, `greenlet`, and `perf-analyzer` (2.61.0, 9.7 MB wheel). So `[grpc]` is enough; the
ML bake-off file (`scripts/curation/bakeoff/requirements.txt:20`, `tritonclient[all]>=2.40`) and `pyproject.toml:35` name `[all]` too and
follow B1's choice. The installed saving is the `cuda-python` stack and `perf-analyzer`; W0's per-package list gives the size.

## 9. The trainer on Python 3.13 (question 9)

| Package | Evidence |
|---|---|
| albumentations 2.0.8 | `requires_python >=3.9`; classifiers 3.9 to 3.13; requires `opencv-python-headless>=4.9.0.80` (https://pypi.org/pypi/albumentations/2.0.8/json) |
| MLflow 3.18.0 | `requires_python >=3.10`, no upper bound, classifier lists only 3.10 (https://pypi.org/pypi/mlflow/3.18.0/json). `scripts/curation/bakeoff/requirements.txt:18` installs the same `mlflow==3.18.0` into the evaluator image on 3.13 (`Dockerfile:184-203`), which the chapter's table sizes at 9.77 GB: it installs there |
| Ultralytics 8.4.220 | classifiers 3.8 to 3.15; the API images run it on 3.13 today (https://pypi.org/pypi/ultralytics/8.4.220/json) |
| torch 2.15.0 | cp313 wheels on PyPI (539 MB) and on the cu132 index |
| onnxruntime-gpu 1.30.0 | `requires_python >=3.11` |

**3.14-only code.** All 19 files of `docker/trainer/*.py` start with `from __future__ import annotations`, so 3.14's deferred annotations
cannot be relied on; all parse with a 3.12 grammar (a 3.14-only syntax such as `except A, B:` would not); an `rg` for 3.14 library
names (`annotationlib`, `compression.zstd`, `string.templatelib`, `concurrent.interpreters`, `uuid7`, `Path.copy`/`move`, ...) over
`docker/trainer` and `src/` finds none. The `src/` subset the trainer imports already runs on 3.13 in the API image.

**Same CUDA?** The PyPI `torch==2.15.0` wheel and `torch-2.15.0+cu132` of the index (its `.metadata`, https://download-r2.pytorch.org/whl/cu132/)
carry the same `Requires-Dist` lines (`cuda-toolkit[...]==13.2.2`, `nvidia-cudnn-cu13==9.26.0.51`, `nvidia-nccl-cu13==2.30.7`,
`triton~=3.9.0`, ...), and the same size to within 1,817 bytes (539,167,086 PyPI; 539,168,903 index); the hashes differ (the local
version label). Binary identity is not proven by metadata. Measurement (W1): `python -c "import torch; print(torch.version.cuda,
torch.backends.cudnn.version())"` in both images.

Smaller notes for P1: the trainer pins `pynvml==13.0.1`, a wrapper that requires `nvidia-ml-py>=12.0.0` (https://pypi.org/pypi/pynvml/13.0.1/json);
on the ML layer `nvidia-ml-py` already provides the `pynvml` module the trainer imports, so the line is redundant. The trainer
installs Ultralytics from a git commit (`docker/trainer/Dockerfile:64-72`); the card says PyPI.

## 10. Polygraphy or the Python builder for the PE engines (question 10)

Today's call (`scripts/lib/model_setup.sh:326-338`, run in `triton-server`): `trtexec --onnx=<file> --saveEngine=<plan>
--minShapes=images:1x3xSxS --optShapes=images:8x3xSxS --maxShapes=images:Bx3xSxS --memPoolSize=workspace:<n>G --skipInference`, where S
is `_ms_pe_size` and B is `trt_max_batch`. The TensorRT install page: "Pip wheels do not include trtexec"
(https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html, TensorRT 11.5.0, read 2026-11-30), so the
export image (a pip install) cannot run it and must build through the Python API.

**What exists in `export/`.** The Python builder is written out five times, each time the same few calls: `export/yolo_trt_build.py:20-38,69-112`
(YOLO, fixed 640), `export/export_mobileclip_image_encoder.py:334-349`, `export/scrfd_triton.py:81-99`,
`export/export_paddleocr_det.py:176-196`, `export/export_paddleocr_rec.py:285-289`: `builder.create_optimization_profile()`,
`profile.set_shape(name, min, opt, max)`, `config.add_optimization_profile`, `config.set_memory_pool_limit(WORKSPACE, bytes)`,
`builder.build_serialized_network`. `export/trt_utils.py` supplies `create_explicit_network`, `validate_serialized_engine` (deserializes)
and `atomic_write_plan` (validate, temp file, `os.replace`). There is no PE builder, and no helper that takes shapes.

**Polygraphy 0.53.6** (wheel read: https://pypi.org/pypi/polygraphy/0.53.6/json, `polygraphy/backend/trt/*.py`, `tools/args/backend/trt/*.py`;
its changelog https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/CHANGELOG.md shows TensorRT 11 handling in 0.53.5, and the
config code branches on `trt.__version__ < 11.0`):

| trtexec flag | Polygraphy CLI (`polygraphy convert X.onnx --convert-to trt -o model.plan`) | Python API |
|---|---|---|
| `--minShapes/--optShapes/--maxShapes` | `--trt-min-shapes images:[1,3,S,S]`, `--trt-opt-shapes images:[8,3,S,S]`, `--trt-max-shapes images:[B,3,S,S]` | `Profile().add('images', min=(1,3,S,S), opt=(8,3,S,S), max=(B,3,S,S))` in `CreateConfig(profiles=[...])` |
| `--memPoolSize=workspace:<n>G` | `--pool-limit workspace:<n>G` (K, M, G suffixes) | `CreateConfig(memory_pool_limits={trt.MemoryPoolType.WORKSPACE: n << 30})` |
| `--skipInference` | `convert` never runs inference | `EngineBytesFromNetwork(NetworkFromOnnxPath(path), config=...)` returns bytes |
| strongly typed (TRT 11 default) | `--strongly-typed` exists; leave unset unless W1 shows the plan differs | `NetworkFromOnnxPath(path, strongly_typed=...)`, default `False` |
| `--saveEngine` | `-o` | `SaveEngine` writes in place; for the validated atomic install use `export/trt_utils.atomic_write_plan(bytes, path)` |

**Recommendation for T1.** Polygraphy is already pinned (`requirements-export.txt`) and used for the PE text plan
(`export/pe_text_engine.py`, `TrtRunner`); use the Python API form with `atomic_write_plan`, so no sixth copy of the builder is written
and the existing validated atomic install is kept. The five existing hand-written builders are out of T1's scope; list them to the
coordinator as one follow-up. The GPU the engine is built on is the one visible to the process (`CUDA_VISIBLE_DEVICES`), as for every
other export step (`_ms_build_gpu_id`). Newer release noticed: Polygraphy 0.53.9 (2026-11-16); not applied.

Measurement (W1, GPU 0): build `pe_image_encoder` and `pe_crop_encoder` both ways (the W0 `trtexec` plan and the Polygraphy plan) and
compare input and output tensor names, dtypes, shapes, the optimization profile, and the outputs of one fixed batch (cosine of each
row); decide `--strongly-typed` from the first run.

**The TensorRT stamp** (`scripts/lib/model_stamps.sh:95-99`, `_ms_trt_version`) reads the banner of `trtexec --help` and records
`v<digits>`; every installer test fixture uses `v110100` (`tests/installer/test_model_setup.py:360`, `test_engine_stamps.py`). The
export image's package gives `tensorrt.__version__` = `11.5.0.63` (the string the engine rows of the database already store,
`export/engine_facts.py:103`; `tests/fixtures/export_env.py:49`). `INTERFACE.md` section 5 chooses
`python -c "import tensorrt; print(tensorrt.__version__)"`. The two forms are different strings, so every stamp an existing install
holds mismatches once and its engines rebuild (F4). T1 should either accept that and say so in the CHANGELOG, or derive the old form
(`v` + `%d%02d%02d` of the first three fields; the format is read from this repo's sed and fixtures, not from NVIDIA's documentation).

## 11. Lingua (question 11)

Source: the 2.2.0 release page and its long description (https://pypi.org/pypi/lingua-language-detector/2.2.0/json, Python
`>=3.12`, no runtime dependency).

- **A smaller install?** The README's install section is `pip install lingua-language-detector`; the wheel bundles all language
  models (170.33 MB for cp313 manylinux x86_64; every platform wheel is about the same size). No subset wheel or extra is documented. The
  documented levers are run-time memory only: `LanguageDetectorBuilder.from_languages(...)`, `.with_low_accuracy_mode()` (loads "only a
  small subset of the language models"; short texts under 120 characters lose accuracy), and lazy loading by default (section 11.4,
  eager `with_preloaded_language_models()`); "multiple instances of `LanguageDetector` share the same language models in memory" within a
  process. None of them shrinks the image.
- **py3langid 0.4.0** (https://pypi.org/pypi/py3langid/0.4.0/json): wheel 4.6 MB, requires `numpy>=2.0.0`, BSD-3-Clause.
- **Sizes and memory, from chapter 10's lane L-ML read (not measured here):** Lingua about 292 MB installed and 22 MB resident per
  process; py3langid 4.5 MB installed and 93 MB per process. The `api-py` worker count is `WEB_CONCURRENCY=${API_WORKERS:-8}`
  (`docker-compose.yml:468`), so 8 by default: Lingua 8 x 22 = 176 MB resident, py3langid 8 x 93 = 744 MB. Image bytes favour
  py3langid (about 288 MB less installed); memory favours Lingua (568 MB less across the 8 workers). It lands in the runtime set only; the
  base commit has no `lingua` line yet (L-ML adds it).
- **Rule for B1** (as the card words it): stay on Lingua while the api image meets bar B1 (3.0 GB) at W1; replace by py3langid only if it
  does not, under L-ML's own tests. Do not decide from this note: the W1 per-package list shows whether the api image is over.

## 12. Ultralytics 8.4.220's own requirements (question 12)

`requires_dist` of 8.4.220 (https://pypi.org/pypi/ultralytics/8.4.220/json): `numpy>=1.23.0`, `matplotlib>=3.3.0`,
`opencv-python!=4.13.0.90,>=4.7.0`, `pillow>=7.1.2`, `requests>=2.23.0`, `torch>=1.8.0`, `torchvision>=0.9.0`, `psutil>=5.8.0`,
`polars>=0.20.0`, `nvidia-ml-py>=12.0.0`, `ultralytics-thop>=2.2.4` (requires `numpy`, `torch`), `ultralytics-platform>=0.1.102`
(requires `httpx>=0.28,<1`; 0.1.125 is current, wheel 0.11 MB, AGPL-3.0). `polars` 2.2.0 is a 1.0 MB shim that requires
`polars-runtime-32==2.2.0`.

**The two installs today.**

- Root `Dockerfile:134-140`: `requirements.txt` names `ultralytics==8.4.220` and `opencv-python==5.1.0.95` (the GUI wheel), plus
  `matplotlib`, so the single OpenCV is `opencv-python`, which is why the base stage carries `libgl1` and `libglib2.0-0t64`
  (`Dockerfile:53-54`).
- `docker/trainer/Dockerfile:68-72`: first `pip install -r requirements.txt` (which has `opencv-python-headless==5.1.0.95`), then
  `pip install "ultralytics @ git+...@<sha>"` with its dependencies. pip sees the requirement `opencv-python`, which the headless
  distribution does not satisfy, and installs it too, so the trainer very probably holds both `opencv-python` and
  `opencv-python-headless` (both own `cv2/`). Inferred from pip's rules; W0 confirms with `pip list` in the image.

**The documented way to a headless-only install.** Ultralytics publishes `ultralytics-opencv-headless` for containers: "install the
variant that depends on `opencv-python-headless` to avoid libGL errors ... It provides the same functionality and API as
`ultralytics`" (https://docs.ultralytics.com/quickstart/, latest, read 2026-11-30). Release 8.4.220 exists
(`ultralytics_opencv_headless-8.4.220-py3-none-any.whl`, 1.47 MB, AGPL-3.0,
https://pypi.org/pypi/ultralytics-opencv-headless/json); its `requires_dist` is the list above with `opencv-python-headless` for
`opencv-python`. The import name stays `ultralytics`. This keeps the version (no pin changes, LANE_RULES item 3.2) and changes only the
distribution name, so `tests/test_requirements_contract.py` and `pyproject.toml` follow B1's choice. The other documented route is
`pip install ultralytics==8.4.220 --no-deps` plus every dependency above listed by hand, which re-creates this list in a file:
not recommended.

**What `requirements-ml.txt` must pin (exact):** `ultralytics-opencv-headless==8.4.220`, `opencv-python-headless==5.1.0.95` (the trainer's
existing pin, same version number as the runtime's `opencv-python`), `matplotlib==3.11.2` (moved), `polars`, `ultralytics-thop`,
`ultralytics-platform` (versions from the W0 `pip freeze` of the evaluator image, so no pin moves), plus `pandas==3.1.1` (moved; MLflow
`pandas<4`, installed by the bake-off and the trainer, so one pin in the ML file serves both), `torch==2.15.0`, `torchvision==0.29.1`,
`onnxruntime-gpu==1.30.0`. `nvidia-ml-py==13.615.71` stays a runtime pin. `numpy` and `requests` are runtime pins.

**The planner's "drop" packages.** `matplotlib` and `pandas` are "move to ML" (both required by Ultralytics or MLflow, which are ML).
`seaborn` is the only true drop of the three (no importer, no requirer). Side effect for B1 to measure: with the headless wheel in the ML
layer, `libgl1` (and perhaps `libglib2.0-0t64`) in the base stage serve no kept package; candidates to drop from `base` with the closure
proof.

## 13. Packages the runtime gets only by accident (question 13)

The AST walk of every module the API-image services run (`src/`, `scripts/curation/worker`, `scripts/db`, `scripts/healthcheck`,
`scripts/flower`, `scripts/library`; third-party top-level imports, lazy imports included) gives these distributions; all are named in
`requirements.txt` except the two marked:

| Imported name | Distribution | Named directly? |
|---|---|---|
| `grpc` (`src/utils/retry.py:13`, `src/clients/triton_deadline.py:13`, `src/clients/frame_engine.py:29`) | `grpcio` | **no**: arrives with `tritonclient[all]` (and `[grpc]`) |
| `pynvml` (`src/tasks/runtime/gpu_app.py:245`, the new A1 caller in the API process) | `nvidia-ml-py` | **no**: today only Ultralytics requires it (and `requirements-export.txt` names it for the export image) |
| `PIL`, `pydantic`, `pydantic_settings`, `starlette`, `numpy`, `scipy`, `sklearn`, `umap`, `joblib`, `faiss`, `onnx`, `yaml`, `requests`, `httpx`, `httpcore`, `aiohttp`, `boto3`, `botocore`, `docker`, `cachetools`, `structlog`, `tenacity`, `orjson`, `psutil`, `prometheus_client`, `kombu`, `celery`, `redis`, `psycopg`, `sqlalchemy`, `alembic`, `asgi_correlation_id`, `cryptography`, `google` (`google-auth`), `google_auth_oauthlib`, `oauthlib`, `icalendar`, `recurring_ical_events`, `caldav`, `lxml`, `holidays`, `dateparser`, `gpxpy`, `imohash`, `rapidfuzz`, `exiftool`, `transformers`, `tritonclient` | the pin of the same name | yes |
| `torch`, `ultralytics`, `onnxruntime` | `torch`, `ultralytics`, `onnxruntime-gpu` | named, but ML-only after A1 and A2 (`health.py:21`, `model_export.py:52-53`, `probe_models.py:74,116,285,376`) |
| `core` (`pe_encoder.py:215`), `beat_this`, `cuml`, `cupy`, `_typeshed` | `perception_models`, `beat-this`, none, `cupy-cuda13x`, none | lazy or guarded; `core` leaves the API closure with A1 |

Needed but not imported (correct dependencies of named packages, no accident): `numba` and `pynndescent` (by `umap-learn`), `tokenizers`
and `safetensors` (by `transformers`), `protobuf`, `python-rapidjson` and `urllib3` (by `tritonclient`), `tqdm` (by `transformers`,
`huggingface-hub`, `umap-learn`).

`tests/test_dependency_manifest.py` `_ALLOWLIST` (B1 owns it): `pynvml` goes with A1 (it becomes a direct pin); `core` goes with A1
(no importer left in `src/`); `mlflow` has no importer in `src/` any more (a stale entry); `PIL` says "transitive of ultralytics" but
`pillow==13.0.0` is a direct pin (stale reason); `pydantic` and `docker` are direct pins (reasons stale); `grpc` stays a legitimate
entry unless B1 adds `grpcio` as a direct pin (the card's choice).

## Other findings for the coordinator

- **F1. `seed_docs_run_results.py` loses `matplotlib` in the api image** (section 1). Options: run it in the ML image
  (`docker exec <ml container> ...`, then the docs and `frontend/scripts/docs_screenshots/seed.py` name that container), or keep
  `matplotlib` in the runtime. No card owns it; it is not a product path.
- **F2. `export/preflight.py:38-45` needs torch CUDA** and no card owns the file. Needed if export moves to CPU torch (B1 or T1).
- **F3. The FAISS GPU path is never taken** (section 7). If the owner decides the GPU index is not worth the CUDA 12 libraries in
  every Python image, `faiss-cpu` (19.5 MB) serves every call site in `src/`; that is a product decision for the owner, not this note.
- **F4. The TensorRT stamp format changes** (question 10).
- **F5. The SAM 3 pins `ftfy==6.1.1` and `numpy<2`**; any merge onto the ML layer is a knowing override (question 4).
- Newer releases noticed, not applied: `faiss-gpu`/`faiss-cpu` 1.16.0, Polygraphy 0.53.9, Ultralytics 8.4.224, `torchaudio` 2.11.1
  (the render's `2.11.0+cpu` pin is below it).

## Measurements the sources do not settle (coordinator runs them)

| When | What | Settles |
|---|---|---|
| W0 | `du -sk` of every site-packages entry per image (`nvidia/*`, `faiss`, `torch`, ...); `pip list \| rg opencv` in the trainer and the root images; `pip freeze` for the exact `polars`, `ultralytics-thop`, `ultralytics-platform` pins | questions 7, 8, 12; B1's pins |
| A1 test (no image) | the PE id fixture compared with the torch-free tokenizer, torch blocked | question 2 |
| W1 | CPU-torch export image: TensorRT builder opens on GPU 0, every engine builds, outputs equal W0's; size against the ML-layer parent | question 3 |
| W1 | segmenter on the ML layer with `--no-deps` SAM 3 and numpy 2.5.5: same boxes as W0 on public inputs | question 4 |
| W1 | beat analysis with `torchaudio==2.11.1` on torch 2.15.0 equals W0's | question 5 |
| W1 | golden slideshow and one beat decode with the jellyfin binary against Debian's: streams, duration, frames, per-frame SSIM | question 6 |
| W1 | Polygraphy-built PE plans against the `trtexec` plans: I/O contract, profile, outputs; `--strongly-typed` yes or no | question 10 |
| W1 | `torch.version.cuda` and cuDNN version, PyPI wheel against the cu132 wheel | question 9 |
| W1 | api image size with Lingua against bar B1 (3.0 GB); per-package list | question 11 |
| W1 | trainer run on Python 3.13 end to end | question 9 |

## Decision table: every package of the two requirement files

"Today's file": R = `requirements.txt`, E = `requirements-export.txt`, D = the root `Dockerfile` (git install). Decisions are `keep (runtime)`,
`move to ML`, `move to export`, `drop`. "Imports" lists the shipped modules; "required by" lists pinned packages (extras that the pin
asks for included).

| Package | File | Decision | Evidence |
|---|---|---|---|
| fastapi 0.165.0 | R | keep (runtime) | imported by 170 modules of `src/` |
| starlette 1.10.0 | R | keep (runtime) | `src/core/request_origin.py`; required by fastapi, asgi-correlation-id |
| uvicorn[standard] 0.55.0 | R | keep (runtime) | compose `command`; no import |
| python-multipart 0.0.34 | R | keep (runtime) | no import; the form-parsing dependency of the upload routes (FastAPI) |
| orjson 3.13.0 | R | keep (runtime) | `src/app/factory.py`, `src/core` |
| pydantic 2.14.4, pydantic-settings 2.16.3 | R | keep (runtime) | `src/config/settings.py` and 193 modules |
| ultralytics 8.4.220 | R | move to ML | `probe_models.py` (A2), `model_export.py` (A1), bake-off; distribution `ultralytics-opencv-headless` (q12) |
| tritonclient[all] 2.75.0 | R | keep (runtime), as `[grpc]` | `tritonclient.grpc`, `.utils` only (q8) |
| onnx 1.21.0 | R | keep (runtime) | `src/utils/uint8_input.py`, `src/services/training/onnx_head.py` (promote path) |
| onnxruntime-gpu 1.30.0 | R | move to ML | `probe_models.py:376`, bake-off, export; modelopt needs `>=1.29,<1.31` |
| torch 2.15.0, torchvision 0.29.1 | R | move to ML | `health.py` (A1), `probe_models.py` (A2); required by ultralytics, timm, open-clip-torch |
| opencv-python 5.1.0.95 | R | move to ML (as `opencv-python-headless`) | no import in `src/`; bake-off `cv2`; required by ultralytics (q12) |
| pillow 13.0.0 | R | keep (runtime) | 7 modules of `src/` (labeling, render, probe); required by ultralytics, torchvision, matplotlib |
| numpy 2.5.5, scipy 1.18.1 | R | keep (runtime) | 77 modules; `src/domain/group_lineage.py`; required by scikit-learn, umap-learn |
| requests 2.34.2 | R | keep (runtime) | calendar, periodic; required by docker, ultralytics |
| aiohttp 3.14.5 | R | keep (runtime) | `scripts/curation/worker/runner.py` |
| httpx 0.29.0, httpcore 1.0.9 | R | keep (runtime) | `src/services/labeling`, `scripts/curation/worker`; `vlm_pinning.py` |
| boto3 1.44.13, botocore 1.44.13 | R | keep (runtime) | `src/clients/s3_client.py`, object store |
| matplotlib 3.11.2 | R | move to ML | only `scripts/curation/seed_docs_run_results.py` (F1); required by ultralytics, MLflow |
| seaborn 0.13.2 | R | drop | no importer; required by nothing |
| pandas 3.1.1 | R | move to ML | importers only `scripts/bench/vectordb`; required by MLflow 3.18.0 (`pandas<4`) |
| psutil 7.2.2 | R | keep (runtime) | `src/routers/health.py:20` |
| tqdm 4.70.1 | R | keep (runtime) | required by transformers, huggingface-hub, umap-learn; direct importer is `scripts/resize_images.py` (not shipped) |
| tabulate 0.10.0 | R | drop | no importer; required by nothing |
| pyyaml 6.0.4 | R | keep (runtime) | `dataset_import/yolo.py`, `safe_yaml.py`; required by uvicorn[standard], transformers |
| cachetools 7.3.4 | R | keep (runtime) | `src/services/curation` (4 modules); MLflow skinny needs `<8` |
| structlog 26.1.0 | R | keep (runtime) | 9 modules |
| tenacity 9.2.1 | R | keep (runtime) | 9 modules |
| prometheus-client 0.26.0 | R | keep (runtime) | 17 modules; required by flower |
| transformers 5.24.1 | R | keep (runtime) | `src/utils/cache.py:31` (`CLIPTokenizer`); no torch needed (q2) |
| rapidfuzz 3.14.6 | R | keep (runtime) | `src/domain/region_text.py` |
| timm 1.0.31 | R | move to export | no importer in shipped code; required by open-clip-torch only |
| huggingface_hub 2.5.0 | R | keep (runtime) | required by transformers (`>=1.31`); the `Dockerfile` builder uses it for the tokenizer snapshot |
| ftfy 6.3.1 | R | keep (runtime), conditional | no importer; needed if A1's PE ids need `ftfy.fix_text` (q2), else move to export (open-clip-torch requires it) |
| open-clip-torch 4.2.2 | R | move to export | importers `export/` (2 files); no shipped runtime module |
| cupy-cuda13x 14.2.0 | R | drop | only behind `import cuml` (not installed); the export image gets it from `nvidia-modelopt[onnx]` |
| faiss-gpu-cu12 1.14.1.post1 | R | keep (runtime) | 6 call sites; no CUDA 13 wheel (q7) |
| imohash 1.1.0 | R | keep (runtime) | `src/domain/content_ref.py` |
| pyexiftool 0.5.6 | R | keep (runtime) | `src/clients/exiftool_client.py` |
| gpxpy 1.6.2 | R | keep (runtime) | `src/domain/gps_track.py` |
| einops 0.8.2 | R | move to export | `export/pe_rearrange_shim.py`; required by `perception_models` and Beat This! (own image pins) |
| regex 2026.11.25 | R | keep (runtime) | required by transformers and dateparser; exact pin kept |
| scikit-learn 1.9.1 | R | keep (runtime) | 6 modules (clustering, memories ranking) |
| umap-learn 0.6.0 | R | keep (runtime) | `src/services/curation/clustering`; brings numba and pynndescent |
| hdbscan 0.8.44 | R | drop | only `scripts/research/baselines.py`; required by nothing |
| joblib 1.6.0 | R | keep (runtime) | `umap_state.py`; required by scikit-learn |
| docker 7.2.0 | R | keep (runtime) | `src/services/periodic/gpu_arbiter_docker.py:20` (module level) |
| SQLAlchemy[asyncio] 2.1.9, alembic 1.20.1, psycopg[c] 3.3.9 | R | keep (runtime) | 642, 66 and 8 modules |
| celery[redis] 5.7.0, kombu 5.7.0, billiard 4.3.2, redis 8.2.0 | R | keep (runtime) | `src/tasks`, `src/clients/task_queue.py`; billiard required by celery |
| asgi-correlation-id 5.0.1 | R | keep (runtime) | `src/app/factory.py` |
| flower 2.2.0 | R | keep (runtime) | compose service `flower` |
| cryptography 50.0.2 | R | keep (runtime) | `src/services/library/calendar/secrets.py` |
| google-auth 2.63.1, google-auth-oauthlib 1.5.0, oauthlib 4.0.1 | R | keep (runtime) | `google_api.py` |
| holidays 0.109 | R | keep (runtime) | `src/domain/holidays.py` |
| icalendar 7.3.2, recurring-ical-events 3.8.2 | R | keep (runtime) | `src/services/library/calendar/ics.py`, `caldav.py` |
| tzdata 2026.6, x-wr-timezone 2.0.1 | R | keep (runtime) | required by icalendar and recurring-ical-events |
| dateparser 1.5.1 | R | keep (runtime) | `src/domain/query_sentence_dates.py` |
| pytz 2026.6, tzlocal 5.4.5 | R | keep (runtime) | required by flower, dateparser; celery |
| caldav 3.7.0a0 | R | keep (runtime) | `src/services/library/calendar/caldav.py` |
| calendaring-config 0.5.0, dnspython 2.9.2, icalendar-searcher 1.3.0, lxml 6.2.0 | R | keep (runtime) | required by caldav; `lxml` imported by `caldav.py` |
| perception_models (git, `--no-deps`) | D | move to export | only importer `pe_encoder.py:215` (A1 replaces it); export imports `core` (4 files) |
| lingua-language-detector 2.2.0 | R (L-ML) | keep (runtime) | search in `api-py` only (q11); not yet at this base |
| nvidia-ml-py 13.615.71 | E | keep (runtime), moved to R | `src/tasks/runtime/gpu_app.py:245` (`pynvml`), reached in the API process by A1; today required by Ultralytics; delete the E line |
| tensorrt-cu13 11.5.0.63 | E | move to export (stays) | `export/trt_utils.py`, `engine_facts.py`; pip wheels carry no `trtexec` |
| nvidia-modelopt[onnx] 0.48.0 | E | keep (export) | AutoCast in four export scripts; requires torch>=2.8, cupy-cuda13x, onnxruntime-gpu `>=1.29,<1.31` |
| polygraphy 0.53.6 | E | keep (export) | `export/pe_text_engine.py`; T1's PE builder (q10); required by modelopt[onnx] |
| onnx-graphsurgeon 0.6.1, onnxsim 0.8.1, onnxslim 0.1.99, onnxscript 0.7.2 | E | keep (export) | modelopt[onnx] and the export scripts; `onnxslim` is also named by the bake-off and trainer files (one pin in the ML file if B1 wants a single copy) |

## Reproduce

All of it works from a clean checkout of `8061fa097` and network access; nothing needs a build.

```bash
# package metadata (one request per pin; extras read from requires_dist)
curl -sS https://pypi.org/pypi/<name>/<version>/json
# importers of a package in the shipped trees
rg -n --glob '*.py' '^\s*(import|from)\s+<module>(\.|\s|$)' src scripts/curation scripts/db scripts/healthcheck scripts/flower scripts/library
# the PE and snapshot BPE comparison (standard library only)
curl -sSL -O https://raw.githubusercontent.com/facebookresearch/perception_models/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder/bpe_simple_vocab_16e6.txt.gz
curl -sSL -o merges.txt https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/merges.txt
# SAM 3 dependency lines at both commits
curl -sS https://raw.githubusercontent.com/facebookresearch/sam3/f1647e8d0c1d280991f4d1b7d974c2704537fe66/pyproject.toml
curl -sS https://raw.githubusercontent.com/facebookresearch/sam3/31cb7e624e4fe95301b1be1d4e809111593d2e45/pyproject.toml
# the wheel index and wheel metadata
curl -sS https://download.pytorch.org/whl/cu132/torchaudio/
curl -sSL https://download-r2.pytorch.org/whl/cu132/torchaudio-2.11.1%2Bcu132-py3-none-manylinux_2_28_x86_64.whl.metadata
```
