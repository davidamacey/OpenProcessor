# OpenProcessor segmenter

`op-segmenter`: promptable segmentation with Meta's SAM 3, served from Rust
([`engine/crates/op_segmenter`](../../engine/crates/op_segmenter) over
[`op_segment`](../../engine/crates/op_segment) and the
[sam3rs](https://github.com/avencera/sam3rs) runtime, no PyTorch). It serves three
callers:

- the **image engine**: its `SegmentPrompt` method sends the picture and the prompts over gRPC and gets masks
  back ([Vision methods](../../docs-site/docs/reference/vision-methods.mdx#prompts-and-masks));
- the **segmenter leg of the curation detection cascade**: when the primary detector misses a region
  or the VLM rejects its candidate, the detection worker
  ([`scripts/curation/worker/client.py`](../../scripts/curation/worker/client.py)) sends that crop
  here with `POST /segment`. See [`docs/CURATION.md`](../../docs/CURATION.md).
- the **open-vocabulary pass**: the API sends one stored photo with every prompt of the active
  prompt set in one `POST /segment/prompts` call, so the image is encoded once however many prompts
  the set has ([Open-vocabulary detection](../../docs-site/docs/guides/open-vocabulary.mdx)).

**The service is domain-neutral.** `text_prompt` is required in every request; there are no class
names, dataset paths or thresholds baked in.

## API

Failures answer `{"detail": ...}`: 422 for a body or number out of range, 400 for an image that
cannot be read, 503 while the model is not ready (with the reason) or the queue is full
(`Retry-After`), 504 after the 120 s request timeout.

### `GET /health`

```jsonc
{
  "status": "healthy",          // or "loading", or "not_ready" with a reason
  "reason": null,
  "model": "sam3",
  "device": "cuda:0",
  "loaded": true,               // false while an on-demand model is not on the card
  "instances": 1,               // 1 when loaded, else 0: one model thread
  "max_candidates": 128,
  "default_min_score": 0.5
}
```

### `POST /segment`

One prompt on one image.

```jsonc
{
  "crop_jpeg_b64": "<base64 jpeg or png>",   // a data: prefix is tolerated
  "text_prompt": "shipping label",            // REQUIRED, no default
  "max_candidates": 4,                        // optional, top-K by score, 1 to 128
  "min_score": 0.4,                           // optional; the model's own 0.5 is the lowest it can give
  "return_masks": false                       // optional: also return each candidate's mask_polygon
}
```

Returns `{candidates: [{bbox_norm, score, mask_iou, mask_polygon}], elapsed_ms, crop_size, prompt}`.
`bbox_norm` is `[x1, y1, x2, y2]` normalized to the submitted image, clamped, corners ordered.
`mask_iou` is the mask's rectangularity (mask area over the area of its own tight box).
`mask_polygon` (only with `return_masks`) is the largest outer contour, at most 256 points, or
`null` when the contour degenerates.

### `POST /segment/prompts`

One image, 1 to 32 prompts, the image encoded once.

```jsonc
{
  "crop_jpeg_b64": "<base64 jpeg or png>",
  "prompts": [{"text_prompt": "traffic cone", "max_candidates": 20, "min_score": 0.5}],
  "return_masks": true
}
```

Returns `{results: [{prompt, candidates, error}], crop_size, elapsed_ms}`, one result per prompt in
the request's order. A prompt that fails alone (a bad prompt, a model failure) carries its `error` in
its own slot and the others are still answered; more than 32 prompts, or none, is 422. The API's
client treats any slot's `error` as a failure of the whole image, so a prompt that was not answered
never reads as "no hit".

There is no batch route: `POST /segment/batch` of the Python service was never called and is gone.

### Loading on demand

With `SEGMENTER_LOAD=on_demand` the model is loaded when a request needs it and takes no card memory until then.
`SEGMENTER_IDLE_UNLOAD_S` gives the memory back after that long without work, never during a job or with one
waiting. Before each load the service reads the card's free memory (NVML) and refuses the load unless
`SEGMENTER_NEED_MIB` and 1,024 MiB more are free; the next request asks again. It needs one visible card, or the
card's UUID in `CUDA_VISIBLE_DEVICES`.

`GET /health` then answers `status: "idle"` (not loaded; a request loads it) or `"waiting_for_memory"` (the last
load was refused), with `loaded: false` and `on_demand: true`, and `op-segmenter health` succeeds in both. A
`POST` waits up to 20 s for the load, then answers 503 with `Retry-After: 5`, as it does when the load is refused:
send it again. A 503 with `Retry-After` means busy, one without it means broken. The API and the curation workers
ask again for up to 3 minutes.

### gRPC: masks from words and clicks

A second port serves `op.segment.v1` for the engine
([`segment.proto`](../../engine/crates/op_segment_proto/proto/op/segment/v1/segment.proto) states every
field, limit and status): `State` says whether the model takes calls, and `Masks` answers up to 32
prompts, words or clicks, on one 1008x1008 picture with run lengths at the display size and outlines.
The picture last asked about stays encoded on the card, so a further click on it skips that step.
A call states which of the model thread's two queues it waits in (see [Sizing](#sizing)), and `State`
also says whether a job runs or waits.
`Load` and `Unload` load an on-demand model and give its memory back; a `State` with `leases` set holds the
segmenter's own loads back while the caller books the card. The engine of this release calls neither.
Neither port has a sign-in. The gRPC port is published on no host port; the HTTP port (`SEGMENTER_PORT`) is
published by a product install and not by `--tiers engine,segmenter`.

**Coordinate frame:** `bbox_norm` is normalized to the **submitted image**. When that image is a crop
of a larger frame, re-projecting to the source frame is the caller's job (the worker does it before
persisting).

## Build and run

The image is built from the repository root (BuildKit; the named build context carries the
retired-variable list the binary embeds):

```bash
docker build -f docker/segmenter/Dockerfile --build-context contracts_json=contracts/json \
  -t op-local/openprocessor-segmenter:dev .
```

Three stages on digest-pinned bases (the Dockerfile header says which): cuBLAS 13 from a
hash-pinned `nvidia-cublas` wheel ([`cuda-pins.txt`](./cuda-pins.txt)), `cargo build --release
--locked` of `op_segmenter`, and a `debian:trixie-slim` runtime that runs as a non-root user. The
image holds no weights and needs no Hugging Face token. The NVIDIA container toolkit mounts the
driver.

The weights are three files in one directory, mounted read-only at `SEGMENTER_MODEL_DIR`
(`model.safetensors`, `vocab.json`, `merges.txt`). The installer fetches them at pinned hashes.

## Environment

| Variable | Default | Purpose |
|---|---|---|
| `SEGMENTER_LISTEN_PORT` | `8000` | HTTP port inside the container. Distinct from `SEGMENTER_PORT`, the host-side port compose maps. |
| `SEGMENTER_GRPC_PORT` | `8001` | gRPC port inside the container, for the engine. Never publish it. |
| `SEGMENTER_LOG_LEVEL` | `info` | `error`, `warn`, `info`, `debug`, `trace` or `off`. |
| `SEGMENTER_MODEL_DIR` | `/models/sam3` | The directory with the three weight files. |
| `SEGMENTER_PRECISION` | `bf16` | `bf16`, `tf32` or `fp32`. |
| `SEGMENTER_LOAD` | `start` | `start` or `on_demand` (see [Loading on demand](#loading-on-demand)). The installer writes `on_demand` for `--tiers engine,segmenter` and the tiny and small footprints. |
| `SEGMENTER_IDLE_UNLOAD_S` | `0` | Seconds without work after which an on-demand model is given back; `0` never. |
| `SEGMENTER_NEED_MIB` | `3096` | Card memory one on-demand load is booked with. |
| `CUDA_CACHE_PATH`, `CUDA_CACHE_MAXSIZE` | `/var/cache/op-segmenter/cuda`, 2 GiB | The driver's compiled-kernel cache: sam3rs ships PTX for compute 8.0 and 12.0, so other cards compile it once; a volume here keeps the result across restarts. |

The pool and device settings of the Python service (`SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`,
`SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS`, `SEGMENTER_DEVICE`) are retired: the service refuses
to start while one is set (`src/config/retired_env.py`). The card is chosen by compose
(`SEGMENTER_GPU_ID`).

## Sizing

One model thread serves every request, behind two queues of 16 jobs each. The first holds the
engine's `live` and `interactive` calls, the second its `bulk` and `backfill` calls and the HTTP routes. A
waiting job of the first is taken before those of the second, and one of the second after 8 of the first. A job
runs to its end, and a caller that leaves takes its waiting job with it. A full queue is answered at once
(HTTP 503, gRPC `RESOURCE_EXHAUSTED`) and leaves the other one open. A panic of the model thread answers the
running and the waiting jobs and ends the process with a failure, so that compose starts it again. SAM 3 needs a card with compute capability 8.0 or newer (Ampere or later) and driver r580
or newer. VRAM and timings are measured at the release's Gate 2 and recorded in
[`docs/PERFORMANCE.md`](../../docs/PERFORMANCE.md).

## Attribution

See [`NOTICE`](./NOTICE) and [`ATTRIBUTION.md`](../../ATTRIBUTION.md): sam3rs is Apache-2.0, the SAM 3
weights are under Meta's SAM License, whose text the image carries at
`/usr/share/licenses/sam3/LICENSE`.
