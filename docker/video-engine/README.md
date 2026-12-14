# Video engine image

The video engine (`engine/video_engine/`, C++ on DeepStream 9.2 Service Maker) analyses many videos at
once on one card and streams each video's stills, boxes and ended tracks back over gRPC. This folder
holds its image: `Dockerfile` (stages `build`, `test-run`, `test`, `test-results`, `runtime`) and `entrypoint.sh`.

**The image is built locally and never pulled or pushed.** It stands on NVIDIA's DeepStream container,
whose licence governs redistribution (see `docs/research/video_engine.md`, Licence, and
`ATTRIBUTION.md`). No release script or workflow names it; `tests/compose/test_image_policy.py`
fails if one does.

## Build

From the repository root:

```bash
make video-engine-image                       # compose build of video-engine-0 (the dev overlay holds the build)

docker build -f docker/video-engine/Dockerfile --build-context engine_src=engine/video_engine \
  --target test -t op-video-engine-test:local docker/video-engine      # the unit tests (no GPU); fails when one fails

docker build -f docker/video-engine/Dockerfile --build-context engine_src=engine/video_engine \
  --target test-results --output type=local,dest=out/video-engine-ctest docker/video-engine
# the same tests, never failing the build: out/video-engine-ctest/ctest.xml is ctest's JUnit file (every case,
# passed or failed) and ctest.exit its exit code; the test round (scripts/test/round.sh) builds this target
```

The base image is pinned by digest (`ARG DS_BASE`). The `build` stage compiles with clang-tidy on; the
`test-run` stage runs `ctest` (no test needs a GPU). The `runtime` stage holds the binary, the parser
library, the configs and the entrypoint, and runs as uid 10001. Nothing walks the GStreamer registry
during a build: a plugin that fails to load without a GPU would be blacklisted into the image for good.

## Run

```bash
docker compose --profile video up -d video-engine-0          # one card (VIDEO_ENGINE_0_GPU_ID, default 0)
docker compose --profile video-second-gpu up -d video-engine-1   # a second card (default 2)
```

`entrypoint.sh` checks, in this order: exactly one GPU is visible; the TensorRT and CUDA versions are
readable; the model manifest is mounted at `/models/video`; every element of the chain loads from a
registry made at that moment. It then builds the TensorRT engines that are missing (`video_engine
--build-engines`, minutes on the first start) into the `openprocessor-video-engines` volume, under the
engine key

```text
trt<TensorRT>-cuda<CUDA>-sm<compute capability>-<card name>-b<slots>-<precision>-m<hash of manifest.json>
```

so another card, TensorRT, slot count, precision or model set builds again under a new folder. When a
build fails the engine still starts, reports itself not ready and names the missing engine in `Status`
(`not_ready_reason`); the healthcheck (`video_engine --probe`, exit 0 only when ready) stays red and no
video is accepted.

Settings (read by the entrypoint, never by C++): `OP_VIDEO_ENGINE_SLOTS` (16),
`OP_VIDEO_ENGINE_FRESH_SLOTS` (2), `OP_VIDEO_DETECTOR_PRECISION` (`fp16`); see `env.template`.

## The service

gRPC `op.video_engine.v1.VideoEngine` on 50051 (internal network only): `Analyse` (server stream per
video), `Status`, `Cancel`; the standard `grpc.health.v1.Health` service too. Messages up to 16 MiB.
Admission: K slots, `fresh_slots` of them held for `PRIORITY_FRESH`, a `solo` request runs with no
batch-mate, at most K requests wait and the next gets `RESOURCE_EXHAUSTED`. On SIGTERM the engine
refuses new videos and ends each running one at its next closed window with `UNAVAILABLE` and the time
to resume at; the compose `stop_grace_period` (45 s) is longer than the 30 s drain.
A call ends, and its slot and pipeline are released, when its client cancels, disconnects or passes
its deadline; as a safety net a call with no event written to its client for 600 s (`VE_IDLE_SECONDS`)
is cancelled by the engine and logged, which also frees a handler blocked writing to a client that
neither reads nor closes.

Prometheus metrics (`op_video_engine_*`) are on 8002 inside the container, published on loopback as
`VIDEO_ENGINE_0_METRICS_PORT` and `VIDEO_ENGINE_1_METRICS_PORT`.

## Stills

A still is the displayed frame at its own size. Each slot's `nvvideoconvert` turns the frame upright
(`flip-method`), and first cuts it to the container's frame size when the decoder's output is larger by
coding padding only. Some encoders code an 854x480 clip as 864x480 and write 854 only in the MP4 sample
entry; `nvv4l2decoder` then outputs 864 columns. The cut uses the same rule as FFmpeg's H.264 decoder
(container size not larger, same 16-pixel grid, kept from the top-left), so a still, its boxes and the
poster match the playback copy. The JPEG comes from the object encoder (`nvds_obj_enc_process`, whole
frame) at quality 95, the top of libjpeg's recommended range. On a discrete GPU its libjpeg encode is
always 4:2:0. The photo engine re-encodes the poster renditions from the still.

## Times

Every time the engine sends (a still's `t_s`, a window's and a track's start and end, the time to resume at)
and the request's `start_s` are seconds from the file's presentation start: the start FFmpeg gives the file,
the earliest start of its audio and video streams (libavformat `update_stream_timings`). FFmpeg's `-ss` counts
from it, and every copy FFmpeg writes (the HLS and remuxed versions, the analysis copy) starts at it, so a time
means the same frame in a still, a storyboard tile, a clip and the player. Each slot reads the start from the
demuxer's own pads, the sound's too; a buffer's PTS goes through its stream's `SEGMENT`
(`gst_segment_to_stream_time_full`) and the start is taken off. A video-only MP4 that opens with an empty edit
(set V's `netflix_meridian`, 16 ms) therefore shows its first frame at 0; a picture that starts after its sound
(an iPhone Live clip, 2.4 s) keeps that delay.
