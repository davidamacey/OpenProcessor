# Run RV5: the video engine on DeepStream 9.2

Measured 1 and 2 December 2026 on branch `lane/c14-rv5` (base `4de8b60c6`). Hardware: one RTX A6000 (GPU 2 of the
development host, driver 620.70.10), host load average 18 to 25 from other sessions. Functional runs only: every timing
row is owed to an exclusive host window and, by the DeepStream licence, stays out of public text (see Licence). Public
data only: video set V (`scripts/datasets/manifests/video_set_v.json`).

Decision in one line: a native C++ engine on DeepStream 9.2, Service Maker for the fixed chain and the GStreamer C API
for K recycled source slots; arm B for stills; grpc++ for the contract. Details in Decision.

## Question

Can one long-lived DeepStream 9.2 process per GPU, written in C++ on Service Maker, analyse a photo library's videos as
chapter 14 plans: many short files through K recycled slots, every codec NVDEC decodes, phone rotation, mixed sizes in
one batch, YOLO26 detection, NvDCF tracking, GPU JPEG stills, resume by seek, and a gRPC contract? Which items the plan
marks unconfirmed hold, and what does the licence of the pinned image allow?

## Setup

| Item | Value |
|---|---|
| Base image | `ghcr.io/nvidia/deepstream:9.2-triton-multiarch@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706`: DeepStream 9.2.0, CUDA 13.2, TensorRT 10.16.0.72, Triton 2.67.0, Ubuntu 24.04. DeepStream 9.2 images are published on GHCR only; `nvcr.io` stops at 9.1 ([Docker containers](https://docs.nvidia.com/deepstream/text/DS_docker_containers), [release notes](https://docs.nvidia.com/deepstream/text/DS_Release_notes)) |
| Detector | Ultralytics YOLO26 small, exported to ONNX with the one-to-one head (`nms=False`, dynamic batch, output `(batch, 300, 6)`), built by `nvinfer` as an FP16 engine (`network-mode=2`, `cluster-mode=4`, `infer-dims=3;640;640`, `maintain-aspect-ratio=1`, `symmetric-padding=1`) with a 60-line custom parser; `interval=1` |
| Tracker | NVIDIA's sample `config_tracker_NvDCF_perf.yml`; for the ReID check the sample `config_tracker_NvDCF_accuracy.yml` with NVIDIA's ReIdentificationNet ONNX (NGC `nvidia/tao/reidentificationnet:deployable_v1.2`, SHA-256 checked against NGC's listing) and `outputReidTensor: 1` |
| Mux | new `nvstreammux` (switched on by the environment variable the plugin page names), adaptive batching, `max-same-source-frames=1`, `drop-pipeline-eos=1`, no per-source scaling ([nvstreammux New](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux2.html)) |
| Stills | `nvds_obj_enc_process` with `isFrame=1` on the sink pad, JPEG quality 85, one still per 1 to 5 s of media per source, as the `deepstream-image-meta-test` sample in the image does |
| Spike | out of tree, in the private research bundle (about 600 lines of C++ plus scripts); lane L-VE1a brings the code into `native/video_engine/` |
| Container | one long-lived container on GPU 2 (`--gpus device=2`, `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility`), every run through `docker exec` under a shared GPU lock |

## Method

The spike builds this pipeline once per process and keeps it running:

```
slot bin x K: nvurisrcbin -> nvvideoconvert (flip-method from the display matrix) -> capsfilter NV12 (NVMM)
  -> nvstreammux (new) -> queue -> nvinfer (YOLO26, FP16) -> queue -> nvtracker -> fakesink [probe]
```

Service Maker C++ (`Pipeline::add`, `link`, `start`) builds and runs the fixed chain. Slot bins are added and removed
through the GStreamer C API on the pipeline's `GstBin`, which Service Maker exposes through `getGObject()`. The sink
probe counts frames, objects and tracks per source, records the decoder each slot's `decodebin` picked, writes stills
with the object encoder, and frees a slot when the mux's per-source `GST_NVEVENT_STREAM_EOS` reaches it; the next file
then takes the same mux pad. A bus sync handler maps a source's error to its slot and frees it. A per-source seek is a
flushing key-unit seek on that slot's `nvurisrcbin`; a pad probe on the slot's converter holds data back until the
seek's new segment and drops the seek's flush events so they never reach the mux.

## Results

### Items the plan marked unconfirmed

| Item | Result |
|---|---|
| Runtime add and remove of sources in C++ | **Proven.** 25 files of mixed codecs, sizes and orientations went through 4 slots in one process; the TensorRT engine was built or loaded once. Service Maker's own dynamic-source paths do not fit as they are: `nvmultiurisrcbin` scales every source to one size and has no per-source rotation; `SourceManager` drives `nvdsdynamicsrcbin` (new in 9.2: one warm decoder, files in sequence), which works for files of one codec (three H.264 clips in sequence, every frame through) but stalled when the next file switched from H.264 to HEVC (the bin loaded it, no frame came out), and Service Maker's bus handler reloads only the first such bin of a pipeline. So the slots are plain `nvurisrcbin` bins, one decoder session per file |
| Seek on `nvurisrcbin` | **Proven.** Asked 20 s on a phone clip: first frame 16.8 s, the sync sample before. Asked 15 s on a 4K HEVC 10-bit clip: 15.0 s. Asked 5 s on a clip whose sync samples are 0, 8.4 and 16.8 s: 0 s (the correct snap). Slots batching beside the seeking one were unaffected |
| Tracker ReID meta type | **Proven.** With ReID on and `outputReidTensor: 1`, objects carry user meta `NVDS_TRACKER_OBJ_REID_META` (`NvDsObjReid`: `featureSize`, `ptr_host`, `ptr_dev`), which Service Maker wraps as `ObjectReidUserMetadata`. DeepStream also defines `NVDS_TRACKER_TERMINATED_LIST_META` (tracks that ended), which suits the window builder |
| grpc++ on the DeepStream base | **Proven.** The image carries Ubuntu's `libgrpc++-dev` 1.51.1 and protobuf 3.21.12 with `protoc` and `grpc_cpp_plugin`; a server-streaming `Analyse` round trip over a Unix socket builds with CMake and runs. No HTTP fallback is needed |

### Codecs and refusals (set V)

| File class | Decoder picked | Result |
|---|---|---|
| H.264 (phone, 1080p60, GoPro 480p) | `nvv4l2decoder` | analysed |
| HEVC 8-bit (`hvc1`, `hev1`), HEVC 10-bit (HLG, HDR10, 4K60) | `nvv4l2decoder` | analysed |
| AV1 1080p | `nvv4l2decoder` | analysed (Ampere has AV1 NVDEC) |
| VP8 (WebM) | `nvv4l2decoder` | analysed |
| Theora (Ogg) | `theoradec`, a CPU decoder | analysed, but its frames cross the host: the engine must refuse it (`video_codec`, then the analysis copy) |
| ProRes 422 HQ | none | refused, "missing a plug-in": `video_codec` |
| Truncated `moov`, missing `moov`, not a video | none | refused with a demux error |
| MP4 whose chapter text track is far longer than its video track | none | refused: `qtdemux` drops a track shorter than 20 percent of the movie as a "preview". Found on set V's AV1 and 4K clips, which keep the source film's chapter track; a clean remux decodes. Maps to `video_unreadable`, then the analysis copy |

Rule for the engine, from this table: a slot whose decoder is not `nvv4l2decoder` is refused with `video_codec` before
any frame is batched, so the "host frame bytes are 0" counter holds by construction.

### Rotation and mixed sizes

Each source's display-matrix rotation becomes its converter's `flip-method`. The still of a rotated phone clip matches
ffmpeg's rotated frame of the same moment. One batch carried 320x240, 848x480, 1440x1080, 1080x1440, 1920x1080 and
3840x2160 frames at once without per-source scaling: `nvinfer` scales each frame into its letterbox, and `nvtracker` and
the object encoder take each surface at its own size. The rotated copy of a clip gave the same classes in near-equal
counts as the original (cat 1,265 against 1,284 frames with a box). So the per-source resize to 1920 the plan kept in
reserve is not needed.

### One or two processes per card, memory

Two engine processes ran at once on one A6000, each with K = 8 slots over half of the phone H.264 clips, with no decoder
session, memory or engine error; a 4K HEVC 10-bit batch of K = 8 ran in one process as well. GPU memory of both stayed
well inside the 24 GB a video engine may use beside the photo stack. In both, the decoder engines were the busiest unit,
as the plan expects (section 7.1: decode is the ceiling). Which layout gives more video hours per wall hour is a timing
row (below).

### Stills: arm B against arm A

Arm A (the encoder inside DeepStream through `nvinferserver` against OP's Triton) was not built. Its adoption bar asks
for at least 1.3 times arm B's video hours per wall hour. By construction it cannot reach that: OCR, faces and quality
still need the JPEG still in the photo engine, so the still is encoded, sent and decoded either way, and the encoder
itself runs the same plan in the same Triton in both arms. Arm A only moves the encoder call and drops one resize of a
frame the photo engine decodes anyway; it adds an `nvdspreprocess` crop whose parity with the photo engine's crop would
need its own proof. Arm B stays, with no `nvinferserver` and no `-triton` dependency beyond the base image.

## Licence of the pinned image

Read from `LicenseAgreementContainer.pdf` (v. 15 February 2022) and `LicenseAgreement.pdf` (v. 14 September 2021)
inside the image:

- Section 1.c of the container licence allows creating a derived container "that includes the CONTAINER ... plus other
  software with primary functionality ... and distribute such derived CONTAINER to run applications", under section 2
  (material added functionality, the notice "This software contains source code provided by NVIDIA Corporation." in
  modified sample code, terms at least as protective).
- Section 4.g of the container licence and section 3.I of the SDK supplement: "You are not permitted to disclose the
  results of any benchmarking or other competitive analysis relating to the DeepStream Deliverables without the prior
  written permission from NVIDIA." So no DeepStream timing is published here or in other public files.
- Section 4.h (and SDK section 2.5): "You may not use the DeepStream Deliverables in any manner that would cause it to
  become subject to a FOSS license." This bears on the planned AGPL section 7 linking permission: the permission must
  keep DeepStream itself outside the AGPL's terms.
- The DeepStream 9.2 GitHub sources are Apache-2.0 for code and CC-BY-4.0 for documentation
  ([LICENSE](https://github.com/NVIDIA/DeepStream/blob/main/LICENSE)); the prebuilt runtime in the image stays under
  the licences above.

## Decision

1. The video engine is native C++ on DeepStream 9.2, pinned by digest from GHCR; one process per GPU.
2. Service Maker C++ builds and runs the fixed chain; the K source slots are GStreamer C API bins, freed on the mux's
   per-source end of stream and refilled on the same pad.
3. Per-source rotation by `nvvideoconvert` flip; mixed sizes go into one batch unscaled.
4. Resume is a per-slot key-unit seek; frames before the asked time are kept (windows upsert).
5. A slot whose decoder is not NVDEC, or whose demuxer fails, is refused with a closed code.
6. Stills by the object encoder (arm B); arm A is not built.
7. The contract is grpc++ (1.51.1 from the image); no HTTP fallback.
8. K, the batch size and one versus two processes per card come from the timing rows owed below; start at K = 16.

## Timing rows owed (exclusive host window, results kept private)

| Row | Command (private bundle, `bin/`) |
|---|---|
| K and batch knee: K = 4, 8, 16, 32 on set V's phone H.264 clips, stills every 1 s | `exp.sh t_h264_k<K> lists/phone_h264.tsv <K> --still-every 1` |
| Stills on against off at the knee | `exp.sh t_h264_k16_nostill lists/phone_h264.tsv 16` |
| Tracker on against off at the knee | `TRACKER= exp.sh t_h264_k16_notrack lists/phone_h264.tsv 16 --still-every 1` |
| HEVC phone clips, 4K HEVC 10-bit, 4K HEVC 8-bit, AV1 | `exp.sh t_hevc_k16 ...`, `t_uhd10_k8`, `t_uhd8_k8`, `t_av1_k8` |
| One against two processes per card | `two_proc.sh t_h264_2proc_k8 8 lists/phone_h264_halfA.tsv lists/phone_h264_halfB.tsv --still-every 1` |
| Cold start to first frame with built engines | from the run logs |

All of them are in `bin/batch_timing.sh`; three repetitions each, load recorded.

## Open issues

- The owner's question 1 now carries two clauses of the licence: no public benchmark numbers, and the AGPL permission
  must not pull DeepStream under an open source licence.
- `nvdsdynamicsrcbin` with several bins per pipeline needs the application's own file-change handler.

## Reproduce

The spike, its lists, configs and scripts are in the private research bundle (`artifacts_local/research_runs/RV5/`,
not in git). With the image pulled and the bundle at a work folder `$RV5` (engine, lists, configs; set V mounted
read-only at `/setv`):

```bash
docker run -d --name rv5-ds --gpus device=2 -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
  -v $RV5:/rv5 -v <set V>:/setv:ro -w /rv5 --entrypoint sleep <image> infinity
bin/ds_run.sh -- 'cmake -S src -B build && make -C build'
bin/exp.sh matrix lists/matrix.tsv 4 --still-every 2   # codec matrix, rotation, mixed sizes, refusals
bin/exp.sh seek lists/seek.tsv 4 --still-every 5       # per-slot seek
TRACKER=configs/tracker_nvdcf_reid.yml bin/exp.sh reid lists/reid.tsv 4 --still-every 5   # exp.sh reads $TRACKER
```
