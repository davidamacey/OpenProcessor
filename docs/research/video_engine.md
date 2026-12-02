# Run RV5: the video engine on DeepStream 9.2 (interim)

Status: interim, 1 December 2026. The functional proofs are done; the timing rows and the arm A bound are still to run
(see Open issues). Measured on one RTX A6000 (GPU 2 of the development host, driver 620.70.10), functional runs only,
not under an exclusive host lock. Public data only: video set V (`scripts/datasets/manifests/video_set_v.json`).

## Question

Can a long-lived DeepStream 9.2 process, written in C++ on Service Maker, analyse a photo library's videos as chapter 14
section 4.1 plans: many short files through K recycled slots, every codec NVDEC decodes, phone rotation, mixed sizes in
one batch, YOLO26 detection, NvDCF tracking, GPU JPEG stills, resume by seek, and a gRPC contract? Which items marked
unconfirmed in the plan hold?

## Setup

| Item | Value |
|---|---|
| Base image | `ghcr.io/nvidia/deepstream:9.2-triton-multiarch@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706` (DeepStream 9.2.0, CUDA 13.2, TensorRT 10.16.0.72, Triton 2.67.0, Ubuntu 24.04). DeepStream 9.2 images are published on GHCR only; `nvcr.io` stops at 9.1 ([Docker containers](https://docs.nvidia.com/deepstream/text/DS_docker_containers), [release notes](https://docs.nvidia.com/deepstream/text/DS_Release_notes)) |
| Detector | Ultralytics YOLO26 small, exported to ONNX with the one-to-one head (`nms=False`, output `(batch, 300, 6)`), built by `nvinfer` as an FP16 engine (`network-mode=2`, `cluster-mode=4`, `infer-dims=3;640;640`) with a small custom parser |
| Tracker | NVIDIA's sample `config_tracker_NvDCF_perf.yml`; for the ReID check the sample `config_tracker_NvDCF_accuracy.yml` with NVIDIA's ReIdentificationNet ONNX (NGC `nvidia/tao/reidentificationnet:deployable_v1.2`) and `outputReidTensor: 1` |
| Mux | new `nvstreammux` (switched on by the environment variable the plugin page names), adaptive batching, `drop-pipeline-eos=1` ([nvstreammux New](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux2.html)) |
| Spike | out of tree (private research bundle); `native/video_engine/` (lane L-VE1a) brings the code in |

## Results (functional)

| Unconfirmed item | Result |
|---|---|
| Runtime add and remove of sources in C++ | **Proven.** Service Maker builds and runs the fixed chain (mux, queues, `nvinfer`, `nvtracker`, sink); each slot is a bin (`nvurisrcbin`, `nvvideoconvert` with the source's flip, NV12 caps filter) added and removed with the GStreamer C API on the pipeline's `GstBin` (Service Maker exposes it through `getGObject()`). A slot is freed when the mux's per-source `GST_NVEVENT_STREAM_EOS` reaches the sink, and the next file takes the same mux pad; 25 files of mixed codecs went through 4 slots with the TensorRT engines loaded once. Service Maker's own dynamic-source paths do not fit as they are: `nvmultiurisrcbin` scales every source to one size and has no per-source rotation, and `SourceManager` over `nvdsdynamicsrcbin` (one warm decoder, files in sequence) reloads only the first such bin of a pipeline |
| Seek on `nvurisrcbin` | **Proven.** A flushing key-unit seek (`SNAP_BEFORE`) on one slot's `nvurisrcbin` while other slots keep batching; the seek's flush events stay inside the slot (dropped at the converter's sink pad). Playback starts at the sync sample at or before the asked time, as section 4.2 step 5 assumes |
| Tracker ReID meta type | **Proven.** With ReID enabled and `outputReidTensor: 1`, objects carry user meta `NVDS_TRACKER_OBJ_REID_META` (`NvDsObjReid`: `featureSize`, `ptr_host`, `ptr_dev`); Service Maker wraps it as `ObjectReidUserMetadata`. DeepStream also defines `NVDS_TRACKER_TERMINATED_LIST_META` (tracks that ended), which suits the window builder |
| grpc++ on the DeepStream base | **Proven.** The image carries Ubuntu's `libgrpc++-dev` 1.51.1 and protobuf 3.21.12 with `protoc` and `grpc_cpp_plugin`; a server-streaming `Analyse` round trip builds with CMake and runs. No HTTP fallback needed |

| Codec or case | Result |
|---|---|
| H.264, HEVC 8-bit, HEVC 10-bit (HLG, HDR10, 4K60), `hev1`, AV1, VP8 | decoded by NVDEC through `nvurisrcbin` |
| ProRes | refused ("missing a plug-in"): maps to `video_codec` |
| Truncated or missing `moov`, not a video | refused with a demux error |
| An MP4 whose chapter text track spans far longer than its video track | `qtdemux` drops the video track as a "preview" (its 20 percent rule): found on set V's AV1 and 4K clips, which keep the source film's chapter track; a clean remux decodes. Maps to `video_unreadable`, then the analysis copy |
| Theora | decoded; which decoder (and so whether frames crossed the host) is still to be recorded |
| Rotation | per-source `flip-method` from the display matrix; the still matches ffmpeg's rotated frame |
| Mixed sizes in one batch (320x240 to 3840x2160, portrait and landscape) | handled by `nvinfer`, `nvtracker` and the object encoder without per-source scaling; a rotated copy of a clip gives near-identical detections |

Licence of the pinned image (read from `LicenseAgreementContainer.pdf` and `LicenseAgreement.pdf` inside it): section 1.c
allows distributing a derived container; section 4.g of the container licence and section 3.I of the SDK supplement
forbid disclosing benchmark results about DeepStream without NVIDIA's written permission, so this note publishes no
DeepStream timings; section 4.h (and SDK section 2.5) forbids using DeepStream in a way that makes it subject to an open
source licence, which bears on the planned AGPL linking permission. The DeepStream 9.2 GitHub sources are Apache-2.0.

## Decision (interim)

Native C++ engine: Service Maker for the fixed chain, GStreamer C API for the K slot bins, new `nvstreammux` without
per-source scaling, grpc++ for the contract. Throughput, the K and batch knee, one versus two processes per card and the
arm A bound are open; the final Decision follows those rows.

## Open issues

- Timing rows (indicative on GPU 2, then the coordinator's quiet window), arm A bound, the `nvdsdynamicsrcbin` path,
  the Theora decoder check.
- Owner question: the licence's benchmark clause (public numbers) and its open source clause (AGPL permission).
