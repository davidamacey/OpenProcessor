# 06: The video path

Paths are relative to W = `.claude/worktrees/int-v080`, release branch at `83582a63d1`. `FE` = `engine/crates/frame_engine/src/video`.
Nothing here was run. "Measured" means a figure already written in a plan; "estimate" means arithmetic from such figures; the rest is reasoning.
The last whole-path figures (plan 06, W0) are from an older tree (`3df5c7b32d`), before the lanes of plans 06a and 16 and before TensorRT became the default executor. **No figure for today's tree exists.** The first step is to repeat W0 at 1, 6 and 16 videos.

## Map

1. One gRPC `Analyse` call is one video. Two threads per video: decode (T_dec: demux, NVDEC, convert, detector inputs, submit, still) and track (T_trk) (`FE/service.rs`).
2. Demux: own MP4 sample table or Matroska reader, synchronous reads on T_dec (`gpu_video/src/demux.rs`, `matroska.rs`).
3. NVDEC through cuvid: one parser, one decoder, one CUDA stream per video. The parser callbacks run on T_dec (`gpu_video/src/session.rs:428-457`).
4. Decode surfaces = the stream's minimum + display delay (`session.rs:262`); `ulNumOutputSurfaces` = 2 (`MAPPED_FRAMES`, `session.rs:43`). The NV12 or P016 surface is mapped and read in place, no NV12 copy. It is unmapped once the convert event is done.
5. Interlaced sequences are deinterlaced (adaptive), progressive ones use weave (`gpu_video/src/ffi.rs:247`). 10-bit is read as P016 by the same convert kernel.
6. Convert: one launch, NV12/P016 to full-size interleaved RGB8 in a ring slot (`FE/card.rs:425-450`). This is the one full-frame copy.
7. Detector inputs: one letterbox launch for all canvases of the frame, one event (`FE/card.rs:553-642`), then two model calls (objects, faces) with delay zero.
8. Detectors run on every 2nd frame (`DEFAULT_OBJECT_INTERVAL = 1`, `FE/settings.rs:36`); faces use the same interval.
9. The model batcher and runner are shared with photos: max batch 16, preferred 4/8/16 (`models/*/config.pbtxt`), at most 2 batches in flight per model.
10. Ticket (slot, answers, still) goes to T_trk over a bounded channel.
11. T_trk per frame: wait answers (detector frames), wait convert event, localize (5 launches, 1 blocking read), associate on the host, learn (4 launches), release the slot with an event.
12. Tracker launches cover all targets of one video in one launch each, not one per target. FFT size 16x16, 10 channels, room for 150 targets (default profile).
13. Stills: nvJPEG on the card from the RGB slot, at most two encoders per card, encoded on T_dec inside the display callback.
14. Pacing: ring target = `W * (interval + 1) + 1` slots, `W = clamp(ceil(4 / active videos), 1, 4)` detector frames (`FE/stage.rs:54-90`): 9 slots for one video, 5 at 2-3, 3 at 4 or more. A full ring stops T_dec.
15. All video runs on card 0 (`CARD`, `FE/wiring.rs:54`).

**Host waits per frame:** plain frame 2 (convert event, peak read); detector frame 3 (plus answers); still frame +1 on T_dec. T_dec also blocks in `cuvidMapVideoFrame` until the picture is decoded.

**Where the limit is** (reasoning over plan 06's older figures; needs measuring on today's tree):

| Load | Measured then | Likely limit |
|---|---|---|
| 1 video | 90-102 fps | Latency, not throughput: the serial chain of one video (map wait, answers, two tracker waits). Kernel time was 2.08 ms per frame, which alone would allow about 480 fps |
| 6 videos | 276-290 fps | Detector time plus host gaps (card busy 61 % in Profile B) |
| 16 videos | 320-326 fps | Detector time: convs were 1.67 of the 2.08 ms per frame |

NVDEC is not the limit at these rates: 748 fps H.264 and 1,415 fps HEVC at 1080p **per engine** on Ampere (NVDEC Application Note 13.0, performance table). It becomes the limit on a GeForce card ("All GeForce products consist of a single NVDEC", same page) once detection passes about 750 fps of 1080p H.264, or about 187 fps of 4K H.264 (estimate, scaled by pixels). One video can never pass one engine's rate (same page).

**Memory per 1080p video** (plan 06 estimate): ring of 3 slots 17.7 MiB, decoder 17-19, tracker 6-8, inputs 2.3, other 2; together 44-47 MiB. Measured slope 42-46 MiB from 6 to 16 videos. 4K: about 150-280 MiB per video. Measured base was 4,886 MiB on the old tree. On a 12 GB card with that base, about 7 GB is left: memory for more than 100 videos at 1080p, or about 25-45 at 4K (estimate). At 1080p the slot default (16) and compute are the limit, not memory.

## Findings

| ID | Title | Where | Class | Expected gain and load | Confidence | Risk | Touches |
|---|---|---|---|---|---|---|---|
| V1 | Detectors get square inputs with 44 % padding; the rectangular ones are built but off | `FE/settings.rs:65-104`, `FE/analyser/inputs.rs:23-73` | config, batch | 40 % fewer detector pixels. About 1.4-1.5x at 6-16 videos if detector time still dominates (estimate) | medium | medium | TensorRT rebuild of 2 detectors; answer change |
| V2 | Work follows frames, not media time | `FE/analyser.rs:336-345`, `FE/settings.rs:36` | config | About 2x on 60 fps files, up to 4x on 120 fps; none at 24-30 fps | high for the ratio | medium | Rust only; answer change on fast clips |
| V3 | Videos with no detector decode, map and post-process every picture | `gpu_video/src/session.rs:373-403`, `FE/analyser.rs:361-370` | sync, config | Skipping non-reference pictures: about 1.5-3x on files with B-frames. Key pictures only: up to the GOP length | medium | low (first), medium (second) | Rust only; no answer change for the first |
| V4 | One video's tracker waits on the host twice per frame, and the waits probably spin | `FE/card.rs:710-718`, `gpu_track/src/dcf/device.rs:545-557` | sync, host | 1-3 videos: fps of one video. 16 videos: CPU, up to 16 spinning threads | medium | low | Rust only |
| V5 | NVDEC and T_dec run in turn; the still encode sits in the display callback | `FE/settings.rs:26,48`, `session.rs:262,451`, `FE/analyser.rs:380` | sync, config | 1 to few videos, plan 16 estimated up to 25 % when decode-bound; about none at 16 | low | low | Env setting first; then Rust only |
| V06 | At 4 or more videos each looks ahead one detector frame, so batches form only by chance | `FE/stage.rs:54-65`, `FE/card.rs:60,633` | batch | 4-16 videos; depends on today's rows per batch | low | low | Rust only |
| V7 | Tracker reads back twice the data it uses, and all of it on frames that use none | `gpu_track/src/dcf/device.rs:482,555-622`, `gpu_nn/src/kernels/track.rs:722` | copy | 103 KB to 0.8 KB per plain frame at 50 targets; small time gain | high (bytes) | low | Rust only; the kernel mode exists |
| V8 | Ring slots are full-size RGB; 4K pays for pixels nothing reads | `FE/card.rs:425-450`, `gpu_video/src/ffi.rs:252-256` | memory | 4K: half the ring (NV12), or more with NVDEC scaling. 9 slots of one 4K video hold 224 MB | medium | medium | cuda-oxide kernels (NV12) or answer change (scaling) |
| V9 | Admission does not charge output surfaces or tracker state | `FE/analyser.rs:411-430` | memory | No speed; honest admission on a 12 GB card | high | low | Rust only |
| V10 | One tracker launch set per video, not per card | `gpu_track/src/dcf/device.rs:424-542` | launch | 9 launches x videos x frames; only at 16 videos | low | high | Rust; maybe cuda-oxide kernels |
| V11 | Device allocation per letterbox launch, 2-3 events created per frame | `FE/kernel.rs:186`, `gpu_frame/src/cuda/event.rs:57-72` | host | Small | medium | low | Rust only |
| V12 | Video uses one card only | `FE/wiring.rs:54` | config | Near 2x total on two equal cards with many videos (estimate) | medium | medium | Rust only; plan 05 L-i is open |

### V1

```rust
/// Every frame goes into the square the model was converted at (arm R0, today's input).
#[default]
Square,
```

- A 1080p frame fills 640x360 of 640x640. The rectangular set uses 640x384, 0.60 of the pixels (plan 06a, table of arms R0 and R1).
- **Estimate:** Profile B had convs and first layer at 1.67 of 2.08 ms per frame. At 0.6 of the pixels that is 2.08 to 1.41 ms, or 1.47x. That profile ran the Rust networks; TensorRT's share must be measured again.
- **It is not just an env change.** `with_rect_shapes` asks every detector for three shapes (`frame_engine/src/models/families.rs:389-396`), and an engine serves only shapes it has a profile for (`models/trt/engine_dir.rs:380-392`, `covers`). Today's engines need a rebuild with three profiles, batch 1-16.
- **Order:** set `OP_VIDEO_DETECTOR_SHAPES` and `OP_VIDEO_FACE_INPUT` to the rectangular values, rebuild `yolo26_small_trt` and `scrfd_10g_bnkps_uint8`, run arms R0 and R1, keep one and delete the other (plan 06 section 5.3).
- **Check before building:** videos of mixed orientation use different shapes, which cannot share a batch. Count rows per batch on a mixed set.
- **Measure:** fps at 6 and 16 videos, detector ms per row, base VRAM with 3 profiles.
- **Correctness:** the truth rows of plan 06 section 5.3 (objects and faces not worse), the video golden clips.

### V2

```rust
.is_multiple_of(u64::from(self.config.interval) + 1),
```

- `frame_no` counts shown frames. A 60 fps clip gets 30 detector runs per second of media, a 30 fps clip 15. Convert and tracking run on every frame too.
- **Change A (detectors):** choose the interval from the stream's frame rate, so detector runs per media second stay near today's rate at 30 fps. Clamp to the existing 0-4 range.
- **Change B (everything after decode):** at 50 fps and above, skip convert, tracking and ticket for alternate frames. This halves all work but decode.
- Variable frame rate: decide from `pts_us`, not from a header rate.
- **Side effects:** track ageing counts detector frames (`FE/analysers.rs`, `counted_shadow_age`), so the time a lost target is held grows on fast clips unless the ages scale too.
- **Measure:** fps and media seconds per second on a 60 fps and a 120 fps clip.
- **Correctness:** 24-30 fps clips must give byte-equal events. Fast clips need new truth rows: same tracks found, ID switches not worse.

### V3

```rust
let mapped = decoder.map(info.picture_index, info, self.stream.cu_stream().cast())?;
```

- The map (with its post-processing) runs before the sink decides whether it wants the frame. A video with no detector converts only frames with a due still (`FE/analyser.rs:361-370`), but still pays decode and map for all.
- **Step 1, map on demand:** ask the sink before mapping. Also helps frames before the start (`pts_us < 0`, `FE/analyser.rs:325`). Small, no answer change.
- **Step 2, drop non-reference pictures before the parser:** H.264 `nal_ref_idc == 0`, HEVC sub-layer non-reference NAL types. The demuxer already has the NAL units and each packet's time, so it can keep the one picture a still is due on. No other picture depends on a dropped one, so stills should stay byte-equal. Leave VP9 and AV1 alone.
- **Step 3, key pictures only:** when stills are far apart, feed key packets only and set `ulIntraDecodeOnly`. The guide says to set it only for streams of I/IDR frames; decode may fail otherwise (NVDEC guide 13.0, 4.4). Stills move to the key picture, so this is an answer change.
- **Measure:** a stills-only run over H.264 files with and without B-frames: fps, NVDEC utilisation, stills per second.
- **Correctness:** step 2, JPEG bytes and times equal to a full decode, including open-GOP HEVC and files whose due picture is a B-frame.

### V4

```rust
// (lane E1 gives it an event wait); the thread of the track side waits instead
Some(ready) => ready.synchronize().map_err(fault),
```

- **Convert wait:** `GpuBackend::stream()` now exposes the tracker's stream (`device.rs:400-404`) and `wait_raw_event` is already used for the decoder's event (`FE/card.rs:435`). Order the tracker stream after the convert on the card and drop this host wait.
- **Peak read:** one round trip per frame is inherent, because the host associates before `learn`. It can be a pinned read plus a blocking event.
- **Spin:** no product code calls `set_flags` or `set_blocking_synchronize` on the context (searched `engine/crates`). `cuStreamSynchronize` and events made without `CU_EVENT_BLOCKING_SYNC` (`gpu_frame/src/cuda/event.rs:61`) then follow `CU_CTX_SCHED_AUTO`, which spins while the process has fewer contexts than CPU cores (CUDA Driver API, `cuCtxCreate`; from memory, not verified). The tracker's upload event already uses the blocking flag (`device.rs:266`).
- **Change:** a blocking event for the peak read at several videos. A blocking wake-up costs some latency, so compare both for a single video.
- **Measure:** CPU seconds per video and fps at 1, 6 and 16 videos, before and after each half.
- **Correctness:** the existing tracker parity and ring-fence tests. Add one that fails if the tracker reads a slot before its convert is done.

### V5

- `OP_VIDEO_DECODE_AHEAD` is 0 by default, so each picture is shown as soon as it is submitted, and the map waits for it.
- NVDEC guide 13.0:
  - 4.2.4: "`cuvidMapVideoFrame()` is a blocking call as it waits for decoding to complete"; it recommends mapping on a separate thread.
  - 4.4: use independent threads for demux, parse and decode, and processing; the driver keeps a queue of 4 frames.
  - The same guide sees little benefit from the split when many sessions run, because NVDEC is then the limit. So this helps one to a few videos.
- An older `nvcuvid.h` recommends a display delay of 2 to 4 (FFmpeg's mirror); the 13.0 guide only says 0 is no delay.
- **Step 1, no code:** run the open arm of plan 16 at delay 0, 2 and 4 with 1 and 6 videos. Cost: one decode surface per step and video.
- **Step 2:** move the still off the callback. `encode_still` waits for nvJPEG on T_dec (`FE/analyser.rs:524-547`) while the session's mutex is held (`session.rs:451-457`), so no picture is submitted meanwhile. The slot already supports extra readers; give the encode to a small worker and let the ticket carry a pending still.
- **Correctness:** same pictures in the same order for every codec clip; stills byte-equal and sent before their window ends.

### V06

- With 4 or more videos `W = 1`, and calls carry delay zero (`VIDEO_CALL_DELAY`). A batch grows only from calls that queue while two batches are in flight.
- **Measure first:** the rows-per-batch histogram already on `/metrics`, at 6 and 16 videos.
  - Mean near 8 or more at 16 videos: leave it alone.
  - Mean of 2-4: try `LOOKAHEAD_TARGET_BATCH` 8 and 16, then a delay of 0.5 ms (an open arm of plan 16).
- **Cost:** each extra detector frame holds 2 more ring slots (12.4 MB at 1080p). NV12 slots (V8) halve that.
- **Correctness:** none expected to change; detector rows must match across batch sizes as today's parity tests require.

### V7

```rust
self.read(targets * (4 + 2 * n * n))
```

- Only the real half of each map is used (`response[(k * n * n + q) * 2]`, `device.rs:620`), after two host copies.
- The map is used only by association on detector frames (`gpu_track/src/sort.rs:693`). The predict-only step (`sort.rs:462`) needs just the peak.
- **Change:** plain frames read `4 * targets` floats; detector frames use `peak_maps_at`, which exists behind `cfg(test, test-support)` (plan 06 K5). At 50 targets: 103 KB becomes 0.8 KB and 52 KB.
- The time gain is small: PCIe moves 103 KB in roughly 10 us. Do it together with V4.
- **Correctness:** its doc comment says the real samples are bit-equal; keep the existing device test and run the tracker golden clips.

### V8

- An RGB slot is 3 bytes per pixel, NV12 is 1.5. At 4K a slot is 24.9 MB.
- **Option A, NV12 ring (plan 16 F3, open):** letterbox, tracker features and still read NV12. Halves the ring. Needs new cuda-oxide kernel variants, and rounding changes unless the kernel converts each source pixel exactly as `vprep` does.
- **Option B, NVDEC scaling:** `ulTargetWidth` and `ulTargetHeight` are set to the coded size (`ffi.rs:252-253`). For 4K sources, output at 1080p would cut convert, ring and output surfaces to a quarter at no CUDA cost. It changes detector pixels and shrinks stills, so stills would need another route.
- **Measure:** peak VRAM and fps for 1, 6 and 16 videos at 4K.

### V9

- `true_up` charges `decode_surfaces * surface_bytes`. Not charged: 2 output surfaces per video (6.2 MB at 1080p, 24.9 MB at 4K) and tracker state (about 8 MB per group with a filter, for 150 targets).
- At 16 4K videos that is about 0.5 GB the budget does not see (estimate).
- **Change:** add both to the charge at admission.
- **Test:** the charge equals decode surfaces + output surfaces + tracker state, against the card's reported use within a margin.

### V10

- One launch set for all targets of all videos would remove launches at 16 videos (plan 05 VS4b, open). It would also make videos wait for each other.
- Tracker kernels took 0.16 of 2.08 ms per frame (plan 06 Profile B), so only launch and wait overhead can be won. Do V4 and V7 first, then decide from a trace.

### Other kernels and TensorRT

- Convert 0.02, letterbox 0.04 and tracker 0.16 ms per frame (Profile B). Tuning these kernels is worth at most a few percent.
- If the tracker is ever tuned: pack two real channels into one complex FFT, and avoid computing features twice per frame (localize and learn). The second is an answer change.
- The networks are where the time is, so V1 matters more than any custom kernel on this path.

### NVDEC options not used

| Option | Today | Use |
|---|---|---|
| Hardware scaling (`ulTargetWidth/Height`) | coded size | V8 option B |
| `ulMaxDisplayDelay` | 0 | V5 |
| Map on its own thread | no | V5 |
| `ulIntraDecodeOnly` | 0 | V3 step 3 |
| `cuvidReconfigureDecoder` | new decoder on each change (`session.rs:326-336`) | Only for files that change size midway; low value |
| `CUVID_PKT_ENDOFPICTURE` | not set | Skips the parser's search for the picture's end. Only for packets of exactly one picture; low value |

Surface counts follow the guide: the stream's minimum, plus the delay. Load balancing across NVDEC engines is done by the driver (Application Note 13.0).

### DeepStream engine

Settings only; no performance figures here, by plan 06's rule.

| Setting | Value | Where (`engine/video_engine/`) |
|---|---|---|
| Slots, fresh slots | 16, 2 | `src/server/flags.cpp:68-69` |
| Batch of mux and both nvinfer | the slots | `src/pipeline/pipeline.cpp:249-262` |
| Mux | new nvstreammux, adaptive batching, 1 frame per source, `overall-min-fps` 5 | `configs/mux.txt` |
| Detector interval | 1 (every 2nd frame), both models | `configs/objects.txt:12`, `faces_primary.txt:9` |
| Thresholds | 0.25 objects, 0.5 faces | same files |
| Sink | `sync=false`, `qos=false` | `pipeline.cpp:275` |
| Decoder source | `nvurisrcbin` with URI, card, no audio, source id | `src/pipeline/slots.cpp:108` |

- Nothing is plainly mis-set for throughput.
- To check: the engine is built at batch 16. Whether nvinfer runs a part-filled batch at its real size or at 16 decides the cost with few videos.
- To check: objects and faces have no `queue` between them (`pipeline.cpp:254-262`). nvinfer has worker threads of its own (from memory, not verified), so this may cost nothing.
- V1 and V2 apply to this engine too: square inputs, frame-counted interval.

## Suggested order

1. Repeat W0 on today's tree: fps, card busy, NVDEC utilisation, rows per batch, CPU, VRAM.
2. V5 step 1 and the V06 arms: settings and one constant.
3. V4, V7 and V9: small Rust changes, same answers.
4. V3 steps 1 and 2.
5. V2, then V1 with its engine rebuild: the two large ones, both need truth rows.
6. V8, V10 and V12 only if the new numbers ask for them.

No single change gives 5-10x on ordinary 30 fps video with both detectors. V1 with better batching may give about 1.5-2x there. V2 adds 2-4x on fast clips, and V3 may reach that range for stills-only runs (all estimates).

## Already good

- The decoded surface is read in place; no NV12 copy, no host copy of pixels.
- Convert, inputs and model calls are chained by events on the card; T_dec does not wait for them.
- One letterbox launch serves both detectors. Tracker launches cover all targets of a video.
- Look-ahead shrinks as videos are added, so memory per video falls to 3 slots.
- Tracker staging is pinned and allocated once. Its upload event is reused and blocking.
- A video with no detector starts no tracker and converts only frames with a due still.
- One CUDA context is shared by all decoders, as the NVDEC guide (4.4) advises.
- Video calls carry a fairness key per video, so one video cannot fill the queue.

## Correctness notes

- V9 is also a correctness point: under pressure the card can run out of memory after admission said yes.
- `true_up`, when shrinking, clears the whole charge and then asks for the smaller one (`FE/analyser.rs:419-423`). Another video can take the bytes in between, and this one can then fail as busy over memory it already held. Charge first or shrink in place.
- `place_samples` (`gpu_video/src/demux.rs:677-683`) scans the chunk runs for each chunk. Harmless on normal files, slow on a long file with many runs.

## Not read

- `FE`: `encoders.rs`, `slots.rs`, `metrics.rs`, `vectors.rs`, `sampling.rs` after line 520, the tests.
- `gpu_track`: Kalman, assignment, re-association and the tracker modes beyond the calls named above.
- `engine/video_engine`: most of `pipeline.cpp`, the tracker library, the custom parsers, the gRPC server.
- Plans 05, 06a, 06b, 13 and 14 were searched, not read in full; plan 06 was read to section 3.4.
- The NVDEC pages were read through a summarising fetch tool: short quotes are as it returned them, the rest is paraphrase.
- Not verified: that today's engine folders lack the rectangular profiles (V1 assumes it), and that the RTX A6000 has 2 NVDEC engines (taken from plan 06).
