//! NVDEC on a card, through the driver's `libnvcuvid`: what the P7.0 spike measured, kept as the
//! device legs of the crate. A wave runs them (`--features gpu-tests`, one card, public data of
//! video set V):
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=2 OP_VIDEO_SET_V=/path/to/video_set_v [GPU_VIDEO_DUMP_DIR=dir] \
//!   cargo test -p gpu_video --features gpu-tests --test nvdec_device -- --nocapture --test-threads=1
//! ```
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use cudakit::cudarc::driver::{CudaContext, result, sys};
use gpu_video::VideoError;
use gpu_video::demux::{Mp4Demuxer, PacketSource};
use gpu_video::session::{DecodedFrame, Decoder, FrameSink, NvdecFactory, PixelFormat, ReadsDone};

fn root() -> PathBuf {
    gpu_parity::inputs::required_path("OP_VIDEO_SET_V", "the folder of video set V")
}

/// The smallest file of a folder of the set, so a run stays short.
fn smallest(dir: &str) -> PathBuf {
    let dir = root().join(dir);
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let found = entries
        .flatten()
        .filter(|e| e.path().is_file())
        .min_by_key(|e| e.metadata().map_or(u64::MAX, |m| m.len()));
    found.map_or_else(|| panic!("{} is empty", dir.display()), |e| e.path())
}

fn mem_used(ctx: &CudaContext) -> usize {
    ctx.bind_to_thread().expect("bind");
    let (free, total) = result::mem_get_info().expect("cuMemGetInfo");
    total - free
}

/// The host waits for the frame's post-processing before a host copy reads it (the session's
/// contract: complete on the device once `ready_event` completes).
fn wait_ready(f: &DecodedFrame) {
    assert_ne!(
        f.ready_event, 0,
        "NVDEC hands every frame over with its event"
    );
    // SAFETY: the event is the session's own, live for the length of the sink call.
    unsafe { result::event::synchronize(f.ready_event as sys::CUevent) }.expect("event sync");
}

#[derive(Default)]
struct Counting {
    frames: u64,
    first: Option<DecodedFrame>,
    last_pts: i64,
    dump: Option<(u64, PathBuf)>,
}

impl FrameSink for Counting {
    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        assert_ne!(f.luma_ptr, 0);
        let bytes = if f.format == PixelFormat::P016 { 2 } else { 1 };
        assert!(f.pitch >= f.coded_width as usize * bytes, "{f:?}");
        assert!(f.display.right <= f.coded_width && f.display.bottom <= f.coded_height);
        assert!(
            f.decode_surfaces >= 1,
            "the decoder's surfaces ride on the frame: {f:?}"
        );
        self.first.get_or_insert(*f);
        // display order: NVDEC reorders B frames, so presentation times only ever rise
        assert!(
            self.frames == 0 || f.pts_us > self.last_pts,
            "frame {} shown at {} us after one at {} us",
            self.frames,
            f.pts_us,
            self.last_pts
        );
        self.last_pts = f.pts_us;
        if let Some((at, path)) = &self.dump
            && *at == self.frames
        {
            let mut luma = vec![0_u8; f.pitch * f.coded_height as usize];
            wait_ready(f);
            // SAFETY: the mapped luma plane holds `pitch * coded_height` bytes until this call returns.
            unsafe { result::memcpy_dtoh_sync(&mut luma, f.luma_ptr) }.expect("copy luma");
            std::fs::write(path, &luma).expect("dump");
        }
        self.frames += 1;
        Ok(None)
    }
}

fn decode_file(
    factory: &NvdecFactory,
    ctx: &Arc<CudaContext>,
    path: &Path,
    max_packets: usize,
    sink: &mut Counting,
) -> Result<(usize, f64), VideoError> {
    let mut demux = Mp4Demuxer::open(path)?;
    let mut decoder = factory.decoder(demux.info().codec)?;
    let started = Instant::now();
    let mut packets = 0;
    while let Some(p) = demux.next_packet()? {
        decoder.decode(&p, sink)?;
        packets += 1;
        if packets == max_packets {
            break;
        }
    }
    decoder.flush(sink)?;
    ctx.bind_to_thread().expect("bind");
    result::ctx::synchronize().expect("sync");
    Ok((packets, started.elapsed().as_secs_f64()))
}

fn setup() -> (NvdecFactory, Arc<CudaContext>) {
    (
        NvdecFactory::open(0).expect("libnvcuvid and a CUDA context (set CUDA_VISIBLE_DEVICES)"),
        CudaContext::new(0).expect("CUDA context"),
    )
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn each_codec_of_set_v_decodes_into_device_frames() {
    let (factory, ctx) = setup();
    let cases = [
        ("h264 phone", "derived/phone_h264"),
        ("hevc phone mov", "derived/phone_hevc"),
        ("h264 rot90", "derived/rot90"),
        ("h264 60 fps", "derived/fps60"),
        ("av1 1080p", "derived/av1"),
        ("av1 4k", "derived/uhd4k"),
        ("hevc 10-bit hdr10", "derived/hdr10"),
    ];
    for (label, dir) in cases {
        let path = smallest(dir);
        let mut sink = Counting::default();
        if let Some(dir) = gpu_parity::inputs::optional("GPU_VIDEO_DUMP_DIR") {
            let name = format!("{}.luma", label.replace(' ', "_"));
            sink.dump = Some((30, PathBuf::from(dir).join(name)));
        }
        let outcome = decode_file(&factory, &ctx, &path, 240, &mut sink);
        match outcome {
            Ok((packets, secs)) => {
                let f = sink.first.expect("a frame");
                println!(
                    "SPIKE decode {label:20} {}x{} display {}x{} {:?} packets={packets} frames={} {:.0} fps  {}",
                    f.coded_width,
                    f.coded_height,
                    f.display.right - f.display.left,
                    f.display.bottom - f.display.top,
                    f.format,
                    sink.frames,
                    sink.frames as f64 / secs,
                    path.file_name().unwrap_or_default().to_string_lossy(),
                );
                assert!(sink.frames > 0, "{label}: no frames");
            }
            Err(e) => panic!("{label} ({}): {e}", path.display()),
        }
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_seek_resumes_at_a_key_frame_and_decodes() {
    let (factory, _ctx) = setup();
    let path = smallest("derived/phone_h264");
    let mut demux = Mp4Demuxer::open(&path).expect("open");
    let mid = demux.info().duration_s / 2.0;
    let key_s = demux.seek(mid);
    assert!(key_s <= mid);
    let mut decoder = factory.decoder(demux.info().codec).expect("decoder");
    let mut sink = Counting::default();
    let first = demux.next_packet().expect("packet").expect("some");
    assert!(first.key && first.discontinuity);
    decoder.decode(&first, &mut sink).expect("decode");
    while let Some(p) = demux.next_packet().expect("packet") {
        decoder.decode(&p, &mut sink).expect("decode");
    }
    decoder.flush(&mut sink).expect("flush");
    println!(
        "SPIKE seek key={key_s:.3}s target={mid:.3}s frames={}",
        sink.frames
    );
    assert!(sink.frames > 0);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn vram_per_decode_slot() {
    let (factory, ctx) = setup();
    let path = smallest("derived/phone_h264");
    let base = mem_used(&ctx);
    let mut slots = Vec::new();
    for n in [1_usize, 4, 8, 16] {
        while slots.len() < n {
            let mut demux = Mp4Demuxer::open(&path).expect("open");
            let mut decoder = factory.decoder(demux.info().codec).expect("decoder");
            let mut sink = Counting::default();
            for _ in 0..40 {
                if let Some(p) = demux.next_packet().expect("packet") {
                    decoder.decode(&p, &mut sink).expect("decode");
                }
            }
            slots.push((decoder, demux, sink));
        }
        let used = mem_used(&ctx) - base;
        println!(
            "SPIKE vram slots={n} total={} MiB per_slot={} MiB",
            used >> 20,
            (used / n) >> 20
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn prores_is_refused_before_any_decode() {
    let path = root().join("existing/derived_prores422hq_1080p.mov");
    let err = Mp4Demuxer::open(&path).expect_err("ProRes is not an NVDEC codec");
    assert!(matches!(err, VideoError::Unsupported(_)), "{err}");
}

/// The containers the crate demuxes besides plain MP4 (`tests/fixtures/card_*`, 256x192, 20 frames,
/// made by FFmpeg): each decodes to 20 device frames, the 10-bit one as P016.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn webm_matroska_and_fragmented_files_decode_into_device_frames() {
    let (factory, ctx) = setup();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cases = [
        ("card_vp9.webm", PixelFormat::Nv12),
        ("card_h264.mkv", PixelFormat::Nv12),
        ("card_hevc.mkv", PixelFormat::Nv12),
        ("card_frag.mp4", PixelFormat::Nv12),
        ("card_hevc10.mp4", PixelFormat::P016),
    ];
    for (name, format) in cases {
        let mut source =
            gpu_video::demux::open(&dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut decoder = factory
            .decoder(source.info().codec)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut sink = Counting::default();
        while let Some(p) = source
            .next_packet()
            .unwrap_or_else(|e| panic!("{name}: {e}"))
        {
            decoder
                .decode(&p, &mut sink)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        decoder
            .flush(&mut sink)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        ctx.bind_to_thread().expect("bind");
        result::ctx::synchronize().expect("sync");
        let first = sink.first.expect("a frame");
        println!("{name}: {} frames, {:?}", sink.frames, first.format);
        assert_eq!(sink.frames, 20, "{name}");
        assert_eq!(first.format, format, "{name}");
    }
}

/// Each frame's luma plane as a reader on a stream of its own sees it, hashed (FNV-1a).
struct Reader {
    stream: sys::CUstream,
    staging: sys::CUdeviceptr,
    staging_bytes: usize,
    /// Wait for the whole context before the read: the reference pass.
    settle: bool,
    hashes: Vec<u64>,
}

impl FrameSink for Reader {
    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        let bytes = f.pitch * f.coded_height as usize;
        assert!(bytes <= self.staging_bytes, "{f:?}");
        if self.settle {
            result::ctx::synchronize().expect("sync");
        }
        // SAFETY: the mapped luma plane holds `bytes` bytes until this call returns, the staging
        // buffer at least as many; the stream is this context's and waited for before returning;
        // the event is the session's own, live for the length of the call, and the reader's
        // stream waits for it on the card before the copy.
        unsafe {
            result::stream::wait_event(
                self.stream,
                f.ready_event as sys::CUevent,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
            .expect("wait for the frame");
            result::memcpy_dtod_async(self.staging, f.luma_ptr, bytes, self.stream)
                .expect("copy luma");
            result::stream::synchronize(self.stream).expect("stream sync");
        }
        let mut luma = vec![0_u8; bytes];
        // SAFETY: the staging buffer holds `bytes` bytes, written above.
        unsafe { result::memcpy_dtoh_sync(&mut luma, self.staging) }.expect("read luma");
        let hash = luma.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        self.hashes.push(hash);
        Ok(None)
    }
}

/// The luma hashes of the first `packets` packets of `path`; with `flood`, the legacy default
/// stream is kept busy before every packet (as another library or stage on the card does).
fn read_frames(
    factory: &NvdecFactory,
    path: &Path,
    packets: usize,
    reader: &mut Reader,
    flood: Option<(sys::CUdeviceptr, usize)>,
) {
    let mut demux = Mp4Demuxer::open(path).expect("open");
    let mut decoder = factory.decoder(demux.info().codec).expect("decoder");
    for _ in 0..packets {
        let Some(p) = demux.next_packet().expect("packet") else {
            break;
        };
        if let Some((ptr, bytes)) = flood {
            for value in 0..8_u8 {
                // SAFETY: `ptr` is `bytes` bytes of device memory of this context; the null
                // stream is the legacy default stream.
                unsafe { result::memset_d8_async(ptr, value, bytes, std::ptr::null_mut()) }
                    .expect("flood");
            }
        }
        decoder.decode(&p, reader).expect("decode");
    }
    decoder.flush(reader).expect("flush");
}

/// A frame handed to the sink is complete for a reader on a non-blocking stream of its own, even
/// while the legacy default stream is busy: the decoder finishes its post-processing of a mapped
/// picture before the sink sees it (NVDEC's `cuvidMapVideoFrame` runs it on
/// `CUVIDPROCPARAMS::output_stream`).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_mapped_frame_is_complete_for_a_reader_on_its_own_stream() {
    let (factory, ctx) = setup();
    let path = smallest("derived/phone_h264");
    ctx.bind_to_thread().expect("bind");
    let staging_bytes = 64 << 20;
    let flood_bytes = 1 << 30;
    // SAFETY: plain allocations of this context, freed below.
    let (staging, flood) = unsafe {
        (
            result::malloc_sync(staging_bytes).expect("staging"),
            result::malloc_sync(flood_bytes).expect("flood buffer"),
        )
    };
    let stream = result::stream::create(result::stream::StreamKind::NonBlocking).expect("a stream");
    let mut reader = Reader {
        stream,
        staging,
        staging_bytes,
        settle: true,
        hashes: Vec::new(),
    };
    read_frames(&factory, &path, 60, &mut reader, None);
    let reference = std::mem::take(&mut reader.hashes);
    reader.settle = false;
    read_frames(&factory, &path, 60, &mut reader, Some((flood, flood_bytes)));
    ctx.bind_to_thread().expect("bind");
    result::ctx::synchronize().expect("sync");
    // SAFETY: allocated above, no work left on them.
    unsafe {
        result::stream::destroy(stream).expect("stream");
        result::free_sync(staging).expect("free");
        result::free_sync(flood).expect("free");
    }
    assert!(!reference.is_empty());
    let differ = reference
        .iter()
        .zip(&reader.hashes)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "{} frames, {differ} read differently under a busy default stream",
        reference.len()
    );
    assert_eq!(reader.hashes.len(), reference.len());
    assert_eq!(differ, 0, "frames read before the decoder finished them");
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn decode_all(
    factory: &NvdecFactory,
    name: &str,
    sink: &mut Counting,
    shift_us: i64,
    decoder: &mut Option<gpu_video::session::NvdecDecoder>,
) -> usize {
    let mut source =
        gpu_video::demux::open(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    if decoder.is_none() {
        *decoder = Some(factory.decoder(source.info().codec).expect("decoder"));
    }
    let decoder = decoder.as_mut().expect("made above");
    let mut packets = 0;
    while let Some(mut p) = source
        .next_packet()
        .unwrap_or_else(|e| panic!("{name}: {e}"))
    {
        p.pts_us += shift_us;
        p.discontinuity |= packets == 0 && shift_us != 0;
        decoder
            .decode(&p, sink)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        packets += 1;
    }
    packets
}

/// Decode order to display order on clips with B frames (the `Counting` sink asserts that
/// presentation times only rise): one frame out for every sample in, after the flush. The clips,
/// made by FFmpeg: x264 with a B pyramid (`seq_b`), x264 with two B frames (`bf2_30fps`), a
/// variable-rate clip with B frames (`vfr_bframes`) and x265 with B frames (`card_hevc`).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn frames_come_out_in_presentation_order_one_for_every_sample() {
    let (factory, ctx) = setup();
    for name in [
        "seq_b.mp4",
        "bf2_30fps.mp4",
        "vfr_bframes.mp4",
        "card_hevc.mkv",
    ] {
        let mut sink = Counting::default();
        let mut decoder = None;
        let packets = decode_all(&factory, name, &mut sink, 0, &mut decoder);
        decoder
            .as_mut()
            .expect("made")
            .flush(&mut sink)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        ctx.bind_to_thread().expect("bind");
        result::ctx::synchronize().expect("sync");
        assert_eq!(sink.frames as usize, packets, "{name}");
    }
}

/// A new sequence of the same size that asks for more decode surfaces (`seq_a`: no B frames, one
/// reference; `seq_b`: a B pyramid, eight references; both 320x240) gets a decoder made for it,
/// not the first one kept: every frame of both comes out and nothing is refused.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_mid_stream_sequence_change_of_the_same_size_decodes() {
    let (factory, ctx) = setup();
    let mut sink = Counting::default();
    let mut decoder = None;
    let a = decode_all(&factory, "seq_a.mp4", &mut sink, 0, &mut decoder);
    let b = decode_all(&factory, "seq_b.mp4", &mut sink, 10_000_000, &mut decoder);
    decoder
        .as_mut()
        .expect("made")
        .flush(&mut sink)
        .expect("flush");
    ctx.bind_to_thread().expect("bind");
    result::ctx::synchronize().expect("sync");
    assert_eq!(sink.frames as usize, a + b);
}

/// An interlaced H.264 clip (`interlaced_h264.mp4`, top field first, made with FFmpeg's
/// `-flags +ildct+ilme`) is deinterlaced by the decoder (adaptive mode): one frame out for each
/// frame in. The row-difference ratio of a frame is printed for the wave to read: adjacent rows
/// differ about as much as rows two apart in a clean frame, and far more in a combed one.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_interlaced_clip_decodes_to_one_deinterlaced_frame_each() {
    let (factory, ctx) = setup();
    let mut sink = Counting {
        dump: Some((10, std::env::temp_dir().join("gpu_video_interlaced.luma"))),
        ..Counting::default()
    };
    let mut decoder = None;
    let packets = decode_all(&factory, "interlaced_h264.mp4", &mut sink, 0, &mut decoder);
    decoder
        .as_mut()
        .expect("made")
        .flush(&mut sink)
        .expect("flush");
    ctx.bind_to_thread().expect("bind");
    result::ctx::synchronize().expect("sync");
    assert_eq!(sink.frames as usize, packets);
    let frame = sink.first.expect("a frame");
    let luma = std::fs::read(std::env::temp_dir().join("gpu_video_interlaced.luma")).expect("dump");
    let row = |y: usize| &luma[y * frame.pitch..y * frame.pitch + frame.coded_width as usize];
    let diff = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| u64::from(x.abs_diff(*y)))
            .sum::<u64>()
    };
    let rows = frame.display.bottom as usize - 2;
    let (adjacent, two_apart) = (0..rows).fold((0_u64, 0_u64), |(n, m), y| {
        (n + diff(row(y), row(y + 1)), m + diff(row(y), row(y + 2)))
    });
    println!(
        "SPIKE interlaced comb ratio {:.2} (adjacent rows over rows two apart)",
        adjacent as f64 / two_apart.max(1) as f64
    );
}

/// Every frame as (presentation time, hash of the luma plane), in display order.
#[derive(Default)]
struct Recording(Vec<(i64, u64)>);

impl FrameSink for Recording {
    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        use std::hash::{Hash, Hasher};
        let mut luma = vec![0_u8; f.pitch * f.coded_height as usize];
        wait_ready(f);
        // SAFETY: the mapped luma plane holds `pitch * coded_height` bytes until this call returns.
        unsafe { result::memcpy_dtoh_sync(&mut luma, f.luma_ptr) }.expect("copy luma");
        let mut hasher = std::hash::DefaultHasher::new();
        luma.hash(&mut hasher);
        self.0.push((f.pts_us, hasher.finish()));
        Ok(None)
    }
}

fn record(factory: &NvdecFactory, name: &str) -> Vec<(i64, u64)> {
    let mut source =
        gpu_video::demux::open(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut decoder = factory.decoder(source.info().codec).expect("decoder");
    let mut sink = Recording::default();
    while let Some(p) = source.next_packet().expect("packet") {
        decoder.decode(&p, &mut sink).expect("decode");
    }
    decoder.flush(&mut sink).expect("flush");
    sink.0
}

/// A display delay of 2 shows the same frames (same pixels) at the same presentation times in the
/// same order as delay 0, on clips with B frames and on a mid-stream sequence change (NVDEC
/// Programming Guide 4.1.1: the delay only lets the decoder run ahead).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_display_delay_shows_the_same_frames_in_the_same_order() {
    let (plain, _ctx) = setup();
    let delayed = NvdecFactory::open_with_display_delay(0, 2).expect("NVDEC");
    for name in ["seq_b.mp4", "bf2_30fps.mp4", "card_hevc.mkv", "seq_a.mp4"] {
        let at0 = record(&plain, name);
        let at2 = record(&delayed, name);
        assert!(!at0.is_empty(), "{name}");
        assert_eq!(at0, at2, "{name}: delay 2 differs from delay 0");
    }
}

/// The measuring rows of lane C2 (pending a wave run, plan 06 section 5.3): decode-only rate and
/// the card's memory with one decoder alive, at delay 0 and 2, on the smallest clip of
/// `OP_VIDEO_SET_V/<OP_DELAY_ROW_DIR, default derived/phone_h264>`. Correctness only is asserted;
/// read the `DELAYROW` lines.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn decode_rate_and_decoder_memory_at_delay_0_and_2() {
    let dir = gpu_parity::inputs::optional("OP_DELAY_ROW_DIR")
        .unwrap_or_else(|| "derived/phone_h264".into());
    let path = smallest(&dir);
    let ctx = CudaContext::new(0).expect("CUDA context");
    for delay in [0_u32, 2, 0, 2] {
        let factory = NvdecFactory::open_with_display_delay(0, delay).expect("NVDEC");
        let base = mem_used(&ctx);
        let mut demux = Mp4Demuxer::open(&path).expect("open");
        let mut decoder = factory.decoder(demux.info().codec).expect("decoder");
        let mut sink = Counting::default();
        let started = Instant::now();
        let mut first = true;
        let mut held = 0;
        while let Some(p) = demux.next_packet().expect("packet") {
            decoder.decode(&p, &mut sink).expect("decode");
            if first {
                held = mem_used(&ctx) - base;
                first = false;
            }
        }
        decoder.flush(&mut sink).expect("flush");
        ctx.bind_to_thread().expect("bind");
        result::ctx::synchronize().expect("sync");
        let secs = started.elapsed().as_secs_f64();
        println!(
            "DELAYROW delay={delay} frames={} fps={:.1} decoder_mib={}",
            sink.frames,
            sink.frames as f64 / secs,
            held >> 20
        );
        assert!(sink.frames > 0);
    }
}

/// What a frame holds (both planes), hashed on the host (FNV-1a).
fn plane_hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Both planes of a frame in bytes: the luma rows, then the interleaved chroma rows.
fn frame_bytes(f: &DecodedFrame) -> usize {
    f.chroma_offset() + f.pitch * (f.coded_height as usize).div_ceil(2)
}

/// Every frame's planes read on the host before the sink returns: the reference.
#[derive(Default)]
struct Settled(Vec<(i64, u64)>);

impl FrameSink for Settled {
    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        wait_ready(f);
        let mut planes = vec![0_u8; frame_bytes(f)];
        // SAFETY: the mapped planes hold `frame_bytes` bytes until this call returns.
        unsafe { result::memcpy_dtoh_sync(&mut planes, f.luma_ptr) }.expect("copy planes");
        self.0.push((f.pts_us, plane_hash(&planes)));
        Ok(None)
    }
}

/// A sink that queues its read (a copy of both planes into a buffer of its own, on a stream of its
/// own after the decoder's event) and returns an event for it: the decoder keeps each frame mapped
/// until that event completes. The copies are hashed after the decode.
struct Deferred {
    stream: sys::CUstream,
    copies: Vec<(i64, sys::CUdeviceptr, usize)>,
    flood: Option<(sys::CUdeviceptr, usize)>,
}

/// The event a `Deferred` frame returns.
#[derive(Debug)]
struct CopyDone(sys::CUevent);

// SAFETY: a CUevent is a driver handle usable from any thread of the process.
unsafe impl Send for CopyDone {}

impl ReadsDone for CopyDone {
    fn is_done(&self) -> Result<bool, VideoError> {
        // SAFETY: the event was made by the sink and lives until `Drop`.
        match unsafe { result::event::query(self.0) } {
            Ok(()) => Ok(true),
            Err(e) if e.0 == sys::cudaError_enum::CUDA_ERROR_NOT_READY => Ok(false),
            Err(e) => Err(VideoError::Sink(e.to_string())),
        }
    }

    fn wait(&self) -> Result<(), VideoError> {
        // SAFETY: as above.
        unsafe { result::event::synchronize(self.0) }.map_err(|e| VideoError::Sink(e.to_string()))
    }
}

impl Drop for CopyDone {
    fn drop(&mut self) {
        // SAFETY: made by the sink, destroyed once; the driver frees it when its work completes.
        let _ = unsafe { result::event::destroy(self.0) };
    }
}

impl FrameSink for Deferred {
    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        let bytes = frame_bytes(f);
        if let Some((ptr, len)) = self.flood {
            // keeps the sink's own stream busy, so its copy of this frame finishes long after the
            // decoder has gone on to the next pictures: an unmap before the event would let NVDEC
            // write over a surface the copy has not read yet
            for value in 0..8_u8 {
                // SAFETY: `ptr` is `len` bytes of this context, used by this stream only.
                unsafe { result::memset_d8_async(ptr, value, len, self.stream) }.expect("flood");
            }
        }
        // SAFETY: the allocation is freed by the test after the stream is idle; the event is the
        // session's, live for this call, and the stream waits for it on the card before the copy;
        // the new event is recorded after the copy and owned by the returned value.
        let done = unsafe {
            let copy = result::malloc_sync(bytes).expect("a copy buffer");
            result::stream::wait_event(
                self.stream,
                f.ready_event as sys::CUevent,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
            .expect("wait for the frame");
            result::memcpy_dtod_async(copy, f.luma_ptr, bytes, self.stream).expect("copy planes");
            let event = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                .expect("an event");
            result::event::record(event, self.stream).expect("record");
            self.copies.push((f.pts_us, copy, bytes));
            event
        };
        Ok(Some(Box::new(CopyDone(done))))
    }
}

/// Frames the decoder keeps mapped while their reads run come out as the frames it unmaps at once
/// do: the same pixels at the same times, with the sink's stream kept busy so its reads are still
/// queued when the next pictures are mapped. 8-bit, 10-bit, B frames, an interlaced
/// clip and a mid-stream sequence change (the decoder is rebuilt with frames held).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn frames_held_mapped_for_a_deferred_read_equal_the_settled_reads() {
    let (factory, ctx) = setup();
    ctx.bind_to_thread().expect("bind");
    let flood_bytes = 1 << 30;
    // SAFETY: plain allocations of this context, freed below.
    let flood = unsafe { result::malloc_sync(flood_bytes).expect("flood buffer") };
    let stream = result::stream::create(result::stream::StreamKind::NonBlocking).expect("a stream");
    for name in [
        "bf2_30fps.mp4",
        "seq_a.mp4",
        "seq_b.mp4",
        "card_hevc.mkv",
        "card_hevc10.mp4",
        "interlaced_h264.mp4",
    ] {
        let run = |sink: &mut dyn FrameSink| {
            let mut source =
                gpu_video::demux::open(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut decoder = factory.decoder(source.info().codec).expect("decoder");
            while let Some(p) = source.next_packet().expect("packet") {
                decoder.decode(&p, sink).expect("decode");
            }
            decoder.flush(sink).expect("flush");
        };
        let mut reference = Settled::default();
        run(&mut reference);
        let mut deferred = Deferred {
            stream,
            copies: Vec::new(),
            flood: Some((flood, flood_bytes)),
        };
        run(&mut deferred);
        ctx.bind_to_thread().expect("bind");
        result::ctx::synchronize().expect("sync");
        let got: Vec<(i64, u64)> = deferred
            .copies
            .iter()
            .map(|&(pts, ptr, bytes)| {
                let mut planes = vec![0_u8; bytes];
                // SAFETY: `ptr` holds `bytes` bytes, written by the stream that is idle now.
                unsafe { result::memcpy_dtoh_sync(&mut planes, ptr) }.expect("read copy");
                // SAFETY: allocated in the sink, read once.
                unsafe { result::free_sync(ptr) }.expect("free");
                (pts, plane_hash(&planes))
            })
            .collect();
        assert!(!reference.0.is_empty(), "{name}");
        assert_eq!(got.len(), reference.0.len(), "{name}: frame count");
        let differ = got.iter().zip(&reference.0).filter(|(a, b)| a != b).count();
        println!("{name}: {} frames, {differ} differ", got.len());
        assert_eq!(
            differ, 0,
            "{name}: frames read after the decoder reused them"
        );
    }
    // SAFETY: allocated above, no work left on them.
    unsafe {
        result::stream::destroy(stream).expect("stream");
        result::free_sync(flood).expect("free");
    }
}
