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

use cudakit::cudarc::driver::{CudaContext, result};
use gpu_video::VideoError;
use gpu_video::demux::{Mp4Demuxer, PacketSource};
use gpu_video::session::{DecodedFrame, Decoder, FrameSink, NvdecFactory, PixelFormat};

fn root() -> PathBuf {
    std::env::var_os("OP_VIDEO_SET_V")
        .map(PathBuf::from)
        .expect("set OP_VIDEO_SET_V to the folder of video set V")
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

#[derive(Default)]
struct Counting {
    frames: u64,
    first: Option<DecodedFrame>,
    last_pts: i64,
    dump: Option<(u64, PathBuf)>,
}

impl FrameSink for Counting {
    fn frame(&mut self, f: &DecodedFrame) -> Result<(), VideoError> {
        assert_ne!(f.luma_ptr, 0);
        let bytes = if f.format == PixelFormat::P016 { 2 } else { 1 };
        assert!(f.pitch >= f.coded_width as usize * bytes, "{f:?}");
        assert!(f.display.right <= f.coded_width && f.display.bottom <= f.coded_height);
        self.first.get_or_insert(*f);
        self.last_pts = f.pts_us;
        if let Some((at, path)) = &self.dump
            && *at == self.frames
        {
            let mut luma = vec![0_u8; f.pitch * f.coded_height as usize];
            // SAFETY: the mapped luma plane holds `pitch * coded_height` bytes until this call returns.
            unsafe { result::memcpy_dtoh_sync(&mut luma, f.luma_ptr) }.expect("copy luma");
            std::fs::write(path, &luma).expect("dump");
        }
        self.frames += 1;
        Ok(())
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
        if let Some(dir) = std::env::var_os("GPU_VIDEO_DUMP_DIR") {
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
fn prores_is_refused_before_any_decode() {
    let path = root().join("existing/derived_prores422hq_1080p.mov");
    let err = Mp4Demuxer::open(&path).expect_err("ProRes is not an NVDEC codec");
    assert!(matches!(err, VideoError::Unsupported(_)), "{err}");
}

/// The containers the crate demuxes besides plain MP4 (`tests/fixtures/card_*`, 256x192, 20 frames,
/// made by FFmpeg): each decodes to 20 device frames, the 10-bit one as P016.
#[test]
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
