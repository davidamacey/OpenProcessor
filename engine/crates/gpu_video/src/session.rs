//! One video's decode: packets in, device frames out.
//!
//! [`Decoder`] is what the engine's video service drives; [`NvdecDecoder`] is the one that talks to
//! the card, and the engine's tests drive the service with a stub. A frame reaches the
//! [`FrameSink`] as device NV12 (P016 for a 10-bit stream) mapped from NVDEC's surface for the
//! length of the call. It is complete on the device once [`DecodedFrame::ready_event`] completes:
//! the decoder's post-processing on its own stream records that event instead of the host waiting
//! for it. A sink orders its reads after the event (a stream wait before a read on its stream,
//! `cuEventSynchronize` before a host copy).
//!
//! The frame stays mapped until the sink's reads are over. A sink that finished them before it
//! returned answers `None` and the surface is unmapped at once. A sink that queued them on the card
//! and returned answers a [`ReadsDone`] (an event it recorded after its last read) and the decoder
//! keeps the picture mapped, up to [`MAPPED_FRAMES`] of them, unmapping each once its event
//! completed: `cuEventQuery` before a map, `cuEventSynchronize` only when every output surface is
//! held, at the end of the stream, before a rebuilt decoder and on drop. The decoder is made with
//! that many output surfaces (`ulNumOutputSurfaces`, NVDEC Video Decoder API Programming Guide
//! 13.0, 4.2.2: "at most `ulNumOutputSurfaces` frames can be mapped at a time").
//!
//! Mapping is work: the card post-processes the picture into an output surface, and the call waits
//! until the picture is decoded (the same guide, 4.2.4). So a progressive picture is offered to
//! [`FrameSink::wants`] first, and one the sink has no use for is never mapped.
//!
//! The parser runs its callbacks on the thread of [`Decoder::decode`]. The sink is lent to them
//! for exactly that call, so the callbacks can map each picture while the parser still holds it
//! (after the display callback returns, the parser may reuse the surface).

use std::ffi::c_int;
use std::sync::{Arc, Mutex, PoisonError};

use cudakit::cudarc::driver::{CudaContext, CudaEvent, CudaStream, sys};

use crate::demux::{Packet, VideoCodec};
use crate::error::VideoError;
use crate::ffi::{
    CHROMA_420, CreateInfo, CudaVideoCodec, Decoder as Nvdec, Detached, DispInfo, Nvcuvid,
    PacketFlags, Parser, ParserEvents, PicRef, PictureStatus, SURFACE_NV12, SURFACE_P016,
    VideoFormat,
};
use crate::held::Held;
pub use crate::held::ReadsDone;

/// Output surfaces of a decoder, the most pictures held mapped while their sink's reads run. Two:
/// the frame being converted while the decoder works on the next; a third would add a surface
/// (3.1 MB at 1080p NV12, 12.4 MB at 4K) for a convert that ends long before the next picture
/// decodes (about 1.3 ms a 1080p frame on one engine against about 0.1 ms to convert).
pub const MAPPED_FRAMES: u32 = 2;

/// The unit of the packets' timestamps in the parser.
const CLOCK_RATE_HZ: u32 = 1_000_000;

/// The layout of a mapped frame's two planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 8-bit 4:2:0, a plane of Y then a plane of interleaved UV.
    Nv12,
    /// 10 or more bits in 16-bit samples, the same two planes (`cudaVideoSurfaceFormat_P016`).
    P016,
}

/// The YCbCr matrix a stream's colours are coded with (ITU-T H.273, `matrix_coefficients`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    /// Rec. 601 (H.273 values 5 and 6), the standard-definition default.
    Bt601,
    /// Rec. 709 (value 1), the high-definition default.
    Bt709,
    /// Rec. 2020 non-constant luminance (value 9), HDR and wide-gamut video.
    Bt2020,
}

/// How the planes of a frame turn into RGB: the stream's matrix and whether its samples use the
/// full range or the studio swing (16 to 235 in 8 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourSpec {
    /// The matrix.
    pub matrix: Matrix,
    /// `video_full_range_flag`.
    pub full_range: bool,
}

/// `matrix_coefficients` and the picture height at and above which an unspecified matrix is read
/// as Rec. 709 (the rule of FFmpeg's swscale and of NVIDIA's converters).
const HD_HEIGHT: u32 = 720;

impl ColourSpec {
    /// The spec of a sequence header's `video_signal_description` (`[flags, primaries, transfer,
    /// matrix]`, the flags byte holding `video_format` in bits 0 to 2 and the full-range flag in
    /// bit 3). A matrix the stream leaves unspecified, or one this decoder has no name for, is
    /// chosen by height: 709 from 720 rows up, 601 below.
    #[must_use]
    pub fn from_signal(signal: [u8; 4], height: u32) -> Self {
        let by_height = if height >= HD_HEIGHT {
            Matrix::Bt709
        } else {
            Matrix::Bt601
        };
        let matrix = match signal[3] {
            1 => Matrix::Bt709,
            5 | 6 => Matrix::Bt601,
            9 | 10 => Matrix::Bt2020,
            _ => by_height,
        };
        Self {
            matrix,
            full_range: signal[0] & 0b1000 != 0,
        }
    }
}

/// The part of the coded frame the stream shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// First column shown.
    pub left: u32,
    /// First row shown.
    pub top: u32,
    /// One past the last column shown.
    pub right: u32,
    /// One past the last row shown.
    pub bottom: u32,
}

/// One decoded frame in device memory: valid inside [`FrameSink::frame`], and past it only while
/// the sink's [`ReadsDone`] has not said its reads are over (a sink that returns none reads it
/// before it returns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedFrame {
    /// Presentation time of the packet it came from, in microseconds.
    pub pts_us: i64,
    /// The plane layout.
    pub format: PixelFormat,
    /// Width of the coded picture (the surface's columns).
    pub coded_width: u32,
    /// Height of the coded picture (the surface's rows of luma).
    pub coded_height: u32,
    /// The shown part of it (the codec's own crop).
    pub display: Rect,
    /// How its planes turn into RGB.
    pub colour: ColourSpec,
    /// The `CUdeviceptr` of the first luma row.
    pub luma_ptr: u64,
    /// Bytes from one row to the next, both planes.
    pub pitch: usize,
    /// The `CUevent` (as an integer) recorded on the decoder's stream after the picture's
    /// post-processing, valid for the length of [`FrameSink::frame`]; 0 when the frame needs no
    /// wait (a decoder that hands over frames complete on the host's side).
    pub ready_event: u64,
    /// The decode surfaces of the decoder that made the frame, its display delay's included: what
    /// it holds on the card.
    pub decode_surfaces: u32,
}

impl DecodedFrame {
    /// Bytes from `luma_ptr` to the first row of the interleaved chroma plane.
    #[must_use]
    pub fn chroma_offset(&self) -> usize {
        self.pitch * self.coded_height as usize
    }

    /// What is known of the frame without its pixels.
    #[must_use]
    pub fn picture(&self) -> Picture {
        Picture {
            pts_us: self.pts_us,
            format: self.format,
            coded_width: self.coded_width,
            coded_height: self.coded_height,
            display: self.display,
            decode_surfaces: self.decode_surfaces,
        }
    }
}

/// A decoded picture before it is mapped: what a [`DecodedFrame`] says of it without its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Picture {
    /// See [`DecodedFrame::pts_us`].
    pub pts_us: i64,
    /// See [`DecodedFrame::format`].
    pub format: PixelFormat,
    /// See [`DecodedFrame::coded_width`].
    pub coded_width: u32,
    /// See [`DecodedFrame::coded_height`].
    pub coded_height: u32,
    /// See [`DecodedFrame::display`].
    pub display: Rect,
    /// See [`DecodedFrame::decode_surfaces`].
    pub decode_surfaces: u32,
}

/// Takes the frames of a decode.
pub trait FrameSink {
    /// Whether the sink needs the pixels of `picture`, the next one in the order of
    /// [`FrameSink::frame`]. `true` (the default) brings the picture to [`FrameSink::frame`];
    /// `false` means the sink is done with it, having counted it if it counts, and the decoder
    /// goes on without mapping it. A decoder need not ask, so a sink's `frame` takes a picture its
    /// `wants` would have refused.
    ///
    /// # Errors
    ///
    /// As [`FrameSink::frame`].
    fn wants(&mut self, _picture: &Picture) -> Result<bool, VideoError> {
        Ok(true)
    }

    /// One frame, in presentation order within the stream's reordering. `None` means every read of
    /// the frame is over (or none was made) when this returns, so the surface is unmapped at once;
    /// `Some(done)` means the reads are queued on the card and the decoder keeps the surface
    /// mapped until `done` says they are over.
    ///
    /// # Errors
    ///
    /// Any error stops the decode; it comes back from [`Decoder::decode`]. A sink that returns an
    /// error has finished its reads of the frame (the surface is unmapped at once).
    fn frame(&mut self, frame: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError>;

    /// `count` pictures of the call that just ended failed to decode (or decoded with an error the
    /// decoder concealed). The decode went on; a failed picture is not shown. The count comes
    /// after the frames of the call, so a sink adds it to the next frame it takes.
    fn decode_errors(&mut self, _count: u32) {}
}

/// A video decoder: packets in, frames to a sink.
pub trait Decoder: Send {
    /// Decodes one packet; frames reach `sink` before the call returns.
    ///
    /// # Errors
    ///
    /// [`VideoError::Bitstream`] for a stream the decoder rejects, [`VideoError::Unsupported`] for
    /// a sequence the card cannot decode, [`VideoError::Driver`] for a fault of the card, and
    /// whatever the sink returned.
    fn decode(&mut self, packet: &Packet, sink: &mut dyn FrameSink) -> Result<(), VideoError>;

    /// Ends the stream: pictures the decoder still holds go to `sink`.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`].
    fn flush(&mut self, sink: &mut dyn FrameSink) -> Result<(), VideoError>;

    /// The decoder's name, reported in the window counters.
    fn name(&self) -> &'static str;
}

fn nvdec_codec(codec: VideoCodec) -> CudaVideoCodec {
    match codec {
        VideoCodec::H264 => CudaVideoCodec::H264,
        VideoCodec::Hevc => CudaVideoCodec::Hevc,
        VideoCodec::Vp9 => CudaVideoCodec::Vp9,
        VideoCodec::Av1 => CudaVideoCodec::Av1,
    }
}

/// The sink lent to the parser's callbacks for one call.
struct SinkSlot(Option<*mut dyn FrameSink>);

// SAFETY: the pointer is set at the start of `decode` and cleared before it returns, so it is only
// ever dereferenced by callbacks on the calling thread while the `&mut dyn FrameSink` it came from
// is borrowed; between calls the slot is `None`.
unsafe impl Send for SinkSlot {}

/// What a decoder is made for: a sequence that changes any of it needs a new one. The surface
/// count is in it: a sequence of the same size that asks for more decode surfaces (a second SPS
/// with a larger `max_dec_frame_buffering`, a concatenated clip) would otherwise be decoded into a
/// decoder too small for the picture indices its parser now hands out. The NVDEC programming
/// guide's sequence callback makes a new decoder (or reconfigures it) on any such change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SequenceKey {
    codec: c_int,
    width: u32,
    height: u32,
    surface: c_int,
    depth: u8,
    surfaces: u32,
    /// The deinterlacing is fixed when the decoder is made.
    interlaced: bool,
}

struct Core {
    lib: Arc<Nvcuvid>,
    /// The stream the decoder post-processes a mapped picture on (`output_stream`): its own, so a
    /// sink's reads on any other stream can be ordered after it. The legacy default stream (a null
    /// `output_stream`) does not order against the engine's non-blocking streams.
    stream: Arc<CudaStream>,
    /// Recorded on `stream` after each picture's post-processing: the frame's
    /// [`DecodedFrame::ready_event`]. One per decoder, recorded again per picture: a wait queued on
    /// it uses its latest record at the time of the wait (CUDA Runtime API, `cudaEventRecord`).
    ready: CudaEvent,
    sink: SinkSlot,
    /// Pictures the sink still reads, mapped on `decoder`: declared before it, so the reads are
    /// waited for before the decoder goes.
    held: Held<Detached>,
    decoder: Option<Nvdec>,
    /// What the decoder was made for, to tell a new sequence that needs a new decoder.
    made_for: Option<SequenceKey>,
    format: Option<(PixelFormat, u32, u32, [i32; 4], ColourSpec)>,
    error: Option<VideoError>,
    /// Pictures of the running call the decoder reported as failed, handed to the sink when it ends.
    pending_errors: u32,
    /// Pictures the decoder may work ahead of the display (the parser's `ulMaxDisplayDelay`); the
    /// decoder holds that many more surfaces.
    display_delay: u32,
}

/// Decode surfaces for a sequence: what the stream needs (`min_num_decode_surfaces`) and one more
/// for each picture of display delay, because the decoder holds delayed pictures until they are shown
/// (NVDEC Programming Guide, 4.1.1: with a display delay the application allocates extra surfaces).
fn decode_surfaces(min: u8, display_delay: u32) -> u32 {
    u32::from(min).max(1) + display_delay
}

impl Core {
    fn fail(&mut self, error: VideoError) -> c_int {
        self.error.get_or_insert(error);
        0
    }

    fn set_up(&mut self, format: &VideoFormat) -> Result<c_int, VideoError> {
        if format.chroma_format != CHROMA_420 {
            return Err(VideoError::Unsupported(format!(
                "chroma format {} (only 4:2:0 is decoded)",
                format.chroma_format
            )));
        }
        let depth = format.bit_depth_luma_minus8;
        if depth > 2 {
            return Err(VideoError::Unsupported(format!(
                "{}-bit samples",
                u32::from(depth) + 8
            )));
        }
        let caps = self
            .lib
            .caps(format.codec, format.chroma_format, u32::from(depth))?;
        if caps.is_supported == 0 {
            return Err(VideoError::Unsupported(format!(
                "the card's decoder does not take this stream (codec {}, {}-bit)",
                format.codec,
                u32::from(depth) + 8
            )));
        }
        if format.coded_width > caps.max_width
            || format.coded_height > caps.max_height
            || format.coded_width < u32::from(caps.min_width)
            || format.coded_height < u32::from(caps.min_height)
        {
            return Err(VideoError::Unsupported(format!(
                "a {}x{} picture is outside the decoder's {}x{} to {}x{}",
                format.coded_width,
                format.coded_height,
                caps.min_width,
                caps.min_height,
                caps.max_width,
                caps.max_height
            )));
        }
        let (pixel, surface) = if depth == 0 {
            (PixelFormat::Nv12, SURFACE_NV12)
        } else {
            (PixelFormat::P016, SURFACE_P016)
        };
        let surfaces = decode_surfaces(format.min_num_decode_surfaces, self.display_delay);
        let key = SequenceKey {
            codec: format.codec,
            width: format.coded_width,
            height: format.coded_height,
            surface,
            depth,
            surfaces,
            interlaced: format.progressive_sequence == 0,
        };
        if self.made_for != Some(key) {
            // A new decoder replaces the old one; the old one must be gone first so the card holds
            // one, and not before the sink's reads of the pictures it has mapped are over.
            self.drain_held()?;
            self.decoder = None;
            self.decoder = Some(Nvdec::create(
                &self.lib,
                &CreateInfo::for_sequence(format, surfaces, MAPPED_FRAMES, surface),
            )?);
            self.made_for = Some(key);
        }
        self.format = Some((
            pixel,
            format.coded_width,
            format.coded_height,
            format.display_area,
            ColourSpec::from_signal(format.video_signal, format.coded_height),
        ));
        Ok(c_int::try_from(surfaces).unwrap_or(c_int::MAX))
    }

    fn show(&mut self, info: &DispInfo) -> Result<(), VideoError> {
        let (Some(decoder), Some((pixel, width, height, area, colour))) =
            (&self.decoder, self.format)
        else {
            return Err(VideoError::Bitstream(
                "a picture came before any sequence".into(),
            ));
        };
        let Some(sink) = self.sink.0 else {
            return Err(VideoError::Sink(
                "a picture was shown outside a decode call".into(),
            ));
        };
        // SAFETY: see `SinkSlot`: the slot is set only while `decode` holds the `&mut` it came
        // from, and the parser runs one callback at a time, so this is the one reference to it.
        let sink = unsafe { &mut *sink };
        // Damaged pictures are counted and the video goes on (the Video Codec SDK's `NvDecoder`
        // reads `cuvidGetDecodeStatus` the same way); one that holds nothing usable is not shown.
        let status = decoder.status(info.picture_index);
        if status != PictureStatus::Fine {
            self.pending_errors += 1;
            if status == PictureStatus::Failed {
                return Ok(());
            }
        }
        let clamp = |v: i32| u32::try_from(v).unwrap_or(0);
        let picture = Picture {
            pts_us: info.timestamp,
            format: pixel,
            coded_width: width,
            coded_height: height,
            display: Rect {
                left: clamp(area[0]),
                top: clamp(area[1]),
                right: clamp(area[2]).min(width),
                bottom: clamp(area[3]).min(height),
            },
            decode_surfaces: self.made_for.map_or(0, |k| k.surfaces),
        };
        // the adaptive deinterlacer may look at the pictures mapped before this one, so an
        // interlaced sequence maps them all
        let progressive = self.made_for.is_some_and(|k| !k.interlaced);
        if progressive && !sink.wants(&picture)? {
            return Ok(());
        }
        // an output surface is free only once the sink's reads of an older picture are over
        self.held.make_room(|picture| decoder.unmap(picture))?;
        let mapped = decoder.map(info.picture_index, info, self.stream.cu_stream().cast())?;
        // the sink reads the surface on a stream of its own, ordered after the post-processing by
        // this event (where the Video Codec SDK's `NvDecoder` synchronizes its `m_cuvidStream`)
        self.ready
            .record(&self.stream)
            .map_err(|e| VideoError::Driver {
                call: "cuEventRecord",
                code: e.0 as i32,
            })?;
        let frame = DecodedFrame {
            pts_us: picture.pts_us,
            format: picture.format,
            coded_width: picture.coded_width,
            coded_height: picture.coded_height,
            display: picture.display,
            colour,
            luma_ptr: mapped.device_ptr(),
            pitch: mapped.pitch(),
            ready_event: self.ready.cu_event() as u64,
            decode_surfaces: picture.decode_surfaces,
        };
        if let Some(reads) = sink.frame(&frame)? {
            self.held.push(mapped.detach(), reads);
        }
        Ok(())
    }

    /// Waits for the sink's reads of every held picture and unmaps them, oldest first.
    fn drain_held(&mut self) -> Result<(), VideoError> {
        match &self.decoder {
            Some(decoder) => self.held.drain(|picture| decoder.unmap(picture)),
            None => Ok(()),
        }
    }
}

/// The callbacks, over the state `NvdecDecoder` shares with them.
struct Events(Arc<Mutex<Core>>);

impl Events {
    fn core(&self) -> std::sync::MutexGuard<'_, Core> {
        lock(&self.0)
    }
}

impl ParserEvents for Events {
    fn sequence(&mut self, format: &VideoFormat) -> c_int {
        let mut core = self.core();
        match core.set_up(format) {
            Ok(surfaces) => surfaces,
            Err(e) => core.fail(e),
        }
    }

    fn decode(&mut self, picture: PicRef<'_>) -> c_int {
        let mut core = self.core();
        let result = match &core.decoder {
            Some(decoder) => decoder.decode(&picture),
            None => Err(VideoError::Bitstream(
                "a picture came before any sequence".into(),
            )),
        };
        match result {
            Ok(()) => 1,
            Err(e) => core.fail(e),
        }
    }

    fn display(&mut self, info: &DispInfo) -> c_int {
        let mut core = self.core();
        match core.show(info) {
            Ok(()) => 1,
            Err(e) => core.fail(e),
        }
    }

    fn panicked(&mut self, what: &str) {
        // a panic is the engine's bug, never a verdict on the video: it must not read as a
        // damaged stream
        self.core().fail(VideoError::Sink(format!(
            "a decoder callback panicked: {what}"
        )));
    }
}

/// The card's NVDEC: the library and the device's primary context, from which a decoder is made per video.
#[derive(Clone)]
pub struct NvdecFactory {
    lib: Arc<Nvcuvid>,
    context: Arc<CudaContext>,
    display_delay: u32,
}

impl NvdecFactory {
    /// Opens `libnvcuvid` and retains the primary context of device `ordinal` (as
    /// `CUDA_VISIBLE_DEVICES` numbers it), the one the rest of the engine runs in.
    ///
    /// # Errors
    ///
    /// [`VideoError::LibraryMissing`] when there is no `libnvcuvid`, [`VideoError::Context`] when the
    /// context cannot be made.
    pub fn open(ordinal: usize) -> Result<Self, VideoError> {
        Self::open_with_display_delay(ordinal, 0)
    }

    /// As [`Self::open`], with decoders that work `display_delay` pictures ahead of the display
    /// (the parser's `ulMaxDisplayDelay` and that many more decode surfaces, NVDEC Programming
    /// Guide 4.1.1). 0 is [`Self::open`]: a picture is shown as soon as it is decoded. Frames come out
    /// in the same order either way; a delay costs the surfaces' memory and lets the next pictures
    /// decode while a shown one is still read.
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn open_with_display_delay(ordinal: usize, display_delay: u32) -> Result<Self, VideoError> {
        let lib = Nvcuvid::open()?;
        let context = CudaContext::new(ordinal).map_err(|e| VideoError::Context(e.to_string()))?;
        Ok(Self {
            lib,
            context,
            display_delay,
        })
    }

    /// A decoder for one video of `codec`.
    ///
    /// # Errors
    ///
    /// As [`NvdecDecoder::new`].
    pub fn decoder(&self, codec: VideoCodec) -> Result<NvdecDecoder, VideoError> {
        NvdecDecoder::new(
            &self.lib,
            Arc::clone(&self.context),
            codec,
            self.display_delay,
        )
    }
}

/// NVDEC on one card, for one video.
pub struct NvdecDecoder {
    context: Arc<CudaContext>,
    core: Arc<Mutex<Core>>,
    parser: Option<Parser>,
}

impl NvdecDecoder {
    /// A decoder for `codec` in `context`'s device. One per video; the card's decoder is made
    /// when the stream's first sequence header arrives.
    ///
    /// # Errors
    ///
    /// [`VideoError::Context`] when the context cannot be bound, [`VideoError::Driver`] when the
    /// parser cannot be made.
    pub fn new(
        lib: &Arc<Nvcuvid>,
        context: Arc<CudaContext>,
        codec: VideoCodec,
        display_delay: u32,
    ) -> Result<Self, VideoError> {
        bind(&context)?;
        // The first stream of a context object synchronizes the context (cudarc), which a capture
        // running in the process forbids: take turns with it.
        let stream = gpu_ctx_gate::context_wide(|| context.new_stream())
            .map_err(|e| VideoError::Context(e.to_string()))?;
        let ready = context
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(|e| VideoError::Context(e.to_string()))?;
        let core = Arc::new(Mutex::new(Core {
            lib: Arc::clone(lib),
            stream,
            ready,
            sink: SinkSlot(None),
            held: Held::new(MAPPED_FRAMES as usize),
            decoder: None,
            made_for: None,
            format: None,
            error: None,
            pending_errors: 0,
            display_delay,
        }));
        let parser = Parser::new(
            lib,
            nvdec_codec(codec),
            CLOCK_RATE_HZ,
            display_delay,
            Box::new(Events(Arc::clone(&core))),
        )?;
        Ok(Self {
            context,
            core,
            parser: Some(parser),
        })
    }

    fn run(
        &mut self,
        sink: &mut dyn FrameSink,
        call: impl FnOnce(&mut Parser) -> Result<(), VideoError>,
    ) -> Result<(), VideoError> {
        bind(&self.context)?;
        let Some(parser) = self.parser.as_mut() else {
            return Err(VideoError::Bitstream("the decoder is closed".into()));
        };
        let borrowed: *mut (dyn FrameSink + '_) = std::ptr::from_mut(sink);
        #[expect(
            clippy::transmute_ptr_to_ptr,
            reason = "a pointer cast cannot extend a trait object's lifetime bound"
        )]
        // SAFETY: only the trait object's lifetime bound is widened (a cast cannot do it), so the
        // pointer can sit in the shared state; the slot is cleared below before `sink`'s borrow
        // ends (see `SinkSlot`).
        let erased = unsafe {
            std::mem::transmute::<*mut (dyn FrameSink + '_), *mut (dyn FrameSink + 'static)>(
                borrowed,
            )
        };
        lock(&self.core).sink = SinkSlot(Some(erased));
        let result = call(parser);
        let mut core = lock(&self.core);
        core.sink = SinkSlot(None);
        let errors = std::mem::take(&mut core.pending_errors);
        let outcome = parser_outcome(core.error.take(), errors > 0, result);
        drop(core);
        if errors > 0 {
            sink.decode_errors(errors);
        }
        outcome
    }
}

/// What a call to the parser came to. A callback's own error is the cause: the parser only says
/// that it stopped. A parser failure that no callback and no failed picture explains is a fault of
/// the card or the driver (an Xid, a lost context), never a verdict on the video: it must not be
/// stored as a corrupt one. After a failed picture the parser's failure is the damaged stream's.
fn parser_outcome(
    callback: Option<VideoError>,
    failed_pictures: bool,
    parser: Result<(), VideoError>,
) -> Result<(), VideoError> {
    match (callback, parser) {
        (Some(e), _) => Err(e),
        (None, Err(VideoError::Driver { call, code })) if failed_pictures => {
            Err(VideoError::Bitstream(format!(
                "{call} stopped after a failed picture (status {code})"
            )))
        }
        (None, parser) => parser,
    }
}

fn lock(core: &Mutex<Core>) -> std::sync::MutexGuard<'_, Core> {
    core.lock().unwrap_or_else(PoisonError::into_inner)
}

fn bind(context: &CudaContext) -> Result<(), VideoError> {
    context
        .bind_to_thread()
        .map_err(|e| VideoError::Context(e.to_string()))
}

impl Decoder for NvdecDecoder {
    fn decode(&mut self, packet: &Packet, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        let flags = PacketFlags {
            discontinuity: packet.discontinuity,
        };
        self.run(sink, |parser| {
            parser.parse(&packet.data, packet.pts_us, flags)
        })
    }

    fn flush(&mut self, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        self.run(sink, Parser::end_of_stream)?;
        // the stream is over: no picture stays mapped past it
        lock(&self.core).drain_held()
    }

    fn name(&self) -> &'static str {
        "nvdec"
    }
}

impl Drop for NvdecDecoder {
    fn drop(&mut self) {
        // The parser goes first (no callback can run after it), then the card's decoder with the
        // context bound; a failure to bind leaves the driver to release them with the context.
        let _ = bind(&self.context);
        self.parser = None;
        let mut core = lock(&self.core);
        // the sink's reads end before the decoder's surfaces go
        let _ = core.drain_held();
        core.decoder = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parser_failure_nothing_explains_stays_a_fault_of_the_card() {
        let driver = VideoError::Driver {
            call: "cuvidParseVideoData",
            code: 999,
        };
        let out = parser_outcome(None, false, Err(driver));
        assert!(
            matches!(out, Err(VideoError::Driver { code: 999, .. })),
            "{out:?}"
        );
        assert_eq!(out.expect_err("a fault").refusal(), None);
    }

    #[test]
    fn a_callbacks_own_error_is_the_cause_not_the_parsers_status() {
        let cause = VideoError::Bitstream("a picture came before any sequence".into());
        let parser = Err(VideoError::Driver {
            call: "cuvidParseVideoData",
            code: 999,
        });
        let out = parser_outcome(Some(cause), false, parser);
        assert!(matches!(out, Err(VideoError::Bitstream(_))), "{out:?}");
    }

    #[test]
    fn a_parser_failure_after_a_failed_picture_is_the_damaged_streams() {
        let parser = Err(VideoError::Driver {
            call: "cuvidParseVideoData",
            code: 999,
        });
        let out = parser_outcome(None, true, parser);
        assert!(matches!(out, Err(VideoError::Bitstream(_))), "{out:?}");
        assert!(parser_outcome(None, true, Ok(())).is_ok());
    }

    fn key(surfaces: u32, interlaced: bool) -> SequenceKey {
        SequenceKey {
            codec: 4,
            width: 1920,
            height: 1088,
            surface: 0,
            depth: 0,
            surfaces,
            interlaced,
        }
    }

    #[test]
    fn a_sequence_of_the_same_size_with_more_surfaces_needs_a_new_decoder() {
        assert_eq!(key(4, false), key(4, false));
        assert_ne!(key(4, false), key(6, false));
        assert_ne!(key(4, false), key(4, true));
    }

    #[test]
    fn the_decode_surfaces_follow_the_display_delay() {
        assert_eq!(
            decode_surfaces(4, 0),
            4,
            "delay 0 is the stream's own count"
        );
        assert_eq!(decode_surfaces(0, 0), 1);
        assert_eq!(decode_surfaces(4, 2), 6);
        // a delay changes the count, so the sequence key makes a new decoder
        assert_ne!(
            key(decode_surfaces(4, 0), false),
            key(decode_surfaces(4, 2), false)
        );
    }

    #[test]
    fn a_named_matrix_is_taken_as_signalled() {
        let spec = |m| ColourSpec::from_signal([0, 0, 0, m], 480);
        assert_eq!(spec(1).matrix, Matrix::Bt709);
        assert_eq!(spec(5).matrix, Matrix::Bt601);
        assert_eq!(spec(6).matrix, Matrix::Bt601);
        assert_eq!(spec(9).matrix, Matrix::Bt2020);
    }

    #[test]
    fn an_unspecified_matrix_follows_the_height() {
        for unnamed in [0, 2, 3] {
            let at = |h| ColourSpec::from_signal([0, 0, 0, unnamed], h).matrix;
            assert_eq!(at(719), Matrix::Bt601);
            assert_eq!(at(720), Matrix::Bt709);
            assert_eq!(at(2160), Matrix::Bt709);
        }
    }

    #[test]
    fn the_full_range_flag_is_bit_three_of_the_first_byte() {
        let full = |b| ColourSpec::from_signal([b, 1, 1, 1], 1080).full_range;
        assert!(full(0b1000));
        assert!(full(0b1011));
        assert!(!full(0b0111));
        assert!(!full(0));
    }
}
