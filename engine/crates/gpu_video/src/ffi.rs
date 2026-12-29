//! Every unsafe call into `libnvcuvid`: the library opened at run time, the parser and decoder
//! as owning types (each create paired with its destroy in a `Drop`), and the three parser
//! callbacks as trampolines onto a [`ParserEvents`] object.
//!
//! The struct layouts are those of `cuviddec.h` and `nvcuvid.h` of the NVIDIA Video Codec SDK
//! 12.1 (the SDK's headers carry the MIT licence, notice in `ATTRIBUTION.md`; the layouts were
//! checked against the sizes bindgen gives them in the `nvidia-video-codec-sdk` 0.4.0 crate, and
//! the `layout` test below pins them). Only the fields and calls the crate uses are written out;
//! `CUVIDPICPARAMS`, the codec-specific picture description the parser makes and the decoder
//! takes back unchanged, stays opaque.
//!
//! NVDEC programming guide: <https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html>
//! (parser, sequence callback, `cuvidCreateDecoder`, `cuvidMapVideoFrame`). The library is the
//! driver's `libnvcuvid.so.1`, mounted into a container by the NVIDIA container toolkit with the
//! `video` driver capability.

use std::ffi::{c_int, c_uint, c_ulong, c_ulonglong, c_void};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::error::VideoError;

/// `CUresult`; zero is `CUDA_SUCCESS`.
pub type CuResult = c_int;
const CUDA_SUCCESS: CuResult = 0;

/// The sonames tried in order: the driver's, then the development link.
const SONAMES: [&str; 2] = ["libnvcuvid.so.1", "libnvcuvid.so"];

/// `cudaVideoCodec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CudaVideoCodec {
    /// `cudaVideoCodec_H264`.
    H264 = 4,
    /// `cudaVideoCodec_HEVC`.
    Hevc = 8,
    /// `cudaVideoCodec_VP8`.
    Vp8 = 9,
    /// `cudaVideoCodec_VP9`.
    Vp9 = 10,
    /// `cudaVideoCodec_AV1`.
    Av1 = 11,
}

/// `cudaVideoChromaFormat_420`.
pub const CHROMA_420: c_int = 1;
/// `cudaVideoSurfaceFormat_NV12`.
pub const SURFACE_NV12: c_int = 0;
/// `cudaVideoSurfaceFormat_P016`.
pub const SURFACE_P016: c_int = 1;
/// `cudaVideoDeinterlaceMode_Weave`: progressive content, and interlaced content shown as coded.
const DEINTERLACE_WEAVE: c_int = 0;
/// `cudaVideoDeinterlaceMode_Adaptive`: the decoder's own deinterlacing, motion adaptive.
const DEINTERLACE_ADAPTIVE: c_int = 2;
/// `cudaVideoCreate_PreferCUVID`: the fixed-function decoder, never the CUDA-core fallback.
const CREATE_PREFER_CUVID: c_ulong = 0x04;

/// `CUVIDPICPARAMS`, opaque.
#[repr(C)]
pub struct PicParams {
    _opaque: [u8; 0],
}

/// `CUVIDEOFORMAT`, the sequence the parser found.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VideoFormat {
    /// `codec`.
    pub codec: c_int,
    /// `frame_rate.numerator`.
    pub frame_rate_num: c_uint,
    /// `frame_rate.denominator`.
    pub frame_rate_den: c_uint,
    /// `progressive_sequence`.
    pub progressive_sequence: u8,
    /// `bit_depth_luma_minus8`.
    pub bit_depth_luma_minus8: u8,
    /// `bit_depth_chroma_minus8`.
    pub bit_depth_chroma_minus8: u8,
    /// `min_num_decode_surfaces`.
    pub min_num_decode_surfaces: u8,
    /// `coded_width`.
    pub coded_width: c_uint,
    /// `coded_height`.
    pub coded_height: c_uint,
    /// `display_area` as left, top, right, bottom.
    pub display_area: [c_int; 4],
    /// `chroma_format`.
    pub chroma_format: c_int,
    /// `bitrate`.
    pub bitrate: c_uint,
    /// `display_aspect_ratio` as x, y.
    pub display_aspect_ratio: [c_int; 2],
    /// `video_signal_description`: the bit field byte, then the three colour bytes.
    pub video_signal: [u8; 4],
    /// `seqhdr_data_length`.
    pub seqhdr_data_length: c_uint,
}

/// `CUVIDPARSERDISPINFO`, one frame to show.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DispInfo {
    /// `picture_index`, the decoder's surface.
    pub picture_index: c_int,
    /// `progressive_frame`.
    pub progressive_frame: c_int,
    /// `top_field_first`.
    pub top_field_first: c_int,
    /// `repeat_first_field`.
    pub repeat_first_field: c_int,
    /// `timestamp`, in the clock the parser was given.
    pub timestamp: i64,
}

#[repr(C)]
struct SourceDataPacket {
    flags: c_ulong,
    payload_size: c_ulong,
    payload: *const u8,
    timestamp: i64,
}

const PKT_ENDOFSTREAM: c_ulong = 0x01;
const PKT_TIMESTAMP: c_ulong = 0x02;
const PKT_DISCONTINUITY: c_ulong = 0x04;

type SequenceCallback = unsafe extern "C" fn(*mut c_void, *mut VideoFormat) -> c_int;
type DecodeCallback = unsafe extern "C" fn(*mut c_void, *mut PicParams) -> c_int;
type DisplayCallback = unsafe extern "C" fn(*mut c_void, *mut DispInfo) -> c_int;
type OtherCallback = Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>;

#[repr(C)]
struct ParserParams {
    codec_type: c_int,
    max_num_decode_surfaces: c_uint,
    clock_rate: c_uint,
    error_threshold: c_uint,
    max_display_delay: c_uint,
    /// `bAnnexb : 1` and 31 reserved bits.
    flags: c_uint,
    reserved1: [c_uint; 4],
    user_data: *mut c_void,
    sequence: Option<SequenceCallback>,
    decode: Option<DecodeCallback>,
    display: Option<DisplayCallback>,
    operating_point: OtherCallback,
    sei: OtherCallback,
    reserved2: [*mut c_void; 5],
    ext_video_info: *mut c_void,
}

/// `CUVIDDECODECAPS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeCaps {
    /// `eCodecType`.
    pub codec: c_int,
    /// `eChromaFormat`.
    pub chroma_format: c_int,
    /// `nBitDepthMinus8`.
    pub bit_depth_minus8: c_uint,
    reserved1: [c_uint; 3],
    /// `bIsSupported`.
    pub is_supported: u8,
    /// `nNumNVDECs`.
    pub num_nvdecs: u8,
    /// `nOutputFormatMask`.
    pub output_format_mask: u16,
    /// `nMaxWidth`.
    pub max_width: c_uint,
    /// `nMaxHeight`.
    pub max_height: c_uint,
    /// `nMaxMBCount`.
    pub max_mb_count: c_uint,
    /// `nMinWidth`.
    pub min_width: u16,
    /// `nMinHeight`.
    pub min_height: u16,
    is_histogram_supported: u8,
    counter_bit_depth: u8,
    max_histogram_bins: u16,
    reserved3: [c_uint; 10],
}

/// `CUVIDDECODECREATEINFO`, the decoder to make.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CreateInfo {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec: c_int,
    chroma_format: c_int,
    creation_flags: c_ulong,
    bit_depth_minus8: c_ulong,
    intra_decode_only: c_ulong,
    max_width: c_ulong,
    max_height: c_ulong,
    reserved1: c_ulong,
    display_area: [i16; 4],
    output_format: c_int,
    deinterlace_mode: c_int,
    target_width: c_ulong,
    target_height: c_ulong,
    num_output_surfaces: c_ulong,
    vid_lock: *mut c_void,
    target_rect: [i16; 4],
    enable_histogram: c_ulong,
    reserved2: [c_ulong; 4],
}

impl CreateInfo {
    /// The decoder of a sequence (deinterlacing it when it is interlaced): output at the coded size (no scaling, the consumer crops to
    /// the display area), `surfaces` decode surfaces and `output_surfaces` output surfaces: the
    /// pictures that may be mapped at once (`ulNumOutputSurfaces`, NVDEC Video Decoder API
    /// Programming Guide 13.0, 4.2.2: "at most `ulNumOutputSurfaces` frames can be mapped at a
    /// time"). The session maps one picture per shown frame and keeps it mapped until its sink's
    /// reads are done, so it asks for as many as it may hold ([`crate::session::MAPPED_FRAMES`]).
    #[must_use]
    pub fn for_sequence(
        format: &VideoFormat,
        surfaces: u32,
        output_surfaces: u32,
        output_format: c_int,
    ) -> Self {
        let wide = |v: c_uint| c_ulong::from(v);
        Self {
            width: wide(format.coded_width),
            height: wide(format.coded_height),
            num_decode_surfaces: c_ulong::from(surfaces),
            codec: format.codec,
            chroma_format: format.chroma_format,
            creation_flags: CREATE_PREFER_CUVID,
            bit_depth_minus8: c_ulong::from(format.bit_depth_luma_minus8),
            intra_decode_only: 0,
            max_width: wide(format.coded_width),
            max_height: wide(format.coded_height),
            reserved1: 0,
            display_area: [0; 4],
            output_format,
            // the NVDEC guide's sample decoder does the same: an interlaced sequence
            // (`progressive_sequence` 0) is deinterlaced, a progressive one is left alone
            deinterlace_mode: if format.progressive_sequence == 0 {
                DEINTERLACE_ADAPTIVE
            } else {
                DEINTERLACE_WEAVE
            },
            target_width: wide(format.coded_width),
            target_height: wide(format.coded_height),
            num_output_surfaces: c_ulong::from(output_surfaces),
            vid_lock: ptr::null_mut(),
            target_rect: [0; 4],
            enable_histogram: 0,
            reserved2: [0; 4],
        }
    }
}

/// `CUVIDGETDECODESTATUS`: what the decoder says of one picture (`cuviddec.h`).
#[repr(C)]
struct DecodeStatus {
    /// `decodeStatus`, a `cuvidDecodeStatus`.
    status: c_int,
    reserved: [c_uint; 31],
    reserved2: [*mut c_void; 8],
}

/// What the decoder says of a decoded picture (`cuvidDecodeStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureStatus {
    /// Decoded, or no verdict (`Invalid`, `InProgress`, `Success`): the picture is shown.
    Fine,
    /// `cuvidDecodeStatus_Error_Concealed` (9): decoded with an error the decoder concealed; the
    /// picture is shown and the error counted.
    Concealed,
    /// `cuvidDecodeStatus_Error` (8): decoded with an error that is not concealed; the surface
    /// holds no usable picture.
    Failed,
}

impl PictureStatus {
    fn from_raw(raw: c_int) -> Self {
        match raw {
            8 => Self::Failed,
            9 => Self::Concealed,
            _ => Self::Fine,
        }
    }
}

/// `CUVIDPROCPARAMS`, how a frame is mapped.
#[repr(C)]
struct ProcParams {
    progressive_frame: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    reserved_flags: c_uint,
    reserved_zero: c_uint,
    raw_input_dptr: c_ulonglong,
    raw_input_pitch: c_uint,
    raw_input_format: c_uint,
    raw_output_dptr: c_ulonglong,
    raw_output_pitch: c_uint,
    reserved1: c_uint,
    output_stream: *mut c_void,
    reserved: [c_uint; 46],
    histogram_dptr: *mut c_ulonglong,
    reserved2: [*mut c_void; 1],
}

type Handle = *mut c_void;

macro_rules! fn_table {
    ($table:ident { $($name:ident : fn($($arg:ty),*) -> $ret:ty;)* }) => {
        #[expect(non_snake_case, reason = "the fields are the C entry points, named as libnvcuvid names them")]
        struct $table {
            $($name: unsafe extern "C" fn($($arg),*) -> $ret,)*
        }

        impl $table {
            /// # Safety
            /// `lib` stays loaded for as long as the table is used, and the declared signatures
            /// match the library's.
            unsafe fn load(lib: &libloading::Library) -> Result<Self, &'static str> {
                Ok($table {
                    // SAFETY: the caller's contract above.
                    $($name: *unsafe { lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>(stringify!($name).as_bytes()) }
                        .map_err(|_| stringify!($name))?,)*
                })
            }
        }
    };
}

fn_table!(Fns {
    cuvidCreateVideoParser: fn(*mut Handle, *mut ParserParams) -> CuResult;
    cuvidParseVideoData: fn(Handle, *mut SourceDataPacket) -> CuResult;
    cuvidDestroyVideoParser: fn(Handle) -> CuResult;
    cuvidGetDecoderCaps: fn(*mut DecodeCaps) -> CuResult;
    cuvidCreateDecoder: fn(*mut Handle, *mut CreateInfo) -> CuResult;
    cuvidDestroyDecoder: fn(Handle) -> CuResult;
    cuvidDecodePicture: fn(Handle, *mut PicParams) -> CuResult;
    cuvidGetDecodeStatus: fn(Handle, c_int, *mut DecodeStatus) -> CuResult;
    cuvidMapVideoFrame64: fn(Handle, c_int, *mut c_ulonglong, *mut c_uint, *mut ProcParams) -> CuResult;
    cuvidUnmapVideoFrame64: fn(Handle, c_ulonglong) -> CuResult;
});

fn check(call: &'static str, code: CuResult) -> Result<(), VideoError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(VideoError::Driver { call, code })
    }
}

/// `libnvcuvid`, opened.
pub struct Nvcuvid {
    fns: Fns,
    // Kept open for the life of `fns`; the table's pointers are into it.
    _lib: libloading::Library,
}

impl std::fmt::Debug for Nvcuvid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Nvcuvid")
    }
}

impl Nvcuvid {
    /// Opens the driver's `libnvcuvid` and resolves every entry point the crate calls.
    ///
    /// # Errors
    ///
    /// [`VideoError::LibraryMissing`] when no soname opens (no `video` driver capability, or no
    /// driver), [`VideoError::SymbolMissing`] naming the first absent entry point.
    pub fn open() -> Result<Arc<Self>, VideoError> {
        let mut last = String::new();
        for name in SONAMES {
            // SAFETY: opening a shared library runs its initialisers; libnvcuvid is NVIDIA's
            // driver library, the one this crate exists to call.
            match unsafe { libloading::Library::new(name) } {
                Ok(lib) => return Self::from_library(lib),
                Err(e) => last = format!("{name}: {e}"),
            }
        }
        Err(VideoError::LibraryMissing(last))
    }

    fn from_library(lib: libloading::Library) -> Result<Arc<Self>, VideoError> {
        // SAFETY: `lib` is stored beside the table and dropped after it; the signatures above are
        // those of `cuviddec.h` and `nvcuvid.h` (SDK 12.1).
        let fns = unsafe { Fns::load(&lib) }.map_err(VideoError::SymbolMissing)?;
        Ok(Arc::new(Self { fns, _lib: lib }))
    }

    /// What the card's decoder takes for a codec, chroma format and bit depth.
    ///
    /// The calling thread must have the CUDA context bound.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the call fails.
    pub fn caps(
        &self,
        codec: c_int,
        chroma_format: c_int,
        bit_depth_minus8: u32,
    ) -> Result<DecodeCaps, VideoError> {
        let mut caps = DecodeCaps {
            codec,
            chroma_format,
            bit_depth_minus8,
            ..DecodeCaps::default()
        };
        // SAFETY: `caps` is a live `CUVIDDECODECAPS`; the context is the caller's to bind.
        check("cuvidGetDecoderCaps", unsafe {
            (self.fns.cuvidGetDecoderCaps)(&raw mut caps)
        })?;
        Ok(caps)
    }
}

/// The three parser callbacks. Each returns what the parser expects: the sequence callback the
/// number of decode surfaces (one or less is a failure), the other two 1, or 0 to stop.
pub trait ParserEvents: Send {
    /// A callback panicked (`what` is the panic's message). The trampoline stops the parser with
    /// the callback's failure code; this records why, so the failure is not read as a damaged
    /// stream.
    fn panicked(&mut self, what: &str);
    /// A new sequence (the first, or one that changes the coded size, codec or chroma format).
    fn sequence(&mut self, format: &VideoFormat) -> c_int;
    /// A picture to decode.
    fn decode(&mut self, picture: PicRef<'_>) -> c_int;
    /// A picture to show.
    fn display(&mut self, info: &DispInfo) -> c_int;
}

/// A picture description the parser made, valid only inside the `decode` callback.
pub struct PicRef<'a> {
    ptr: NonNull<PicParams>,
    _scope: PhantomData<&'a mut PicParams>,
}

/// The parser of one video's bitstream.
pub struct Parser {
    lib: Arc<Nvcuvid>,
    handle: Handle,
    // The callbacks' `user_data`: a leaked thin pointer to the boxed events, freed in `Drop`.
    events: NonNull<Box<dyn ParserEvents>>,
}

// SAFETY: the parser handle is used from one thread at a time (`parse` takes `&mut self`), the
// events are `Send`, and libnvcuvid keeps no thread-local state for a parser.
unsafe impl Send for Parser {}

/// What the parser is told about a packet.
#[derive(Debug, Clone, Copy, Default)]
pub struct PacketFlags {
    /// The packet follows a seek: the parser forgets the pictures before it.
    pub discontinuity: bool,
}

/// The parser's creation parameters (`CUVIDPARSERPARAMS`).
fn parser_params(
    codec: CudaVideoCodec,
    clock_rate: u32,
    display_delay: u32,
    user_data: *mut c_void,
) -> ParserParams {
    ParserParams {
        codec_type: codec as c_int,
        // The sequence callback's answer sets the real count; the parser needs a bound first.
        max_num_decode_surfaces: 1,
        clock_rate,
        error_threshold: 100,
        max_display_delay: display_delay,
        flags: 0,
        reserved1: [0; 4],
        user_data,
        sequence: Some(sequence_trampoline),
        decode: Some(decode_trampoline),
        display: Some(display_trampoline),
        operating_point: None,
        sei: None,
        reserved2: [ptr::null_mut(); 5],
        ext_video_info: ptr::null_mut(),
    }
}

impl Parser {
    /// A parser for `codec` that calls `events`. `clock_rate` is the unit of the packets'
    /// timestamps (microseconds here); `display_delay` is the parser's `ulMaxDisplayDelay`: 0 shows
    /// a picture as soon as it is decoded, `n` lets the decoder work `n` pictures ahead of the display.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the parser cannot be made.
    pub fn new(
        lib: &Arc<Nvcuvid>,
        codec: CudaVideoCodec,
        clock_rate: u32,
        display_delay: u32,
        events: Box<dyn ParserEvents>,
    ) -> Result<Self, VideoError> {
        let events = NonNull::from(Box::leak(Box::new(events)));
        let mut params = parser_params(codec, clock_rate, display_delay, events.as_ptr().cast());
        let mut handle: Handle = ptr::null_mut();
        // SAFETY: `params` and `handle` are live for the call; the callbacks and `user_data`
        // stay valid until `Drop` destroys the parser and then frees `events`.
        let code = unsafe { (lib.fns.cuvidCreateVideoParser)(&raw mut handle, &raw mut params) };
        if let Err(e) = check("cuvidCreateVideoParser", code) {
            // SAFETY: made by `Box::leak` just above and never shared: the parser was not made.
            drop(unsafe { Box::from_raw(events.as_ptr()) });
            return Err(e);
        }
        Ok(Self {
            lib: Arc::clone(lib),
            handle,
            events,
        })
    }

    /// Gives the parser one packet; its callbacks run on this thread before the call returns.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the parser or a callback fails.
    pub fn parse(
        &mut self,
        payload: &[u8],
        timestamp_us: i64,
        flags: PacketFlags,
    ) -> Result<(), VideoError> {
        let mut bits = PKT_TIMESTAMP;
        if flags.discontinuity {
            bits |= PKT_DISCONTINUITY;
        }
        let mut packet = SourceDataPacket {
            flags: bits,
            payload_size: payload.len() as c_ulong,
            payload: payload.as_ptr(),
            timestamp: timestamp_us,
        };
        self.send(&mut packet)
    }

    /// Tells the parser the stream ended, so it shows the pictures it still holds.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the parser or a callback fails.
    pub fn end_of_stream(&mut self) -> Result<(), VideoError> {
        let mut packet = SourceDataPacket {
            flags: PKT_ENDOFSTREAM,
            payload_size: 0,
            payload: ptr::null(),
            timestamp: 0,
        };
        self.send(&mut packet)
    }

    fn send(&mut self, packet: &mut SourceDataPacket) -> Result<(), VideoError> {
        // SAFETY: the handle is live; the packet and its payload outlive the call, which reads
        // them and returns (the parser copies what it keeps).
        let code = unsafe { (self.lib.fns.cuvidParseVideoData)(self.handle, packet) };
        check("cuvidParseVideoData", code)
    }
}

impl Drop for Parser {
    fn drop(&mut self) {
        // SAFETY: the handle is the one made in `new`; destroying it stops every callback, after
        // which `events` (leaked in `new`) is freed exactly once.
        unsafe {
            (self.lib.fns.cuvidDestroyVideoParser)(self.handle);
            drop(Box::from_raw(self.events.as_ptr()));
        }
    }
}

/// Runs a callback body on the parser's events. A panic must not unwind into C: it stops the
/// parser (the callback's failure code, 0) and is handed to the events, which keep it as the cause.
///
/// # Safety
///
/// `user` is the pointer [`Parser::new`] leaked, alive until the parser is dropped; the parser
/// calls its callbacks one at a time on the thread inside `parse`.
unsafe fn guarded(user: *mut c_void, body: impl FnOnce(&mut dyn ParserEvents) -> c_int) -> c_int {
    // SAFETY: the caller's contract above.
    let events = unsafe { &mut **user.cast::<Box<dyn ParserEvents>>() };
    match catch_unwind(AssertUnwindSafe(|| body(&mut *events))) {
        Ok(code) => code,
        Err(payload) => {
            let what = crate::error::panic_message(&*payload);
            // a second panic out of the handler would unwind into C: it is the same failure
            let _ = catch_unwind(AssertUnwindSafe(|| events.panicked(&what)));
            0
        }
    }
}

unsafe extern "C" fn sequence_trampoline(user: *mut c_void, format: *mut VideoFormat) -> c_int {
    // SAFETY: see `guarded`; `format` is valid for the call.
    unsafe { guarded(user, |events| events.sequence(&*format)) }
}

unsafe extern "C" fn decode_trampoline(user: *mut c_void, picture: *mut PicParams) -> c_int {
    // SAFETY: see `guarded`; the picture is valid only for this call, and `PicRef` borrows it for
    // no longer.
    unsafe {
        guarded(user, |events| {
            let Some(ptr) = NonNull::new(picture) else {
                return 0;
            };
            events.decode(PicRef {
                ptr,
                _scope: PhantomData,
            })
        })
    }
}

unsafe extern "C" fn display_trampoline(user: *mut c_void, info: *mut DispInfo) -> c_int {
    // SAFETY: see `guarded`. A null `info` is the end-of-stream notice (`CUVID_PKT_NOTIFY_EOS`,
    // which this crate does not ask for): nothing to show.
    unsafe {
        guarded(user, |events| match info.as_ref() {
            Some(info) => events.display(info),
            None => 1,
        })
    }
}

/// The hardware decoder of one sequence.
pub struct Decoder {
    lib: Arc<Nvcuvid>,
    handle: Handle,
}

// SAFETY: one thread at a time uses the handle, and each call binds the context first (the
// session does); libnvcuvid takes no thread affinity for a decoder.
unsafe impl Send for Decoder {}

impl Decoder {
    /// Creates the decoder, with no stream capture running in the process: beside one the driver
    /// invalidates the capture (measured, as is the destruction in `Drop`; the calls made for each
    /// picture do not). The calling thread must have the CUDA context bound.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the card or the memory refuses it.
    pub fn create(lib: &Arc<Nvcuvid>, info: &CreateInfo) -> Result<Self, VideoError> {
        let mut handle: Handle = ptr::null_mut();
        let mut info = *info;
        // SAFETY: both pointers are live for the call.
        let code = gpu_ctx_gate::context_wide(|| unsafe {
            (lib.fns.cuvidCreateDecoder)(&raw mut handle, &raw mut info)
        });
        check("cuvidCreateDecoder", code)?;
        Ok(Self {
            lib: Arc::clone(lib),
            handle,
        })
    }

    /// Decodes the picture the parser described.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the decoder fails.
    pub fn decode(&self, picture: &PicRef<'_>) -> Result<(), VideoError> {
        // SAFETY: the picture is the parser's, valid inside the callback this runs in.
        let code = unsafe { (self.lib.fns.cuvidDecodePicture)(self.handle, picture.ptr.as_ptr()) };
        check("cuvidDecodePicture", code)
    }

    /// What the decoder says of picture `picture_index`, after the parser handed it over. The
    /// verdict is advisory (not every codec reports one): a call that fails reads as no verdict.
    pub fn status(&self, picture_index: i32) -> PictureStatus {
        let mut status = DecodeStatus {
            status: 0,
            reserved: [0; 31],
            reserved2: [ptr::null_mut(); 8],
        };
        // SAFETY: the handle is live and `status` is a live `CUVIDGETDECODESTATUS`.
        let code = unsafe {
            (self.lib.fns.cuvidGetDecodeStatus)(self.handle, picture_index, &raw mut status)
        };
        if code == CUDA_SUCCESS {
            PictureStatus::from_raw(status.status)
        } else {
            PictureStatus::Fine
        }
    }

    /// Maps a decoded picture into device memory until the returned guard drops. The decoder's
    /// post-processing of the picture into the mapped surface runs on `stream`
    /// (`CUVIDPROCPARAMS::output_stream`): the surface is complete once `stream` is.
    ///
    /// # Errors
    ///
    /// [`VideoError::Driver`] when the picture cannot be mapped.
    pub fn map(
        &self,
        picture_index: i32,
        info: &DispInfo,
        stream: *mut c_void,
    ) -> Result<Mapped<'_>, VideoError> {
        let mut params = ProcParams {
            progressive_frame: info.progressive_frame,
            second_field: 0,
            top_field_first: info.top_field_first,
            unpaired_field: c_int::from(info.repeat_first_field < 0),
            reserved_flags: 0,
            reserved_zero: 0,
            raw_input_dptr: 0,
            raw_input_pitch: 0,
            raw_input_format: 0,
            raw_output_dptr: 0,
            raw_output_pitch: 0,
            reserved1: 0,
            output_stream: stream,
            reserved: [0; 46],
            histogram_dptr: ptr::null_mut(),
            reserved2: [ptr::null_mut(); 1],
        };
        let mut device_ptr: c_ulonglong = 0;
        let mut pitch: c_uint = 0;
        // SAFETY: every pointer is live for the call.
        let code = unsafe {
            (self.lib.fns.cuvidMapVideoFrame64)(
                self.handle,
                picture_index,
                &raw mut device_ptr,
                &raw mut pitch,
                &raw mut params,
            )
        };
        check("cuvidMapVideoFrame64", code)?;
        Ok(Mapped {
            decoder: self,
            device_ptr,
            pitch,
        })
    }
}

impl Decoder {
    /// Unmaps a picture [`Mapped::detach`] kept mapped, making its output surface available again
    /// (guide 4.2.4: `cuvidUnmapVideoFrame` "must be called to make the output surface available").
    /// The calling thread must have the CUDA context bound.
    pub fn unmap(&self, picture: Detached) {
        // SAFETY: the pointer is the one `cuvidMapVideoFrame64` gave for this decoder.
        unsafe {
            (self.lib.fns.cuvidUnmapVideoFrame64)(self.handle, picture.device_ptr);
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the handle is the one made in `create`, destroyed once; the owner binds the
        // context before dropping.
        gpu_ctx_gate::context_wide(|| unsafe {
            (self.lib.fns.cuvidDestroyDecoder)(self.handle);
        });
    }
}

/// A decoded picture mapped into device memory; unmapped when dropped.
pub struct Mapped<'d> {
    decoder: &'d Decoder,
    device_ptr: c_ulonglong,
    pitch: c_uint,
}

impl Mapped<'_> {
    /// The `CUdeviceptr` of the first row of the luma plane.
    #[must_use]
    pub fn device_ptr(&self) -> u64 {
        self.device_ptr
    }

    /// Bytes from one row to the next, both planes.
    #[must_use]
    pub fn pitch(&self) -> usize {
        self.pitch as usize
    }
}

impl Mapped<'_> {
    /// Keeps the picture mapped past this guard: it stays mapped until the caller hands the
    /// returned value to [`Decoder::unmap`] (or the decoder is destroyed).
    #[must_use]
    pub fn detach(self) -> Detached {
        let device_ptr = self.device_ptr;
        std::mem::forget(self);
        Detached { device_ptr }
    }
}

/// A picture that stays mapped until [`Decoder::unmap`] is called for it: the session holds it
/// while a sink's reads of it are still queued on the card.
#[derive(Debug, PartialEq, Eq)]
pub struct Detached {
    device_ptr: c_ulonglong,
}

impl Drop for Mapped<'_> {
    fn drop(&mut self) {
        // SAFETY: the pointer is the one `cuvidMapVideoFrame64` gave for this decoder.
        unsafe {
            (self.decoder.lib.fns.cuvidUnmapVideoFrame64)(self.decoder.handle, self.device_ptr);
        }
    }
}

#[cfg(test)]
mod layout {
    use std::mem::size_of;

    use super::{
        CreateInfo, DecodeCaps, DecodeStatus, DispInfo, ParserParams, ProcParams, SourceDataPacket,
        VideoFormat,
    };

    /// The sizes bindgen derived from the SDK 12.1 headers (`nvidia-video-codec-sdk` 0.4.0,
    /// `linux_sys` layout tests, LP64).
    #[test]
    fn struct_sizes_are_the_headers() {
        assert_eq!(size_of::<VideoFormat>(), 64);
        assert_eq!(size_of::<SourceDataPacket>(), 32);
        assert_eq!(size_of::<DispInfo>(), 24);
        assert_eq!(size_of::<ParserParams>(), 136);
        assert_eq!(size_of::<DecodeCaps>(), 88);
        assert_eq!(size_of::<CreateInfo>(), 176);
        assert_eq!(size_of::<ProcParams>(), 264);
        // `CUVIDGETDECODESTATUS`: an int, 31 reserved ints, 8 reserved pointers (cuviddec.h)
        assert_eq!(size_of::<DecodeStatus>(), 192);
    }
}

#[cfg(test)]
mod callbacks {
    use std::sync::{Arc, Mutex};

    use super::*;

    struct Panicky {
        saw: Arc<Mutex<Vec<String>>>,
    }

    impl ParserEvents for Panicky {
        fn panicked(&mut self, what: &str) {
            self.saw.lock().expect("lock").push(what.to_owned());
        }
        fn sequence(&mut self, _format: &VideoFormat) -> c_int {
            panic!("a tracker bug");
        }
        fn decode(&mut self, _picture: PicRef<'_>) -> c_int {
            1
        }
        fn display(&mut self, _info: &DispInfo) -> c_int {
            1
        }
    }

    pub(super) fn format() -> VideoFormat {
        VideoFormat {
            codec: CudaVideoCodec::H264 as c_int,
            frame_rate_num: 30,
            frame_rate_den: 1,
            progressive_sequence: 1,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            min_num_decode_surfaces: 4,
            coded_width: 64,
            coded_height: 48,
            display_area: [0, 0, 64, 48],
            chroma_format: CHROMA_420,
            bitrate: 0,
            display_aspect_ratio: [4, 3],
            video_signal: [0; 4],
            seqhdr_data_length: 0,
        }
    }

    #[test]
    fn the_parser_shows_pictures_after_the_display_delay() {
        let params = |delay| {
            parser_params(CudaVideoCodec::H264, 1_000_000, delay, ptr::null_mut()).max_display_delay
        };
        assert_eq!(
            params(0),
            0,
            "the default shows a picture as soon as it is decoded"
        );
        assert_eq!(params(2), 2);
    }

    #[test]
    fn an_interlaced_sequence_is_deinterlaced_and_a_progressive_one_is_not() {
        let mut f = format();
        f.progressive_sequence = 0;
        let mode =
            |f: &VideoFormat| CreateInfo::for_sequence(f, 4, 1, SURFACE_NV12).deinterlace_mode;
        assert_eq!(mode(&f), DEINTERLACE_ADAPTIVE);
        f.progressive_sequence = 1;
        assert_eq!(mode(&f), DEINTERLACE_WEAVE);
    }

    #[test]
    fn a_panic_in_a_callback_stops_the_parser_and_reaches_the_events() {
        let saw = Arc::new(Mutex::new(Vec::new()));
        let events: Box<dyn ParserEvents> = Box::new(Panicky {
            saw: Arc::clone(&saw),
        });
        let user = Box::into_raw(Box::new(events));
        let mut format = format();
        // SAFETY: `user` is a live leaked box of the kind `Parser::new` makes, freed just below;
        // `format` is valid for the call.
        let code = unsafe { sequence_trampoline(user.cast(), &raw mut format) };
        // SAFETY: made by `Box::into_raw` above and not used again.
        drop(unsafe { Box::from_raw(user) });
        assert_eq!(code, 0, "the parser is stopped, not unwound through");
        assert_eq!(*saw.lock().expect("lock"), ["a tracker bug"]);
    }
}

#[cfg(test)]
mod status {
    use super::PictureStatus;

    #[test]
    fn only_the_error_statuses_are_errors() {
        // cuvidDecodeStatus: Invalid 0, InProgress 1, Success 2, Error 8, Error_Concealed 9
        for fine in [0, 1, 2, 3] {
            assert_eq!(PictureStatus::from_raw(fine), PictureStatus::Fine, "{fine}");
        }
        assert_eq!(PictureStatus::from_raw(8), PictureStatus::Failed);
        assert_eq!(PictureStatus::from_raw(9), PictureStatus::Concealed);
    }
}
