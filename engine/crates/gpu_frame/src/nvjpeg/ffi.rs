//! Every unsafe call into nvJPEG: the library loaded at run time, owning types for its objects
//! (each create paired with its destroy in a `Drop`), and the counting allocators.
//!
//! Derived from the nvJPEG part of `src/decode/nvjpeg/ffi.rs` of ortloom, the owner's Rust
//! serving project, at commit 59fbb42, used here under its MIT licence:
//!
//! > Copyright (c) 2026 David Macey
//! >
//! > Permission is hereby granted, free of charge, to any person obtaining a copy of this
//! > software and associated documentation files (the "Software"), to deal in the Software
//! > without restriction, including without limitation the rights to use, copy, modify, merge,
//! > publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
//! > to whom the Software is furnished to do so, subject to the following conditions:
//! >
//! > The above copyright notice and this permission notice shall be included in all copies or
//! > substantial portions of the Software.
//! >
//! > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//! > INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
//! > PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
//! > FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//! > OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//! > DEALINGS IN THE SOFTWARE.
//!
//! Taken: the symbol table resolved through `libloading` (`fn_table!`), the leaked library
//! handle, the status names, the decoupled decode sequence and the drop order of states before
//! their buffers. Changed: the CUDA runtime, NVRTC and driver tables are not taken (streams and
//! memory come from cudarc, `cuda.rs`); handles are created with the V2 allocators so every byte
//! nvJPEG allocates is counted (device bytes from the engine's pool in one [`ByteCount`], pinned
//! host bytes in another); each lane keeps a pinned and a device buffer per backend state, as
//! the Python engine's `nvjpeg_lanes.py` does.
//!
//! Signatures are those of `nvjpeg.h` in the `nvidia-nvjpeg` 13.2.3.58 wheel the engine image
//! ships (`NVJPEG_VER` 13.2.3.58); handles are pointers, enums C `int`s. nvJPEG documentation:
//! <https://docs.nvidia.com/cuda/nvjpeg/index.html> (1.3 thread safety: the handle is shared,
//! states, streams and buffers are per thread, user allocators must be thread safe; 2.2.8 and
//! 2.2.11 the V2 allocators; 2.3.1.6 `nvjpegCreateExV2`; decoupled decoding).

use std::ffi::{c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use cudakit::cudarc::driver::sys;

use crate::budget::ByteCount;
use crate::cuda::{Context, MemPool};
use crate::nvjpeg::alloc::{
    Counters, DevAllocatorV2, PinnedAllocatorV2, dev_free, dev_malloc, pinned_free, pinned_malloc,
};
use crate::nvjpeg::hardware::{HardwareProbe, HardwareUnavailable};
use crate::nvjpeg::status::{Backend, NvjpegFailure, NvjpegStatus, check};

pub(super) type Status = c_int;
pub(super) type Handle = *mut c_void;
type Decoder = *mut c_void;
type State = *mut c_void;
type JpegStream = *mut c_void;
type DecodeParams = *mut c_void;
type BufferPinned = *mut c_void;
type BufferDevice = *mut c_void;
pub(super) type CudaStream = *mut c_void;
pub(super) type EncoderState = *mut c_void;
pub(super) type EncoderParams = *mut c_void;

/// `nvjpegImage_t`.
#[repr(C)]
pub(super) struct NvjpegImage {
    pub(super) channel: [*mut u8; 4],
    pub(super) pitch: [usize; 4],
}

const NVJPEG_BACKEND_DEFAULT: c_int = 0;
const NVJPEG_FLAGS_DEFAULT: c_uint = 0;
const NVJPEG_OUTPUT_RGBI: c_int = 5;
const NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION: c_uint = 1 << 5;

/// The shared library's name, as the CUDA 13 toolkit and the `nvidia-nvjpeg` wheel install it.
pub const NVJPEG_SONAME: &str = "libnvjpeg.so.13";

/// Declares a table of C entry points and a loader that resolves every one of them or names the
/// first that is missing.
macro_rules! fn_table {
    ($vis:vis $table:ident { $($name:ident : fn($($arg:ty),*) -> $ret:ty;)* }) => {
        #[expect(non_snake_case, reason = "the fields are the C entry points, named as nvJPEG names them")]
        $vis struct $table {
            $($vis $name: unsafe extern "C" fn($($arg),*) -> $ret,)*
        }

        impl $table {
            /// # Safety
            /// `lib` stays loaded for as long as the table is used (it is leaked), and the
            /// declared signatures match the library's.
            unsafe fn load(lib: &libloading::Library) -> Result<Self, &'static str> {
                Ok($table {
                    // SAFETY: the caller's contract above.
                    $($name: *unsafe { lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>(stringify!($name)) }
                        .map_err(|_| stringify!($name))?,)*
                })
            }
        }
    };
}

fn_table!(Fns {
    nvjpegCreateExV2: fn(c_int, *mut DevAllocatorV2, *mut PinnedAllocatorV2, c_uint, *mut Handle) -> Status;
    nvjpegDestroy: fn(Handle) -> Status;
    nvjpegDecoderCreate: fn(Handle, c_int, *mut Decoder) -> Status;
    nvjpegDecoderDestroy: fn(Decoder) -> Status;
    nvjpegDecoderStateCreate: fn(Handle, Decoder, *mut State) -> Status;
    nvjpegJpegStateDestroy: fn(State) -> Status;
    nvjpegJpegStreamCreate: fn(Handle, *mut JpegStream) -> Status;
    nvjpegJpegStreamDestroy: fn(JpegStream) -> Status;
    nvjpegJpegStreamParse: fn(Handle, *const u8, usize, c_int, c_int, JpegStream) -> Status;
    nvjpegJpegStreamGetFrameDimensions: fn(JpegStream, *mut c_uint, *mut c_uint) -> Status;
    nvjpegJpegStreamGetComponentsNum: fn(JpegStream, *mut c_uint) -> Status;
    nvjpegDecodeParamsCreate: fn(Handle, *mut DecodeParams) -> Status;
    nvjpegDecodeParamsDestroy: fn(DecodeParams) -> Status;
    nvjpegDecodeParamsSetOutputFormat: fn(DecodeParams, c_int) -> Status;
    nvjpegDecoderJpegSupported: fn(Decoder, JpegStream, DecodeParams, *mut c_int) -> Status;
    nvjpegBufferPinnedCreateV2: fn(Handle, *mut PinnedAllocatorV2, *mut BufferPinned) -> Status;
    nvjpegBufferPinnedDestroy: fn(BufferPinned) -> Status;
    nvjpegBufferDeviceCreateV2: fn(Handle, *mut DevAllocatorV2, *mut BufferDevice) -> Status;
    nvjpegBufferDeviceDestroy: fn(BufferDevice) -> Status;
    nvjpegStateAttachPinnedBuffer: fn(State, BufferPinned) -> Status;
    nvjpegStateAttachDeviceBuffer: fn(State, BufferDevice) -> Status;
    nvjpegDecodeJpegHost: fn(Handle, Decoder, State, DecodeParams, JpegStream) -> Status;
    nvjpegDecodeJpegTransferToDevice: fn(Handle, Decoder, State, JpegStream, CudaStream) -> Status;
    nvjpegDecodeJpegDevice: fn(Handle, Decoder, State, *mut NvjpegImage, CudaStream) -> Status;
    nvjpegGetHardwareDecoderInfo: fn(Handle, *mut c_uint, *mut c_uint) -> Status;
    nvjpegJpegStateCreate: fn(Handle, *mut State) -> Status;
    nvjpegDecodeBatchedInitialize: fn(Handle, State, c_int, c_int, c_int) -> Status;
    nvjpegDecodeBatchedSupported: fn(Handle, JpegStream, *mut c_int) -> Status;
    nvjpegDecodeBatched: fn(Handle, State, *const *const u8, *const usize, *mut NvjpegImage, CudaStream) -> Status;
});

// The encoder's entry points (nvJPEG documentation 2.3.5, "JPEG Encoding"), a table of their own
// so a test can record the calls without filling the decoder's entries; loaded from the same
// library handle as `Fns`.
fn_table!(pub(super) EncFns {
    nvjpegEncoderStateCreate: fn(Handle, *mut EncoderState, CudaStream) -> Status;
    nvjpegEncoderStateDestroy: fn(EncoderState) -> Status;
    nvjpegEncoderParamsCreate: fn(Handle, *mut EncoderParams, CudaStream) -> Status;
    nvjpegEncoderParamsDestroy: fn(EncoderParams) -> Status;
    nvjpegEncoderParamsSetQuality: fn(EncoderParams, c_int, CudaStream) -> Status;
    nvjpegEncoderParamsSetEncoding: fn(EncoderParams, c_int, CudaStream) -> Status;
    nvjpegEncoderParamsSetOptimizedHuffman: fn(EncoderParams, c_int, CudaStream) -> Status;
    nvjpegEncoderParamsSetSamplingFactors: fn(EncoderParams, c_int, CudaStream) -> Status;
    nvjpegEncodeImage: fn(Handle, EncoderState, EncoderParams, *const NvjpegImage, c_int, c_int, c_int, CudaStream) -> Status;
    nvjpegEncodeRetrieveBitstream: fn(Handle, EncoderState, *mut u8, *mut usize, CudaStream) -> Status;
});

/// Load `soname` from `dir` when given and present there, else from the loader path. The handle
/// is leaked: every function pointer taken from it must stay valid for the life of the process,
/// and unloading a library that ran CUDA initialisers is worse than a leaked handle.
fn open(soname: &str, dir: Option<&Path>) -> Result<&'static libloading::Library, String> {
    let candidate = dir.map(|d| d.join(soname)).filter(|p| p.exists());
    let lib = match &candidate {
        // SAFETY: loading a shared library runs its initialisers; this is NVIDIA's nvJPEG.
        Some(path) => unsafe { libloading::Library::new(path) },
        // SAFETY: as above.
        None => unsafe { libloading::Library::new(soname) },
    }
    .map_err(|e| format!("{soname}: {e}"))?;
    Ok(Box::leak(Box::new(lib)))
}

/// The library's version (`nvjpegGetProperty` MAJOR, MINOR, PATCH), read before the rest of the
/// table so a missing symbol can name the version that lacks it.
#[expect(
    clippy::tuple_array_conversions,
    reason = "the three parts are read in a loop into an array and kept as the tuple `version()` returns"
)]
fn version_of(lib: &libloading::Library) -> Result<(i32, i32, i32), String> {
    type GetProperty = unsafe extern "C" fn(c_int, *mut c_int) -> Status;
    // SAFETY: the library is leaked (`open`); the signature is the header's.
    let get = *unsafe { lib.get::<GetProperty>("nvjpegGetProperty") }
        .map_err(|e| format!("{NVJPEG_SONAME}: nvjpegGetProperty: {e}"))?;
    let mut v = [0 as c_int; 3];
    for (kind, slot) in v.iter_mut().enumerate() {
        // SAFETY: `libraryPropertyType` MAJOR/MINOR/PATCH are 0/1/2; `slot` is a valid out-param.
        check("nvjpegGetProperty", unsafe { get(kind as c_int, slot) })
            .map_err(|e| e.to_string())?;
    }
    Ok((v[0], v[1], v[2]))
}

/// The library, one handle created with the counting allocators, and one decoder per backend.
/// The handle and the decoders are shared by every lane: the handle is documented thread safe;
/// sharing the decoders is what the Python lanes and the throwaway pipeline do (practice, not a
/// documented guarantee; plan 17 section 2.1).
pub(crate) struct Shared {
    fns: Fns,
    enc: EncFns,
    handle: Handle,
    decoders: [(Backend, Decoder); 2],
    /// A second handle created for `NVJPEG_BACKEND_HARDWARE` (the engine decodes only through
    /// the batched API of a handle made for it); null when the probe found no engine.
    hw_handle: Handle,
    hardware: HardwareProbe,
    version: (i32, i32, i32),
    // The callbacks' context and allocator descriptions, at fixed addresses for the handle's life.
    dev_alloc: Box<DevAllocatorV2>,
    pinned_alloc: Box<PinnedAllocatorV2>,
    _counters: Arc<Counters>,
}

#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "the raw handles are the fields the SAFETY note below covers"
)]
// SAFETY: the handle and decoders are shared across threads as documented (handle) and practised
// (decoders), see above; the boxes are never mutated after creation; the counters are atomics.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    /// Load nvJPEG (from `dir` first when given) and create the handle and decoders. The calling
    /// thread must have `ctx` bound.
    pub(crate) fn new(
        dir: Option<&Path>,
        ctx: &Arc<Context>,
        pool: &Arc<MemPool>,
        device: &Arc<ByteCount>,
        host: &Arc<ByteCount>,
    ) -> Result<Self, String> {
        let lib = open(NVJPEG_SONAME, dir)?;
        let version = version_of(lib)?;
        let lacks = |missing: &str| {
            format!(
                "{NVJPEG_SONAME} version {}.{}.{} lacks {missing} (the engine needs the V2 allocator and encoder API)",
                version.0, version.1, version.2
            )
        };
        // SAFETY: the library is leaked; the signatures are those of the shipped header.
        let fns = unsafe { Fns::load(lib) }.map_err(lacks)?;
        // SAFETY: as above.
        let enc = unsafe { EncFns::load(lib) }.map_err(lacks)?;
        let counters = Arc::new(Counters::new(
            ctx.clone(),
            pool.clone(),
            device.clone(),
            host.clone(),
        ));
        // The callbacks only read through this pointer (atomics and shared handles).
        let cptr: *mut c_void = Arc::as_ptr(&counters).cast_mut().cast();
        let mut dev_alloc = Box::new(DevAllocatorV2 {
            dev_malloc,
            dev_free,
            dev_ctx: cptr,
        });
        let mut pinned_alloc = Box::new(PinnedAllocatorV2 {
            pinned_malloc,
            pinned_free,
            pinned_ctx: cptr,
        });
        let mut handle: Handle = ptr::null_mut();
        // SAFETY: both allocator descriptions and their context live in boxes owned by the value
        // returned below, which destroys the handle before dropping them; `handle` is a valid
        // out-parameter.
        check("nvjpegCreateExV2", unsafe {
            (fns.nvjpegCreateExV2)(
                NVJPEG_BACKEND_DEFAULT,
                &raw mut *dev_alloc,
                &raw mut *pinned_alloc,
                NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION,
                &raw mut handle,
            )
        })
        .map_err(|e| e.to_string())?;
        let mut shared = Self {
            fns,
            enc,
            handle,
            decoders: [
                (Backend::GpuHybrid, ptr::null_mut()),
                (Backend::Hybrid, ptr::null_mut()),
            ],
            hw_handle: ptr::null_mut(),
            hardware: HardwareProbe::Unavailable(HardwareUnavailable::NoEngine),
            version,
            dev_alloc,
            pinned_alloc,
            _counters: counters,
        };
        for i in 0..shared.decoders.len() {
            let backend = shared.decoders[i].0;
            let mut d: Decoder = ptr::null_mut();
            // SAFETY: the handle is live; `d` is a valid out-parameter. On failure `shared` is
            // dropped, destroying exactly what was created (null decoders are skipped).
            check("nvjpegDecoderCreate", unsafe {
                (shared.fns.nvjpegDecoderCreate)(shared.handle, backend.raw(), &raw mut d)
            })
            .map_err(|e| e.to_string())?;
            shared.decoders[i].1 = d;
        }
        shared.probe_hardware();
        Ok(shared)
    }

    /// Ask the library for the hardware backend: create a handle for it and count its engines.
    /// A card without the engine answers a status or zero engines; either is recorded as the
    /// reason and the handle is destroyed, so the lanes decode on the other backends.
    fn probe_hardware(&mut self) {
        let mut h: Handle = ptr::null_mut();
        // SAFETY: the allocator descriptions live in boxes owned by `self`, which destroys the
        // handle before dropping them; `h` is a valid out-parameter.
        let created = check("nvjpegCreateExV2", unsafe {
            (self.fns.nvjpegCreateExV2)(
                Backend::Hardware.raw(),
                &raw mut *self.dev_alloc,
                &raw mut *self.pinned_alloc,
                NVJPEG_FLAGS_DEFAULT,
                &raw mut h,
            )
        });
        let answer = created.and_then(|()| {
            let (mut engines, mut cores) = (0 as c_uint, 0 as c_uint);
            // SAFETY: `h` is the live handle just created; both counts are valid out-parameters.
            check("nvjpegGetHardwareDecoderInfo", unsafe {
                (self.fns.nvjpegGetHardwareDecoderInfo)(h, &raw mut engines, &raw mut cores)
            })
            .map(|()| (engines, cores))
        });
        self.hardware = HardwareProbe::from_answer(answer);
        if self.hardware.is_available() {
            self.hw_handle = h;
        } else if !h.is_null() {
            // SAFETY: `h` was created above and is destroyed once; nothing was made from it.
            unsafe { (self.fns.nvjpegDestroy)(h) };
        }
    }

    /// What the probe found.
    pub(crate) fn hardware(&self) -> &HardwareProbe {
        &self.hardware
    }

    pub(crate) fn version(&self) -> (i32, i32, i32) {
        self.version
    }

    /// The encoder's entry points and the handle they take.
    pub(super) fn encoder(&self) -> (&EncFns, Handle) {
        (&self.enc, self.handle)
    }
}

/// The slot of a backend of the decoupled API; the hardware backend has none.
fn slot(backend: Backend) -> Result<usize, NvjpegFailure> {
    match backend {
        Backend::GpuHybrid => Ok(0),
        Backend::Hybrid => Ok(1),
        Backend::Hardware => Err(NvjpegFailure {
            call: "decoupled call on the hardware backend (batched API only)",
            status: NvjpegStatus(2),
        }),
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // The allocator callbacks bind the context themselves; the allocator descriptions and
        // their context are fields, dropped only after this body destroyed the handle.
        // SAFETY: every lane holds an `Arc<Shared>`, so none is alive; decoders go before the
        // handle; null decoders (a failed start) are skipped.
        unsafe {
            for (_, d) in &self.decoders {
                if !d.is_null() {
                    (self.fns.nvjpegDecoderDestroy)(*d);
                }
            }
            if !self.hw_handle.is_null() {
                (self.fns.nvjpegDestroy)(self.hw_handle);
            }
            if !self.handle.is_null() {
                (self.fns.nvjpegDestroy)(self.handle);
            }
        }
    }
}

/// What nvJPEG read from a JPEG's headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamInfo {
    pub width: u32,
    pub height: u32,
    pub components: u32,
}

/// One lane's objects for the hardware engine: a state and a parsed-stream object made on the
/// hardware handle, and the batch size the state was last initialised for (0 = not yet, or
/// after a failed batch, which nvJPEG wants re-initialised).
struct HwLane {
    state: State,
    stream: JpegStream,
    batch: usize,
}

// SAFETY: the state and stream object move between threads as long as one thread uses them at a
// time (nvJPEG documentation 1.3), which `&mut self` on every `LaneObjects` method enforces.
unsafe impl Send for HwLane {}

impl HwLane {
    /// Create the objects on `shared`'s hardware handle; what was made is destroyed on failure.
    fn create(shared: &Shared) -> Result<Self, NvjpegFailure> {
        let f = &shared.fns;
        let mut lane = Self {
            state: ptr::null_mut(),
            stream: ptr::null_mut(),
            batch: 0,
        };
        // SAFETY: the hardware handle is live for as long as `shared`; the out-parameters are
        // valid; a failure destroys what was made (null ones are skipped).
        let made = unsafe {
            check(
                "nvjpegJpegStateCreate",
                (f.nvjpegJpegStateCreate)(shared.hw_handle, &raw mut lane.state),
            )
            .and_then(|()| {
                check(
                    "nvjpegJpegStreamCreate",
                    (f.nvjpegJpegStreamCreate)(shared.hw_handle, &raw mut lane.stream),
                )
            })
        };
        match made {
            Ok(()) => Ok(lane),
            Err(e) => {
                lane.destroy(f);
                Err(e)
            }
        }
    }

    fn destroy(&mut self, f: &Fns) {
        // SAFETY: each object was created by `create` (null ones are skipped) and the lane's
        // CUDA stream was synchronised by its owner; the state goes before the stream.
        unsafe {
            if !self.state.is_null() {
                (f.nvjpegJpegStateDestroy)(self.state);
            }
            if !self.stream.is_null() {
                (f.nvjpegJpegStreamDestroy)(self.stream);
            }
        }
        self.state = ptr::null_mut();
        self.stream = ptr::null_mut();
    }
}

/// One lane's nvJPEG objects: a state per backend, each with its own pinned and device buffer
/// (`nvjpeg_lanes.py`), one parsed-stream object and the decode parameters (RGBI output), and
/// the hardware engine's objects when the card has the engine. Used by one thread at a time:
/// `Send`, not `Sync`.
pub(crate) struct LaneObjects {
    shared: Arc<Shared>,
    states: [State; 2],
    pinned: [BufferPinned; 2],
    device: [BufferDevice; 2],
    stream: JpegStream,
    params: DecodeParams,
    hw: Option<HwLane>,
}

// SAFETY: nvJPEG states, streams and buffers may move between threads as long as one thread uses
// them at a time (documentation 1.3), which `&mut self` on every method enforces.
unsafe impl Send for LaneObjects {}

/// Parse `data`'s headers into `stream`. With `save_stream = 0` the object keeps pointers into
/// `data`: the caller keeps `data` alive and unchanged until the lane's CUDA stream was
/// synchronised after the decode.
fn parse_into(
    f: &Fns,
    handle: Handle,
    stream: JpegStream,
    data: &[u8],
) -> Result<StreamInfo, NvjpegFailure> {
    let (mut w, mut h, mut n) = (0 as c_uint, 0 as c_uint, 0 as c_uint);
    // SAFETY: `data` is live for the call and, by the contract above, until the decode's stream
    // wait; `stream` and `handle` are the caller's live objects of the same handle.
    unsafe {
        check(
            "nvjpegJpegStreamParse",
            (f.nvjpegJpegStreamParse)(handle, data.as_ptr(), data.len(), 0, 0, stream),
        )?;
        check(
            "nvjpegJpegStreamGetFrameDimensions",
            (f.nvjpegJpegStreamGetFrameDimensions)(stream, &raw mut w, &raw mut h),
        )?;
        check(
            "nvjpegJpegStreamGetComponentsNum",
            (f.nvjpegJpegStreamGetComponentsNum)(stream, &raw mut n),
        )?;
    }
    Ok(StreamInfo {
        width: w,
        height: h,
        components: n,
    })
}

impl LaneObjects {
    /// Create a lane's objects; the calling thread must have the context bound.
    pub(crate) fn new(shared: Arc<Shared>) -> Result<Self, NvjpegFailure> {
        let mut lane = Self {
            shared,
            states: [ptr::null_mut(); 2],
            pinned: [ptr::null_mut(); 2],
            device: [ptr::null_mut(); 2],
            stream: ptr::null_mut(),
            params: ptr::null_mut(),
            hw: None,
        };
        let sh = lane.shared.clone();
        let f = &sh.fns;
        lane.create_decoding()?;
        // SAFETY: every call gets the live handle and a valid out-parameter; on failure `lane` is
        // dropped and destroys exactly the objects created so far (null ones are skipped).
        unsafe {
            check(
                "nvjpegJpegStreamCreate",
                (f.nvjpegJpegStreamCreate)(sh.handle, &raw mut lane.stream),
            )?;
            check(
                "nvjpegDecodeParamsCreate",
                (f.nvjpegDecodeParamsCreate)(sh.handle, &raw mut lane.params),
            )?;
            check(
                "nvjpegDecodeParamsSetOutputFormat",
                (f.nvjpegDecodeParamsSetOutputFormat)(lane.params, NVJPEG_OUTPUT_RGBI),
            )?;
        }
        // A card that passed the probe but cannot make the lane's engine objects decodes on the
        // other backends: the lane has no hardware path, the rest of it is unaffected.
        if sh.hardware().is_available() {
            lane.hw = HwLane::create(&sh).ok();
        }
        Ok(lane)
    }

    /// The states, pinned buffers and device buffers of both backends, each state with its
    /// buffers attached. These are what grows to the largest photo decoded.
    fn create_decoding(&mut self) -> Result<(), NvjpegFailure> {
        let sh = self.shared.clone();
        let f = &sh.fns;
        // SAFETY: every call gets the live handle and a valid out-parameter; the allocator
        // descriptions live in `sh`; on failure the caller's drop (or `destroy_decoding`)
        // destroys exactly the objects created so far (null ones are skipped).
        unsafe {
            for (i, (_, decoder)) in sh.decoders.iter().enumerate() {
                check(
                    "nvjpegDecoderStateCreate",
                    (f.nvjpegDecoderStateCreate)(sh.handle, *decoder, &raw mut self.states[i]),
                )?;
                let pinned_alloc = (&raw const *sh.pinned_alloc).cast_mut();
                check(
                    "nvjpegBufferPinnedCreateV2",
                    (f.nvjpegBufferPinnedCreateV2)(
                        sh.handle,
                        pinned_alloc,
                        &raw mut self.pinned[i],
                    ),
                )?;
                let dev_alloc = (&raw const *sh.dev_alloc).cast_mut();
                check(
                    "nvjpegBufferDeviceCreateV2",
                    (f.nvjpegBufferDeviceCreateV2)(sh.handle, dev_alloc, &raw mut self.device[i]),
                )?;
                check(
                    "nvjpegStateAttachPinnedBuffer",
                    (f.nvjpegStateAttachPinnedBuffer)(self.states[i], self.pinned[i]),
                )?;
                check(
                    "nvjpegStateAttachDeviceBuffer",
                    (f.nvjpegStateAttachDeviceBuffer)(self.states[i], self.device[i]),
                )?;
            }
        }
        Ok(())
    }

    /// Destroy what [`LaneObjects::create_decoding`] made, states before the buffers attached to
    /// them. The lane's CUDA stream must have been synchronised by the caller.
    fn destroy_decoding(&mut self) {
        let f = &self.shared.fns;
        // SAFETY: each object was created by this lane (null ones are skipped) and is destroyed
        // once, then nulled.
        unsafe {
            for s in &mut self.states {
                if !s.is_null() {
                    (f.nvjpegJpegStateDestroy)(*s);
                }
                *s = ptr::null_mut();
            }
            for b in &mut self.pinned {
                if !b.is_null() {
                    (f.nvjpegBufferPinnedDestroy)(*b);
                }
                *b = ptr::null_mut();
            }
            for b in &mut self.device {
                if !b.is_null() {
                    (f.nvjpegBufferDeviceDestroy)(*b);
                }
                *b = ptr::null_mut();
            }
        }
    }

    /// Give back the buffers a large photo grew (nvJPEG's buffers only ever grow): destroy the
    /// states and buffers and make them again, empty. The lane's CUDA stream must have been
    /// synchronised, and no decode may be pending.
    pub(crate) fn release_buffers(&mut self) -> Result<(), NvjpegFailure> {
        self.destroy_decoding();
        self.create_decoding()
    }

    /// Parse `data`'s headers into the lane's stream object (see [`parse_into`] for the
    /// lifetime the caller owes `data`).
    pub(crate) fn parse(&self, data: &[u8]) -> Result<StreamInfo, NvjpegFailure> {
        parse_into(&self.shared.fns, self.shared.handle, self.stream, data)
    }

    /// Whether `backend` decodes the stream last parsed (nvJPEG answers 0 for supported).
    pub(crate) fn supported(&mut self, backend: Backend) -> Result<bool, NvjpegFailure> {
        let decoder = self.shared.decoders[slot(backend)?].1;
        let mut answer: c_int = 1;
        // SAFETY: the decoder, stream object and params are live; `answer` is a valid out-param.
        check("nvjpegDecoderJpegSupported", unsafe {
            (self.shared.fns.nvjpegDecoderJpegSupported)(
                decoder,
                self.stream,
                self.params,
                &raw mut answer,
            )
        })?;
        Ok(answer == 0)
    }

    /// Decode the stream last parsed with `backend` into `dst` (interleaved RGB, `pitch` bytes per
    /// row, `pitch x height` bytes) on `cuda_stream`; the device work completes in stream order.
    pub(crate) fn decode(
        &mut self,
        backend: Backend,
        dst: u64,
        dst_len: usize,
        info: StreamInfo,
        cuda_stream: sys::CUstream,
    ) -> Result<(), NvjpegFailure> {
        let pitch = info.width as usize * 3;
        if dst_len < pitch * info.height as usize {
            return Err(NvjpegFailure {
                call: "decode (output smaller than the frame)",
                status: NvjpegStatus(2),
            });
        }
        let index = slot(backend)?;
        let (f, handle, decoder, state) = (
            &self.shared.fns,
            self.shared.handle,
            self.shared.decoders[index].1,
            self.states[index],
        );
        let mut image = NvjpegImage {
            channel: [
                dst as *mut u8,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ],
            pitch: [pitch, 0, 0, 0],
        };
        let stream: CudaStream = cuda_stream.cast();
        // SAFETY: `image` names a device buffer of at least `pitch x height` bytes (checked
        // above), what RGBI output of the parsed frame needs; state, decoder, params, stream
        // object and CUDA stream belong to this lane; the parsed input stays alive by `parse`'s
        // contract until the stream is synchronised.
        unsafe {
            check(
                "nvjpegDecodeJpegHost",
                (f.nvjpegDecodeJpegHost)(handle, decoder, state, self.params, self.stream),
            )?;
            check(
                "nvjpegDecodeJpegTransferToDevice",
                (f.nvjpegDecodeJpegTransferToDevice)(handle, decoder, state, self.stream, stream),
            )?;
            check(
                "nvjpegDecodeJpegDevice",
                (f.nvjpegDecodeJpegDevice)(handle, decoder, state, &raw mut image, stream),
            )?;
        }
        Ok(())
    }

    /// Whether this lane can decode on the hardware engine.
    pub(crate) fn hardware_ready(&self) -> bool {
        self.hw.is_some()
    }

    /// Parse `data` on the hardware handle and ask whether the engine decodes it; the stream's
    /// dimensions when it does, `None` when it does not (progressive, 4:1:0, 4:1:1, a component
    /// count the engine lacks) or when the lane has no hardware path. `data` is kept alive by
    /// the caller as for [`LaneObjects::parse`].
    pub(crate) fn hardware_supported(
        &self,
        data: &[u8],
    ) -> Result<Option<StreamInfo>, NvjpegFailure> {
        let Some(hw) = &self.hw else {
            return Ok(None);
        };
        let (f, handle) = (&self.shared.fns, self.shared.hw_handle);
        let info = parse_into(f, handle, hw.stream, data)?;
        let mut answer: c_int = 1;
        // SAFETY: the hardware handle and this lane's parsed-stream object are live; `answer` is
        // a valid out-parameter.
        check("nvjpegDecodeBatchedSupported", unsafe {
            (f.nvjpegDecodeBatchedSupported)(handle, hw.stream, &raw mut answer)
        })?;
        Ok((answer == 0).then_some(info))
    }

    /// Decode `inputs` as one batch on the hardware engine into the RGBI destinations `dsts`
    /// (device address, byte length and parsed dimensions of each), on `cuda_stream`; device
    /// work completes in stream order. `inputs` stay alive until the stream is synchronised. A
    /// failed batch needs the state initialised again, which the next call does.
    pub(crate) fn hardware_decode_batch(
        &mut self,
        inputs: &[&[u8]],
        dsts: &[(u64, usize, StreamInfo)],
        cuda_stream: sys::CUstream,
    ) -> Result<(), NvjpegFailure> {
        let bad = |call| NvjpegFailure {
            call,
            status: NvjpegStatus(2),
        };
        let n = inputs.len();
        if n == 0 || n != dsts.len() || n > c_int::MAX as usize {
            return Err(bad(
                "hardware batch (inputs and destinations differ or are empty)",
            ));
        }
        if dsts
            .iter()
            .any(|(_, len, info)| *len < info.width as usize * 3 * info.height as usize)
        {
            return Err(bad("hardware batch (an output is smaller than its frame)"));
        }
        let Some(hw) = self.hw.as_mut() else {
            return Err(bad("hardware batch (no hardware engine on this lane)"));
        };
        let (f, handle) = (&self.shared.fns, self.shared.hw_handle);
        let stream: CudaStream = cuda_stream.cast();
        if hw.batch != n {
            // SAFETY: the hardware handle and this lane's state are live; one CPU thread for the
            // host part (the lane's own thread does the rest).
            check("nvjpegDecodeBatchedInitialize", unsafe {
                (f.nvjpegDecodeBatchedInitialize)(
                    handle,
                    hw.state,
                    n as c_int,
                    1,
                    NVJPEG_OUTPUT_RGBI,
                )
            })?;
            hw.batch = n;
        }
        let pointers: Vec<*const u8> = inputs.iter().map(|d| d.as_ptr()).collect();
        let lengths: Vec<usize> = inputs.iter().map(|d| d.len()).collect();
        let mut images: Vec<NvjpegImage> = dsts
            .iter()
            .map(|(addr, _, info)| NvjpegImage {
                channel: [
                    *addr as *mut u8,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ],
                pitch: [info.width as usize * 3, 0, 0, 0],
            })
            .collect();
        // SAFETY: the arrays have `n` entries, the `n` the state was initialised for; every
        // destination is a device buffer of at least `pitch x height` bytes (checked above); the
        // inputs stay alive and unchanged until the lane's stream was
        // synchronised (the caller holds them).
        let done = check("nvjpegDecodeBatched", unsafe {
            (f.nvjpegDecodeBatched)(
                handle,
                hw.state,
                pointers.as_ptr(),
                lengths.as_ptr(),
                images.as_mut_ptr(),
                stream,
            )
        });
        if done.is_err() {
            hw.batch = 0;
        }
        done
    }
}

impl Drop for LaneObjects {
    fn drop(&mut self) {
        self.destroy_decoding();
        let f = &self.shared.fns;
        if let Some(hw) = &mut self.hw {
            hw.destroy(f);
        }
        // SAFETY: each object was created by this lane (null ones are skipped) and the lane's
        // CUDA stream was synchronised by its owner before the drop.
        unsafe {
            if !self.stream.is_null() {
                (f.nvjpegJpegStreamDestroy)(self.stream);
            }
            if !self.params.is_null() {
                (f.nvjpegDecodeParamsDestroy)(self.params);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_an_error_value() {
        let dir = std::env::temp_dir().join("gpu_frame-no-such-dir");
        assert!(open("libgpu_frame_no_such_library.so.0", Some(&dir)).is_err());
    }
}
