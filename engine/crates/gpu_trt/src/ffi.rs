//! The C ABI of `shim/op_trt_shim.h`, declared by hand, and every `unsafe` call into it.
//!
//! - **Declarations.** The 24 shim functions, linked statically from the library build.rs compiles.
//!   Each wraps one TensorRT 11.5 call (named in `shim/op_trt_shim.cpp`; TensorRT 11.5 C++ API,
//!   `NvInferRuntime.h` at tag v11.5). `bindgen` is not used: the header is small and plain C, and
//!   it would add libclang to every build (plan 09 section 3.6).
//! - **[`Shim`].** The same 24 operations as safe methods over the opaque handles [`RawRuntime`],
//!   [`RawEngine`] and [`RawContext`]; [`CShim`] calls the shim, `crate::fake` emulates it. Only the
//!   owning types of `runtime.rs`, `engine.rs` and `context.rs` call it.
//! - **Callbacks.** The `extern "C"` trampolines TensorRT's logger, error recorder and GPU allocator
//!   call. Each body runs under `catch_unwind`: a panic never crosses into C++ and becomes the
//!   interface's failure value (null, `false`, or "fatal" for the recorder).
//!
//! The handle invariant every safe method relies on: a raw handle is made only by the `Shim` that
//! later receives it, is owned by exactly one owning type, is destroyed exactly once in that type's
//! `Drop`, and its owner keeps its parent alive (`Arc`), so a context never outlives its engine and an
//! engine never outlives its runtime ("How TensorRT Works", Object Lifetimes;
//! `IRuntime::deserializeCudaEngine`: "Destroying the `IRuntime` before destroying all associated
//! `ICudaEngine` instances results in undefined behavior"). The handle types are only reachable inside
//! this crate, so no caller can forge or mix them.

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};

use crate::runtime::{CallbackState, Logger, Severity};

/// `OP_TRT_MAX_DIMS`, `nvinfer1::Dims64::MAX_DIMS`.
pub const MAX_DIMS: usize = 8;

/// `OpTrtDims`, `nvinfer1::Dims64`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OpTrtDims {
    nb_dims: i32,
    d: [i64; MAX_DIMS],
}

impl OpTrtDims {
    /// The extents, or `None` for TensorRT's "no such tensor or profile" (`nbDims == -1`) or a rank
    /// outside `0..=8`.
    pub fn extents(&self) -> Option<Vec<i64>> {
        let rank = usize::try_from(self.nb_dims).ok()?;
        self.d.get(..rank).map(<[i64]>::to_vec)
    }

    /// A shape of at most [`MAX_DIMS`] extents; longer shapes are refused by the caller.
    fn from_extents(extents: &[i64]) -> Option<Self> {
        let mut d = [0; MAX_DIMS];
        d.get_mut(..extents.len())?.copy_from_slice(extents);
        Some(Self {
            nb_dims: i32::try_from(extents.len()).ok()?,
            d,
        })
    }
}

/// `createInferRuntime_INTERNAL(void* logger, int32_t version)`.
pub type CreateRuntimeFn = unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void;

/// `OpTrtCallbacks`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OpTrtCallbacks {
    user: *mut c_void,
    report_error: extern "C" fn(*mut c_void, i32, *const c_char) -> bool,
    allocate: extern "C" fn(*mut c_void, u64, u64, u32) -> *mut c_void,
    deallocate: extern "C" fn(*mut c_void, *mut c_void) -> bool,
}

/// `OpTrtLogSink`: the process's one logger.
#[repr(C)]
struct OpTrtLogSink {
    user: *mut c_void,
    log: extern "C" fn(*mut c_void, i32, *const c_char),
}

#[repr(C)]
struct OpTrtRuntime {
    _opaque: [u8; 0],
}
#[repr(C)]
struct OpTrtEngine {
    _opaque: [u8; 0],
}
#[repr(C)]
struct OpTrtContext {
    _opaque: [u8; 0],
}

// SAFETY: every declaration matches `shim/op_trt_shim.h` (same names, argument and return types:
// `int32_t` is i32, `int64_t` i64, `uint64_t` u64, `size_t` usize, `bool` bool, pointers to the opaque
// structs); the library is linked statically by build.rs.
unsafe extern "C" {
    fn op_trt_header_version() -> i32;
    fn op_trt_header_build() -> i32;
    fn op_trt_runtime_create(
        create: CreateRuntimeFn,
        logger: *const OpTrtLogSink,
        callbacks: *const OpTrtCallbacks,
    ) -> *mut OpTrtRuntime;
    fn op_trt_runtime_destroy(runtime: *mut OpTrtRuntime);
    fn op_trt_engine_deserialize(
        runtime: *mut OpTrtRuntime,
        plan: *const c_void,
        size: usize,
    ) -> *mut OpTrtEngine;
    fn op_trt_engine_destroy(engine: *mut OpTrtEngine);
    fn op_trt_engine_nb_io_tensors(engine: *const OpTrtEngine) -> i32;
    fn op_trt_engine_io_tensor_name(engine: *const OpTrtEngine, index: i32) -> *const c_char;
    fn op_trt_engine_tensor_io_mode(engine: *const OpTrtEngine, name: *const c_char) -> i32;
    fn op_trt_engine_tensor_data_type(engine: *const OpTrtEngine, name: *const c_char) -> i32;
    fn op_trt_engine_tensor_format(
        engine: *const OpTrtEngine,
        name: *const c_char,
        profile: i32,
    ) -> i32;
    fn op_trt_engine_tensor_shape(engine: *const OpTrtEngine, name: *const c_char) -> OpTrtDims;
    fn op_trt_engine_nb_profiles(engine: *const OpTrtEngine) -> i32;
    fn op_trt_engine_profile_shape(
        engine: *const OpTrtEngine,
        name: *const c_char,
        profile: i32,
        selector: i32,
    ) -> OpTrtDims;
    fn op_trt_engine_device_memory_for_profile(engine: *const OpTrtEngine, profile: i32) -> i64;
    fn op_trt_engine_stat(engine: *const OpTrtEngine, stat: i32) -> i64;
    fn op_trt_context_create_user_managed(engine: *mut OpTrtEngine) -> *mut OpTrtContext;
    fn op_trt_context_destroy(context: *mut OpTrtContext);
    fn op_trt_context_set_profile(context: *mut OpTrtContext, profile: i32, stream: u64) -> bool;
    fn op_trt_context_set_input_shape(
        context: *mut OpTrtContext,
        name: *const c_char,
        dims: *const OpTrtDims,
    ) -> bool;
    fn op_trt_context_tensor_shape(context: *const OpTrtContext, name: *const c_char) -> OpTrtDims;
    fn op_trt_context_set_tensor_address(
        context: *mut OpTrtContext,
        name: *const c_char,
        address: u64,
    ) -> bool;
    fn op_trt_context_set_device_memory(context: *mut OpTrtContext, address: u64, size: i64);
    fn op_trt_context_all_input_shapes_set(context: *const OpTrtContext) -> bool;
    fn op_trt_context_enqueue(context: *mut OpTrtContext, stream: u64) -> bool;
}

/// The TensorRT version the shim was compiled against (`NV_TENSORRT_VERSION`, `NV_TENSORRT_BUILD` of
/// the vendored `NvInferVersion.h`).
pub fn header_version() -> (i32, i32) {
    // SAFETY: both functions return a compile-time constant and touch no state.
    unsafe { (op_trt_header_version(), op_trt_header_build()) }
}

/// A runtime handle (module docs: the handle invariant).
#[derive(Debug)]
pub struct RawRuntime(NonNull<c_void>);
/// An engine handle (module docs: the handle invariant).
#[derive(Debug)]
pub struct RawEngine(NonNull<c_void>);
/// A context handle (module docs: the handle invariant).
#[derive(Debug)]
pub struct RawContext(NonNull<c_void>);

// SAFETY: TensorRT's runtime and engine are safe to use from several threads for the operations this
// crate performs on them ("How TensorRT Works", Threading: non-modifying operations on a runtime or
// engine, deserializing an engine, creating contexts, including concurrently on one engine).
unsafe impl Send for RawRuntime {}
// SAFETY: as for `Send` above.
unsafe impl Sync for RawRuntime {}
// SAFETY: as for `RawRuntime`.
unsafe impl Send for RawEngine {}
// SAFETY: as for `RawRuntime`.
unsafe impl Sync for RawEngine {}
// SAFETY: a context may move between threads; it is not `Sync` (Threading: "using the same context
// concurrently from different threads results in undefined behavior"), and every call that changes it
// takes `&mut`.
unsafe impl Send for RawContext {}

macro_rules! handle_from_index {
    ($ty:ident) => {
        impl $ty {
            /// A handle that is an index, for the fake (never dereferenced).
            pub fn from_index(index: usize) -> Self {
                Self(
                    NonNull::new(ptr::without_provenance_mut(index + 1))
                        .unwrap_or(NonNull::dangling()),
                )
            }

            /// The index of [`Self::from_index`].
            pub fn index(&self) -> usize {
                self.0.as_ptr().addr() - 1
            }
        }
    };
}
handle_from_index!(RawRuntime);
handle_from_index!(RawEngine);
handle_from_index!(RawContext);

/// The TensorRT operations, over opaque handles: [`CShim`] for the real library, `crate::fake` for
/// tests. Methods mirror `shim/op_trt_shim.h`; a failure is `None`, `false` or a negative number, and its
/// reason went to the error recorder callback.
pub trait Shim: Send + Sync + 'static {
    /// The process's one logger: TensorRT messages and recorded errors go to it, whichever runtime they
    /// come from (TensorRT keeps the first logger it is given, so a runtime has none of its own).
    fn logger(&self) -> Logger;
    /// `op_trt_runtime_create`.
    fn runtime_create(&self, callbacks: &Callbacks) -> Option<RawRuntime>;
    /// `op_trt_runtime_destroy`.
    fn runtime_destroy(&self, runtime: &RawRuntime);
    /// `op_trt_engine_deserialize`.
    fn engine_deserialize(&self, runtime: &RawRuntime, plan: &[u8]) -> Option<RawEngine>;
    /// `op_trt_engine_destroy`.
    fn engine_destroy(&self, engine: &RawEngine);
    /// `op_trt_engine_nb_io_tensors`.
    fn nb_io_tensors(&self, engine: &RawEngine) -> i32;
    /// `op_trt_engine_io_tensor_name`, copied.
    fn io_tensor_name(&self, engine: &RawEngine, index: i32) -> Option<String>;
    /// `op_trt_engine_tensor_io_mode`.
    fn tensor_io_mode(&self, engine: &RawEngine, name: &CStr) -> i32;
    /// `op_trt_engine_tensor_data_type`.
    fn tensor_data_type(&self, engine: &RawEngine, name: &CStr) -> i32;
    /// `op_trt_engine_tensor_format`.
    fn tensor_format(&self, engine: &RawEngine, name: &CStr, profile: i32) -> i32;
    /// `op_trt_engine_tensor_shape`.
    fn tensor_shape(&self, engine: &RawEngine, name: &CStr) -> Option<Vec<i64>>;
    /// `op_trt_engine_nb_profiles`.
    fn nb_profiles(&self, engine: &RawEngine) -> i32;
    /// `op_trt_engine_profile_shape`.
    fn profile_shape(
        &self,
        engine: &RawEngine,
        name: &CStr,
        profile: i32,
        selector: i32,
    ) -> Option<Vec<i64>>;
    /// `op_trt_engine_device_memory_for_profile`.
    fn device_memory_for_profile(&self, engine: &RawEngine, profile: i32) -> i64;
    /// `op_trt_engine_stat`.
    fn engine_stat(&self, engine: &RawEngine, stat: i32) -> i64;
    /// `op_trt_context_create_user_managed`.
    fn context_create(&self, engine: &RawEngine) -> Option<RawContext>;
    /// `op_trt_context_destroy`.
    fn context_destroy(&self, context: &RawContext);
    /// `op_trt_context_set_profile`.
    fn set_profile(&self, context: &mut RawContext, profile: i32, stream: u64) -> bool;
    /// `op_trt_context_set_input_shape`; at most [`MAX_DIMS`] extents.
    fn set_input_shape(&self, context: &mut RawContext, name: &CStr, dims: &[i64]) -> bool;
    /// `op_trt_context_tensor_shape`.
    fn context_tensor_shape(&self, context: &RawContext, name: &CStr) -> Option<Vec<i64>>;
    /// `op_trt_context_set_tensor_address`.
    fn set_tensor_address(&self, context: &mut RawContext, name: &CStr, address: u64) -> bool;
    /// `op_trt_context_set_device_memory`.
    fn set_device_memory(&self, context: &mut RawContext, address: u64, size: i64);
    /// `op_trt_context_all_input_shapes_set`.
    fn all_input_shapes_set(&self, context: &RawContext) -> bool;
    /// `op_trt_context_enqueue`.
    fn enqueue(&self, context: &mut RawContext, stream: u64) -> bool;
}

/// Gives the [`Shim`] behind a public API object; the seal of `crate::TrtApi`.
pub trait ShimSource {
    /// The operations.
    fn shim(&self) -> std::sync::Arc<dyn Shim>;
}

/// The real shim: the C functions, with the `createInferRuntime_INTERNAL` of the opened library.
pub struct CShim {
    create: CreateRuntimeFn,
    /// Leaked: the shim hands TensorRT a pointer to it, and TensorRT may call it until the process ends
    /// (the logger must outlive every object made through it).
    logger: &'static Logger,
}

impl CShim {
    /// # Safety
    ///
    /// `create` is `createInferRuntime_INTERNAL` of a TensorRT library whose version matches the
    /// vendored headers and that stays loaded for the life of the process.
    pub unsafe fn new(create: CreateRuntimeFn, logger: Logger) -> Self {
        Self {
            create,
            logger: Box::leak(Box::new(logger)),
        }
    }
}

fn runtime(raw: &RawRuntime) -> *mut OpTrtRuntime {
    raw.0.as_ptr().cast()
}

fn engine(raw: &RawEngine) -> *mut OpTrtEngine {
    raw.0.as_ptr().cast()
}

fn context(raw: &RawContext) -> *mut OpTrtContext {
    raw.0.as_ptr().cast()
}

fn copy_c_string(text: *const c_char) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: non-null, and the shim returns NUL-terminated text that lives as long as the engine,
    // which the caller holds for this call.
    Some(
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned(),
    )
}

// SAFETY (every block in this impl): the handles obey the module's handle invariant, so each pointer
// is a live object of the kind the shim function expects, created by this `CShim`; names are
// NUL-terminated `CStr`s that outlive the call; `create` is valid by `CShim::new`'s contract.
impl Shim for CShim {
    fn logger(&self) -> Logger {
        self.logger.clone()
    }

    fn runtime_create(&self, callbacks: &Callbacks) -> Option<RawRuntime> {
        let sink = OpTrtLogSink {
            user: ptr::from_ref(self.logger).cast_mut().cast(),
            log: log_trampoline,
        };
        // SAFETY: the table's `user` points at the `CallbackState` the caller keeps alive until after
        // `runtime_destroy` (runtime.rs); the shim copies the table. The sink's `user` is the leaked
        // logger, valid for the process; the shim copies the sink too, and keeps only the first.
        let raw = unsafe {
            op_trt_runtime_create(self.create, &raw const sink, &raw const callbacks.table)
        };
        NonNull::new(raw.cast()).map(RawRuntime)
    }

    fn runtime_destroy(&self, raw: &RawRuntime) {
        // SAFETY: impl note; called once, after every engine of the runtime was destroyed.
        unsafe { op_trt_runtime_destroy(runtime(raw)) }
    }

    fn engine_deserialize(&self, raw: &RawRuntime, plan: &[u8]) -> Option<RawEngine> {
        // SAFETY: impl note; `plan` is valid for `plan.len()` bytes during the call (TensorRT copies
        // what it keeps).
        let e =
            unsafe { op_trt_engine_deserialize(runtime(raw), plan.as_ptr().cast(), plan.len()) };
        NonNull::new(e.cast()).map(RawEngine)
    }

    fn engine_destroy(&self, raw: &RawEngine) {
        // SAFETY: impl note; called once, after every context of the engine was destroyed.
        unsafe { op_trt_engine_destroy(engine(raw)) }
    }

    fn nb_io_tensors(&self, raw: &RawEngine) -> i32 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_nb_io_tensors(engine(raw)) }
    }

    fn io_tensor_name(&self, raw: &RawEngine, index: i32) -> Option<String> {
        // SAFETY: impl note.
        copy_c_string(unsafe { op_trt_engine_io_tensor_name(engine(raw), index) })
    }

    fn tensor_io_mode(&self, raw: &RawEngine, name: &CStr) -> i32 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_tensor_io_mode(engine(raw), name.as_ptr()) }
    }

    fn tensor_data_type(&self, raw: &RawEngine, name: &CStr) -> i32 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_tensor_data_type(engine(raw), name.as_ptr()) }
    }

    fn tensor_format(&self, raw: &RawEngine, name: &CStr, profile: i32) -> i32 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_tensor_format(engine(raw), name.as_ptr(), profile) }
    }

    fn tensor_shape(&self, raw: &RawEngine, name: &CStr) -> Option<Vec<i64>> {
        // SAFETY: impl note.
        unsafe { op_trt_engine_tensor_shape(engine(raw), name.as_ptr()) }.extents()
    }

    fn nb_profiles(&self, raw: &RawEngine) -> i32 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_nb_profiles(engine(raw)) }
    }

    fn profile_shape(
        &self,
        raw: &RawEngine,
        name: &CStr,
        profile: i32,
        selector: i32,
    ) -> Option<Vec<i64>> {
        // SAFETY: impl note.
        unsafe { op_trt_engine_profile_shape(engine(raw), name.as_ptr(), profile, selector) }
            .extents()
    }

    fn device_memory_for_profile(&self, raw: &RawEngine, profile: i32) -> i64 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_device_memory_for_profile(engine(raw), profile) }
    }

    fn engine_stat(&self, raw: &RawEngine, stat: i32) -> i64 {
        // SAFETY: impl note.
        unsafe { op_trt_engine_stat(engine(raw), stat) }
    }

    fn context_create(&self, raw: &RawEngine) -> Option<RawContext> {
        // SAFETY: impl note; concurrent context creation on one engine is documented thread safe.
        let c = unsafe { op_trt_context_create_user_managed(engine(raw)) };
        NonNull::new(c.cast()).map(RawContext)
    }

    fn context_destroy(&self, raw: &RawContext) {
        // SAFETY: impl note; called once.
        unsafe { op_trt_context_destroy(context(raw)) }
    }

    fn set_profile(&self, raw: &mut RawContext, profile: i32, stream: u64) -> bool {
        // SAFETY: impl note; `&mut` gives this thread the context alone.
        unsafe { op_trt_context_set_profile(context(raw), profile, stream) }
    }

    fn set_input_shape(&self, raw: &mut RawContext, name: &CStr, dims: &[i64]) -> bool {
        let Some(dims) = OpTrtDims::from_extents(dims) else {
            return false;
        };
        // SAFETY: impl note; `dims` lives on this frame for the call.
        unsafe { op_trt_context_set_input_shape(context(raw), name.as_ptr(), &raw const dims) }
    }

    fn context_tensor_shape(&self, raw: &RawContext, name: &CStr) -> Option<Vec<i64>> {
        // SAFETY: impl note; a const query, `name` is NUL terminated.
        unsafe { op_trt_context_tensor_shape(context(raw), name.as_ptr()) }.extents()
    }

    fn set_tensor_address(&self, raw: &mut RawContext, name: &CStr, address: u64) -> bool {
        // SAFETY: impl note; TensorRT stores the address and dereferences it only in `enqueueV3`, whose
        // caller keeps the memory alive (context.rs).
        unsafe { op_trt_context_set_tensor_address(context(raw), name.as_ptr(), address) }
    }

    fn set_device_memory(&self, raw: &mut RawContext, address: u64, size: i64) {
        // SAFETY: impl note; as for `set_tensor_address`.
        unsafe { op_trt_context_set_device_memory(context(raw), address, size) }
    }

    fn all_input_shapes_set(&self, raw: &RawContext) -> bool {
        // SAFETY: impl note; a const query.
        unsafe { op_trt_context_all_input_shapes_set(context(raw)) }
    }

    fn enqueue(&self, raw: &mut RawContext, stream: u64) -> bool {
        // SAFETY: impl note; every address bound to the context is a device range its caller keeps
        // alive until the stream has run the work (context.rs `Context::enqueue`).
        unsafe { op_trt_context_enqueue(context(raw), stream) }
    }
}

/// The callback table TensorRT's logger, error recorder and allocator call, over one
/// [`CallbackState`]. The state must outlive every TensorRT object made with the table (runtime.rs
/// keeps it boxed until after `runtime_destroy`).
#[derive(Clone)]
pub struct Callbacks {
    table: OpTrtCallbacks,
}

// SAFETY: the table holds plain function pointers and a pointer to a `CallbackState`, which is `Sync`
// (its record and allocator sit behind mutexes, its logger is `Send + Sync`), so the table may be kept
// and called from any thread, as TensorRT does with its worker threads.
unsafe impl Send for Callbacks {}
// SAFETY: as for `Send` above.
unsafe impl Sync for Callbacks {}

impl Callbacks {
    /// The table over `state`.
    pub fn new(state: &CallbackState) -> Self {
        Self {
            table: OpTrtCallbacks {
                user: ptr::from_ref(state).cast_mut().cast(),
                report_error: report_trampoline,
                allocate: allocate_trampoline,
                deallocate: deallocate_trampoline,
            },
        }
    }

    /// Calls the `report_error` entry as TensorRT would.
    pub fn report_error(&self, code: i32, description: &CStr) -> bool {
        (self.table.report_error)(self.table.user, code, description.as_ptr())
    }

    /// Calls the `allocate` entry as TensorRT would; the address, or 0 for null.
    pub fn allocate(&self, size: u64, alignment: u64, flags: u32) -> u64 {
        (self.table.allocate)(self.table.user, size, alignment, flags).addr() as u64
    }

    /// Calls the `deallocate` entry as TensorRT would.
    pub fn deallocate(&self, address: u64) -> bool {
        (self.table.deallocate)(
            self.table.user,
            ptr::without_provenance_mut(address as usize),
        )
    }
}

/// The state behind `user`, or `None` for a null pointer.
fn state<'a>(user: *mut c_void) -> Option<&'a CallbackState> {
    // SAFETY: `user` is the pointer `Callbacks::new` took from a `&CallbackState`, which runtime.rs keeps
    // alive and unmoved (boxed) until every TensorRT object that may call back is destroyed.
    unsafe { user.cast::<CallbackState>().as_ref() }
}

fn text(message: *const c_char) -> String {
    copy_c_string(message).unwrap_or_default()
}

extern "C" fn log_trampoline(user: *mut c_void, severity: i32, message: *const c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` is the leaked `Logger` of the `CShim` that made the sink (`CShim::runtime_create`),
        // valid for the rest of the process.
        if let Some(logger) = unsafe { user.cast::<Logger>().as_ref() } {
            logger.log(Severity::from_raw(severity), &text(message));
        }
    }));
}

extern "C" fn report_trampoline(user: *mut c_void, code: i32, description: *const c_char) -> bool {
    // A panic or a missing state is fatal: TensorRT must stop the current function.
    catch_unwind(AssertUnwindSafe(|| {
        state(user).is_none_or(|state| state.report(code, &text(description)))
    }))
    .unwrap_or(true)
}

extern "C" fn allocate_trampoline(
    user: *mut c_void,
    size: u64,
    alignment: u64,
    flags: u32,
) -> *mut c_void {
    let Some(state) = state(user) else {
        return ptr::null_mut();
    };
    if let Ok(address) = catch_unwind(AssertUnwindSafe(|| state.allocate(size, alignment, flags))) {
        ptr::without_provenance_mut(address as usize)
    } else {
        let _ = catch_unwind(AssertUnwindSafe(|| state.allocation_panicked()));
        ptr::null_mut()
    }
}

extern "C" fn deallocate_trampoline(user: *mut c_void, memory: *mut c_void) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        state(user).is_some_and(|state| state.deallocate(memory.addr() as u64))
    }))
    .unwrap_or(false)
}
