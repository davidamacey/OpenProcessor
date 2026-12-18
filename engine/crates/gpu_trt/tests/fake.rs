//! Every rule above the FFI, on the fake (plan 09 section 9.1, row T1 `gpu_trt::fake`): deserialize,
//! the IO list, profile shapes, contexts, the error recorder's codes, panicking callbacks and the
//! lifetimes TensorRT requires.

#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too"
)]

mod common;

use std::sync::Arc;

use common::{MIB, Mode, PLAN, fake, fake_logging, recording_logger, runtime};
use gpu_runtime::ModelId;
use gpu_trt::fake::{FakeCall, FakeEvent, FakeRows};
use gpu_trt::{
    Allocator, Context, DataType, DeviceMemory, Engine, ErrorCode, IoMode, Runtime, Severity,
    TensorFormat, TrtError,
};

const STREAM: u64 = 0x7f00_0000_1000;

fn violations(events: &[FakeEvent]) -> Vec<&FakeEvent> {
    events
        .iter()
        .filter(|e| matches!(e, FakeEvent::Violation(_)))
        .collect()
}

/// A context bound and ready to enqueue on profile 0 at batch 4.
fn ready(engine: &Engine) -> Context {
    let mut ctx = Context::new_user_managed(engine).unwrap();
    ctx.set_profile(0, STREAM).unwrap();
    ctx.set_input_shape("images", &[4, 3, 640, 640]).unwrap();
    ctx.set_tensor_address("images", 0x2000_0000).unwrap();
    ctx.set_tensor_address("boxes", 0x2100_0000).unwrap();
    ctx.set_tensor_address("scores", 0x2200_0000).unwrap();
    ctx.set_device_memory(0x3000_0000, 3 * MIB).unwrap();
    ctx
}

#[test]
fn deserialize_lists_the_io_tensors_in_order() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let io = engine.io_tensors().unwrap();
    let names: Vec<_> = io
        .iter()
        .map(|t| (t.name.as_str(), t.mode, t.dtype))
        .collect();
    assert_eq!(
        names,
        [
            ("images", IoMode::Input, DataType::Uint8),
            ("boxes", IoMode::Output, DataType::Float),
            ("scores", IoMode::Output, DataType::Float),
        ]
    );
    assert_eq!(io[0].shape, [-1, 3, -1, -1]);
    assert_eq!(io[1].formats, [TensorFormat::Linear, TensorFormat::Linear]);
}

#[test]
fn profiles_scratch_and_weights_are_the_engines() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let profiles = engine.profiles().unwrap();
    assert_eq!(profiles.len(), 2);
    assert_eq!(profiles[1].index, 1);
    assert_eq!(profiles[1].inputs[0].name, "images");
    assert_eq!(profiles[1].inputs[0].min, [1, 3, 384, 640]);
    assert_eq!(profiles[1].inputs[0].opt, [8, 3, 384, 640]);
    assert_eq!(profiles[1].inputs[0].max, [32, 3, 384, 640]);
    assert_eq!(engine.device_memory_for_profile(0).unwrap(), 3 * MIB);
    assert_eq!(engine.device_memory_for_profile(1).unwrap(), 2 * MIB);
    assert!(matches!(
        engine.device_memory_for_profile(2),
        Err(TrtError::Refused { .. })
    ));
    assert_eq!(engine.total_weights().unwrap(), 5 * MIB);
}

#[test]
fn an_unknown_plan_fails_with_the_recorded_code() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let err = Engine::deserialize(&rt, b"not a plan").unwrap_err();
    let TrtError::Call { call, errors } = &err else {
        panic!("{err:?}");
    };
    assert_eq!(*call, "deserializeCudaEngine");
    assert_eq!(errors.0[0].code, ErrorCode::InvalidArgument);
    assert!(err.to_string().contains("not a serialized engine"), "{err}");
}

#[test]
fn a_context_enqueues_with_the_bound_state() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = ready(&engine);
    ctx.enqueue(STREAM).unwrap();
    let enqueued = fake
        .events()
        .into_iter()
        .find(|e| matches!(e, FakeEvent::Enqueued { .. }))
        .unwrap();
    assert_eq!(
        enqueued,
        FakeEvent::Enqueued {
            context: 0,
            stream: STREAM,
            profile: 0,
            addresses: vec![
                ("boxes".to_owned(), 0x2100_0000),
                ("images".to_owned(), 0x2000_0000),
                ("scores".to_owned(), 0x2200_0000),
            ],
            shapes: vec![("images".to_owned(), vec![4, 3, 640, 640])],
            scratch: Some((0x3000_0000, (3 * MIB) as i64)),
        }
    );
}

#[test]
fn two_contexts_share_one_scratch_range_and_switch_profiles() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut a = ready(&engine);
    let mut b = Context::new_user_managed(&engine).unwrap();
    b.set_profile(1, STREAM).unwrap();
    assert_eq!(b.scratch_needed(), 2 * MIB);
    b.set_input_shape("images", &[2, 3, 384, 640]).unwrap();
    for (name, address) in [
        ("images", 0x4000_0000),
        ("boxes", 0x4100_0000),
        ("scores", 0x4200_0000),
    ] {
        b.set_tensor_address(name, address).unwrap();
    }
    b.set_device_memory(0x3000_0000, 3 * MIB).unwrap();
    a.enqueue(STREAM).unwrap();
    b.enqueue(STREAM).unwrap();
    assert!(violations(&fake.events()).is_empty());
}

#[test]
fn an_output_shape_is_read_after_the_input_shape_is_set() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    ctx.set_profile(0, STREAM).unwrap();
    // `getTensorShape` before the input shape is set: the dynamic extent is still -1.
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [-1, 64, 8400]);
    ctx.set_input_shape("images", &[4, 3, 640, 640]).unwrap();
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [4, 64, 8400]);
    assert_eq!(ctx.tensor_shape("scores").unwrap(), [4, 80, 8400]);
    assert_eq!(ctx.tensor_shape("images").unwrap(), [4, 3, 640, 640]);
    ctx.set_input_shape("images", &[2, 3, 640, 640]).unwrap();
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [2, 64, 8400]);
    let err = ctx.tensor_shape("nothing").unwrap_err();
    assert!(matches!(err, TrtError::Refused { .. }), "{err:?}");
}

#[test]
fn an_outputs_rows_follow_the_input_shape_by_the_rule_the_fake_was_given() {
    // a range engine: the output's rows are dynamic and follow the input's height and width
    let mut plan = common::detector_plan();
    plan.tensors[1].shape = vec![-1, -1, 1];
    plan.tensors[2].shape = vec![-1, -1, 80];
    plan.profiles.truncate(1);
    plan.profiles[0].inputs[0].min = vec![1, 3, 32, 32];
    plan.profiles[0].inputs[0].max = vec![32, 3, 1920, 1920];
    let fake = fake();
    fake.add_plan(b"a range plan", plan);
    fake.resolve_rows("boxes", FakeRows::Area);
    fake.resolve_rows("scores", FakeRows::WidthOver(8));
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, b"a range plan").unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    ctx.set_profile(0, STREAM).unwrap();
    // before the input shape is set nothing is resolved
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [-1, -1, 1]);
    ctx.set_input_shape("images", &[2, 3, 64, 96]).unwrap();
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [2, 64 * 96, 1]);
    assert_eq!(ctx.tensor_shape("scores").unwrap(), [2, 12, 80]);
    ctx.set_input_shape("images", &[1, 3, 736, 992]).unwrap();
    assert_eq!(ctx.tensor_shape("boxes").unwrap(), [1, 736 * 992, 1]);
}

#[test]
fn enqueue_is_refused_until_every_rule_holds() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    let refused = |r: Result<(), TrtError>, what: &str| {
        let err = r.unwrap_err();
        assert!(matches!(err, TrtError::Refused { .. }), "{err:?}");
        assert!(err.to_string().contains(what), "{err} should say {what}");
    };
    refused(ctx.enqueue(STREAM), "no address");
    for (name, address) in [
        ("images", 0x2000_0000),
        ("boxes", 0x2100_0000),
        ("scores", 0x2200_0000),
    ] {
        ctx.set_tensor_address(name, address).unwrap();
    }
    refused(ctx.enqueue(STREAM), "scratch");
    ctx.set_device_memory(0x3000_0000, MIB).unwrap();
    refused(ctx.enqueue(STREAM), "scratch");
    ctx.set_device_memory(0x3000_0000, 3 * MIB).unwrap();
    refused(ctx.enqueue(STREAM), "input shape");
    ctx.set_input_shape("images", &[1, 3, 640, 640]).unwrap();
    refused(ctx.enqueue(0), "default stream");
    ctx.enqueue(STREAM).unwrap();
}

#[test]
fn bad_arguments_never_reach_tensorrt() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    let refused =
        |r: Result<(), TrtError>| assert!(matches!(r, Err(TrtError::Refused { .. })), "{r:?}");
    refused(ctx.set_tensor_address("images", 0x2000_0010));
    refused(ctx.set_tensor_address("images", 0));
    refused(ctx.set_tensor_address("nope", 0x2000_0000));
    refused(ctx.set_input_shape("boxes", &[1, 64, 8400]));
    refused(ctx.set_input_shape("images", &[1, 3, -1, 640]));
    refused(ctx.set_input_shape("images", &[1; 9]));
    refused(ctx.set_input_shape("ima\0ges", &[1, 3, 640, 640]));
    refused(ctx.set_device_memory(0x3000_0010, MIB));
    refused(ctx.set_profile(2, STREAM));
    refused(ctx.set_profile(1, 0));
    assert!(
        !fake
            .events()
            .iter()
            .any(|e| matches!(e, FakeEvent::Enqueued { .. }))
    );
}

/// `setDeviceMemoryV2` asks for the card's CUDA memory alignment (512), twice what a tensor address
/// asks (256): a range at a multiple of 256 that is not one of 512 is refused before TensorRT is
/// reached, naming the alignment, and 512 is taken.
#[test]
fn a_scratch_range_off_the_cuda_memory_alignment_is_refused_naming_it() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    assert_eq!(gpu_trt::ADDRESS_ALIGNMENT, 256);
    let err = ctx.set_device_memory(0x3000_0100, 3 * MIB).unwrap_err();
    assert!(err.to_string().contains("512-byte aligned"), "{err}");
    ctx.set_device_memory(0x3000_0200, 3 * MIB).unwrap();
    assert!(violations(&fake.events()).is_empty());
}

#[test]
fn a_shape_outside_the_profile_fails_with_tensorrts_code() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    let err = ctx
        .set_input_shape("images", &[64, 3, 640, 640])
        .unwrap_err();
    let TrtError::Call { call, errors } = err else {
        panic!("{err:?}");
    };
    assert_eq!(call, "setInputShape");
    assert_eq!(errors.0[0].code, ErrorCode::InvalidArgument);
}

#[test]
fn the_error_recorder_maps_every_code_into_the_failed_call() {
    for (raw, code) in [
        (1, ErrorCode::Unspecified),
        (2, ErrorCode::Internal),
        (4, ErrorCode::InvalidConfig),
        (6, ErrorCode::FailedInitialization),
        (7, ErrorCode::FailedExecution),
        (8, ErrorCode::FailedComputation),
        (9, ErrorCode::InvalidState),
        (10, ErrorCode::UnsupportedState),
        (42, ErrorCode::Other(42)),
    ] {
        assert_eq!(ErrorCode::from_raw(raw), code);
        assert_eq!(code.raw(), raw);
        let fake = fake();
        let memory = common::Memory::new(Mode::Aligned);
        let (rt, _) = runtime(&fake, &memory, 64 * MIB);
        let engine = Engine::deserialize(&rt, PLAN).unwrap();
        let mut ctx = ready(&engine);
        fake.fail_next(FakeCall::Enqueue, code, "kernel launch failed");
        let err = ctx.enqueue(STREAM).unwrap_err();
        let TrtError::Call { call, errors } = &err else {
            panic!("{err:?}");
        };
        assert_eq!(*call, "enqueueV3");
        assert_eq!(errors.0.len(), 1);
        assert_eq!(errors.0[0].code, code);
        assert_eq!(errors.0[0].description, "kernel launch failed");
        // The next enqueue starts clean.
        ctx.enqueue(STREAM).unwrap();
    }
}

#[test]
fn an_error_recorded_by_a_call_that_returns_nothing_fails_it() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = Context::new_user_managed(&engine).unwrap();
    fake.fail_next(
        FakeCall::SetDeviceMemory,
        ErrorCode::InvalidArgument,
        "too small",
    );
    let err = ctx.set_device_memory(0x3000_0000, 3 * MIB).unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::Call {
                call: "setDeviceMemoryV2",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn failed_creation_of_runtime_engine_and_context_is_reported() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    fake.fail_next(
        FakeCall::RuntimeCreate,
        ErrorCode::FailedInitialization,
        "no CUDA",
    );
    let allocator = Allocator::new(
        common::governor(64 * MIB),
        ModelId::new("detector"),
        Arc::clone(&memory) as Arc<dyn DeviceMemory>,
    );
    let err = Runtime::new(&fake, allocator).unwrap_err();
    assert!(err.to_string().contains("no CUDA"), "{err}");

    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    fake.fail_next(
        FakeCall::Deserialize,
        ErrorCode::FailedInitialization,
        "bad plan",
    );
    assert!(Engine::deserialize(&rt, PLAN).is_err());
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    fake.fail_next(
        FakeCall::ContextCreate,
        ErrorCode::FailedAllocation,
        "no host memory",
    );
    let err = Context::new_user_managed(&engine).unwrap_err();
    assert!(matches!(err, TrtError::Call { .. }), "{err:?}");
}

#[test]
fn a_panicking_logger_never_unwinds_into_tensorrt() {
    let fake = fake_logging(gpu_trt::Logger::new(|_, _| panic!("logger panics")));
    let memory = common::Memory::new(Mode::Aligned);
    let allocator = Allocator::new(
        common::governor(64 * MIB),
        ModelId::new("detector"),
        Arc::clone(&memory) as Arc<dyn DeviceMemory>,
    );
    let rt = Runtime::new(&fake, allocator).unwrap();
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = ready(&engine);
    fake.fail_next(
        FakeCall::Enqueue,
        ErrorCode::FailedExecution,
        "logged by a panicking logger",
    );
    assert!(ctx.enqueue(STREAM).is_err());
    ctx.enqueue(STREAM).unwrap();
}

#[test]
fn a_panicking_allocation_fails_deserialization_with_tensorrts_null() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Panics);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let err = Engine::deserialize(&rt, PLAN).unwrap_err();
    assert!(err.to_string().contains("panicked"), "{err}");
    assert_eq!(governor.snapshot().leased_bytes(), 0);
    memory.set_mode(Mode::Aligned);
    Engine::deserialize(&rt, PLAN).unwrap();
}

#[test]
fn the_logger_receives_tensorrts_messages_and_recorded_errors() {
    let (logger, messages) = recording_logger();
    let fake = fake_logging(logger);
    let memory = common::Memory::new(Mode::Aligned);
    let allocator = Allocator::new(
        common::governor(64 * MIB),
        ModelId::new("detector"),
        Arc::clone(&memory) as Arc<dyn DeviceMemory>,
    );
    let rt = Runtime::new(&fake, allocator).unwrap();
    assert!(Engine::deserialize(&rt, b"junk").is_err());
    let messages = messages.lock().unwrap();
    assert!(
        messages
            .iter()
            .any(|(s, m)| *s == Severity::Info && m == "fake runtime created")
    );
    assert!(
        messages
            .iter()
            .any(|(s, m)| *s == Severity::Error && m.contains("InvalidArgument"))
    );
}

/// TensorRT keeps the first logger it is given and warns "The logger passed into createInferRuntime differs
/// from one already registered" for every other, once per model. Every runtime of a library therefore logs
/// through the library's one logger (a runtime takes none of its own), and a runtime that outlives the first
/// keeps working: the messages and the recorded errors of the second model reach the same sink, named by model.
#[test]
fn every_runtime_of_a_library_logs_through_its_one_logger() {
    let (logger, messages) = recording_logger();
    let fake = fake_logging(logger);
    let memory = common::Memory::new(Mode::Aligned);
    let make = |model: &str| {
        let allocator = Allocator::new(
            common::governor(64 * MIB),
            ModelId::new(model),
            Arc::clone(&memory) as Arc<dyn DeviceMemory>,
        );
        Runtime::new(&fake, allocator).unwrap()
    };
    let first = make("detector");
    drop(first);
    let second = make("recogniser");
    assert!(Engine::deserialize(&second, b"junk").is_err());
    let messages = messages.lock().unwrap();
    let created = messages
        .iter()
        .filter(|(s, m)| *s == Severity::Info && m == "fake runtime created")
        .count();
    assert_eq!(created, 2, "{messages:?}");
    assert!(
        messages
            .iter()
            .any(|(s, m)| *s == Severity::Error && m.starts_with("recogniser: recorded "))
    );
}

#[test]
fn objects_are_destroyed_child_first_whatever_the_drop_order() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = ready(&engine);
    drop(rt);
    drop(engine);
    // The context still holds its engine and runtime.
    ctx.enqueue(STREAM).unwrap();
    drop(ctx);
    let events = fake.events();
    assert!(violations(&events).is_empty(), "{events:?}");
    let order: Vec<_> = events
        .iter()
        .filter(|e| {
            matches!(
                e,
                FakeEvent::ContextDestroyed(_)
                    | FakeEvent::EngineDestroyed(_)
                    | FakeEvent::RuntimeDestroyed(_)
            )
        })
        .collect();
    assert_eq!(
        order,
        [
            &FakeEvent::ContextDestroyed(0),
            &FakeEvent::EngineDestroyed(0),
            &FakeEvent::RuntimeDestroyed(0)
        ]
    );
    assert_eq!(
        memory.live_bytes(),
        0,
        "the weights were freed with the engine"
    );
}

#[test]
fn objects_cross_threads_as_tensorrt_allows() {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    send::<Runtime>();
    sync::<Runtime>();
    send::<Engine>();
    sync::<Engine>();
    send::<Context>();
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, _) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let mut ctx = ready(&engine);
    std::thread::spawn(move || ctx.enqueue(STREAM).unwrap())
        .join()
        .unwrap();
}
