//! The tail program of a network trunk that runs in `TensorRT`: a program fed [`ProgramInput::Maps`]
//! (plan 09 section 3.2), and the trunk session's layout, which needs no card.

use gpu_nn::net::heads::Softmax;
use gpu_nn::net::session::arena;
use gpu_nn::net::{
    BufferDesc, BufferId, FirstConv, MAX_MAPS, Maps, Program, ProgramError, ProgramInput, Step,
    View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

const ROWS: usize = 16;
const C: usize = 8;

fn whole(buf: u32) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c: C,
        row_off: 0,
    }
}

fn softmax(src: u32, dst: u32) -> Step {
    Step::Softmax(Softmax {
        src: whole(src),
        dst: whole(dst),
        rows: ROWS,
    })
}

/// Buffers 0 and 2 are maps the trunk fills; the tail reads 0 first (step 0 into 1, step 1 into
/// 3) and map 2 only at step 2: without the maps' own liveness the planner may give 2 the bytes
/// of 0, which the trunk has already written over when the tail starts.
fn tail() -> Program {
    Program {
        buffers: vec![BufferDesc { rows: ROWS, c: C }; 5],
        weights: Vec::new(),
        steps: vec![softmax(0, 1), softmax(1, 3), softmax(2, 4)],
        input: ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(2)]).expect("two maps")),
        output: BufferId(4),
    }
}

#[test]
fn a_tail_fed_maps_validates_and_has_no_input_bytes() {
    let p = tail();
    p.validate().expect("a tail validates");
    assert_eq!(p.input.bytes(3), 0);
}

#[test]
fn every_map_is_live_from_step_zero() {
    let lives = tail().lifetimes();
    assert_eq!(lives[0].map(|l| l.0), Some(0));
    assert_eq!(
        lives[2].map(|l| l.0),
        Some(0),
        "map 2 is first read at step 2"
    );
}

#[test]
fn no_buffer_shares_bytes_with_a_map_the_trunk_has_written() {
    let p = tail();
    let plan = arena(&p, 2).expect("a plan");
    let bytes = p.buffer_bytes(BufferId(0), 2);
    let span = |i: usize| plan.offsets[i]..plan.offsets[i] + bytes;
    let overlaps = |a: usize, b: usize| span(a).start < span(b).end && span(b).start < span(a).end;
    // Buffer 1 is written by step 0, while map 2 still holds the trunk's values.
    assert!(!overlaps(2, 0), "the two maps share bytes");
    assert!(!overlaps(2, 1), "map 2 shares bytes with a step's output");
    assert!(!overlaps(2, 3), "map 2 shares bytes with a step's output");
}

#[test]
fn a_map_the_program_does_not_have_is_refused() {
    let mut p = tail();
    p.input = ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(9)]).expect("two ids"));
    assert!(matches!(
        p.validate(),
        Err(ProgramError::Unknown {
            what: "buffer",
            index: 9,
            ..
        })
    ));
}

#[test]
fn naming_a_map_twice_is_refused() {
    let mut p = tail();
    p.input = ProgramInput::Maps(Maps::new(&[BufferId(2), BufferId(2)]).expect("two ids"));
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
}

#[test]
fn more_maps_than_the_array_holds_are_refused_at_construction() {
    let ids: Vec<BufferId> = (0..=MAX_MAPS as u32).map(BufferId).collect();
    let error = Maps::new(&ids).expect_err("too many");
    assert_eq!(error.given, MAX_MAPS + 1);
    assert!(Maps::new(&ids[..MAX_MAPS]).is_ok());
}

#[test]
fn a_first_layer_in_a_program_fed_maps_is_refused() {
    let mut p = tail();
    p.weights = vec![WeightDesc { len: C * 8 }, WeightDesc { len: C }];
    p.steps.insert(
        0,
        Step::First(FirstConv {
            dst: whole(1),
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 8,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            centred: false,
            in_hw: (4, 4),
        }),
    );
    assert!(matches!(p.validate(), Err(ProgramError::Geometry { .. })));
}

#[test]
fn the_host_runner_refuses_a_maps_program_whose_maps_are_not_all_fed() {
    use gpu_nn::net::host::{self, Feed};
    let p = tail();
    let plan = arena(&p, 1).expect("a plan");
    let map = vec![0.5f32; ROWS * C];
    let fed = |ids: &[u32]| {
        let feeds: Vec<Feed<'_>> = ids
            .iter()
            .map(|id| Feed {
                buffer: BufferId(*id),
                data: &map,
            })
            .collect();
        host::run_with(&p, &[], &plan, 1, &[], &feeds)
    };
    assert!(fed(&[0, 2]).is_ok());
    let Err(error) = fed(&[0]) else {
        panic!("a map nobody fed ran as zeros");
    };
    let text = error.to_string();
    assert!(text.contains("map 2") && text.contains("1 feeds"), "{text}");
    assert!(fed(&[]).is_err());
}

#[test]
fn the_ids_come_back_in_the_order_given() {
    let m = Maps::new(&[BufferId(7), BufferId(3), BufferId(5)]).expect("three");
    assert_eq!(
        m.ids().collect::<Vec<_>>(),
        [BufferId(7), BufferId(3), BufferId(5)]
    );
    assert_eq!(m.ids().len(), 3);
}

// ---- the trunk session's layout, with a fake engine ----

mod layout {
    use gpu_nn::net::cuda::{
        Bindings, ContextKey, LayoutError, ShapeProfile, ShapeSpec, SharedSizes, Trunk, TrunkError,
        TrunkLayout, TrunkOutput, bind_batches, bind_contexts,
    };
    use gpu_nn::net::heads::Softmax;
    use gpu_nn::net::{BufferDesc, BufferId, Maps, Program, ProgramInput, Step, View};

    const C: usize = 8;

    /// A tail over `rows` rows reading two maps (buffers 0 and 1) into buffer 2.
    fn tail(rows: usize) -> Program {
        let view = |buf: u32| View {
            buf: BufferId(buf),
            c_off: 0,
            c: C,
            row_off: 0,
        };
        Program {
            buffers: vec![BufferDesc { rows, c: C }; 3],
            weights: Vec::new(),
            steps: vec![
                Step::Softmax(Softmax {
                    src: view(0),
                    dst: view(2),
                    rows,
                }),
                Step::Softmax(Softmax {
                    src: view(1),
                    dst: view(2),
                    rows,
                }),
            ],
            input: ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(1)]).expect("two")),
            output: BufferId(2),
        }
    }

    /// The profile of the shape with `rows` rows (its input is 16 x 16 pixels for 16 rows, else
    /// 32 x 32): the two maps are of one size, `cls` fills buffer 0 and `box` buffer 1.
    fn profile(rows: usize, max_batch: usize) -> ShapeProfile {
        let bytes = (rows * C * 4) as u64;
        ShapeProfile {
            min_batch: 1,
            max_batch,
            input_bytes_per_image: if rows == 16 { 3 * 16 * 16 } else { 3 * 32 * 32 },
            outputs: [("cls", 0), ("box", 1)]
                .map(|(name, map)| TrunkOutput {
                    name: name.to_owned(),
                    map: BufferId(map),
                    bytes_per_image: bytes,
                })
                .to_vec(),
        }
    }

    const STREAM: u64 = 0x5eed;

    /// Records every call; the scratch it asks for is not a multiple of 256.
    struct Fake {
        shapes: Vec<ShapeProfile>,
        bound: Vec<(ContextKey, Bindings, u64)>,
        refuse: Option<ContextKey>,
    }

    impl Fake {
        fn new(shapes: Vec<ShapeProfile>) -> Self {
            Self {
                shapes,
                bound: Vec::new(),
                refuse: None,
            }
        }
    }

    impl Trunk for Fake {
        fn shapes(&self) -> &[ShapeProfile] {
            &self.shapes
        }

        fn scratch_bytes(&self) -> u64 {
            1000
        }

        fn bind(&mut self, key: ContextKey, at: &Bindings, stream: u64) -> Result<(), TrunkError> {
            if self.refuse == Some(key) {
                return Err(TrunkError::Bind {
                    key,
                    reason: "refused".to_owned(),
                });
            }
            self.bound.push((key, at.clone(), stream));
            Ok(())
        }

        fn enqueue(&mut self, _key: ContextKey, _stream: u64) -> Result<(), TrunkError> {
            Ok(())
        }
    }

    fn specs<'a>(a: &'a Program, b: &'a Program) -> Vec<ShapeSpec<'a>> {
        vec![
            ShapeSpec {
                tail: a,
                input_bytes: 3 * 16 * 16,
            },
            ShapeSpec {
                tail: b,
                input_bytes: 3 * 32 * 32,
            },
        ]
    }

    #[test]
    fn every_trunk_output_sits_at_a_256_byte_offset_and_the_scratch_at_a_512_byte_one() {
        let (a, b) = (tail(16), tail(40));
        let fake = Fake::new(vec![profile(16, 4), profile(40, 4)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 4).expect("a layout");
        assert_eq!(layout.contexts().len(), 8);
        for c in layout.contexts() {
            assert_eq!(c.outputs.len(), 2);
            for o in &c.outputs {
                assert_eq!(o % 256, 0, "{:?}", c.key);
            }
            // setDeviceMemoryV2: "aligned with CUDA memory alignment property", 512 on the card
            assert_eq!(c.scratch % 512, 0, "{:?}", c.key);
            assert!(c.scratch >= c.plan.total_bytes);
            assert_eq!(c.bytes, c.scratch + 1000);
            // The two maps never share bytes: both are written by the engine before the tail runs.
            let bytes = (c.key.batch * if c.key.shape == 0 { 16 } else { 40 } * C * 4) as u64;
            let (x, y) = (c.outputs[0], c.outputs[1]);
            assert!(x + bytes <= y || y + bytes <= x, "{:?}", c.key);
        }
        let largest = layout.contexts().iter().map(|c| c.bytes).max().unwrap_or(0);
        assert_eq!(layout.arena_bytes(), largest);
        assert_eq!(layout.input_bytes(), 3 * 32 * 32 * 4);
        // the fixture has plans that end at a 256 but not a 512 boundary, or the check proves nothing
        assert!(
            layout
                .contexts()
                .iter()
                .any(|c| c.plan.total_bytes % 512 == 256),
            "no plan of the fixture ends between two 512 boundaries"
        );
    }

    #[test]
    fn one_context_is_bound_per_shape_and_batch_in_order_at_the_arena_addresses() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 3), profile(40, 3)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 3).expect("a layout");
        bind_contexts(&layout, &mut fake, (0x10_0000, 0x90_0000), STREAM).expect("binds");
        let keys: Vec<(usize, usize)> = fake
            .bound
            .iter()
            .map(|(k, ..)| (k.shape, k.batch))
            .collect();
        assert_eq!(keys, [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]);
        for (key, at, stream) in &fake.bound {
            assert_eq!(*stream, STREAM);
            let c = layout.context(*key).expect("a context");
            assert_eq!(at.input, 0x90_0000);
            assert_eq!(at.scratch, 0x10_0000 + c.scratch);
            for (addr, offset) in at.outputs.iter().zip(&c.outputs) {
                assert_eq!(*addr, 0x10_0000 + offset);
                assert_eq!(addr % 256, 0);
            }
        }
    }

    #[test]
    fn a_session_of_one_batch_binds_that_batch_of_each_shape_alone_at_the_same_addresses() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 3), profile(40, 3)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 3).expect("a layout");
        bind_batches(&layout, &mut fake, (0x10_0000, 0x90_0000), STREAM, 2..=2).expect("binds");
        let keys: Vec<(usize, usize)> = fake
            .bound
            .iter()
            .map(|(k, ..)| (k.shape, k.batch))
            .collect();
        assert_eq!(keys, [(0, 2), (1, 2)]);
        for (key, at, _) in &fake.bound {
            let c = layout.context(*key).expect("a context");
            assert_eq!(at.scratch, 0x10_0000 + c.scratch);
        }
        // the alignment is checked for a one-batch session too
        let mut other = Fake::new(vec![profile(16, 3), profile(40, 3)]);
        let error = bind_batches(&layout, &mut other, (0x10_0100, 0x90_0000), STREAM, 3..=3)
            .expect_err("misaligned");
        assert!(error.to_string().contains("multiple of 512"), "{error}");
        assert!(other.bound.is_empty());
    }

    #[test]
    fn an_engine_that_refuses_a_binding_fails_the_binding_with_its_context() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 2), profile(40, 2)]);
        fake.refuse = Some(ContextKey { shape: 1, batch: 2 });
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 2).expect("a layout");
        let error =
            bind_contexts(&layout, &mut fake, (0x10_0000, 0x90_0000), STREAM).expect_err("refused");
        assert!(error.to_string().contains("shape 1 at batch 2"), "{error}");
        assert_eq!(fake.bound.len(), 3);
    }

    #[test]
    fn a_batch_outside_the_profiles_is_refused() {
        let (a, b) = (tail(16), tail(40));
        let fake = Fake::new(vec![profile(16, 4), profile(40, 2)]);
        // The second shape's profile stops at 2: a session of 4 is refused, naming the shape.
        assert_eq!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 4),
            Err(LayoutError::Profile {
                shape: 1,
                wanted: 4,
                have: 2
            })
        );
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 2).expect("a layout");
        for (shape, batch) in [(0, 0), (0, 3), (2, 1)] {
            assert!(matches!(
                layout.context(ContextKey { shape, batch }),
                Err(LayoutError::OutOfRange { .. })
            ));
        }
        assert!(layout.context(ContextKey { shape: 1, batch: 2 }).is_ok());
    }

    #[test]
    fn tails_that_do_not_match_the_engine_are_refused() {
        let (a, b) = (tail(16), tail(40));
        // One shape of the engine, two tails.
        let one = Fake::new(vec![profile(16, 2)]);
        assert!(matches!(
            TrunkLayout::plan(&specs(&a, &b), &one, 2),
            Err(LayoutError::Shapes { trunk: 1, tails: 2 })
        ));
        // An output of another size than its map.
        let mut wrong = profile(40, 2);
        wrong.outputs[1].bytes_per_image += 4;
        let fake = Fake::new(vec![profile(16, 2), wrong]);
        assert!(matches!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 2),
            Err(LayoutError::OutputSize {
                shape: 1,
                output: 1,
                ..
            })
        ));
        // Three outputs for a tail of two maps.
        let mut extra = profile(16, 2);
        extra.outputs.push(extra.outputs[0].clone());
        let fake = Fake::new(vec![extra, profile(40, 2)]);
        assert!(matches!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 2),
            Err(LayoutError::MapCount {
                shape: 0,
                maps: 2,
                outputs: 3
            })
        ));
        // A tail fed planes is no tail.
        let mut planes = tail(16);
        planes.input = ProgramInput::Planes { hw: (4, 4) };
        let fake = Fake::new(vec![profile(16, 2), profile(40, 2)]);
        assert!(matches!(
            TrunkLayout::plan(&specs(&planes, &b), &fake, 2),
            Err(LayoutError::NotMaps { shape: 0 })
        ));
        assert_eq!(TrunkLayout::plan(&[], &fake, 2), Err(LayoutError::Empty));
        assert_eq!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 0),
            Err(LayoutError::Empty)
        );
    }

    #[test]
    fn outputs_are_bound_by_the_map_they_declare_not_by_position() {
        let (a, b) = (tail(16), tail(40));
        // The engine lists `box` before `cls`: each address still follows its own map.
        let mut swapped = profile(16, 2);
        swapped.outputs.reverse();
        let mut fake = Fake::new(vec![swapped, profile(40, 2)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 2).expect("a layout");
        let straight = Fake::new(vec![profile(16, 2), profile(40, 2)]);
        let reference = TrunkLayout::plan(&specs(&a, &b), &straight, 2).expect("a layout");
        for (c, r) in layout.contexts().iter().zip(reference.contexts()) {
            if c.key.shape == 0 {
                assert_eq!(c.outputs, [r.outputs[1], r.outputs[0]], "{:?}", c.key);
            } else {
                assert_eq!(c.outputs, r.outputs, "{:?}", c.key);
            }
        }
        bind_contexts(&layout, &mut fake, (0x10_0000, 0x90_0000), STREAM).expect("binds");
    }

    #[test]
    fn outputs_of_one_size_that_name_the_wrong_map_are_refused() {
        let (a, b) = (tail(16), tail(40));
        // `box` says it fills buffer 5, which the tail does not read as a map.
        let mut unknown = profile(16, 2);
        unknown.outputs[1].map = BufferId(5);
        let fake = Fake::new(vec![unknown, profile(40, 2)]);
        let error = TrunkLayout::plan(&specs(&a, &b), &fake, 2).expect_err("refused");
        assert!(matches!(
            error,
            LayoutError::OutputMap {
                shape: 0,
                output: 1,
                map: 5,
                ..
            }
        ));
        let text = error.to_string();
        assert!(
            text.contains("box") && text.contains('5') && text.contains("[0, 1]"),
            "{text}"
        );
        // Both outputs say they fill buffer 0: the two maps would swap, or one would stay unfilled.
        let mut twice = profile(16, 2);
        twice.outputs[1].map = BufferId(0);
        let fake = Fake::new(vec![twice, profile(40, 2)]);
        assert_eq!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 2),
            Err(LayoutError::OutputTwice {
                shape: 0,
                first: 0,
                second: 1,
                map: 0
            })
        );
    }

    #[test]
    fn an_input_of_another_size_or_a_profile_above_one_image_is_refused() {
        let (a, b) = (tail(16), tail(40));
        let mut input = profile(40, 2);
        input.input_bytes_per_image += 3;
        let fake = Fake::new(vec![profile(16, 2), input]);
        assert_eq!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 2),
            Err(LayoutError::InputSize {
                shape: 1,
                engine: 3 * 32 * 32 + 3,
                spec: 3 * 32 * 32
            })
        );
        let mut min = profile(16, 2);
        min.min_batch = 2;
        let fake = Fake::new(vec![min, profile(40, 2)]);
        assert_eq!(
            TrunkLayout::plan(&specs(&a, &b), &fake, 2),
            Err(LayoutError::MinBatch { shape: 0, min: 2 })
        );
    }

    #[test]
    fn a_base_address_off_its_alignment_or_one_that_overflows_is_refused_naming_it() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 1), profile(40, 1)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 1).expect("a layout");
        for (arena, input, want) in [
            (0x10_0010, 0x90_0000, "0x100010"),
            // 256-aligned is enough for a tensor, not for the scratch cut from the arena
            (0x10_0100, 0x90_0000, "0x100100"),
            (0x10_0000, 0x90_0008, "0x900008"),
            (u64::MAX - 511, 0x90_0000, "overflows"),
        ] {
            let error =
                bind_contexts(&layout, &mut fake, (arena, input), STREAM).expect_err("refused");
            assert!(error.to_string().contains(want), "{error}");
        }
        assert!(fake.bound.is_empty(), "nothing is bound at a bad address");
    }

    #[test]
    fn a_card_alignment_the_scratch_offsets_do_not_satisfy_is_refused_naming_it() {
        use gpu_nn::net::cuda::{TrunkSessionError, check_scratch_alignment};
        for ok in [512, 256, 128, 1] {
            assert!(check_scratch_alignment(ok).is_ok(), "{ok}");
        }
        for bad in [1024, 768, 0, -512] {
            let error = check_scratch_alignment(bad).expect_err("refused");
            assert!(
                error.to_string().contains(&format!("{bad} bytes")),
                "{error}"
            );
            assert!(matches!(error, TrunkSessionError::ScratchAlignment { card } if card == bad));
        }
    }

    #[test]
    fn the_device_bytes_are_the_arena_the_input_the_empty_input_and_the_flags() {
        let (a, b) = (tail(16), tail(40));
        let fake = Fake::new(vec![profile(16, 3), profile(40, 3)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 3).expect("a layout");
        let base = layout.arena_bytes() + layout.input_bytes() as u64 + 1;
        assert_eq!(layout.device_bytes(false), base);
        assert_eq!(layout.device_bytes(true), base + 12);
    }

    /// A session of one shape alone, as a range engine's group of one `(shape, batch)` is.
    fn alone(rows: usize, batch: usize) -> (TrunkLayout, Fake) {
        let tail = tail(rows);
        let fake = Fake::new(vec![profile(rows, batch)]);
        let spec = [ShapeSpec {
            tail: &tail,
            input_bytes: if rows == 16 { 3 * 16 * 16 } else { 3 * 32 * 32 },
        }];
        let layout = TrunkLayout::plan(&spec, &fake, batch).expect("a layout");
        (layout, fake)
    }

    const READ: usize = 4096;

    #[test]
    fn two_sessions_bind_into_the_one_arena_sized_for_the_larger() {
        let ((small, mut one), (large, mut two)) = (alone(16, 2), alone(40, 4));
        assert!(small.arena_bytes() < large.arena_bytes());
        let shared = SharedSizes::of(&large, READ);
        assert_eq!(shared.arena, large.arena_bytes());
        assert_eq!(shared.input, large.input_bytes());
        // Both sessions fit what the larger one sized; each binds every context at the same
        // base address, inside the shared bytes.
        for layout in [&small, &large] {
            shared
                .check_holds(SharedSizes::of(layout, READ))
                .expect("the shared buffers hold it");
            for c in layout.contexts() {
                assert!(c.bytes <= shared.arena, "{:?}", c.key);
            }
        }
        let at = (0x10_0000, 0x90_0000);
        bind_contexts(&small, &mut one, at, STREAM).expect("binds");
        bind_contexts(&large, &mut two, at, STREAM).expect("binds");
        for fake in [&one, &two] {
            assert!(fake.bound.iter().all(|(_, b, _)| b.input == at.1));
        }
    }

    #[test]
    fn a_layout_larger_than_the_shared_buffers_is_refused_naming_the_buffer() {
        let (small, _) = alone(16, 2);
        let (large, _) = alone(40, 4);
        let shared = SharedSizes::of(&small, READ);
        assert_eq!(
            shared.check_holds(SharedSizes::of(&large, READ)),
            Err(LayoutError::SharedTooSmall {
                what: "arena",
                need: large.arena_bytes(),
                have: small.arena_bytes()
            })
        );
        // The arena is large enough; the input is not.
        let arena_only = SharedSizes {
            arena: large.arena_bytes(),
            ..shared
        };
        let error = arena_only
            .check_holds(SharedSizes::of(&large, READ))
            .expect_err("the input is too small");
        assert!(
            error.to_string().contains("input") && error.to_string().contains("bytes"),
            "{error}"
        );
        // Both are large enough; the read-back block is not.
        let block = SharedSizes::of(&large, READ - 1);
        assert_eq!(
            block.check_holds(SharedSizes::of(&large, READ)),
            Err(LayoutError::SharedTooSmall {
                what: "read-back block",
                need: READ as u64,
                have: READ as u64 - 1
            })
        );
        assert!(
            SharedSizes::of(&large, READ)
                .check_holds(SharedSizes::of(&small, READ))
                .is_ok()
        );
    }
}
