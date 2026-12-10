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
        Bindings, ContextKey, LayoutError, ShapeProfile, ShapeSpec, Trunk, TrunkError, TrunkLayout,
        TrunkOutput, bind_contexts,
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

    fn profile(rows: usize, max_batch: usize) -> ShapeProfile {
        let bytes = (rows * C * 4) as u64;
        ShapeProfile {
            max_batch,
            outputs: ["cls", "box"]
                .map(|name| TrunkOutput {
                    name: name.to_owned(),
                    bytes_per_image: bytes,
                })
                .to_vec(),
        }
    }

    /// Records every call; the scratch it asks for is not a multiple of 256.
    struct Fake {
        shapes: Vec<ShapeProfile>,
        bound: Vec<(ContextKey, Bindings)>,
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

        fn bind(&mut self, key: ContextKey, at: &Bindings) -> Result<(), TrunkError> {
            if self.refuse == Some(key) {
                return Err(TrunkError::Bind {
                    key,
                    reason: "refused".to_owned(),
                });
            }
            self.bound.push((key, at.clone()));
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
    fn every_trunk_output_and_the_scratch_sit_at_a_256_byte_offset() {
        let (a, b) = (tail(16), tail(40));
        let fake = Fake::new(vec![profile(16, 4), profile(40, 4)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 4).expect("a layout");
        assert_eq!(layout.contexts().len(), 8);
        for c in layout.contexts() {
            assert_eq!(c.outputs.len(), 2);
            for o in &c.outputs {
                assert_eq!(o % 256, 0, "{:?}", c.key);
            }
            assert_eq!(c.scratch % 256, 0, "{:?}", c.key);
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
    }

    #[test]
    fn one_context_is_bound_per_shape_and_batch_in_order_at_the_arena_addresses() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 3), profile(40, 3)]);
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 3).expect("a layout");
        bind_contexts(&layout, &mut fake, (0x10_0000, 0x90_0000)).expect("binds");
        let keys: Vec<(usize, usize)> =
            fake.bound.iter().map(|(k, _)| (k.shape, k.batch)).collect();
        assert_eq!(keys, [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]);
        for (key, at) in &fake.bound {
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
    fn an_engine_that_refuses_a_binding_fails_the_binding_with_its_context() {
        let (a, b) = (tail(16), tail(40));
        let mut fake = Fake::new(vec![profile(16, 2), profile(40, 2)]);
        fake.refuse = Some(ContextKey { shape: 1, batch: 2 });
        let layout = TrunkLayout::plan(&specs(&a, &b), &fake, 2).expect("a layout");
        let error = bind_contexts(&layout, &mut fake, (0x10_0000, 0x90_0000)).expect_err("refused");
        assert!(error.to_string().contains("1x2"), "{error}");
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
}
