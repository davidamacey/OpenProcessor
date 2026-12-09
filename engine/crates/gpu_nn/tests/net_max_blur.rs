//! The max-blur step (card P3.2): the host runner follows the views and the arena offsets and gives
//! the reference's values, and validation refuses what the kernel would index outside of.

use gpu_nn::net::host::{Arena, Feed, run_with};
use gpu_nn::net::{
    BufferDesc, BufferId, MaxBlur, Program, ProgramError, ProgramInput, Step, View, WeightDesc,
    WeightId,
};
use gpu_nn::reference::conv::max_blur;
use gpu_nn::shape::{Layout, MapShape};

fn view(buf: u32, c_off: usize, c: usize, row_off: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off,
    }
}

/// A 7 x 9 map in channels 2..5 of a 6-channel buffer, pooled into channels 1..4 of a 5-channel
/// buffer from its row 2, over `in_hw`.
fn program(in_hw: (usize, usize), weight_len: usize) -> Program {
    let (oh, ow) = (
        in_hw.0.saturating_sub(2) / 2 + 1,
        in_hw.1.saturating_sub(2) / 2 + 1,
    );
    Program {
        buffers: vec![
            BufferDesc {
                rows: in_hw.0 * in_hw.1,
                c: 6,
            },
            BufferDesc {
                rows: oh * ow + 2,
                c: 5,
            },
        ],
        weights: vec![WeightDesc { len: weight_len }],
        steps: vec![Step::MaxBlur(MaxBlur {
            src: view(0, 2, 3, 0),
            dst: view(1, 1, 3, 2),
            weight: WeightId(0),
            in_hw,
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    }
}

fn data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 5.0)
        .collect()
}

#[test]
fn the_host_runner_gives_the_reference_through_offset_views_at_odd_and_even_sizes() {
    for in_hw in [(7, 9), (8, 10), (2, 2), (3, 2)] {
        let batch = 2;
        let p = program(in_hw, 27);
        let (oh, ow) = ((in_hw.0 - 2) / 2 + 1, (in_hw.1 - 2) / 2 + 1);
        let src = data(batch * in_hw.0 * in_hw.1 * 6, in_hw.0);
        let weight = data(27, 5);
        let arena = Arena {
            offsets: vec![
                0,
                (batch * in_hw.0 * in_hw.1 * 6 * 4).next_multiple_of(8) as u64,
            ],
            total_bytes: 1 << 16,
        };
        let out = run_with(
            &p,
            std::slice::from_ref(&weight),
            &arena,
            batch,
            &[],
            &[Feed {
                buffer: BufferId(0),
                data: &src,
            }],
        )
        .expect("a run");
        let shape = MapShape {
            batch,
            h: in_hw.0,
            w: in_hw.1,
            c: 3,
        };
        // The view starts at channel 2 of a 6-channel buffer.
        let want = max_blur(
            &shape,
            &src[2..],
            Layout {
                pix: 6,
                img: in_hw.0 * in_hw.1 * 6,
            },
            &weight,
        );
        let rows = oh * ow + 2;
        for n in 0..batch {
            for pixel in 0..oh * ow {
                for c in 0..3 {
                    let got = out[(n * rows + 2 + pixel) * 5 + 1 + c];
                    let expect = want[(n * oh * ow + pixel) * 3 + c];
                    assert_eq!(got.to_bits(), expect.to_bits(), "{in_hw:?} {n} {pixel} {c}");
                }
            }
        }
        // The channels and rows the step does not own are untouched.
        assert_eq!(out[0].to_bits(), 0);
        assert_eq!(out[4].to_bits(), 0);
    }
}

#[test]
fn a_max_blur_that_would_index_outside_its_buffers_or_weights_is_refused() {
    let geometry = |p: &Program| match p.validate() {
        Err(ProgramError::Geometry { .. }) => true,
        other => panic!("expected a geometry error, got {other:?}"),
    };
    assert!(geometry(&program((1, 5), 27)), "a map one pixel high");
    program((7, 9), 27).validate().expect("a valid program");
    assert!(matches!(
        program((7, 9), 26).validate(),
        Err(ProgramError::WeightLength {
            want: 27,
            have: 26,
            ..
        })
    ));
    let mut wide = program((7, 9), 27);
    if let Step::MaxBlur(m) = &mut wide.steps[0] {
        m.dst.c = 4;
    }
    assert!(geometry(&wide), "the pool keeps its channels");
    let mut low = program((7, 9), 27);
    if let Step::MaxBlur(m) = &mut low.steps[0] {
        m.dst.row_off = 5;
    }
    assert!(matches!(
        low.validate(),
        Err(ProgramError::ViewOutside { what: "rows", .. })
    ));
}
