//! The programs of the transpose step, shared by the host tests (`net_transpose.rs`) and the device
//! legs (`gpu/transpose.rs`): token ids gathered from a table into `[rows][c]`, then transposed
//! into `[c][rows]`. The gather moves values and the transpose moves values, so the answer of every
//! runner is exactly the plain loop's, whatever the card.

#![allow(
    dead_code,
    reason = "each test uses a different subset of the helpers and programs"
)]

use gpu_nn::net::clip::Gather;
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::host::Arena;
use gpu_nn::net::vit::{Rows, Transpose};
use gpu_nn::net::{BufferDesc, BufferId, Program, ProgramInput, Step, View, WeightDesc, WeightId};

/// `(tokens, channels)` of the buffers the blendshape model swaps: `[2, 96]` and `[97, 64]`, each
/// way.
pub const SHAPES: [(usize, usize); 4] = [(2, 96), (96, 2), (97, 64), (64, 97)];

/// The batches the byte-exact rows run at.
pub const BATCHES: [usize; 3] = [1, 2, 16];

pub fn whole(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

/// The embedding table: `rows` rows of `c` distinct values, all exact in FP16 (multiples of 1/64
/// below 32), so an FP16 pass over them loses nothing.
pub fn table(rows: usize, c: usize) -> Vec<f32> {
    (0..rows * c)
        .map(|i| ((i * 37 % 4001) as f32 - 2000.0) / 64.0)
        .collect()
}

/// The ids of `batch` images of `rows` tokens, in `0..rows`, different for every image.
pub fn ids(batch: usize, rows: usize) -> Vec<i32> {
    (0..batch)
        .flat_map(|n| (0..rows).map(move |t| ((t * 3 + n * 5 + 1) % rows) as i32))
        .collect()
}

/// A program of `rows` tokens of `c` channels gathered from `table(rows, c)` and transposed.
pub fn program(rows: usize, c: usize) -> (Program, Vec<Vec<f32>>) {
    let program = Program {
        buffers: vec![BufferDesc { rows, c }, BufferDesc { rows: c, c: rows }],
        weights: vec![WeightDesc { len: rows * c }],
        steps: vec![
            Step::Gather(Gather {
                dst: whole(0, c),
                table: WeightId(0),
                tokens: rows,
            }),
            Step::Transpose(Transpose {
                src: whole(0, c),
                dst: whole(1, rows),
                rows,
            }),
        ],
        input: ProgramInput::Tokens {
            len: rows,
            vocab: rows,
        },
        output: BufferId(1),
    };
    (program, vec![table(rows, c)])
}

/// The form the FP16 session takes: a row table written into the first tokens of every image (an
/// FP16 step, which the gather is not: an FP16 step cannot read what the FP32 island wrote), then
/// the transpose.
pub fn program16(rows: usize, c: usize) -> (Program, Vec<Vec<f32>>) {
    let program = Program {
        buffers: vec![BufferDesc { rows, c }, BufferDesc { rows: c, c: rows }],
        weights: vec![WeightDesc { len: rows * c }],
        steps: vec![
            Step::SetRows(Rows {
                x: whole(0, c),
                rows,
                table: WeightId(0),
            }),
            Step::Transpose(Transpose {
                src: whole(0, c),
                dst: whole(1, rows),
                rows,
            }),
        ],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    };
    (program, vec![table(rows, c)])
}

/// What [`program16`] answers: every image is the table transposed.
pub fn expected16(rows: usize, c: usize, batch: usize) -> Vec<f32> {
    let table = table(rows, c);
    let mut out = Vec::with_capacity(batch * rows * c);
    for _ in 0..batch {
        for ch in 0..c {
            out.extend((0..rows).map(|t| table[t * c + ch]));
        }
    }
    out
}

/// What the program answers: `out[n][ch][t] = table[ids[n][t]][ch]`, by a plain loop.
pub fn expected(rows: usize, c: usize, batch: usize, ids: &[i32]) -> Vec<f32> {
    let table = table(rows, c);
    let mut out = vec![0.0; batch * rows * c];
    for n in 0..batch {
        for t in 0..rows {
            let row = usize::try_from(ids[n * rows + t]).expect("an id");
            for ch in 0..c {
                out[(n * c + ch) * rows + t] = table[row * c + ch];
            }
        }
    }
    out
}

/// Every buffer one after another, 256-byte aligned.
pub fn arena_of(program: &Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

/// The same at the FP16 form's sizes (two bytes per element of an FP16 buffer, twins included).
pub fn arena_of16(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
