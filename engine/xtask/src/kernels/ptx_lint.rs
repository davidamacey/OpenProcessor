//! A lint over the committed PTX: no 64-bit subtraction of two registers that only ever hold a
//! zero-extended `u32`.
//!
//! Why: NVIDIA's `ptxas` (12.9 through 13.5, and the driver's JIT) miscompiles `sub.s64 d, a, b`
//! when `a` and `b` both come from `cvt.u64.u32` and `b` is zero at run time: the high word of `d`
//! comes out as all ones. A tap coordinate `o * stride + t - pad` written in 64 bits did exactly
//! that, and a convolution without padding summed to 0. The source rule is in `coordinate` of
//! `engine/kernels/op-nn-kernels/src/common.rs` (narrow to `u32` / `i32` before subtracting). A
//! source lint cannot see this: the widening is implicit in `usize` arithmetic over `u32` kernel
//! parameters, and LLVM decides where it lands. The PTX shows the pattern whatever its source form,
//! so the check reads the built PTX, with no GPU.
//!
//! A register counts as a zero-extended `u32` when every instruction that writes it is a
//! `cvt.u64.u32`; a register with another writer (a loop-carried value, a `div.u64`) is left alone,
//! so a finding is a real `cvt`-fed subtraction, not a guess.

use std::collections::BTreeMap;

/// One instruction of a PTX function: its opcode and operands.
struct Instruction<'a> {
    opcode: &'a str,
    operands: Vec<&'a str>,
}

fn instruction(line: &str) -> Option<Instruction<'_>> {
    let code = line.split_once("//").map_or(line, |(code, _)| code).trim();
    let code = code.strip_suffix(';')?;
    let code = match code.strip_prefix('@') {
        Some(rest) => rest.split_once(char::is_whitespace)?.1.trim_start(),
        None => code,
    };
    let (opcode, rest) = code.split_once(char::is_whitespace)?;
    if opcode.starts_with('.') {
        return None;
    }
    Some(Instruction {
        opcode,
        operands: rest.split(',').map(str::trim).collect(),
    })
}

/// The `sub.s64` / `sub.u64` instructions of `function` whose two sources are zero-extended `u32`
/// registers, as the text of each.
fn narrowed_subtractions(function: &str) -> Vec<String> {
    let instructions: Vec<Instruction<'_>> = function.lines().filter_map(instruction).collect();
    // Register -> whether every writer is `cvt.u64.u32`.
    let mut widened: BTreeMap<&str, bool> = BTreeMap::new();
    for i in &instructions {
        if let Some(dst) = i.operands.first().filter(|d| d.starts_with("%rd")) {
            let entry = widened.entry(dst).or_insert(true);
            *entry &= i.opcode == "cvt.u64.u32";
        }
    }
    let is_widened = |register: &&str| widened.get(register).copied().unwrap_or(false);
    instructions
        .iter()
        .filter(|i| matches!(i.opcode, "sub.s64" | "sub.u64") && i.operands.len() == 3)
        .filter(|i| i.operands[1..].iter().all(is_widened))
        .map(|i| format!("{} {}", i.opcode, i.operands.join(", ")))
        .collect()
}

/// Every function of `ptx` (an `.entry` or `.func`) with a subtraction of two zero-extended `u32`
/// registers, as `file: function: instruction` lines.
pub(crate) fn problems(file: &str, ptx: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut starts: Vec<usize> = ptx
        .lines()
        .scan(0usize, |at, line| {
            let start = *at;
            *at += line.len() + 1;
            Some((start, line))
        })
        .filter(|(_, line)| {
            let line = line.trim_start();
            line.starts_with(".visible .entry")
                || line.starts_with(".entry")
                || line.starts_with(".func")
                || line.starts_with(".visible .func")
        })
        .map(|(start, _)| start)
        .collect();
    starts.push(ptx.len());
    for pair in starts.windows(2) {
        let body = &ptx[pair[0]..pair[1].min(ptx.len())];
        let name = body
            .lines()
            .next()
            .and_then(|head| head.split(['(', ' ']).rfind(|t| !t.is_empty()))
            .unwrap_or("?");
        for sub in narrowed_subtractions(body) {
            found.push(format!(
                "{file}: `{name}` has `{sub}` of two zero-extended u32 values: ptxas folds a zero \
                 subtrahend into a high word of all ones; narrow to 32 bits before subtracting \
                 (see `coordinate` in engine/kernels/op-nn-kernels/src/common.rs)"
            ));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::problems;

    /// The shape the first-layer kernel of the first build had: `lane / 9` minus `pad`.
    const FOLDED: &str = ".visible .entry conv_first_u8_f32(\n\t.param .u64 a\n)\n{\n\
        \tld.param.b32 \t%r156, [conv_first_u8_f32_param_17];\n\
        \tcvt.u64.u32 \t%rd18, %r156;\n\
        \tcvt.u64.u32 \t%rd31, %r238;\n\
        \tsub.s64 \t%rd44, %rd31, %rd18;\n\
        \tmad.lo.s64 \t%rd176, %rd206, %rd17, %rd44;\n}\n";

    #[test]
    fn a_subtraction_of_two_widened_u32_is_found() {
        let found = problems("conv.ptx", FOLDED);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("conv_first_u8_f32"), "{found:?}");
        assert!(
            found[0].contains("sub.s64 %rd44, %rd31, %rd18"),
            "{found:?}"
        );
    }

    #[test]
    fn a_predicated_subtraction_is_found_too() {
        let ptx = FOLDED.replace("\tsub.s64", "\t@%p3 sub.u64");
        assert_eq!(problems("conv.ptx", &ptx).len(), 1);
    }

    #[test]
    fn a_register_with_another_writer_is_left_alone() {
        let ptx = FOLDED.replace(
            "\tcvt.u64.u32 \t%rd31, %r238;\n",
            "\tcvt.u64.u32 \t%rd31, %r238;\n\tdiv.u64 \t%rd31, %rd5, %rd4;\n",
        );
        assert!(problems("conv.ptx", &ptx).is_empty());
    }

    #[test]
    fn a_32_bit_subtraction_and_a_64_bit_one_of_other_values_pass() {
        let ptx = ".visible .entry k(\n)\n{\n\
            \tsub.s32 \t%r3, %r1, %r2;\n\
            \tcvt.u64.u32 \t%rd1, %r1;\n\
            \tld.param.b64 \t%rd2, [k_param_0];\n\
            \tsub.s64 \t%rd3, %rd1, %rd2;\n\
            \tsub.s64 \t%rd4, %rd1, 7;\n}\n";
        assert!(problems("k.ptx", ptx).is_empty());
    }

    #[test]
    fn each_function_is_judged_alone() {
        let ptx = format!(
            ".visible .entry safe(\n)\n{{\n\tcvt.u64.u32 \t%rd31, %r1;\n\tld.param.b64 \t%rd18, [p];\n\
             \tsub.s64 \t%rd44, %rd31, %rd18;\n}}\n{FOLDED}"
        );
        let found = problems("k.ptx", &ptx);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("conv_first_u8_f32"), "{found:?}");
    }
}
