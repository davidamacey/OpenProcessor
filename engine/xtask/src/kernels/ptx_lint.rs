//! Lints over the committed PTX. It shows what the compiler made, whatever the source looked like,
//! so the checks need no GPU.
//!
//! # Narrowed subtractions (`problems`)
//!
//! No 64-bit subtraction of two registers that only ever hold a zero-extended `u32`.
//!
//! Why: NVIDIA's `ptxas` (12.9 through 13.5, and the driver's JIT) miscompiles `sub.s64 d, a, b`
//! when `a` and `b` both come from `cvt.u64.u32` and `b` is zero at run time: the high word of `d`
//! comes out as all ones. A tap coordinate `o * stride + t - pad` written in 64 bits did exactly
//! that, and a convolution without padding summed to 0. The source rule is in `coordinate` of
//! `engine/kernels/op-nn-kernels/src/common.rs` (narrow to `u32` / `i32` before subtracting). A
//! source lint cannot see this: the widening is implicit in `usize` arithmetic over `u32` kernel
//! parameters, and LLVM decides where it lands.
//!
//! A register counts as a zero-extended `u32` when every instruction that writes it is a
//! `cvt.u64.u32`; a register with another writer (a loop-carried value, a `div.u64`) is left alone,
//! so a finding is a real `cvt`-fed subtraction, not a guess.
//!
//! # Stack memory (`stack_problems`)
//!
//! A local array that LLVM cannot keep in registers (one indexed at run time, for instance) lives
//! in the thread's local memory, and a kernel that uses it in its inner loop pays for that on every
//! turn. The PTX declares it (`.local .. __local_depot0[N]`), so a function that declares `.local`
//! memory is a finding unless `xtask/src/kernels/stack_allowed.toml` has a row that says why. A row
//! that no function needs is a finding too, so the list only shrinks. Device functions (`.func`)
//! count like entries: LLVM does not always inline a kernel's body into its entry.

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::Path;

use toml_edit::{DocumentMut, Item};

/// The functions that may keep stack memory, relative to the root.
const STACK_ALLOWED: &str = "xtask/src/kernels/stack_allowed.toml";

/// One instruction of a PTX function: its opcode and operands.
pub(super) struct Instruction<'a> {
    pub(super) opcode: &'a str,
    pub(super) operands: Vec<&'a str>,
}

pub(super) fn instruction(line: &str) -> Option<Instruction<'_>> {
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

/// Whether `line` opens a function: `.entry` or `.func`, with or without a linking directive.
fn opens_function(line: &str) -> bool {
    let line = line.trim_start();
    let line = line
        .strip_prefix(".visible ")
        .or_else(|| line.strip_prefix(".weak "))
        .unwrap_or(line)
        .trim_start();
    line.starts_with(".entry") || line.starts_with(".func")
}

/// Every function of `ptx` as its name and its text, from its header to the next one.
pub(super) fn functions(ptx: &str) -> Vec<(&str, &str)> {
    let mut starts: Vec<usize> = ptx
        .split_inclusive('\n')
        .scan(0usize, |at, line| {
            let start = *at;
            *at += line.len();
            Some((start, line))
        })
        .filter(|(_, line)| opens_function(line))
        .map(|(start, _)| start)
        .collect();
    starts.push(ptx.len());
    starts
        .windows(2)
        .map(|pair| {
            let body = &ptx[pair[0]..pair[1]];
            let name = body
                .lines()
                .next()
                .and_then(|head| head.split(['(', ')', ' ']).rfind(|t| !t.is_empty()))
                .unwrap_or("?");
            (name, body)
        })
        .collect()
}

/// Every function of `ptx` (an `.entry` or `.func`) with a subtraction of two zero-extended `u32`
/// registers, as `file: function: instruction` lines.
pub(crate) fn problems(file: &str, ptx: &str) -> Vec<String> {
    let mut found = Vec::new();
    for (name, body) in functions(ptx) {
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

/// One `[[allow]]` row of the stack list.
struct Allowed {
    file: String,
    entry: String,
    used: bool,
}

/// The stack list of one check, and which of its rows a module has needed.
pub(crate) struct StackList {
    rows: Vec<Allowed>,
}

impl StackList {
    /// Reads the list under `root` and returns it with what is wrong with the file. A file that is
    /// not there is an empty list, so every function with stack memory fails.
    pub(crate) fn read(root: &Path) -> (Self, Vec<String>) {
        match std::fs::read_to_string(root.join(STACK_ALLOWED)) {
            Ok(text) => Self::parse(&text),
            Err(error) if error.kind() == ErrorKind::NotFound => Self::parse(""),
            Err(error) => (
                Self { rows: Vec::new() },
                vec![format!("{STACK_ALLOWED}: {error}")],
            ),
        }
    }

    /// The rows of the list's text that are whole, and a line for each thing that is not.
    fn parse(text: &str) -> (Self, Vec<String>) {
        let mut list = Self { rows: Vec::new() };
        let doc: DocumentMut = match text.parse() {
            Ok(doc) => doc,
            Err(error) => return (list, vec![format!("{STACK_ALLOWED}: {error}")]),
        };
        let Some(allow) = doc.get("allow") else {
            return (list, Vec::new());
        };
        let Some(tables) = allow.as_array_of_tables() else {
            let why = format!("{STACK_ALLOWED}: `allow` must be [[allow]]");
            return (list, vec![why]);
        };
        let mut problems = Vec::new();
        for (index, table) in tables.iter().enumerate() {
            let field = |key: &str| {
                table
                    .get(key)
                    .and_then(Item::as_str)
                    .filter(|value| !value.trim().is_empty())
            };
            let (Some(file), Some(entry), Some(_)) =
                (field("file"), field("entry"), field("reason"))
            else {
                problems.push(format!(
                    "{STACK_ALLOWED}: row {} needs a `file`, an `entry` and a `reason`",
                    index + 1
                ));
                continue;
            };
            if list.rows.iter().any(|r| r.file == file && r.entry == entry) {
                problems.push(format!(
                    "{STACK_ALLOWED} has two rows for `{entry}` of {file}"
                ));
                continue;
            }
            list.rows.push(Allowed {
                file: file.to_owned(),
                entry: entry.to_owned(),
                used: false,
            });
        }
        (list, problems)
    }

    /// Whether a row allows `entry` of `file`; the row is then needed.
    fn allows(&mut self, file: &str, entry: &str) -> bool {
        let Some(row) = self
            .rows
            .iter_mut()
            .find(|row| row.file == file && row.entry == entry)
        else {
            return false;
        };
        row.used = true;
        true
    }

    /// A line for each row no module needed. Only meaningful once every module has been judged.
    pub(crate) fn stale(&self) -> Vec<String> {
        self.rows
            .iter()
            .filter(|row| !row.used)
            .map(|row| {
                format!(
                    "{STACK_ALLOWED}: `{}` of {} declares no stack memory; delete the row",
                    row.entry, row.file
                )
            })
            .collect()
    }
}

/// A line for every function of `ptx` that declares stack memory and has no row in `allowed`.
pub(crate) fn stack_problems(file: &str, ptx: &str, allowed: &mut StackList) -> Vec<String> {
    let mut found = Vec::new();
    for (name, body) in functions(ptx) {
        // The declarations only: the loads, stores and moves that name a depot are not counted.
        let declarations: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|line| line.split_whitespace().next() == Some(".local"))
            .collect();
        if declarations.is_empty() || allowed.allows(file, name) {
            continue;
        }
        found.push(format!(
            "{file}: `{name}` keeps stack memory (`{}`) and {STACK_ALLOWED} has no row for it: \
             keep the values in registers (an array indexed at run time lives on the stack), or \
             add a row that says why not",
            declarations.join(" ")
        ));
    }
    found
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{StackList, problems, stack_problems};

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

    /// A kernel with a depot, as LLVM writes one.
    const KEEPS: &str = ".visible .entry k(\n\t.param .u64 a\n)\n{\n\
        \t.local .align 8 .b8 \t__local_depot0[80];\n\
        \tmov.b64 \t%SPL, __local_depot0;\n\
        \tst.local.b64 \t[%r1], %rd64;\n}\n";

    /// A list with a row for each `(file, entry)`.
    fn list(rows: &[(&str, &str)]) -> StackList {
        let text: String = rows
            .iter()
            .map(|(file, entry)| {
                format!("[[allow]]\nfile = \"{file}\"\nentry = \"{entry}\"\nreason = \"a table\"\n")
            })
            .collect();
        let (list, wrong) = StackList::parse(&text);
        assert!(wrong.is_empty(), "{wrong:?}");
        list
    }

    #[test]
    fn stack_memory_without_a_row_fails() {
        let found = stack_problems("k.ptx", KEEPS, &mut list(&[]));
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("`k` keeps stack memory"), "{found:?}");
        assert!(found[0].contains("__local_depot0[80]"), "{found:?}");
        assert!(!found[0].contains("%SPL"), "{found:?}");
    }

    #[test]
    fn a_row_covers_the_function_it_names() {
        let mut allowed = list(&[("k.ptx", "k")]);
        assert_eq!(
            stack_problems("k.ptx", KEEPS, &mut allowed),
            Vec::<String>::new()
        );
        assert_eq!(allowed.stale(), Vec::<String>::new());
    }

    #[test]
    fn a_row_of_another_file_does_not_cover_it() {
        let mut allowed = list(&[("other.ptx", "k")]);
        assert_eq!(stack_problems("k.ptx", KEEPS, &mut allowed).len(), 1);
        assert_eq!(allowed.stale().len(), 1);
    }

    #[test]
    fn a_row_nothing_needs_is_stale() {
        let mut allowed = list(&[("k.ptx", "k")]);
        let ptx = ".visible .entry k(\n)\n{\n\tret;\n}\n";
        assert!(stack_problems("k.ptx", ptx, &mut allowed).is_empty());
        let stale = allowed.stale();
        assert_eq!(stale.len(), 1, "{stale:?}");
        assert!(stale[0].contains("`k` of k.ptx"), "{stale:?}");
        assert!(stale[0].contains("delete the row"), "{stale:?}");
    }

    #[test]
    fn lines_that_only_name_local_memory_are_not_declarations() {
        let ptx = ".visible .entry k(\n\t.param .u64 .ptr .local .align 4 a\n)\n{\n\
            \t// .local .align 8 .b8 __local_depot0[80];\n\
            \tmov.b64 \t%SPL, __local_depot0;\n\
            \tld.local.b64 \t%rd1, [%r1];\n\
            \tst.local.b64 \t[%r1], %rd1;\n}\n";
        assert_eq!(
            stack_problems("k.ptx", ptx, &mut list(&[])),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_device_function_is_judged_under_its_own_name() {
        let ptx = format!(
            "{KEEPS}.weak .func  (.param .b32 func_retval0) helper(\n\t.param .b64 p\n)\n{{\n\
             \t.local .align 4 .b8 \t__local_depot1[128];\n}}\n\
             .func bare()\n{{\n\t.local .align 4 .b8 \t__local_depot2[4];\n}}\n"
        );
        let found = stack_problems("k.ptx", &ptx, &mut list(&[("k.ptx", "k")]));
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("`helper`"), "{found:?}");
        assert!(found[1].contains("`bare`"), "{found:?}");
    }

    #[test]
    fn a_row_without_a_reason_or_given_twice_is_a_problem() {
        let row = "[[allow]]\nfile = \"k.ptx\"\nentry = \"k\"\n";
        let (mut unreasoned, wrong) = StackList::parse(&format!("{row}reason = \" \"\n"));
        assert_eq!(wrong.len(), 1, "{wrong:?}");
        assert_eq!(stack_problems("k.ptx", KEEPS, &mut unreasoned).len(), 1);
        let whole = format!("{row}reason = \"a table\"\n");
        let (_, wrong) = StackList::parse(&format!("{whole}{whole}"));
        assert_eq!(wrong.len(), 1, "{wrong:?}");
        assert_eq!(StackList::parse("[[allow").1.len(), 1);
        assert_eq!(StackList::parse("allow = 1").1.len(), 1);
    }

    /// No committed function keeps stack memory without a row, and no row is left over.
    #[test]
    fn the_committed_modules_and_the_committed_list_agree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (mut allowed, unreadable) = StackList::read(&root);
        assert_eq!(unreadable, Vec::<String>::new());
        let mut found = Vec::new();
        let mut modules = 0;
        for package in std::fs::read_dir(root.join("crates")).unwrap() {
            let ptx_dir = package.unwrap().path().join("ptx");
            for entry in std::fs::read_dir(ptx_dir).into_iter().flatten() {
                let path = entry.unwrap().path();
                if path.extension().is_some_and(|ext| ext == "ptx") {
                    let file = path.strip_prefix(&root).unwrap().to_string_lossy();
                    let ptx = std::fs::read_to_string(&path).unwrap();
                    found.extend(stack_problems(&file, &ptx, &mut allowed));
                    modules += 1;
                }
            }
        }
        assert!(modules > 0, "no committed PTX under {}", root.display());
        assert_eq!(found, Vec::<String>::new());
        assert_eq!(allowed.stale(), Vec::<String>::new());
    }
}
