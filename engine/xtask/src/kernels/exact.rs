//! Exact arithmetic of the kernels `xtask/src/kernels/exact_entries.toml` lists, judged in the
//! committed PTX, so it needs no GPU. A kernel whose answer is a reference's bit for bit holds that
//! by the form of its source, and the toolchain can change the form: it fuses a multiply and an add
//! by itself. The list's header says what is forbidden.
//!
//! PTX registers are not written once (a loop carries its values in them), so the products are
//! followed along the paths of a function: a register holds a product from a `mul` until another
//! instruction writes it, unless that write is predicated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use toml_edit::{DocumentMut, Item};

use super::manifest::AreaEntry;
use super::ptx_lint::{functions, instruction};

/// The list of the exact kernels, relative to the root.
const EXACT_ENTRIES: &str = "xtask/src/kernels/exact_entries.toml";

/// One `[[entry]]` row.
struct Row {
    name: String,
    reason: String,
    planned_in: Option<String>,
}

/// The kernels that must be exact.
pub(crate) struct ExactList {
    rows: Vec<Row>,
}

impl ExactList {
    /// Reads the list under `root` and returns it with what is wrong with the file. A file that is
    /// not there is wrong: without it no kernel is judged.
    pub(crate) fn read(root: &Path) -> (Self, Vec<String>) {
        match std::fs::read_to_string(root.join(EXACT_ENTRIES)) {
            Ok(text) => Self::parse(&text),
            Err(error) => (
                Self { rows: Vec::new() },
                vec![format!("{EXACT_ENTRIES}: {error}")],
            ),
        }
    }

    /// The rows of the list's text that are whole, and a line for each thing that is not.
    fn parse(text: &str) -> (Self, Vec<String>) {
        let mut list = Self { rows: Vec::new() };
        let doc: DocumentMut = match text.parse() {
            Ok(doc) => doc,
            Err(error) => return (list, vec![format!("{EXACT_ENTRIES}: {error}")]),
        };
        let Some(tables) = doc.get("entry").and_then(Item::as_array_of_tables) else {
            let why = format!("{EXACT_ENTRIES} has no [[entry]] row");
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
            let (Some(name), Some(reason)) = (field("name"), field("reason")) else {
                problems.push(format!(
                    "{EXACT_ENTRIES}: row {} needs a `name` and a `reason`",
                    index + 1
                ));
                continue;
            };
            if list.rows.iter().any(|row| row.name == name) {
                problems.push(format!("{EXACT_ENTRIES} has two rows for `{name}`"));
                continue;
            }
            list.rows.push(Row {
                name: name.to_owned(),
                reason: reason.to_owned(),
                planned_in: field("planned_in").map(str::to_owned),
            });
        }
        (list, problems)
    }

    /// A line for every row that does not fit the kernels `areas` declare: a name the manifest
    /// does not list (a typo, or a kernel that is gone), unless the row names the plan under
    /// `root` that will add it; and a row that still calls a listed kernel planned.
    pub(crate) fn declaration_problems(&self, root: &Path, areas: &[AreaEntry]) -> Vec<String> {
        let declared: BTreeSet<&str> = areas
            .iter()
            .flat_map(|area| area.entry_points.iter().map(String::as_str))
            .collect();
        self.rows
            .iter()
            .filter_map(|row| {
                let name = row.name.as_str();
                let why = match (&row.planned_in, declared.contains(name)) {
                    (None, true) => return None,
                    (None, false) => "kernels/manifest.toml lists no such kernel".to_owned(),
                    (Some(_), true) => {
                        "kernels/manifest.toml lists it now; delete `planned_in`".to_owned()
                    }
                    (Some(plan), false) => match std::fs::read_to_string(root.join(plan)) {
                        Ok(text) if has_word(&text, name) => return None,
                        Ok(_) => format!("`planned_in` {plan} does not name it"),
                        Err(error) => format!("`planned_in` {plan}: {error}"),
                    },
                };
                Some(format!("{EXACT_ENTRIES}: `{name}`: {why}"))
            })
            .collect()
    }

    /// A line for every instruction of a listed entry of `ptx`, or of a device function it names,
    /// that is not exact arithmetic.
    pub(crate) fn problems(&self, file: &str, ptx: &str) -> Vec<String> {
        let all = functions(ptx);
        let mut found = Vec::new();
        for row in &self.rows {
            for (function, body) in reached(&all, &row.name) {
                for wrong in inexact(body) {
                    found.push(format!(
                        "{file}: `{}` must be exact ({}) and `{function}` has {wrong}",
                        row.name, row.reason
                    ));
                }
            }
        }
        found
    }
}

/// Whether `text` holds `word` as a whole PTX name.
fn has_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'))
        .any(|part| part == word)
}

/// The line without its comment.
fn code(line: &str) -> &str {
    line.split_once("//").map_or(line, |(code, _)| code).trim()
}

/// The functions of `all` called `entry`, and every function they name, in turn.
fn reached<'a>(all: &[(&'a str, &'a str)], entry: &str) -> Vec<(&'a str, &'a str)> {
    let mut found: Vec<(&str, &str)> = all
        .iter()
        .filter(|(name, _)| *name == entry)
        .copied()
        .collect();
    let mut at = 0;
    while let Some(&(_, body)) = found.get(at) {
        for &(name, _) in all {
            let named = || body.lines().any(|line| has_word(code(line), name));
            if !found.iter().any(|(seen, _)| *seen == name) && named() {
                found.extend(all.iter().filter(|(other, _)| *other == name));
            }
        }
        at += 1;
    }
    found
}

/// The register of an operand, without the braces of a vector's first and last.
fn bare(operand: &str) -> &str {
    operand.trim_matches(|c: char| c == '{' || c == '}' || c.is_whitespace())
}

/// One instruction on the paths of a function.
struct Step<'a> {
    opcode: &'a str,
    operands: Vec<&'a str>,
    predicated: bool,
}

impl<'a> Step<'a> {
    fn of(line: &'a str) -> Option<Self> {
        let text = code(line);
        let predicated = text.starts_with('@');
        if let Some(parsed) = instruction(line) {
            return Some(Self {
                opcode: parsed.opcode,
                operands: parsed.operands,
                predicated,
            });
        }
        // an instruction without operands: `ret;`, `exit;`, `trap;`
        let opcode = text.strip_suffix(';')?.split_whitespace().last()?;
        matches!(opcode, "ret" | "exit" | "trap").then(|| Self {
            opcode,
            operands: Vec::new(),
            predicated,
        })
    }

    /// The operands written and the operands read, each register without a vector's braces.
    fn registers(&self) -> (Vec<&'a str>, Vec<&'a str>) {
        let writes_none = ["st.", "bra", "brx", "call"]
            .iter()
            .any(|prefix| self.opcode.starts_with(prefix));
        let written = if writes_none {
            0
        } else if self.operands.first().is_some_and(|o| o.starts_with('{')) {
            let closing = self.operands.iter().position(|o| o.ends_with('}'));
            closing.map_or(self.operands.len(), |last| last + 1)
        } else {
            self.operands.len().min(1)
        };
        let (writes, reads) = self.operands.split_at(written);
        (
            writes.iter().copied().map(bare).collect(),
            reads.iter().copied().map(bare).collect(),
        )
    }

    /// An f32 multiply, whatever its modifiers.
    fn is_product(&self) -> bool {
        self.opcode.starts_with("mul.") && self.opcode.rsplit('.').next() == Some("f32")
    }

    /// The registers that hold a product after this step, from those that held one before it.
    fn apply(&self, holds: &mut BTreeSet<&'a str>) {
        let (writes, _) = self.registers();
        for register in writes {
            if self.is_product() {
                holds.insert(register);
            } else if !self.predicated {
                holds.remove(register);
            }
        }
    }

    /// The steps that may run after step `at`.
    fn successors(&self, at: usize, labels: &BTreeMap<&str, usize>) -> Vec<usize> {
        let mut next = Vec::new();
        let jumps = if self.opcode.starts_with("bra") {
            let target = self
                .operands
                .first()
                .and_then(|label| labels.get::<str>(label));
            next.extend(target);
            target.is_some()
        } else if self.opcode.starts_with("brx") {
            // a table of targets: any label
            next.extend(labels.values());
            true
        } else {
            matches!(self.opcode, "ret" | "exit" | "trap")
        };
        if self.predicated || !jumps {
            next.push(at + 1);
        }
        next
    }
}

/// The steps of a function's text and the step each of its labels stands before.
fn steps(body: &str) -> (Vec<Step<'_>>, BTreeMap<&str, usize>) {
    let mut found = Vec::new();
    let mut labels = BTreeMap::new();
    for line in body.lines() {
        match code(line).strip_suffix(':') {
            Some(label) if label.starts_with('$') => {
                labels.insert(label, found.len());
            }
            _ => found.extend(Step::of(line)),
        }
    }
    (found, labels)
}

/// The registers that may hold a product before each step, grown until no path adds one.
fn products_held<'a>(steps: &[Step<'a>], labels: &BTreeMap<&str, usize>) -> Vec<BTreeSet<&'a str>> {
    let mut holds: Vec<BTreeSet<&str>> = vec![BTreeSet::new(); steps.len()];
    let mut work: Vec<usize> = (0..steps.len()).rev().collect();
    while let Some(at) = work.pop() {
        let step = &steps[at];
        let mut after = holds[at].clone();
        step.apply(&mut after);
        for next in step.successors(at, labels) {
            let Some(before) = holds.get_mut(next) else {
                continue;
            };
            if !after.is_subset(before) {
                before.extend(after.iter().copied());
                work.push(next);
            }
        }
    }
    holds
}

/// What is not exact in a function's text, as the words of each finding.
fn inexact(body: &str) -> Vec<String> {
    let (steps, labels) = steps(body);
    let holds = products_held(&steps, &labels);
    let mut found = Vec::new();
    for (step, held) in steps.iter().zip(&holds) {
        let text = || format!("`{} {}`", step.opcode, step.operands.join(", "));
        let mut parts = step.opcode.split('.');
        if step.opcode.starts_with("div.full") || parts.any(|p| p == "approx" || p == "ftz") {
            found.push(format!(
                "{}: an approximate or flushing instruction",
                text()
            ));
        }
        let (_, reads) = step.registers();
        // `fma.rn.f32 d, a, b, c`: a product may only be `a` or `b`
        let stray = reads.iter().enumerate().any(|(index, register)| {
            held.contains(register) && !(step.opcode == "fma.rn.f32" && index < 2)
        });
        if stray {
            found.push(format!(
                "{}: a product read by something other than a multiplicand of `fma.rn.f32`; write \
                 the multiply and the add as one `mul_add`",
                text()
            ));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{EXACT_ENTRIES, ExactList};
    use crate::kernels::manifest::{AreaEntry, Manifest, State};

    /// Every form an exact kernel may have: a rounded division and products that are
    /// multiplicands only.
    const CLEAN: &str = ".visible .entry grid(\n\t.param .u64 a\n)\n{\n\
        \tld.param.b32 \t%r1, [grid_param_0];\n\
        \tsub.f32 \t%r2, %r3, %r1;\n\
        \tdiv.rn.f32 \t%r4, %r2, 0f43200000;\n\
        \tmul.f32 \t%r5, %r4, %r2;\n\
        \tfma.rn.f32 \t%r6, %r5, %r1, %r2;\n\
        \tfma.rn.f32 \t%r7, %r1, %r5, %r6;\n\
        \tret;\n}\n";

    const READ: &str = "\tfma.rn.f32 \t%r7, %r1, %r5, %r6;\n";

    fn list(name: &str) -> ExactList {
        let (list, wrong) = ExactList::parse(&format!(
            "[[entry]]\nname = \"{name}\"\nreason = \"bits\"\n"
        ));
        assert!(wrong.is_empty(), "{wrong:?}");
        list
    }

    fn found(ptx: &str) -> Vec<String> {
        list("grid").problems("k.ptx", ptx)
    }

    #[test]
    fn a_clean_listed_entry_passes() {
        assert_eq!(found(CLEAN), Vec::<String>::new());
    }

    #[test]
    fn each_forbidden_form_fails_by_name() {
        for opcode in [
            "rcp.approx.ftz.f32",
            "rcp.approx.f32",
            "div.approx.f32",
            "div.full.f32",
            "sqrt.approx.f32",
            "div.rn.ftz.f32",
        ] {
            let wrong = found(&CLEAN.replace("div.rn.f32", opcode));
            assert_eq!(wrong.len(), 1, "{opcode}: {wrong:?}");
            assert!(wrong[0].contains(&format!("`{opcode} %r4")), "{wrong:?}");
            assert!(
                wrong[0].contains("`grid` must be exact (bits)"),
                "{wrong:?}"
            );
        }
    }

    #[test]
    fn a_product_read_by_anything_but_a_multiplicand_fails() {
        for read in [
            "add.f32 \t%r7, %r5, %r6",
            "add.rn.f32 \t%r7, %r6, %r5",
            "sub.f32 \t%r7, %r6, %r5",
            "fma.rn.f32 \t%r7, %r1, %r2, %r5",
            "mul.f32 \t%r7, %r5, %r6",
            "st.global.b32 \t[%rd1], %r5",
        ] {
            let wrong = found(&CLEAN.replace(READ, &format!("\t{read};\n")));
            assert_eq!(wrong.len(), 1, "{read}: {wrong:?}");
            assert!(wrong[0].contains("`mul_add`"), "{wrong:?}");
        }
    }

    #[test]
    fn a_register_written_again_holds_no_product() {
        let written = CLEAN.replace(READ, "\tmov.b32 \t%r5, %r1;\n\tadd.f32 \t%r7, %r5, %r6;\n");
        assert_eq!(found(&written), Vec::<String>::new());
        // a predicated write may not happen
        let maybe = written.replace("\tmov.b32", "\t@%p1 mov.b32");
        assert_eq!(found(&maybe).len(), 1);
    }

    #[test]
    fn a_product_that_comes_round_a_loop_is_found() {
        let looped = CLEAN.replace(
            READ,
            "$L__BB0_1:\n\tadd.f32 \t%r7, %r8, %r6;\n\tmul.f32 \t%r8, %r1, %r2;\n\
             \t@%p1 bra \t$L__BB0_1;\n",
        );
        let wrong = found(&looped);
        assert_eq!(wrong.len(), 1, "{wrong:?}");
        assert!(wrong[0].contains("add.f32 %r7, %r8, %r6"), "{wrong:?}");
        // jumped over on every path, the product reaches nothing
        let skipped = CLEAN.replace(
            READ,
            "\tbra.uni \t$L__BB0_2;\n$L__BB0_1:\n\tmul.f32 \t%r8, %r1, %r2;\n\tret;\n\
             $L__BB0_2:\n\tadd.f32 \t%r7, %r8, %r6;\n",
        );
        assert_eq!(found(&skipped), Vec::<String>::new());
    }

    #[test]
    fn a_device_function_the_entry_names_is_judged_with_it() {
        let ptx = format!(
            ".weak .func helper(\n\t.param .b64 p\n)\n{{\n\trcp.approx.ftz.f32 \t%r1, %r2;\n}}\n{}",
            CLEAN.replace(READ, "\tcall.uni \n\thelper, \n\t(\n\t);\n")
        );
        let wrong = found(&ptx);
        assert_eq!(wrong.len(), 1, "{wrong:?}");
        assert!(wrong[0].contains("`helper` has"), "{wrong:?}");
    }

    #[test]
    fn an_unlisted_entry_with_the_same_forms_passes() {
        let ptx = CLEAN
            .replace("div.rn.f32", "div.full.f32")
            .replace(READ, "\tadd.f32 \t%r7, %r5, %r6;\n");
        assert_eq!(found(&ptx).len(), 2);
        assert_eq!(list("other").problems("k.ptx", &ptx), Vec::<String>::new());
    }

    fn areas(entries: &[&str]) -> Vec<AreaEntry> {
        vec![AreaEntry {
            project: "p".to_owned(),
            name: "a".to_owned(),
            state: State::Built,
            entry_points: entries.iter().map(|e| (*e).to_owned()).collect(),
        }]
    }

    #[test]
    fn a_name_no_manifest_lists_fails_unless_its_plan_names_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("plan.md"), "Add `grid` next.").unwrap();
        let row = |name: &str, extra: &str| {
            ExactList::parse(&format!(
                "[[entry]]\nname = \"{name}\"\nreason = \"bits\"\n{extra}"
            ))
            .0
        };
        let wrong = |list: ExactList, entries: &[&str]| {
            list.declaration_problems(dir.path(), &areas(entries))
        };
        let planned = "planned_in = \"plan.md\"\n";
        assert_eq!(wrong(row("grid", ""), &["grid"]), Vec::<String>::new());
        assert!(wrong(row("gird", ""), &["grid"])[0].contains("no such kernel"));
        assert_eq!(wrong(row("grid", planned), &[]), Vec::<String>::new());
        assert!(wrong(row("gri", planned), &[])[0].contains("does not name it"));
        assert!(wrong(row("grid", planned), &["grid"])[0].contains("delete `planned_in`"));
        let gone = "planned_in = \"gone.md\"\n";
        assert!(wrong(row("grid", gone), &[])[0].contains("gone.md"));
    }

    #[test]
    fn a_list_that_judges_nothing_or_is_not_whole_is_a_problem() {
        let row = "[[entry]]\nname = \"grid\"\n";
        assert_eq!(ExactList::parse(row).1.len(), 1);
        let whole = format!("{row}reason = \"bits\"\n");
        assert_eq!(ExactList::parse(&format!("{whole}{whole}")).1.len(), 1);
        assert_eq!(ExactList::parse("").1.len(), 1);
        assert_eq!(ExactList::parse("[[entry").1.len(), 1);
        let dir = tempfile::tempdir().unwrap();
        assert!(ExactList::read(dir.path()).1[0].contains(EXACT_ENTRIES));
    }

    /// The committed list fits the committed manifest, and the committed modules pass it.
    #[test]
    fn the_committed_modules_and_the_committed_list_agree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (list, unreadable) = ExactList::read(&root);
        assert_eq!(unreadable, Vec::<String>::new());
        let manifest = Manifest::read(&root).unwrap();
        assert_eq!(
            list.declaration_problems(&root, &manifest.areas),
            Vec::<String>::new()
        );
        for package in std::fs::read_dir(root.join("crates")).unwrap() {
            let ptx_dir = package.unwrap().path().join("ptx");
            for entry in std::fs::read_dir(ptx_dir).into_iter().flatten() {
                let path = entry.unwrap().path();
                if path.extension().is_some_and(|ext| ext == "ptx") {
                    let ptx = std::fs::read_to_string(&path).unwrap();
                    let file = path.to_string_lossy();
                    assert_eq!(list.problems(&file, &ptx), Vec::<String>::new());
                }
            }
        }
    }
}
