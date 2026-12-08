//! `kernels/tolerances.toml`: every entry point of `kernels/manifest.toml` has a row, and no row
//! is left over.
//!
//! The file format and its limits belong to the `gpu_parity` crate (`ToleranceFile`), which the
//! kernel tests load; xtask has no CUDA-free dependency on it and reads only the shape a
//! GPU-free hook can judge: each kernel row names a defined class, and a row whose class sets no
//! limit sets one itself, because a row that judges nothing would pass any output
//! (plan section 7, rung 2).

use std::collections::BTreeSet;
use std::path::Path;

use toml_edit::{DocumentMut, Item, Table};

use super::manifest::AreaEntry;

/// The tolerance file, relative to the root.
pub(crate) const PATH: &str = "kernels/tolerances.toml";

/// The keys of a class or row that set a limit.
const LIMITS: [&str; 5] = [
    "max_ulp",
    "max_scaled_excess",
    "max_differing_fraction",
    "max_rel_l2",
    "max_abs",
];

/// Every problem between the manifest's entry points and the tolerance file under `root`.
pub(crate) fn problems(root: &Path, areas: &[AreaEntry]) -> Vec<String> {
    let text = match std::fs::read_to_string(root.join(PATH)) {
        Ok(text) => text,
        Err(error) => return vec![format!("{PATH}: {error}")],
    };
    let doc: DocumentMut = match text.parse() {
        Ok(doc) => doc,
        Err(error) => return vec![format!("{PATH}: {error}")],
    };
    let table = |name: &str| doc.get(name).and_then(Item::as_table);
    let (classes, rows) = (table("classes"), table("kernels"));
    let mut problems = Vec::new();
    let entries: BTreeSet<&str> = areas
        .iter()
        .flat_map(|area| area.entry_points.iter().map(String::as_str))
        .collect();
    for entry in &entries {
        match rows
            .and_then(|rows| rows.get(entry))
            .and_then(Item::as_table)
        {
            Some(row) => problems.extend(row_problems(entry, row, classes)),
            None => problems.push(format!(
                "{PATH} has no [kernels.{entry}] row; a kernel nobody measured has no tolerance"
            )),
        }
    }
    for name in rows.into_iter().flat_map(Table::iter).map(|(name, _)| name) {
        if !entries.contains(name) {
            problems.push(format!(
                "{PATH} has a [kernels.{name}] row for an entry point kernels/manifest.toml does not list"
            ));
        }
    }
    problems
}

/// The row of one kernel: a defined class, and at least one limit between class and row.
fn row_problems(entry: &str, row: &Table, classes: Option<&Table>) -> Vec<String> {
    let Some(class_name) = row.get("class").and_then(Item::as_str) else {
        return vec![format!("{PATH}: [kernels.{entry}] has no string `class`")];
    };
    let Some(class) = classes
        .and_then(|classes| classes.get(class_name))
        .and_then(Item::as_table)
    else {
        return vec![format!(
            "{PATH}: [kernels.{entry}] names class `{class_name}`, which [classes.{class_name}] does not define"
        )];
    };
    let sets_limit = |table: &Table| LIMITS.iter().any(|key| table.contains_key(key));
    if sets_limit(class) || sets_limit(row) {
        return Vec::new();
    }
    vec![format!(
        "{PATH}: [kernels.{entry}] would judge nothing: class `{class_name}` sets no limit yet and \
         the row sets none; measure the class's limits or give the row its own"
    )]
}

#[cfg(test)]
mod tests {
    use super::problems;
    use crate::kernels::manifest::{AreaEntry, State};

    fn area(entries: &[&str]) -> AreaEntry {
        AreaEntry {
            project: "p".to_owned(),
            name: "a".to_owned(),
            state: State::SourceOnly,
            entry_points: entries.iter().map(|e| (*e).to_owned()).collect(),
        }
    }

    fn with_file(text: &str, entries: &[&str]) -> Vec<String> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(super::PATH);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
        problems(dir.path(), &[area(entries)])
    }

    const GOOD: &str = "[classes.exact]\nmax_abs = 0.0\n\n[classes.fused]\n\n\
                        [kernels.k_copy]\nclass = \"exact\"\n";

    #[test]
    fn a_row_per_entry_point_with_a_limit_passes() {
        assert_eq!(with_file(GOOD, &["k_copy"]), Vec::<String>::new());
    }

    #[test]
    fn a_kernel_without_a_row_fails() {
        let found = with_file(GOOD, &["k_copy", "k_other"]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("no [kernels.k_other] row"), "{found:?}");
    }

    #[test]
    fn a_row_for_an_unlisted_entry_point_fails() {
        let found = with_file(GOOD, &[]);
        assert!(
            found[0].contains("[kernels.k_copy] row for an entry point"),
            "{found:?}"
        );
    }

    #[test]
    fn an_unknown_class_fails() {
        let text = GOOD.replace("class = \"exact\"", "class = \"approximate\"");
        let found = with_file(&text, &["k_copy"]);
        assert!(found[0].contains("class `approximate`"), "{found:?}");
    }

    #[test]
    fn a_row_that_judges_nothing_fails_until_it_sets_a_limit() {
        let text = GOOD.replace("class = \"exact\"", "class = \"fused\"");
        let found = with_file(&text, &["k_copy"]);
        assert!(found[0].contains("would judge nothing"), "{found:?}");
        let limited = format!("{text}max_rel_l2 = 0.002\n");
        assert_eq!(with_file(&limited, &["k_copy"]), Vec::<String>::new());
    }

    #[test]
    fn a_missing_or_malformed_file_is_a_problem() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(problems(dir.path(), &[]).len(), 1);
        assert!(with_file("[classes", &[])[0].contains("tolerances.toml"));
    }
}
