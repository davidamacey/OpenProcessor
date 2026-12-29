//! `cargo xtask kernels check`: every check, collected into one report.
//!
//! Source: `engine/xtask/src/kernels/check.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`); the tolerance rows check is new and the image checks are
//! left out.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use cudakit_build::Area;

use super::frame::{self, Compiler};
use super::gate::{self, Dep, Package};
use super::manifest::{AreaEntry, Manifest, State};
use super::projects::{KernelProject, PROJECTS};
use super::{KernelsError, embeds, exact, ptx_lint, scope, tolerances};

/// What `check` does about the frame engine's cubins.
#[derive(Clone, Copy)]
pub(crate) enum FrameCheck<'a> {
    /// Leave them out (a `--project` named another project).
    Skip,
    /// Verify the manifest, the hashes and the embed crate.
    Check,
    /// Also recompile every cubin with the compiler and compare bytes.
    Rebuild(&'a dyn Compiler),
}

/// Checks `projects` under `root`; `rebuild` also rebuilds cubins byte for byte (pinned
/// ptxas required).
///
/// # Errors
///
/// [`KernelsError::Check`] listing every problem found, or the error that stopped the check.
pub(crate) fn check(
    projects: &[&KernelProject],
    root: &Path,
    rebuild: bool,
    frame_check: FrameCheck<'_>,
) -> Result<(), KernelsError> {
    let manifest = Manifest::read(root)?;
    let mut problems = unknown_projects(&manifest);
    problems.extend(tolerances::problems(root, &manifest.areas));
    let (mut stack, unreadable) = ptx_lint::StackList::read(root);
    problems.extend(unreadable);
    let (exact, unreadable) = exact::ExactList::read(root);
    problems.extend(unreadable);
    problems.extend(exact.declaration_problems(root, &manifest.areas));
    let packages = workspace_packages(root)?;
    for project in projects {
        let areas: Vec<&AreaEntry> = manifest.areas_of(project.build.name).collect();
        problems.extend(declaration_problems(project, &areas));
        problems.extend(source_problems(project, root, &areas));
        let built: Vec<&str> = areas
            .iter()
            .filter(|area| area.state == State::Built)
            .map(|area| area.name.as_str())
            .collect();
        if !built.is_empty() {
            let lints = (&mut stack, &exact);
            problems.extend(built_problems(
                project, root, &areas, &built, rebuild, lints,
            ));
        }
        let host = root.join(project.build.host_kernels);
        if std::fs::read_to_string(&host).ok() != Some(embeds::render(project, &built)) {
            problems.push(format!(
                "{} is missing or stale; run `cargo xtask kernels embeds`",
                project.build.host_kernels
            ));
        }
        if areas.iter().any(|area| area.state == State::SourceOnly) {
            problems.extend(feature_problems(project, &packages));
        }
    }
    // A row of the stack list is stale only if no project's module needed it.
    if projects.len() == PROJECTS.len() {
        problems.extend(stack.stale());
    }
    let frame_count = match frame_check {
        FrameCheck::Skip => 0,
        FrameCheck::Check => {
            problems.extend(frame::check(root, None)?);
            1
        }
        FrameCheck::Rebuild(compiler) => {
            problems.extend(frame::check(root, Some(compiler))?);
            1
        }
    };
    if problems.is_empty() {
        println!(
            "kernel checks passed for {} project(s)",
            projects.len() + frame_count
        );
        Ok(())
    } else {
        Err(KernelsError::Check(problems))
    }
}

fn unknown_projects(manifest: &Manifest) -> Vec<String> {
    manifest
        .areas
        .iter()
        .filter(|area| super::projects::find(&area.project).is_none())
        .map(|area| {
            format!(
                "kernels/manifest.toml: area `{}` names unknown project `{}`",
                area.name, area.project
            )
        })
        .collect()
}

/// The manifest and the project's `areas` must list the same areas.
fn declaration_problems(project: &KernelProject, areas: &[&AreaEntry]) -> Vec<String> {
    let listed: BTreeSet<&str> = areas.iter().map(|area| area.name.as_str()).collect();
    let declared: BTreeSet<&str> = project.build.areas.iter().map(|area| area.name()).collect();
    let name = project.build.name;
    let unlisted = declared.difference(&listed).map(|area| {
        format!("{name}: area `{area}` is declared in xtask but not in kernels/manifest.toml")
    });
    let undeclared = listed.difference(&declared).map(|area| {
        format!("{name}: area `{area}` is in kernels/manifest.toml but not declared in xtask")
    });
    unlisted.chain(undeclared).collect()
}

/// Every listed entry point is a `#[kernel]` in the area's source, and nothing else is.
fn source_problems(project: &KernelProject, root: &Path, areas: &[&AreaEntry]) -> Vec<String> {
    let src = root.join(project.build.kernel_crate).join("src");
    areas
        .iter()
        .flat_map(|area| {
            let path = src.join(format!("{}.rs", area.name));
            let mut kernels = BTreeSet::new();
            let mut files = vec![path];
            files.extend(rust_files(&src.join(&area.name)));
            for file in &files {
                if let Ok(text) = std::fs::read_to_string(file) {
                    kernels.extend(gate::kernel_functions(&text));
                }
            }
            let what = format!("the `{}` kernel source", area.name);
            gate::entry_differences(&what, &area.entry_points, &kernels)
        })
        .collect()
}

fn rust_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .flat_map(|path| {
            if path.is_dir() {
                rust_files(&path)
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                vec![path]
            } else {
                Vec::new()
            }
        })
        .collect()
}

/// cudakit-build's check over the built areas (narrowed by [`scope::narrow`], so source-only
/// areas neither fail it nor change its hashes), then the PTX entry points and the PTX lints of
/// each variant.
fn built_problems(
    project: &KernelProject,
    root: &Path,
    areas: &[&AreaEntry],
    built: &[&str],
    rebuild: bool,
    (stack, exact): (&mut ptx_lint::StackList, &exact::ExactList),
) -> Vec<String> {
    let built_areas: Vec<Area> = project
        .build
        .areas
        .iter()
        .copied()
        .filter(|area| built.contains(&area.name()))
        .collect();
    let mut problems = Vec::new();
    match scope::narrow(&project.build, root, built) {
        Ok(narrowed) => {
            if let Err(error) = narrowed.project.check(root, rebuild) {
                problems.push(format!("{}: {error:#}", project.build.name));
            }
        }
        Err(error) => problems.push(format!("{}: {error}", project.build.name)),
    }
    for area in &built_areas {
        let Some(entry) = areas.iter().find(|entry| entry.name == area.name()) else {
            continue;
        };
        for tier in area.tiers() {
            let dir = project.build.tier_crate.path.replace("{tier}", tier.name());
            let file = format!("{dir}/ptx/{}.{}.ptx", area.name(), tier.name());
            match std::fs::read_to_string(root.join(&file)) {
                Ok(ptx) => {
                    problems.extend(gate::entry_differences(
                        &file,
                        &entry.entry_points,
                        &gate::ptx_entries(&ptx),
                    ));
                    problems.extend(ptx_lint::problems(&file, &ptx));
                    problems.extend(ptx_lint::stack_problems(&file, &ptx, stack));
                    problems.extend(exact.problems(&file, &ptx));
                }
                Err(error) => problems.push(format!("{file}: {error}")),
            }
        }
    }
    problems
}

/// A project with a source-only area must have its kernel features off in every default build.
fn feature_problems(project: &KernelProject, packages: &BTreeMap<String, Package>) -> Vec<String> {
    gate::default_kernel_features(packages, project.host_crate, project.feature_prefix)
        .into_iter()
        .map(|why| {
            format!(
                "{}: {why}, but the project has a source-only area (kernels/manifest.toml); \
                 keep the kernel features off until `cargo xtask kernels build` has run",
                project.build.name
            )
        })
        .collect()
}

/// The feature tables and dependencies of the workspace at `root` (`cargo metadata --no-deps`,
/// which reads manifests only and needs no network).
fn workspace_packages(root: &Path) -> Result<BTreeMap<String, Package>, KernelsError> {
    let metadata = cargo_metadata::MetadataCommand::new()
        .manifest_path(root.join("Cargo.toml"))
        .no_deps()
        .exec()
        .map_err(|error| KernelsError::Metadata(error.to_string()))?;
    Ok(metadata
        .packages
        .into_iter()
        .map(|package| {
            let deps = package
                .dependencies
                .into_iter()
                .map(|dep| Dep {
                    alias: dep.rename.clone().unwrap_or_else(|| dep.name.clone()),
                    package: dep.name,
                    features: dep.features,
                    default: dep.uses_default_features,
                    optional: dep.optional,
                })
                .collect();
            let features = package.features.into_iter().collect();
            (package.name.to_string(), Package { features, deps })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{FrameCheck, built_problems, check};
    use crate::kernels::exact::ExactList;
    use crate::kernels::manifest::{AreaEntry, State};
    use crate::kernels::projects::{KernelProject, NN, TWO_AREAS};
    use crate::kernels::ptx_lint::StackList;

    fn write(root: &Path, relative: &str, text: &str) {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn a_built_module_with_unlisted_stack_memory_is_a_problem() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "crates/gpu_test_ptx_sm75/ptx/tone.sm75.ptx",
            ".visible .entry tone(\n)\n{\n\t.local .align 8 .b8 \t__local_depot0[16];\n}\n",
        );
        let tone = AreaEntry {
            project: TWO_AREAS.build.name.to_owned(),
            name: "tone".to_owned(),
            state: State::Built,
            entry_points: vec!["tone".to_owned()],
        };
        let (mut stack, _) = StackList::read(dir.path());
        let (exact, _) = ExactList::read(dir.path());
        // The fixture has no kernel crate, so cudakit-build's own check reports too.
        let found = built_problems(
            &TWO_AREAS,
            dir.path(),
            &[&tone],
            &["tone"],
            false,
            (&mut stack, &exact),
        );
        assert!(
            found
                .iter()
                .any(|p| p.contains("`tone` keeps stack memory")),
            "{found:?}"
        );
    }

    #[test]
    fn a_leftover_row_fails_only_a_check_that_read_every_project() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[workspace]\nresolver = \"3\"\nmembers = [\"a\"]\n",
        );
        write(
            root,
            "a/Cargo.toml",
            "[package]\nname = \"a\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
        );
        write(root, "a/src/lib.rs", "");
        write(root, "kernels/manifest.toml", "");
        write(
            root,
            "xtask/src/kernels/stack_allowed.toml",
            "[[allow]]\nfile = \"gone.ptx\"\nentry = \"gone\"\nreason = \"was a table\"\n",
        );
        // Both checks fail (the fixture has no tolerance file); only one judges the rows.
        let failure = |projects: &[&KernelProject]| {
            check(projects, root, false, FrameCheck::Skip)
                .unwrap_err()
                .to_string()
        };
        assert!(failure(&[&NN]).contains("delete the row"));
        assert!(!failure(&[]).contains("delete the row"));
    }
}
