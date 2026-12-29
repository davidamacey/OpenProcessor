//! `cargo xtask kernels build|build-cubins|frame-cubins|embeds|check`: the engine's kernel toolchain.
//!
//! The machinery is cudakit-build's (<https://docs.rs/cudakit-build/0.3.0>): it builds each
//! area of a cuda-oxide kernel crate to PTX with the pinned cuda-oxide rev and toolchain, pins
//! cubins with the pinned ptxas, writes per-area manifests binding sources, PTX and cubins by
//! hash, generates the `gpu_kernels_ptx_<tier>` crates, and checks all of it without a GPU. This module
//! declares the projects (`projects.rs`) and adds what cudakit-build has no notion of:
//!
//! - an area's state in `kernels/manifest.toml`: lanes commit source only and the coordinator
//!   builds in the pinned image, so an area is `source-only` until its first build;
//! - the generated embed module (`embeds.rs`), so a build changes no hand-written code;
//! - a project whose built and source-only areas coexist (`scope.rs`): cudakit-build sees only
//!   the built areas, with each area's source hash independent of the others' state;
//! - the gate: a project with a source-only area must not have its kernel features on in any
//!   default build, and every entry point the manifest lists must be a `#[kernel]` in
//!   the source and an `.entry` in every built PTX variant.
//! - lints over the built PTX (`ptx_lint.rs`), and exact arithmetic in the kernels
//!   `exact_entries.toml` lists (`exact.rs`).
//!
//! The frame engine's CUDA C kernels are a second project (`frame/`): `frame-cubins` compiles them
//! offline with the pinned NVRTC into the committed cubins of `crates/frame_engine_cubins`, and
//! `embeds` and `check` cover it with the cuda-oxide projects.
//!
//! `build`, `build-cubins` and `frame-cubins` need the builder image; `embeds` and `check` run
//! anywhere (`check --rebuild` needs the image).
//!
//! Source: `engine/xtask/src/kernels/mod.rs` of the sibling transcription project (`release/v0.8.0`,
//! commit `748d2d78e`); one project, and the tolerance check.

mod check;
pub(crate) mod embeds;
mod exact;
mod frame;
pub(crate) mod gate;
pub(crate) mod manifest;
pub(crate) mod projects;
mod ptx_lint;
mod scope;
mod tolerances;

use std::path::{Path, PathBuf};

pub(crate) use check::{FrameCheck, check};

use projects::KernelProject;

/// Usage of the `kernels` task.
pub(crate) const USAGE: &str = "  kernels build [--project P] [--root DIR] [AREA...]\n\
  \x20     build PTX and cubins in the pinned builder image, then embeds and check\n\
  kernels build-cubins [--project P] [--root DIR] [AREA...]\n\
  \x20     rebuild cubins from the committed PTX (pinned ptxas only)\n\
  kernels embeds [--project P] [--root DIR]   regenerate the embed modules\n\
  kernels check [--project P] [--root DIR] [--rebuild]\n\
  \x20     verify artifacts, manifests, embeds and the feature gate (no GPU)";

/// What can go wrong in a kernels task.
#[derive(Debug, thiserror::Error)]
pub(crate) enum KernelsError {
    /// A file could not be read or written.
    #[error("cannot access {path}: {source}")]
    Io {
        /// The file involved.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// `kernels/manifest.toml` is malformed or disagrees with the project declarations.
    #[error("{0}")]
    Manifest(String),
    /// cudakit-build failed (its report, with causes).
    #[error("cudakit-build: {0}")]
    Toolchain(String),
    /// `cargo metadata` failed.
    #[error("cargo metadata: {0}")]
    Metadata(String),
    /// `check` found problems; each line names one.
    #[error("kernel checks failed:\n  {}", .0.join("\n  "))]
    Check(Vec<String>),
}

/// A parsed `kernels` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Command {
    /// What to do.
    pub action: Action,
    /// Only this project (default: every project).
    pub project: Option<String>,
    /// The engine workspace root (default: the real one); tests point it at a fixture.
    pub root: Option<PathBuf>,
}

/// The `kernels` subcommands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Action {
    /// PTX and cubins for these areas (all when empty).
    Build(Vec<String>),
    /// Cubins from committed PTX for these areas (all when empty).
    BuildCubins(Vec<String>),
    /// The frame engine's CUDA C kernels, compiled by NVRTC into cubins.
    FrameCubins,
    /// Rewrite the embed modules from the manifest.
    Embeds,
    /// Verify everything; `rebuild` also rebuilds cubins byte for byte.
    Check {
        /// Rebuild cubins with the pinned ptxas and compare bytes.
        rebuild: bool,
    },
}

/// Parses the arguments after `kernels`.
///
/// # Errors
///
/// A message naming the argument that is not understood.
pub(crate) fn parse(args: &[&str]) -> Result<Command, String> {
    let (action, rest) = match args.split_first() {
        Some((&"build", rest)) => ("build", rest),
        Some((&"build-cubins", rest)) => ("build-cubins", rest),
        Some((&"frame-cubins", rest)) => ("frame-cubins", rest),
        Some((&"embeds", rest)) => ("embeds", rest),
        Some((&"check", rest)) => ("check", rest),
        _ => {
            return Err(
                "kernels needs build, build-cubins, frame-cubins, embeds or check".to_owned(),
            );
        }
    };
    let mut project = None;
    let mut root = None;
    let mut rebuild = false;
    let mut areas = Vec::new();
    let mut rest = rest.iter();
    while let Some(arg) = rest.next() {
        match *arg {
            "--project" => {
                project = Some(rest.next().ok_or("--project needs a value")?.to_string());
            }
            "--root" => root = Some(PathBuf::from(rest.next().ok_or("--root needs a value")?)),
            "--rebuild" if action == "check" => rebuild = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag}")),
            area if action.starts_with("build") => areas.push(area.to_owned()),
            other => return Err(format!("unexpected argument {other}")),
        }
    }
    let action = match action {
        "build" => Action::Build(areas),
        "build-cubins" => Action::BuildCubins(areas),
        "frame-cubins" => Action::FrameCubins,
        "embeds" => Action::Embeds,
        _ => Action::Check { rebuild },
    };
    Ok(Command {
        action,
        project,
        root,
    })
}

/// Runs a parsed command against `default_root` unless the command names a root.
///
/// # Errors
///
/// Any [`KernelsError`] of the action.
pub(crate) fn run(command: &Command, default_root: &Path) -> Result<(), KernelsError> {
    let root = command.root.as_deref().unwrap_or(default_root);
    let frame_named = command.project.as_deref() == Some(frame::PROJECT);
    let selected: Vec<&KernelProject> =
        match &command.project {
            Some(_) if frame_named => Vec::new(),
            Some(name) => vec![projects::find(name).ok_or_else(|| {
                KernelsError::Manifest(format!("no kernel project named `{name}`"))
            })?],
            None => projects::PROJECTS.iter().collect(),
        };
    let with_frame = frame_named || command.project.is_none();
    if command.action == Action::FrameCubins {
        if !with_frame {
            return Err(KernelsError::Manifest(format!(
                "frame-cubins builds the `{}` project only",
                frame::PROJECT
            )));
        }
        frame::build(root, &frame::Nvrtc)?;
        return check(&[], root, false, FrameCheck::Check);
    }
    for project in &selected {
        match &command.action {
            Action::Build(areas) => build(project, root, areas, false)?,
            Action::BuildCubins(areas) => build(project, root, areas, true)?,
            Action::Embeds => write_embeds(project, root)?,
            Action::Check { .. } | Action::FrameCubins => {}
        }
    }
    if with_frame && command.action == Action::Embeds {
        frame::embeds(root)?;
    }
    match command.action {
        Action::Embeds | Action::FrameCubins => Ok(()),
        Action::Check { rebuild } => {
            let frame_check = match (with_frame, rebuild) {
                (false, _) => FrameCheck::Skip,
                (true, false) => FrameCheck::Check,
                (true, true) => FrameCheck::Rebuild(&frame::Nvrtc),
            };
            check(&selected, root, rebuild, frame_check)
        }
        // A build ends with the full check, so a bad artifact never looks finished.
        Action::Build(_) | Action::BuildCubins(_) => {
            check(&selected, root, false, FrameCheck::Skip)
        }
    }
}

/// Builds `areas` (all when empty), marks them built, regenerates the embed module.
///
/// The build runs on the project narrowed to the areas that have artifacts once it is done
/// (those already built plus `areas`), so the tier crates embed only files that exist and every
/// source hash is the one `check` recomputes ([`scope::narrow`]).
fn build(
    project: &KernelProject,
    root: &Path,
    areas: &[String],
    cubins_only: bool,
) -> Result<(), KernelsError> {
    let manifest = manifest::Manifest::read(root)?;
    let names: Vec<&str> = if areas.is_empty() {
        project.build.areas.iter().map(|area| area.name()).collect()
    } else {
        areas.iter().map(String::as_str).collect()
    };
    let mut with_artifacts: Vec<&str> = manifest
        .areas_of(project.build.name)
        .filter(|area| area.state == manifest::State::Built)
        .map(|area| area.name.as_str())
        .collect();
    with_artifacts.extend(&names);
    let narrowed = scope::narrow(&project.build, root, &with_artifacts)?;
    let built = if cubins_only {
        narrowed.project.build_cubins(root, areas)
    } else {
        narrowed.project.build(root, areas)
    };
    built.map_err(|error| KernelsError::Toolchain(format!("{error:#}")))?;
    manifest::mark_built(root, project.build.name, &names)?;
    write_embeds(project, root)
}

/// Rewrites the project's embed module from the manifest.
fn write_embeds(project: &KernelProject, root: &Path) -> Result<(), KernelsError> {
    let manifest = manifest::Manifest::read(root)?;
    let built: Vec<&str> = manifest
        .areas_of(project.build.name)
        .filter(|area| area.state == manifest::State::Built)
        .map(|area| area.name.as_str())
        .collect();
    write(
        &root.join(project.build.host_kernels),
        &embeds::render(project, &built),
    )
}

/// Reads a UTF-8 file.
fn read(path: &Path) -> Result<String, KernelsError> {
    std::fs::read_to_string(path).map_err(|source| KernelsError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Writes a file, creating its directory.
fn write(path: &Path, text: &str) -> Result<(), KernelsError> {
    let io = |source| KernelsError::Io {
        path: path.to_owned(),
        source,
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    std::fs::write(path, text).map_err(io)
}

#[cfg(test)]
mod tests {
    use super::{Action, parse};

    #[test]
    fn subcommands_and_flags_parse() {
        let command = parse(&["build", "--project", "op-nn", "ncopy"]).unwrap();
        assert_eq!(command.action, Action::Build(vec!["ncopy".to_owned()]));
        assert_eq!(command.project.as_deref(), Some("op-nn"));
        let command = parse(&["check", "--rebuild", "--root", "/x"]).unwrap();
        assert_eq!(command.action, Action::Check { rebuild: true });
        assert!(parse(&["check", "ncopy"]).is_err());
        assert!(parse(&["embeds", "--rebuild"]).is_err());
        assert!(parse(&[]).is_err());
    }
}
