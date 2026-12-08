//! `kernels frame-cubins` and the frame part of `kernels check`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::manifest::{Hashes, Manifest, State, render, sha256};
use super::{
    ARCHES, CRATE_DIR, Compiler, MANIFEST, NVRTC_VERSION, PROGRAMS, SOURCE_DIR, cubin_path,
    options, render_embed,
};
use crate::kernels::{KernelsError, read, write};

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> KernelsError + '_ {
    |source| KernelsError::Io {
        path: path.to_owned(),
        source,
    }
}

/// Refuses a compiler that is not the pinned NVRTC build: its cubins would not be the ones the
/// engine used to compile at start.
fn require_version(compiler: &dyn Compiler) -> Result<(), KernelsError> {
    let version = compiler.version().map_err(KernelsError::Toolchain)?;
    if version == NVRTC_VERSION {
        Ok(())
    } else {
        Err(KernelsError::Toolchain(format!(
            "NVRTC {}.{} is loaded but the frame cubins are built with NVRTC {}.{}; run the build \
             in the kernel builder image (docker/kernel-builder/run.sh), which puts the pinned \
             wheel's libnvrtc first on LD_LIBRARY_PATH",
            version.0, version.1, NVRTC_VERSION.0, NVRTC_VERSION.1
        )))
    }
}

/// The text of every kernel file, in [`PROGRAMS`] order.
fn read_sources(root: &Path) -> Result<Vec<(&'static str, String)>, KernelsError> {
    PROGRAMS
        .iter()
        .map(|name| {
            read(&root.join(SOURCE_DIR).join(format!("{name}.cu"))).map(|text| (*name, text))
        })
        .collect()
}

/// One compiled cubin: the program, the architecture and the bytes.
type Image = (&'static str, u32, Vec<u8>);

/// Compiles every program for every architecture; nothing is written unless all compile.
fn compile_all(
    compiler: &dyn Compiler,
    sources: &[(&'static str, String)],
) -> Result<Vec<Image>, KernelsError> {
    let mut images = Vec::new();
    for (name, source) in sources {
        for arch in ARCHES {
            let cubin = compiler
                .compile(&format!("{name}.cu"), source, &options(arch))
                .map_err(|log| {
                    KernelsError::Toolchain(format!("{name}.cu for sm_{arch}: {log}"))
                })?;
            if cubin.is_empty() {
                return Err(KernelsError::Toolchain(format!(
                    "{name}.cu for sm_{arch}: NVRTC returned an empty cubin"
                )));
            }
            images.push((*name, arch, cubin));
        }
    }
    Ok(images)
}

/// Compiles the seven kernel files for every architecture and writes the cubins, the manifest and
/// the embed crate's `src/lib.rs`.
///
/// # Errors
///
/// [`KernelsError::Toolchain`] when NVRTC is not the pinned build or refuses a file;
/// [`KernelsError::Io`] when a file cannot be read or written.
pub(crate) fn build(root: &Path, compiler: &dyn Compiler) -> Result<(), KernelsError> {
    require_version(compiler)?;
    let sources = read_sources(root)?;
    let images = compile_all(compiler, &sources)?;
    let cubins = root.join(CRATE_DIR).join("cubins");
    if cubins.exists() {
        std::fs::remove_dir_all(&cubins).map_err(io(&cubins))?;
    }
    for (name, arch, bytes) in &images {
        let path = root.join(CRATE_DIR).join(cubin_path(name, *arch));
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(io(dir))?;
        }
        std::fs::write(&path, bytes).map_err(io(&path))?;
    }
    let programs = sources
        .iter()
        .map(|(name, source)| Hashes {
            name: (*name).to_owned(),
            source: sha256(source.as_bytes()),
            cubins: images
                .iter()
                .filter(|(program, ..)| program == name)
                .map(|(_, arch, bytes)| (*arch, sha256(bytes)))
                .collect(),
        })
        .collect();
    write(&root.join(MANIFEST), &render(&State::Built(programs)))?;
    write_embed(root, true)
}

/// Rewrites the embed crate's `src/lib.rs` for the manifest's state.
///
/// # Errors
///
/// [`KernelsError::Manifest`] or [`KernelsError::Io`] when the manifest cannot be read or the
/// file written.
pub(crate) fn embeds(root: &Path) -> Result<(), KernelsError> {
    let manifest = Manifest::parse(&read(&root.join(MANIFEST))?)?;
    write_embed(root, matches!(manifest.state, State::Built(_)))
}

fn write_embed(root: &Path, built: bool) -> Result<(), KernelsError> {
    write(
        &root.join(CRATE_DIR).join("src/lib.rs"),
        &render_embed(built),
    )
}

/// Every problem of the frame cubins under `root`; with a `rebuild` compiler, every cubin is also
/// recompiled and compared byte for byte.
///
/// # Errors
///
/// [`KernelsError::Io`] when a file that must exist for the check to run cannot be read.
pub(crate) fn check(
    root: &Path,
    rebuild: Option<&dyn Compiler>,
) -> Result<Vec<String>, KernelsError> {
    let manifest = match std::fs::read_to_string(root.join(MANIFEST)) {
        Ok(text) => match Manifest::parse(&text) {
            Ok(manifest) => manifest,
            Err(error) => return Ok(vec![error.to_string()]),
        },
        Err(error) => return Ok(vec![format!("{MANIFEST}: cannot read: {error}")]),
    };
    let mut problems = header_problems(&manifest);
    problems.extend(source_problems(root));
    let built = matches!(manifest.state, State::Built(_));
    let on_disk = cubin_files(root);
    if let State::Built(programs) = &manifest.state {
        problems.extend(built_problems(root, programs, &on_disk));
        if let Some(compiler) = rebuild {
            problems.extend(rebuild_problems(root, compiler)?);
        }
    } else if !on_disk.is_empty() {
        problems.push(format!(
            "{MANIFEST} is source-only but {CRATE_DIR}/cubins/ holds {} file(s)",
            on_disk.len()
        ));
    }
    let lib = root.join(CRATE_DIR).join("src/lib.rs");
    if std::fs::read_to_string(&lib).ok() != Some(render_embed(built)) {
        problems.push(format!(
            "{CRATE_DIR}/src/lib.rs is missing or stale; run `cargo xtask kernels embeds`"
        ));
    }
    Ok(problems)
}

fn header_problems(manifest: &Manifest) -> Vec<String> {
    let mut problems = Vec::new();
    let nvrtc = format!("{}.{}", NVRTC_VERSION.0, NVRTC_VERSION.1);
    if manifest.nvrtc != nvrtc {
        problems.push(format!(
            "{MANIFEST}: nvrtc is {} but the xtask pins {nvrtc}",
            manifest.nvrtc
        ));
    }
    if manifest.options != super::OPTIONS {
        problems.push(format!(
            "{MANIFEST}: options {:?} are not the xtask's {:?}",
            manifest.options,
            super::OPTIONS
        ));
    }
    if manifest.arches != ARCHES {
        problems.push(format!(
            "{MANIFEST}: arches {:?} are not the xtask's {ARCHES:?}",
            manifest.arches
        ));
    }
    problems
}

/// The kernel files of the source directory must be exactly [`PROGRAMS`].
fn source_problems(root: &Path) -> Vec<String> {
    let dir = root.join(SOURCE_DIR);
    let found: BTreeSet<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(".cu").map(str::to_owned))
        .collect();
    let declared: BTreeSet<String> = PROGRAMS.iter().map(|name| (*name).to_owned()).collect();
    let mut problems: Vec<String> = declared
        .difference(&found)
        .map(|name| format!("{SOURCE_DIR}/{name}.cu is declared (frame/mod.rs) but missing"))
        .collect();
    problems.extend(found.difference(&declared).map(|name| {
        format!("{SOURCE_DIR}/{name}.cu is not declared in PROGRAMS (frame/mod.rs); add it")
    }));
    problems
}

/// Every file under the embed crate's `cubins/`, relative to the crate.
fn cubin_files(root: &Path) -> BTreeSet<String> {
    let base = root.join(CRATE_DIR);
    let mut found = BTreeSet::new();
    let mut pending: Vec<PathBuf> = vec![base.join("cubins")];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if let Ok(relative) = path.strip_prefix(&base) {
                found.insert(relative.to_string_lossy().into_owned());
            }
        }
    }
    found
}

fn built_problems(root: &Path, programs: &[Hashes], on_disk: &BTreeSet<String>) -> Vec<String> {
    let mut problems = Vec::new();
    let names: Vec<&str> = programs.iter().map(|p| p.name.as_str()).collect();
    if names != PROGRAMS {
        problems.push(format!(
            "{MANIFEST}: programs {names:?} are not the xtask's {PROGRAMS:?}"
        ));
    }
    let mut expected = BTreeSet::new();
    for program in programs {
        let source = std::fs::read(root.join(SOURCE_DIR).join(format!("{}.cu", program.name)));
        if source.map(|bytes| sha256(&bytes)).ok().as_deref() != Some(program.source.as_str()) {
            problems.push(format!(
                "{SOURCE_DIR}/{}.cu changed since its cubins were built; run `cargo xtask kernels \
                 frame-cubins` in the builder image",
                program.name
            ));
        }
        for (arch, hash) in &program.cubins {
            let relative = cubin_path(&program.name, *arch);
            let bytes = std::fs::read(root.join(CRATE_DIR).join(&relative));
            if bytes.map(|bytes| sha256(&bytes)).ok().as_deref() != Some(hash.as_str()) {
                problems.push(format!(
                    "{CRATE_DIR}/{relative} is missing or edited by hand (its hash is not the \
                     manifest's)"
                ));
            }
            expected.insert(relative);
        }
    }
    problems.extend(
        on_disk
            .difference(&expected)
            .map(|extra| format!("{CRATE_DIR}/{extra} is not in {MANIFEST}; remove it or rebuild")),
    );
    problems
}

/// Recompiles every cubin and compares it with the committed bytes.
fn rebuild_problems(root: &Path, compiler: &dyn Compiler) -> Result<Vec<String>, KernelsError> {
    require_version(compiler)?;
    let images = compile_all(compiler, &read_sources(root)?)?;
    Ok(images
        .into_iter()
        .filter_map(|(name, arch, bytes)| {
            let relative = cubin_path(name, arch);
            (std::fs::read(root.join(CRATE_DIR).join(&relative)).ok() != Some(bytes))
                .then(|| format!("{CRATE_DIR}/{relative} differs from a rebuild with NVRTC"))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::Path;

    use super::super::manifest::{State, render};
    use super::super::{ARCHES, CRATE_DIR, Compiler, MANIFEST, PROGRAMS, SOURCE_DIR};
    use super::{build, check, render_embed};
    use crate::kernels::KernelsError;

    /// Stands in for NVRTC: the "cubin" is the program, its options and its source, so a change of
    /// any of them changes the bytes, and every call is recorded.
    struct Fake {
        version: (i32, i32),
        fail_on: Option<&'static str>,
        calls: RefCell<Vec<(String, Vec<String>)>>,
        tag: &'static str,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                version: (13, 2),
                fail_on: None,
                calls: RefCell::new(Vec::new()),
                tag: "",
            }
        }
    }

    impl Compiler for Fake {
        fn version(&self) -> Result<(i32, i32), String> {
            Ok(self.version)
        }

        fn compile(&self, name: &str, source: &str, options: &[String]) -> Result<Vec<u8>, String> {
            self.calls
                .borrow_mut()
                .push((name.to_owned(), options.to_vec()));
            if self.fail_on == Some(name) {
                return Err("error: expected a \";\"".to_owned());
            }
            Ok(format!("{}|{name}|{}|{source}", self.tag, options.join(" ")).into_bytes())
        }
    }

    /// A root with the seven kernel files and the source-only state.
    fn root() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let sources = dir.path().join(SOURCE_DIR);
        std::fs::create_dir_all(&sources).unwrap();
        for program in PROGRAMS {
            std::fs::write(
                sources.join(format!("{program}.cu")),
                format!("// {program}\n"),
            )
            .unwrap();
        }
        std::fs::create_dir_all(dir.path().join("kernels")).unwrap();
        std::fs::write(dir.path().join(MANIFEST), render(&State::SourceOnly)).unwrap();
        let lib = dir.path().join(CRATE_DIR).join("src/lib.rs");
        std::fs::create_dir_all(lib.parent().unwrap()).unwrap();
        std::fs::write(lib, render_embed(false)).unwrap();
        dir
    }

    fn problems(root: &Path, rebuild: Option<&dyn Compiler>) -> Vec<String> {
        check(root, rebuild).unwrap()
    }

    fn built() -> (tempfile::TempDir, Fake) {
        let dir = root();
        let fake = Fake::new();
        build(dir.path(), &fake).unwrap();
        (dir, fake)
    }

    #[test]
    fn a_source_only_tree_passes() {
        let dir = root();
        assert_eq!(problems(dir.path(), None), Vec::<String>::new());
    }

    #[test]
    fn a_compiler_of_another_nvrtc_version_is_refused_and_writes_nothing() {
        let dir = root();
        let fake = Fake {
            version: (13, 0),
            ..Fake::new()
        };
        let error = build(dir.path(), &fake).unwrap_err().to_string();
        assert!(
            error.contains("NVRTC 13.0") && error.contains("13.2"),
            "{error}"
        );
        assert!(fake.calls.borrow().is_empty());
        assert!(!dir.path().join(CRATE_DIR).join("cubins").exists());
        assert_eq!(
            std::fs::read_to_string(dir.path().join(MANIFEST)).unwrap(),
            render(&State::SourceOnly)
        );
    }

    #[test]
    fn build_compiles_every_program_for_every_arch_with_the_cupy_options() {
        let (dir, fake) = built();
        let calls = fake.calls.borrow();
        assert_eq!(calls.len(), PROGRAMS.len() * ARCHES.len());
        assert!(calls.contains(&(
            "prep.cu".to_owned(),
            vec![
                "-ftz=true".to_owned(),
                "-arch=sm_86".to_owned(),
                "--device-as-default-execution-space".to_owned()
            ]
        )));
        let cubin = std::fs::read(
            dir.path()
                .join(CRATE_DIR)
                .join("cubins/sm_120/faces_warp.cubin"),
        )
        .unwrap();
        assert!(String::from_utf8(cubin).unwrap().contains("-arch=sm_120"));
        // The two cards the run-time compile served beyond the op-nn list: GB10 and B200.
        for arch in [100, 121] {
            let path = dir
                .path()
                .join(CRATE_DIR)
                .join(format!("cubins/sm_{arch}/prep.cubin"));
            let cubin = String::from_utf8(std::fs::read(path).unwrap()).unwrap();
            assert!(cubin.contains(&format!("-arch=sm_{arch}")), "{cubin}");
        }
        assert_eq!(problems(dir.path(), None), Vec::<String>::new());
        let lib = std::fs::read_to_string(dir.path().join(CRATE_DIR).join("src/lib.rs")).unwrap();
        assert_eq!(lib, render_embed(true));
    }

    #[test]
    fn a_compile_failure_names_the_file_and_arch_and_leaves_the_tree_as_it_was() {
        let dir = root();
        let fake = Fake {
            fail_on: Some("orient.cu"),
            ..Fake::new()
        };
        let error = build(dir.path(), &fake).unwrap_err();
        assert!(matches!(error, KernelsError::Toolchain(_)), "{error}");
        let text = error.to_string();
        assert!(
            text.contains("orient.cu for sm_75") && text.contains("expected"),
            "{text}"
        );
        assert!(!dir.path().join(CRATE_DIR).join("cubins").exists());
    }

    #[test]
    fn an_edited_cubin_an_edited_source_and_a_stray_file_each_fail_the_check() {
        let (dir, _) = built();
        let cubin = dir.path().join(CRATE_DIR).join("cubins/sm_86/prep.cubin");
        std::fs::write(&cubin, b"hand edit").unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found
                .iter()
                .any(|p| p.contains("sm_86/prep.cubin") && p.contains("edited")),
            "{found:?}"
        );

        let (dir, _) = built();
        std::fs::write(dir.path().join(SOURCE_DIR).join("prep.cu"), "// changed\n").unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found.iter().any(|p| p.contains("prep.cu changed since")),
            "{found:?}"
        );

        let (dir, _) = built();
        std::fs::write(
            dir.path().join(CRATE_DIR).join("cubins/sm_86/extra.cubin"),
            b"x",
        )
        .unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found
                .iter()
                .any(|p| p.contains("extra.cubin") && p.contains("not in")),
            "{found:?}"
        );
    }

    #[test]
    fn a_kernel_file_nobody_declared_and_a_missing_one_fail_the_check() {
        let dir = root();
        std::fs::write(dir.path().join(SOURCE_DIR).join("new.cu"), "// new\n").unwrap();
        std::fs::remove_file(dir.path().join(SOURCE_DIR).join("signals.cu")).unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found.iter().any(|p| p.contains("new.cu is not declared")),
            "{found:?}"
        );
        assert!(
            found.iter().any(|p| p.contains("signals.cu is declared")),
            "{found:?}"
        );
    }

    #[test]
    fn a_stale_embed_crate_and_a_source_only_tree_with_cubins_fail_the_check() {
        let (dir, _) = built();
        std::fs::write(
            dir.path().join(CRATE_DIR).join("src/lib.rs"),
            render_embed(false),
        )
        .unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found
                .iter()
                .any(|p| p.contains("lib.rs is missing or stale")),
            "{found:?}"
        );

        let dir = root();
        let stray = dir.path().join(CRATE_DIR).join("cubins/sm_86");
        std::fs::create_dir_all(&stray).unwrap();
        std::fs::write(stray.join("prep.cubin"), b"x").unwrap();
        let found = problems(dir.path(), None);
        assert!(
            found.iter().any(|p| p.contains("source-only but")),
            "{found:?}"
        );
    }

    #[test]
    fn rebuild_compares_every_cubin_byte_for_byte() {
        let (dir, fake) = built();
        assert_eq!(problems(dir.path(), Some(&fake)), Vec::<String>::new());
        let other = Fake {
            tag: "another NVRTC build",
            ..Fake::new()
        };
        let found = problems(dir.path(), Some(&other));
        assert_eq!(found.len(), PROGRAMS.len() * ARCHES.len(), "{found:?}");
        assert!(found[0].contains("differs from a rebuild"), "{found:?}");
    }
}
