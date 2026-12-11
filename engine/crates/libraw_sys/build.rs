//! Compiles the unmodified LibRaw 0.22.3 source under `LibRaw/` into a static library.
//!
//! The source list is every `LibRaw/src/**/*.cpp` except the `*_ph.cpp` placeholders, which is the
//! `lib_libraw_a_SOURCES` list of LibRaw's own `Makefile.am`. Defines, from plan 08 section 4.1:
//!
//! - `LIBRAW_NODLL`: a static library, no export decoration;
//! - `USE_X3FTOOLS`: the Sigma X3F decoder LibRaw ships;
//! - `USE_6BY9RPI`: the Raspberry Pi 6by9 raw JPEG envelope.
//!
//! Left off on purpose: `USE_ZLIB` (the lock has no `libz-sys`, so a deflate-compressed DNG is
//! refused), `USE_JPEG` (a lossy DNG is refused rather than link a second libjpeg beside
//! `turbojpeg-sys`'s), `USE_DNGSDK`, `USE_GPRSDK`, OpenMP and `LIBRAW_NOTHREADS` (the library stays
//! reentrant: one `libraw_data_t` per decode).
//!
//! Modelled on the `rsraw-sys` crate's build script (MIT, <https://crates.io/crates/rsraw-sys>).
//! `cc` reference: <https://docs.rs/cc/1.13.0/cc/struct.Build.html>.

use std::path::{Path, PathBuf};
use std::{fs, io};

const DEFINES: &[&str] = &["LIBRAW_NODLL", "USE_X3FTOOLS", "USE_6BY9RPI"];

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("LibRaw");
    let mut sources = Vec::new();
    collect(&root.join("src"), &mut sources).expect("LibRaw/src is readable");
    sources.sort();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++14")
        .include(&root)
        .flag_if_supported("-pthread")
        // LibRaw's own Makefile.am builds with `-w`: the third-party source is not ours to warn about.
        .warnings(false)
        .extra_warnings(false);
    for define in DEFINES {
        build.define(define, None);
    }
    build.files(&sources).compile("raw");

    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=LibRaw");
}

/// Every `*.cpp` under `dir` that is not a `*_ph.cpp` placeholder.
fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "cpp")
            && !path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with("_ph.cpp"))
        {
            out.push(path);
        }
    }
    Ok(())
}
