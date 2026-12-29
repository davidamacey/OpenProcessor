//! `cargo xtask kernels` end to end on a fixture tree, with stand-ins for the two tools the
//! builder image provides (`tests/common`). Everything else is the real thing: the real `op-nn`
//! project declaration, cudakit-build's build and check, the manifests, the generated embed module,
//! the tolerance rows and the feature gate. No GPU, CUDA toolkit or nightly is involved.
//!
//! Source: `engine/xtask/tests/kernels_check.rs` and `kernels_mixed.rs` of the sibling
//! transcription project (`release/v0.8.0`, commit `748d2d78e`), on this repository's project.

#![cfg(unix)]

mod common;

use std::fmt::Write;
use std::process::Output;

use common::{Fixture, kernel_source, stderr};

/// The areas of the real project besides `ncopy`, which the tests build: each stays source-only
/// with one entry point, because the check requires the manifest to list every declared area.
const OTHER_AREAS: [(&str, &str); 14] = [
    ("elementwise", "elementwise_relu_f16"),
    ("gelu", "gelu_erf_f16"),
    ("norm", "norm_layernorm_f16"),
    ("conv", "conv_nhwc_f32"),
    ("yolo", "yolo_maxpool5_f32"),
    ("attn", "attn_rope_f16"),
    ("obb", "obb_decode_f32"),
    ("clip", "clip_scale_f32"),
    ("convmma", "convmma_f16_t64x128"),
    ("track", "track_peak_f32"),
    ("anchor", "anchor_decode_f32"),
    ("vprep", "vprep_nv12_rgb_u8"),
    ("ocr16", "ocr16_window_f16"),
    ("vit16", "vit16_attn_h64_f16"),
];

fn manifest() -> String {
    let mut text = String::new();
    for (name, entry) in [("ncopy", "ncopy_u32")].into_iter().chain(OTHER_AREAS) {
        let _ = write!(
            text,
            "[[area]]\nproject = \"op-nn\"\nname = \"{name}\"\nstate = \"source-only\"\nentry_points = [\"{entry}\"]\n\n"
        );
    }
    text
}

fn tolerances() -> String {
    let mut text = String::from("[classes.exact]\nmax_abs = 0.0\n\n");
    for entry in ["ncopy_u32"]
        .into_iter()
        .chain(OTHER_AREAS.map(|(_, entry)| entry))
    {
        let _ = write!(text, "[kernels.{entry}]\nclass = \"exact\"\n\n");
    }
    text
}

const ENTRIES: &[&str] = &["ncopy_u32"];
const KERNEL_SOURCE: &str = "kernels/op-nn-kernels/src/ncopy.rs";
const EMBEDDED: &str = "crates/gpu_nn/src/kernels/embedded.rs";
const PTX: &str = "crates/gpu_kernels_ptx_sm75/ptx/ncopy.sm75.ptx";

/// A source-only `ncopy` area; the host's default features are `host_default`.
fn engine(host_default: &[&str]) -> Fixture {
    let fixture = Fixture::new("op_nn_kernels.ptx");
    let default = host_default
        .iter()
        .map(|feature| format!("\"{feature}\""))
        .collect::<Vec<_>>()
        .join(", ");
    fixture.write(
        "Cargo.toml",
        "[workspace]\nresolver = \"3\"\nmembers = [\"crates/gpu_nn\", \"crates/frame_engine\"]\n",
    );
    fixture.write(
        "crates/gpu_nn/Cargo.toml",
        &format!("[package]\nname = \"gpu_nn\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[features]\ndefault = [{default}]\nkernels = [\"kernels-sm75\", \"kernels-sm80\", \"kernels-sm120\"]\nkernels-sm75 = []\nkernels-sm80 = [\"kernels-sm75\"]\nkernels-sm120 = [\"kernels-sm80\"]\n"),
    );
    fixture.write("crates/gpu_nn/src/lib.rs", "");
    fixture.write(
        "crates/frame_engine/Cargo.toml",
        "[package]\nname = \"frame_engine\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[dependencies]\ngpu_nn = { path = \"../gpu_nn\" }\n\n[features]\nkernels = [\"gpu_nn/kernels\"]\n",
    );
    fixture.write("crates/frame_engine/src/lib.rs", "");
    fixture.write("kernels/manifest.toml", &manifest());
    fixture.write("kernels/tolerances.toml", &tolerances());
    // The check refuses to run without the list of exact kernels.
    fixture.write(
        "xtask/src/kernels/exact_entries.toml",
        "[[entry]]\nname = \"ncopy_u32\"\nreason = \"a copy\"\n",
    );
    fixture.write(
        "kernels/op-nn-kernels/Cargo.toml",
        "[package]\nname = \"op-nn-kernels\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[workspace]\n\n[features]\nncopy = []\nelementwise = []\ngelu = []\nnorm = []\nconv = []\nyolo = []\nattn = []\nobb = []\nclip = []\nconvmma = []\ntrack = []\nanchor = []\nvprep = []\nocr16 = []\nvit16 = []\ntier-sm80 = []\n",
    );
    fixture.write("kernels/op-nn-kernels/Cargo.lock", "version = 4\n");
    fixture.write(
        "kernels/op-nn-kernels/src/lib.rs",
        "#[cfg(feature = \"ncopy\")]\npub mod ncopy;\n#[cfg(feature = \"elementwise\")]\npub mod elementwise;\n#[cfg(feature = \"gelu\")]\npub mod gelu;\n#[cfg(feature = \"norm\")]\npub mod norm;\n#[cfg(feature = \"conv\")]\npub mod conv;\n#[cfg(feature = \"yolo\")]\npub mod yolo;\n#[cfg(feature = \"attn\")]\npub mod attn;\n#[cfg(feature = \"obb\")]\npub mod obb;\n#[cfg(feature = \"clip\")]\npub mod clip;\n#[cfg(feature = \"convmma\")]\npub mod convmma;\n#[cfg(feature = \"track\")]\npub mod track;\n#[cfg(feature = \"anchor\")]\npub mod anchor;\n#[cfg(feature = \"vprep\")]\npub mod vprep;\n#[cfg(feature = \"ocr16\")]\npub mod ocr16;\n#[cfg(feature = \"vit16\")]\npub mod vit16;\n",
    );
    fixture.write(KERNEL_SOURCE, &kernel_source(ENTRIES));
    for (name, entry) in OTHER_AREAS {
        fixture.write(
            &format!("kernels/op-nn-kernels/src/{name}.rs"),
            &kernel_source(&[entry]),
        );
    }
    for tier in ["sm75", "sm80", "sm120"] {
        fixture.write(&format!("crates/gpu_kernels_ptx_{tier}/Cargo.toml"), "");
    }
    let out = fixture.xtask(&["kernels", "embeds", "--project", "op-nn"]);
    assert!(out.status.success(), "{}", stderr(&out));
    fixture
}

/// `kernels build` with a canned PTX module exporting `entries`.
fn build(fixture: &Fixture, entries: &[&str]) -> Output {
    fixture.canned("ncopy", "sm_75", entries);
    fixture.xtask(&["kernels", "build", "ncopy", "--project", "op-nn"])
}

fn check(fixture: &Fixture, extra: &[&str]) -> Output {
    let mut args = vec!["kernels", "check", "--project", "op-nn"];
    args.extend_from_slice(extra);
    fixture.xtask(&args)
}

fn fails_with(out: &Output, expected: &str) {
    assert!(!out.status.success(), "the check passed");
    let message = stderr(out);
    assert!(message.contains(expected), "{message}");
}

#[test]
fn a_source_only_project_with_kernels_off_passes() {
    let fixture = engine(&[]);
    let out = check(&fixture, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
}

#[test]
fn source_only_with_kernels_enabled_fails() {
    let fixture = engine(&["kernels"]);
    let out = check(&fixture, &[]);
    fails_with(&out, "a default build of gpu_nn turns on gpu_nn/kernels");
    fails_with(&out, "source-only area");
}

#[test]
fn a_built_area_passes_and_a_planted_ptx_edit_fails() {
    let fixture = engine(&[]);
    let out = build(&fixture, ENTRIES);
    assert!(out.status.success(), "{}", stderr(&out));
    let manifest = fixture.read("kernels/manifest.toml");
    assert!(manifest.contains("state = \"built\""), "{manifest}");
    let embeds = fixture.read(EMBEDDED);
    assert!(embeds.contains("\"ptx/ncopy.sm75\""), "{embeds}");
    // The baseline area is embedded for every target tier, each with its cubins.
    assert!(embeds.contains("\"kernels-sm120\"]"), "{embeds}");
    // Once built, kernels may be on: the gate only guards source-only projects.
    assert!(check(&fixture, &[]).status.success());
    // The stand-in ptxas copies the PTX, so the rebuilt cubins equal the committed ones.
    let rebuilt = check(&fixture, &["--rebuild"]);
    assert!(rebuilt.status.success(), "{}", stderr(&rebuilt));

    let file = fixture.path(PTX);
    let mut text = std::fs::read_to_string(&file).unwrap();
    text.push_str("// edited by hand\n");
    std::fs::write(&file, text).unwrap();
    fails_with(
        &check(&fixture, &[]),
        "ncopy.sm75.ptx does not match its manifest",
    );
}

#[test]
fn an_inexact_instruction_in_a_listed_kernel_fails_the_check() {
    let fixture = engine(&[]);
    let out = build(&fixture, ENTRIES);
    assert!(out.status.success(), "{}", stderr(&out));
    let inexact = fixture
        .read(PTX)
        .replace("\tret;\n", "\trcp.approx.f32 \t%f1, %f2;\n\tret;\n");
    fixture.write(PTX, &inexact);
    fails_with(&check(&fixture, &[]), "`ncopy_u32` must be exact (a copy)");
}

#[test]
fn an_edited_source_in_a_built_area_is_refused() {
    let fixture = engine(&[]);
    let out = build(&fixture, ENTRIES);
    assert!(out.status.success(), "{}", stderr(&out));
    fixture.write(
        KERNEL_SOURCE,
        &format!("{}// edited\n", fixture.read(KERNEL_SOURCE)),
    );
    fails_with(
        &check(&fixture, &[]),
        "ncopy: kernel sources or build pins changed since ncopy.sm75.ptx",
    );
}

#[test]
fn a_changed_cubin_fails_the_check_and_the_rebuild() {
    let fixture = engine(&[]);
    let out = build(&fixture, ENTRIES);
    assert!(out.status.success(), "{}", stderr(&out));
    let cubin = fixture.path("crates/gpu_kernels_ptx_sm75/ptx/ncopy.sm75.sm_86.cubin");
    std::fs::write(cubin, b"not the pinned build").unwrap();
    fails_with(&check(&fixture, &[]), "ncopy.sm75.sm_86.cubin cubin sha256");
}

#[test]
fn a_missing_entry_point_fails() {
    let fixture = engine(&[]);
    let out = build(&fixture, &[]);
    assert!(!out.status.success());
    let message = stderr(&out);
    assert!(
        message.contains("ncopy.sm75.ptx lacks entry point `ncopy_u32`"),
        "{message}"
    );
}

#[test]
fn a_listed_entry_point_missing_from_the_source_fails() {
    let fixture = engine(&[]);
    fixture.write(KERNEL_SOURCE, &kernel_source(&["ncopy_u64"]));
    fails_with(
        &check(&fixture, &[]),
        "kernel source lacks entry point `ncopy_u32`",
    );
}

#[test]
fn a_stale_embed_module_fails() {
    let fixture = engine(&[]);
    fixture.write(EMBEDDED, "// edited\n");
    fails_with(&check(&fixture, &[]), "embedded.rs is missing or stale");
}

#[test]
fn an_entry_point_with_no_tolerance_row_fails() {
    let fixture = engine(&[]);
    fixture.write(
        "kernels/tolerances.toml",
        "[classes.exact]\nmax_abs = 0.0\n",
    );
    fails_with(
        &check(&fixture, &[]),
        "has no [kernels.ncopy_u32] row; a kernel nobody measured has no tolerance",
    );
}

const FRAME_PROGRAMS: [&str; 7] = [
    "prep",
    "orient",
    "colour",
    "signals",
    "planes_to_rgb",
    "ocr_warp",
    "faces_warp",
];

/// The frame engine's kernel files and its source-only state, as the repository commits them.
fn frame_files(fixture: &Fixture) {
    for program in FRAME_PROGRAMS {
        fixture.write(
            &format!("crates/frame_engine/kernels/{program}.cu"),
            "// kernel\n",
        );
    }
    // The committed file is `built` with the hashes of the real cubins; this fixture has neither,
    // so it starts from the committed header (NVRTC build, options, architectures) as `source-only`.
    let committed = include_str!("../../kernels/frame_cubins.toml");
    let header = committed
        .split("[[program]]")
        .next()
        .expect("split yields a first piece")
        .replace("state = \"built\"", "state = \"source-only\"");
    fixture.write("kernels/frame_cubins.toml", &header);
}

#[test]
fn the_frame_cubins_embed_crate_is_generated_and_then_checked() {
    let fixture = engine(&[]);
    frame_files(&fixture);
    let check = |extra: &[&str]| {
        let mut args = vec!["kernels", "check", "--project", "frame-engine"];
        args.extend_from_slice(extra);
        fixture.xtask(&args)
    };
    fails_with(
        &check(&[]),
        "frame_engine_cubins/src/lib.rs is missing or stale",
    );
    let out = fixture.xtask(&["kernels", "embeds", "--project", "frame-engine"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let lib = fixture.read("crates/frame_engine_cubins/src/lib.rs");
    assert!(
        lib.contains("pub static PLANES_TO_RGB: &[(u32, &[u8])] = &[];"),
        "{lib}"
    );
    let out = check(&[]);
    assert!(out.status.success(), "{}", stderr(&out));
    // A kernel file the xtask does not declare is a plain failure of the check.
    fixture.write("crates/frame_engine/kernels/extra.cu", "// extra\n");
    fails_with(&check(&[]), "extra.cu is not declared in PROGRAMS");
}

#[test]
fn frame_cubins_refuses_another_project_name() {
    let fixture = engine(&[]);
    let out = fixture.xtask(&["kernels", "frame-cubins", "--project", "op-nn"]);
    fails_with(&out, "frame-cubins builds the `frame-engine` project only");
}
