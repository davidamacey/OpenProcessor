//! The launchers against the device source: every kernel's parameter list in the launcher's `ABI`
//! table equals the one in `engine/kernels/op-nn-kernels` (a mismatch would push the wrong
//! arguments, which no CPU test of a launch could see), the entry lists equal the tables, and the
//! constants the launch shapes share with the device crate agree.

use gpu_nn::kernels::{
    anchor, attn, clip, conv, convmma, convmma_layers, elementwise, gelu, norm, obb, ocr16, track,
    vit16, vprep, yolo,
};
use gpu_nn::reference::emulate;

const ACTIVATION: &str =
    include_str!("../../../kernels/op-nn-kernels/src/elementwise/activation.rs");
const EPILOGUE: &str = include_str!("../../../kernels/op-nn-kernels/src/elementwise/epilogue.rs");
const LAYOUT: &str = include_str!("../../../kernels/op-nn-kernels/src/elementwise/layout.rs");
const IM2COL: &str = include_str!("../../../kernels/op-nn-kernels/src/elementwise/im2col.rs");
const GELU: &str = include_str!("../../../kernels/op-nn-kernels/src/gelu.rs");
const LAYERNORM: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/layernorm.rs");
const L2: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/l2.rs");
const SOFTMAX: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/softmax.rs");
const SELECT: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/select.rs");
const ROWS_ABOVE: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/rows.rs");
const FINITE: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/finite.rs");
const NORM_MOD: &str = include_str!("../../../kernels/op-nn-kernels/src/norm/mod.rs");

const CONV: &str = include_str!("../../../kernels/op-nn-kernels/src/conv.rs");
const FIRST: &str = include_str!("../../../kernels/op-nn-kernels/src/first.rs");
const POOL: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/pool.rs");
const ATTN: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/attn.rs");
const DFL: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/dfl.rs");
const DECODE: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/decode.rs");
const AVGPOOL: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/avgpool.rs");
const CONVT: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/convt.rs");
const ROWS_EXTRA: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/rows_extra.rs");
const NMS: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/nms.rs");
const ANCHOR: &str = include_str!("../../../kernels/op-nn-kernels/src/anchor.rs");
const KPTS: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/kpts.rs");
const MASKS: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/masks.rs");
const YOLO_MOD: &str = include_str!("../../../kernels/op-nn-kernels/src/yolo/mod.rs");

const CLIP_PIXELS: &str = include_str!("../../../kernels/op-nn-kernels/src/clip/pixels.rs");
const CLIP_TOKENS: &str = include_str!("../../../kernels/op-nn-kernels/src/clip/tokens.rs");
const OBB_DECODE: &str = include_str!("../../../kernels/op-nn-kernels/src/obb/decode.rs");
const OBB_SUPPRESS: &str = include_str!("../../../kernels/op-nn-kernels/src/obb/suppress.rs");
const OBB_ROWS: &str = include_str!("../../../kernels/op-nn-kernels/src/obb/rows.rs");

const TRACK_FEATURES: &str = include_str!("../../../kernels/op-nn-kernels/src/track/features.rs");
const TRACK_FFT: &str = include_str!("../../../kernels/op-nn-kernels/src/track/fft.rs");
const TRACK_FILTER: &str = include_str!("../../../kernels/op-nn-kernels/src/track/filter.rs");
const TRACK_PEAK: &str = include_str!("../../../kernels/op-nn-kernels/src/track/peak.rs");

const VPREP_CONVERT: &str = include_str!("../../../kernels/op-nn-kernels/src/vprep/convert.rs");
const VPREP_LETTERBOX: &str = include_str!("../../../kernels/op-nn-kernels/src/vprep/letterbox.rs");
const COMMON: &str = include_str!("../../../kernels/op-nn-kernels/src/common.rs");
const CONVMMA_MOD: &str = include_str!("../../../kernels/op-nn-kernels/src/convmma/mod.rs");
const CONVMMA_CONV: &str = include_str!("../../../kernels/op-nn-kernels/src/convmma/conv_mma.rs");
const CONVMMA_ATTN: &str = include_str!("../../../kernels/op-nn-kernels/src/convmma/attn_flash.rs");
const CONVMMA_LAYERS: &str = include_str!("../../../kernels/op-nn-kernels/src/convmma/layers.rs");
const CONVMMA_SE_GATE: &str = include_str!("../../../kernels/op-nn-kernels/src/convmma/se_gate.rs");

const OCR16_WINDOW: &str = include_str!("../../../kernels/op-nn-kernels/src/ocr16/window.rs");
const OCR16_GPOOL: &str = include_str!("../../../kernels/op-nn-kernels/src/ocr16/gpool.rs");
const VIT16_FLASH: &str = include_str!("../../../kernels/op-nn-kernels/src/vit16/flash.rs");
const VIT16_MOD: &str = include_str!("../../../kernels/op-nn-kernels/src/vit16/mod.rs");
const OCR16_SCALE: &str = include_str!("../../../kernels/op-nn-kernels/src/ocr16/scale.rs");

const ROPE: &str = include_str!("../../../kernels/op-nn-kernels/src/attn/rope.rs");
const SDPA: &str = include_str!("../../../kernels/op-nn-kernels/src/attn/sdpa.rs");
const ROWS: &str = include_str!("../../../kernels/op-nn-kernels/src/attn/rows.rs");
const ATTN_MOD: &str = include_str!("../../../kernels/op-nn-kernels/src/attn/mod.rs");

const SOURCES: [&str; 48] = [
    FINITE,
    ROWS_ABOVE,
    VPREP_CONVERT,
    VPREP_LETTERBOX,
    TRACK_FEATURES,
    TRACK_FFT,
    TRACK_FILTER,
    TRACK_PEAK,
    COMMON,
    CONVMMA_LAYERS,
    CONVMMA_MOD,
    CONVMMA_CONV,
    CONVMMA_ATTN,
    CONVMMA_SE_GATE,
    ACTIVATION,
    EPILOGUE,
    LAYOUT,
    IM2COL,
    GELU,
    LAYERNORM,
    L2,
    SOFTMAX,
    SELECT,
    CONV,
    POOL,
    ATTN,
    DFL,
    DECODE,
    AVGPOOL,
    CONVT,
    ROWS_EXTRA,
    KPTS,
    MASKS,
    NMS,
    ANCHOR,
    CLIP_PIXELS,
    CLIP_TOKENS,
    OBB_DECODE,
    OBB_SUPPRESS,
    OBB_ROWS,
    YOLO_MOD,
    ROPE,
    SDPA,
    ROWS,
    OCR16_WINDOW,
    OCR16_GPOOL,
    OCR16_SCALE,
    VIT16_FLASH,
];

/// The parameters of `pub fn name(...)` in the sources, normalised: no `mut`, one space after each
/// comma.
fn source_signature(name: &str) -> String {
    let (source, start, substitutions) = locate(name);
    let end = source[start..].find(')').map_or(start, |at| start + at);
    let mut text = source[start..end].to_owned();
    for (placeholder, value) in substitutions {
        text = text.replace(&placeholder, &value);
    }
    normalise(&text)
}

/// Where the parameters of kernel `name` start: in its own `pub fn name(`, or, for a kernel made by
/// a `<kind>_entry!(name, ..)` macro invocation, in the macro's `pub fn $name(` with the invocation's
/// arguments substituted for the macro's placeholders.
fn locate(name: &str) -> (&'static str, usize, Vec<(String, String)>) {
    let direct = format!("pub fn {name}(");
    if let Some((source, at)) = SOURCES
        .iter()
        .find_map(|source| source.find(&direct).map(|at| (*source, at)))
    {
        return (source, at + direct.len(), Vec::new());
    }
    let invocation = format!("({name},");
    let (macro_name, args) = SOURCES
        .iter()
        .find_map(|source| {
            source.match_indices(&invocation).find_map(|(at, _)| {
                let before = &source[..at];
                let macro_name = before
                    .strip_suffix('!')?
                    .rsplit(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .next()?;
                macro_name.ends_with("_entry").then(|| {
                    let rest = &source[at + 1..];
                    let list = &rest[..rest.find(')').unwrap_or(rest.len())];
                    (
                        macro_name.to_owned(),
                        list.split(',')
                            .map(|a| a.trim().to_owned())
                            .collect::<Vec<_>>(),
                    )
                })
            })
        })
        .unwrap_or_else(|| panic!("no kernel `{name}` in the device sources"));
    let definition = format!("macro_rules! {macro_name} {{");
    let (source, at) = SOURCES
        .iter()
        .find_map(|source| source.find(&definition).map(|at| (*source, at)))
        .unwrap_or_else(|| panic!("no macro `{macro_name}` for kernel `{name}`"));
    let pattern_start = source[at..]
        .find("($")
        .map(|p| at + p + 1)
        .expect("a pattern");
    let pattern = &source
        [pattern_start..pattern_start + source[pattern_start..].find(')').expect("a pattern end")];
    let placeholders: Vec<String> = pattern
        .split(',')
        .map(|p| p.trim().split(':').next().unwrap_or("").to_owned())
        .collect();
    assert_eq!(
        placeholders.len(),
        args.len(),
        "{name}: arguments of {macro_name}"
    );
    let signature = source[pattern_start..]
        .find("pub fn $name(")
        .map(|p| pattern_start + p + "pub fn $name(".len())
        .expect("a kernel in the macro");
    (
        source,
        signature,
        placeholders.into_iter().zip(args).collect(),
    )
}

fn normalise(parameters: &str) -> String {
    parameters
        .split(',')
        .map(|part| part.split_whitespace().collect::<Vec<_>>().join(" "))
        .map(|part| part.strip_prefix("mut ").unwrap_or(&part).to_owned())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Every `(entry, parameters)` a table promises, `{T}` expanded to `u16` for `_f16` and `f32`.
fn expand(table: &[(&str, &str)]) -> Vec<(String, String)> {
    table
        .iter()
        .flat_map(|(base, parameters)| {
            [("f16", "u16"), ("f32", "f32")].map(|(suffix, element)| {
                (
                    format!("{base}_{suffix}"),
                    normalise(&parameters.replace("{T}", element)),
                )
            })
        })
        .collect()
}

fn check(entries: &[&str], tables: &[Vec<(String, String)>]) {
    let mut promised: Vec<&str> = tables
        .iter()
        .flatten()
        .map(|(name, _)| name.as_str())
        .collect();
    promised.sort_unstable();
    let mut listed = entries.to_vec();
    listed.sort_unstable();
    assert_eq!(
        promised, listed,
        "the ABI table and the entry list name different kernels"
    );
    for (name, parameters) in tables.iter().flatten() {
        assert_eq!(
            &source_signature(name),
            parameters,
            "{name}: launcher and device source disagree"
        );
    }
}

#[test]
fn the_elementwise_launchers_follow_the_device_signatures() {
    check(elementwise::ENTRIES, &[expand(elementwise::ABI)]);
}

#[test]
fn the_gelu_launcher_follows_the_device_signature() {
    check(gelu::ENTRIES, &[expand(gelu::ABI)]);
}

#[test]
fn the_norm_launchers_follow_the_device_signatures() {
    let f32_only: Vec<(String, String)> = norm::ABI_F32_ONLY
        .iter()
        .map(|(name, parameters)| ((*name).to_owned(), normalise(parameters)))
        .collect();
    check(norm::ENTRIES, &[expand(norm::ABI), f32_only]);
}

/// The launcher tables of the FP32-only areas: one entry per kernel, no `{T}`.
fn plain(table: &[(&str, &str)]) -> Vec<(String, String)> {
    table
        .iter()
        .map(|(name, parameters)| ((*name).to_owned(), normalise(parameters)))
        .collect()
}

#[test]
fn the_conv_launchers_follow_the_device_signatures() {
    check(conv::ENTRIES, &[plain(conv::ABI)]);
}

#[test]
fn the_attn_launchers_follow_the_device_signatures() {
    check(attn::ENTRIES, &[expand(attn::ABI)]);
}

#[test]
fn the_attention_launch_shape_shares_the_vit_device_constants() {
    assert_eq!(constant(ATTN_MOD, "SDPA_WARPS"), attn::SDPA_WARPS as usize);
    assert_eq!(
        constant(ATTN_MOD, "SDPA_QUERIES"),
        attn::SDPA_QUERIES as usize
    );
    assert_eq!(
        constant(ATTN_MOD, "SDPA_TILE_FLOATS"),
        attn::SDPA_TILE_FLOATS
    );
    assert_eq!(constant(ATTN_MOD, "MAX_HEAD_DIM"), attn::MAX_HEAD_DIM);
    // The lane layout of the kernel and of its host emulation is one warp of 32 lanes per row.
    assert_eq!(attn::MAX_HEAD_DIM % 32, 0);
}

#[test]
fn the_yolo_launchers_follow_the_device_signatures() {
    check(yolo::ENTRIES, &[plain(yolo::ABI)]);
}

#[test]
fn the_vit16_launchers_follow_the_device_signatures() {
    check(vit16::ENTRIES, &[plain(vit16::ABI)]);
}

#[test]
fn the_vit16_launch_shape_shares_the_device_constants() {
    assert_eq!(constant(VIT16_MOD, "KEY_TILE"), vit16::KEY_TILE);
    assert_eq!(constant(VIT16_MOD, "FLASH_WARPS"), vit16::FLASH_WARPS);
    for head_dim in [32, 64] {
        assert!(vit16::shared_bytes(head_dim) <= 48 * 1024, "{head_dim}");
    }
    // The device crate's `shared_bytes` is the same formula: queries of four warps, two key and two
    // value tiles, rows padded by 8 halves.
    assert!(VIT16_MOD.contains("(16 * FLASH_WARPS + 4 * KEY_TILE) * (head_dim + 8) * 2"));
}

#[test]
fn the_ocr16_launchers_follow_the_device_signatures() {
    check(ocr16::ENTRIES, &[plain(ocr16::ABI)]);
}

#[test]
fn the_track_launchers_follow_the_device_signatures() {
    check(track::ENTRIES, &[plain(track::ABI)]);
}

#[test]
fn the_track_launch_shapes_share_the_device_constants() {
    assert_eq!(
        constant(TRACK_FILTER, "TRAIN_THREADS"),
        track::TRAIN_THREADS as usize
    );
    assert_eq!(
        constant(TRACK_FILTER, "TRAIN_THREADS"),
        gpu_nn::reference::track::TRAIN_THREADS
    );
    assert_eq!(constant(TRACK_FILTER, "MAX_CHANNELS"), track::MAX_CHANNELS);
    assert_eq!(
        constant(TRACK_PEAK, "PEAK_THREADS"),
        track::PEAK_THREADS as usize
    );
    assert_eq!(
        constant(TRACK_FFT, "MAX_SIDE"),
        *track::SIDES.last().expect("sides")
    );
    // the train block is whole warps, and the weights block (one warp a channel) fits a block
    assert_eq!(track::TRAIN_THREADS % 32, 0);
    const { assert!(32 * track::MAX_CHANNELS <= 1024) };
}

#[test]
fn the_anchor_launchers_follow_the_device_signatures() {
    check(anchor::ENTRIES, &[plain(anchor::ABI)]);
}

#[test]
fn the_vprep_launchers_follow_the_device_signatures() {
    check(vprep::ENTRIES, &[plain(vprep::ABI)]);
    assert_eq!(
        constant(VPREP_CONVERT, "BLOCK_THREADS"),
        vprep::BLOCK_THREADS as usize
    );
    assert_eq!(
        constant(VPREP_LETTERBOX, "BLOCK_THREADS"),
        vprep::BLOCK_THREADS as usize
    );
    assert_eq!(
        constant(VPREP_LETTERBOX, "CANVAS_WORDS"),
        vprep::CANVAS_WORDS
    );
}

#[test]
fn the_clip_launchers_follow_the_device_signatures() {
    check(clip::ENTRIES, &[plain(clip::ABI)]);
}

#[test]
fn the_convmma_launchers_follow_the_device_signatures() {
    let tiles: Vec<(String, String)> = convmma::Tile::ALL
        .iter()
        .map(|t| (t.entry().to_owned(), normalise(convmma::TILE_ABI)))
        .collect();
    check(
        convmma::ENTRIES,
        &[tiles, plain(convmma::ABI), plain(convmma_layers::ABI)],
    );
}

#[test]
fn the_convmma_layer_entries_are_the_area_entries_of_their_file() {
    for name in convmma_layers::LAYER_ENTRIES {
        assert!(convmma::ENTRIES.contains(name), "{name}");
    }
}

#[test]
fn the_convmma_launch_shapes_share_the_device_constants() {
    assert_eq!(constant(CONVMMA_MOD, "BK"), convmma::BK);
    assert_eq!(constant(CONVMMA_SE_GATE, "SE_THREADS"), convmma::SE_THREADS);
    assert_eq!(constant(COMMON, "AVGPOOL_THREADS"), convmma::SE_THREADS);
    let device_code = CONVMMA_MOD
        .split("pub const ACT_PRELU: u32 = ")
        .nth(1)
        .and_then(|rest| rest.split(';').next())
        .and_then(|code| code.trim().parse::<u32>().ok());
    assert_eq!(device_code, Some(convmma::ACT_PRELU));
    assert_eq!(constant(CONVMMA_ATTN, "ATTN_WARPS"), convmma::ATTN_WARPS);
    assert_eq!(
        constant(CONVMMA_ATTN, "ATTN_KEY_DIM"),
        convmma::ATTN_KEY_DIM
    );
    assert_eq!(
        constant(CONVMMA_ATTN, "ATTN_HEAD_DIM"),
        convmma::ATTN_HEAD_DIM
    );
    assert_eq!(
        constant(CONVMMA_ATTN, "ATTN_KEY_TILE"),
        convmma::ATTN_KEY_TILE
    );
    // The host's emulation tiles keys by the same number.
    assert_eq!(gpu_nn::reference::convmma::KEY_TILE, convmma::ATTN_KEY_TILE);
}

/// The `tile_entry!(name, bm, bn, warps_m, warps_n, mi, ni, slots, stages)` invocations of the device
/// source, as `(name, [bm, bn, warps_m, warps_n, mi, ni, slots, stages])`.
fn device_tiles() -> Vec<(String, [usize; 8])> {
    CONVMMA_CONV
        .lines()
        .filter_map(|line| line.strip_prefix("tile_entry!(")?.strip_suffix(");"))
        .map(|args| {
            let mut parts = args.split(',').map(str::trim);
            let name = parts.next().expect("a name").to_owned();
            let numbers: Vec<usize> = parts
                .map(|p| p.parse().unwrap_or_else(|_| panic!("{name}: `{p}`")))
                .collect();
            (name, numbers.try_into().expect("eight numbers"))
        })
        .collect()
}

/// The most dynamic shared memory one block may opt in to on the cards the engine serves from compute
/// capability 8.0: 99 KiB on 8.6, 8.9 and 12.0 (CUDA C++ Programming Guide, "Compute Capabilities",
/// table of technical specifications); 8.0 allows 163 KiB.
const MOST_SHARED_PER_BLOCK: usize = 99 * 1024;

#[test]
fn every_convmma_tile_fits_its_threads_slots_and_shared_memory() {
    let device = device_tiles();
    assert_eq!(device.len(), convmma::Tile::ALL.len(), "{device:?}");
    for tile in convmma::Tile::ALL {
        let (_, [bm, bn, warps_m, warps_n, mi, ni, slots, stages]) = device
            .iter()
            .find(|(name, _)| name == tile.entry())
            .unwrap_or_else(|| panic!("{tile:?} has no tile_entry! in the device source"));
        assert_eq!((*bm, *bn), (tile.bm(), tile.bn()), "{tile:?}");
        assert_eq!(warps_m * warps_n * 32, tile.threads(), "{tile:?}");
        // The warp tile is MI x NI mma tiles of 16 x 8; `ldmatrix.x4` covers two n8 tiles.
        assert_eq!(warps_m * mi * 16, tile.bm(), "{tile:?}");
        assert_eq!(warps_n * ni * 8, tile.bn(), "{tile:?}");
        assert_eq!(ni % 2, 0, "{tile:?}: ldmatrix.x4 covers two n8 tiles");
        // Every 16-byte A segment (four per row) is loaded by one slot of one thread.
        assert_eq!(slots * tile.threads(), tile.bm() * 4, "{tile:?}");
        assert_eq!(*stages, tile.stages(), "{tile:?}");
        assert_eq!(
            tile.shared_bytes(),
            tile.stages() * (tile.bm() + tile.bn()) * convmma::BK * 2,
            "{tile:?}"
        );
        assert!(tile.shared_bytes() <= MOST_SHARED_PER_BLOCK, "{tile:?}");
    }
    assert!(convmma::attn_shared_bytes() <= 48 * 1024);
}

#[test]
fn the_obb_launchers_follow_the_device_signatures() {
    check(obb::ENTRIES, &[plain(obb::ABI)]);
}

#[test]
fn the_angle_form_codes_are_the_device_constants() {
    use gpu_nn::shape::AngleForm;
    let code = |name: &str| {
        let needle = format!("pub const {name}: u32 = ");
        let at = OBB_DECODE
            .find(&needle)
            .unwrap_or_else(|| panic!("no `{name}`"))
            + needle.len();
        OBB_DECODE[at..]
            .chars()
            .take_while(|c| *c != ';')
            .collect::<String>()
            .trim()
            .parse::<u32>()
            .unwrap_or_else(|_| panic!("`{name}` is not a literal"))
    };
    assert_eq!(
        code("FORM_SIGMOID_SHIFTED"),
        AngleForm::SigmoidShifted.code()
    );
    assert_eq!(code("FORM_RAW"), AngleForm::Raw.code());
}

#[test]
fn the_obb_class_offset_is_the_reference_constant() {
    // `non_max_suppression`'s `max_wh`; the launcher passes the reference's number to the kernel.
    assert!((gpu_nn::reference::obb::CLASS_OFFSET - 7680.0).abs() < f32::EPSILON);
}

#[test]
fn the_keypoint_form_codes_are_the_device_constants() {
    use gpu_nn::shape::KeypointForm;
    let code = |name: &str| {
        let needle = format!("pub const {name}: u32 = ");
        let at = KPTS.find(&needle).unwrap_or_else(|| panic!("no `{name}`")) + needle.len();
        KPTS[at..]
            .chars()
            .take_while(|c| *c != ';')
            .collect::<String>()
            .trim()
            .parse::<u32>()
            .unwrap_or_else(|_| panic!("`{name}` is not a literal"))
    };
    assert_eq!(code("FORM_SCALED"), KeypointForm::Scaled.code());
    assert_eq!(code("FORM_PLAIN"), KeypointForm::Plain.code());
}

#[test]
fn the_attention_launch_shape_shares_the_device_constants() {
    assert_eq!(
        constant(ATTN, "MAX_TOKENS"),
        yolo::MAX_TOKENS,
        "the attention kernel's shared scores"
    );
    assert_eq!(
        constant(YOLO_MOD, "ATTN_THREADS"),
        yolo::ATTN_THREADS as usize
    );
    // A block must be whole warps for the shuffle reductions.
    assert_eq!(yolo::ATTN_THREADS % 32, 0);
}

#[test]
fn the_nms_block_is_the_device_constant_and_whole_warps() {
    assert_eq!(
        constant(YOLO_MOD, "NMS_THREADS"),
        yolo::NMS_THREADS as usize
    );
    assert_eq!(yolo::NMS_THREADS % 32, 0);
}

fn constant(source: &str, name: &str) -> usize {
    let needle = format!("pub const {name}: usize = ");
    let at = source
        .find(&needle)
        .unwrap_or_else(|| panic!("no `{name}` in the device source"))
        + needle.len();
    let text: String = source[at..]
        .chars()
        .take_while(|c| *c != ';')
        .filter(|c| *c != '_')
        .collect();
    text.trim()
        .parse()
        .unwrap_or_else(|_| panic!("`{name}` is `{text}`, not a literal"))
}

#[test]
fn the_mask_grid_launch_shares_the_device_side() {
    assert_eq!(
        constant(MASKS, "MASK_GRID"),
        gpu_nn::reference::segpose::MASK_GRID
    );
}

#[test]
fn the_tiled_launch_shapes_share_the_device_constants() {
    assert_eq!(
        constant(CONV, "DENSE_THREADS"),
        conv::DENSE_THREADS as usize
    );
    assert_eq!(constant(CONV, "DENSE_PIXELS"), conv::DENSE_PIXELS);
    assert_eq!(constant(CONV, "DENSE_CHANNELS"), conv::DENSE_CHANNELS);
    assert_eq!(conv::DENSE_THREADS % 32, 0);
    assert_eq!(
        constant(COMMON, "AVGPOOL_THREADS"),
        yolo::AVGPOOL_THREADS as usize
    );
    assert_eq!(constant(COMMON, "AVGPOOL_CHANNELS"), yolo::AVGPOOL_CHANNELS);
    assert_eq!(yolo::AVGPOOL_THREADS as usize % yolo::AVGPOOL_CHANNELS, 0);
}

#[test]
fn the_launch_shapes_share_the_device_constants() {
    assert_eq!(
        constant(NORM_MOD, "ROW_THREADS"),
        norm::ROW_THREADS as usize
    );
    assert_eq!(norm::ROW_THREADS as usize, emulate::ROW_THREADS);
    assert_eq!(
        constant(FIRST, "STRIP_THREADS"),
        conv::FIRST_STRIP_THREADS as usize
    );
    assert_eq!(constant(FIRST, "STRIP"), conv::FIRST_STRIP);
    assert_eq!(constant(FIRST, "CHANNELS"), conv::FIRST_CHANNELS);
    // The 3 x 3 path's blocks are whole warps, and a warp's lanes are its channels.
    assert_eq!(conv::FIRST_STRIP_THREADS % 32, 0);
    assert_eq!(conv::FIRST_CHANNELS, 32);
    assert_eq!(constant(SELECT, "MAX_K"), norm::MAX_K);
    assert_eq!(constant(SELECT, "MAX_N"), norm::MAX_N);
    // The kernels take their thread count from `ROW_THREADS`; a block must be whole warps.
    assert!(SELECT.contains("pub const THREADS: usize = super::ROW_THREADS;"));
    assert!(ROWS_ABOVE.contains("pub const THREADS: usize = super::ROW_THREADS;"));
    assert!(FINITE.contains("pub const THREADS: usize = super::ROW_THREADS;"));
    assert_eq!(norm::ROW_THREADS % 32, 0);
}
