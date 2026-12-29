//! The hard ceilings of the contract: what `max N` in the proto means. An install's live limits
//! are never above them and are stated in the capabilities answer
//! (`docs/design/v080_rust/37_shared_service_phase0_cards.md`, section B6).
//!
//! A ceiling is permanent once the package is `v1`: raising an input ceiling is a breaking change
//! for an engine built before it (AIP-180).

/// One chunk of a clip sent as bytes.
pub const MAX_CHUNK_BYTES: usize = 1_048_576;
/// Boxes, detections, people, objects or regions of one image.
pub const MAX_RESULTS_PER_IMAGE: usize = 1000;
/// Faces of one image.
pub const MAX_FACES: usize = 512;
/// Text lines of one image.
pub const MAX_TEXT_LINES: usize = 4096;
/// Images of one `Text` call.
pub const MAX_TEXT_IMAGES: usize = 64;
/// Texts of one `EmbedText` or `Score` call.
pub const MAX_TEXTS: usize = 256;
/// One text of an `EmbedText` or `Score` call.
pub const MAX_TEXT_BYTES: usize = 2048;
/// Images of one `Score` call.
pub const MAX_SCORE_IMAGES: usize = 64;
/// Values of one vector.
pub const MAX_VECTOR_LENGTH: usize = 4096;
/// Cells of one side of a mask grid.
pub const MAX_MASK_CELLS_PER_SIDE: usize = 256;
/// Prompts of one `SegmentPrompt` call.
pub const MAX_PROMPTS: usize = 32;
/// One prompt.
pub const MAX_PROMPT_BYTES: usize = 512;
/// Candidates of one prompt.
pub const MAX_CANDIDATES: usize = 128;
/// Points of one prompt, include and exclude together. Following an object through a video takes 16 at
/// most in the first model and a box counts as two, so prompts that hold on a picture hold on a video.
pub const MAX_PROMPT_POINTS: usize = 14;
/// Boxes of one prompt.
pub const MAX_PROMPT_BOXES: usize = 1;
/// Runs of one mask.
pub const MAX_MASK_RUNS: usize = 262_144;
/// Runs of all the masks of one answer, which keeps it below the message limit.
pub const MAX_ANSWER_MASK_RUNS: usize = 2_097_152;
/// A side of a picture that masks are asked of, in pixels.
pub const MAX_MASK_SIDE: u32 = 16_384;
/// Boxes of a vehicle given to `Plates`.
pub const MAX_VEHICLE_BOXES: usize = 256;
/// Vehicle class names given to `Plates`.
pub const MAX_VEHICLE_CLASSES: usize = 64;
/// Class names of a box filter or of a condition.
pub const MAX_CLASS_FILTER_NAMES: usize = 256;
/// Conditions of one `Analyze` call.
pub const MAX_CONDITIONS: usize = 16;
/// Classes per region of a `Classify` answer.
pub const MAX_TOP_K: usize = 5;
/// A class name.
pub const MAX_CLASS_NAME_BYTES: usize = 256;
/// A string with no bound beside it in the proto: a model name, a space name.
pub const MAX_NAME_BYTES: usize = 128;
/// A file key.
pub const MAX_KEY_BYTES: usize = 1024;
/// A caller's reference.
pub const MAX_CLIENT_REF_BYTES: usize = 64;
/// A refusal reason.
pub const MAX_REASON_BYTES: usize = 63;
/// The hexadecimal SHA-256 of a clip.
pub const SHA256_HEX_BYTES: usize = 64;
/// The sampled content hash of a file key, in hexadecimal.
pub const CONTENT_HASH_BYTES: usize = 32;
