//! Shared by the capture tests: the JSON form of the capture fields is the library's capture
//! document, the shape Python's `dataclasses.asdict` gives them in
//! `contracts/json/capture_cases.json`.

pub use op_media::capture::capture_document as capture_json;
