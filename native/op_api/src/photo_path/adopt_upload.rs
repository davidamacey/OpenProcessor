//! `POST /internal/photo-path/v1/adopt_upload`: the request and answer of the call that takes a
//! finished phone upload into the landing folder (`chapters/16_lanes/INTERFACE.md` sections 7
//! and 10).
//!
//! The Python side of the same two shapes is `AdoptRequest` and `AdoptAnswer` in
//! `src/schemas/curation/phone.py`; the tests below read the very examples that file serves.

use serde::{Deserialize, Serialize};

/// The body of the call: one finished upload, the project it belongs to and the SHA-256 the phone
/// declared for the whole file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptRequest {
    /// The project's integer key (at least 1).
    pub project_key: i64,
    /// Where the upload service left the file: an absolute path under the upload folder.
    pub path: String,
    /// The SHA-256 of the file as the phone declared it, 64 lower-case hex digits.
    pub expect_sha256: String,
}

/// What the front found in the file it took: its landing key and both hashes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdoptAnswer {
    /// The landing key of the moved file, `landing/<project>/<sha256>.<upload>.<index>`.
    pub landing_key: String,
    /// Its SHA-256, 64 lower-case hex digits.
    pub sha256: String,
    /// Its duplicate hash (`imohash`), 32 lower-case hex digits.
    pub imohash: String,
    /// Its size in bytes.
    pub size: u64,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const SHA256: &str = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    #[test]
    fn the_request_is_read_from_the_python_example() {
        let body = json!({
            "project_key": 7,
            "path": "/data/store/phone-uploads/12-0f3a9c1e",
            "expect_sha256": SHA256,
        });
        let request: AdoptRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(request.project_key, 7);
        assert_eq!(request.path, "/data/store/phone-uploads/12-0f3a9c1e");
        assert_eq!(request.expect_sha256, SHA256);
        assert_eq!(serde_json::to_value(&request).unwrap(), body);
    }

    #[test]
    fn a_request_with_an_unknown_or_missing_field_is_refused() {
        let extra = json!({"project_key": 7, "path": "/p", "expect_sha256": SHA256, "more": 1});
        assert!(serde_json::from_value::<AdoptRequest>(extra).is_err());
        let missing = json!({"project_key": 7, "path": "/p"});
        assert!(serde_json::from_value::<AdoptRequest>(missing).is_err());
    }

    #[test]
    fn the_answer_has_the_four_fields_python_reads() {
        let answer = AdoptAnswer {
            landing_key: "landing/7/0f3a9c1e5b7d.jpg".into(),
            sha256: SHA256.into(),
            imohash: "1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c".into(),
            size: 3_481_920,
        };
        let value = serde_json::to_value(&answer).unwrap();
        assert_eq!(
            value,
            json!({
                "landing_key": "landing/7/0f3a9c1e5b7d.jpg",
                "sha256": SHA256,
                "imohash": "1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c",
                "size": 3_481_920,
            })
        );
        assert_eq!(
            serde_json::from_value::<AdoptAnswer>(value).unwrap(),
            answer
        );
    }
}
