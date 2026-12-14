//! The Rust client against the native engine on a card, photo by photo, equal to what the Python client read
//! from the same engine (`scripts/bench/frame_engine_client_answers.py` writes the Python side). Compiled only
//! with the cargo feature `stack-tests` (tier `rust-stack`, nextest profile `stack-tests`), against the
//! real-engine harness stack.
//!
//! ```text
//! OP_R1E_URL=127.0.0.1:8001 OP_R1E_EXPECTED=<jsonl of the script> \
//!   cargo nextest run -p op_engine_client --features op_engine_client/stack-tests --profile stack-tests
//! ```
//!
//! Pass rule: every photo equal, no photo without an answer, and the plan text equal to the one
//! the Python script wrote in its first line.

use std::path::PathBuf;

use gpu_parity::inputs;
use op_config::Env;
use op_engine_client::{
    CropVectors, DetectorSpec, EncoderModels, EngineClient, EnginePlan, EngineSettings, IngestPlan,
};
use serde_json::Value;

use crate::answers::{check_detections, check_faces_and_text, check_vectors};

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[tokio::test]
async fn native_engine_answers_equal_the_python_clients() {
    let env = Env::from_process();
    let url = inputs::required("OP_R1E_URL", "the real engine's address, host:port");
    let expected_path = inputs::required(
        "OP_R1E_EXPECTED",
        "the JSON lines the Python client wrote for the photo list",
    );
    let text = read(&expected_path);
    let mut lines = text.lines();
    let header: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let detector = DetectorSpec {
        model: header["detector"].as_str().unwrap().to_owned(),
        input_size: u32::try_from(header["input_size"].as_u64().unwrap()).unwrap(),
        letterbox_fill: u8::try_from(header["fill"].as_u64().unwrap()).unwrap(),
        suppression: None,
    };
    let plan = EnginePlan::ingest(
        &IngestPlan {
            detector,
            crop_vectors: CropVectors::Every,
            frame_vector: true,
        },
        &EncoderModels::from_env(&env).unwrap(),
    );
    assert_eq!(
        plan.to_json().unwrap(),
        header["plan"].as_str().unwrap(),
        "the plans differ"
    );
    let mut settings = EngineSettings::from_env(&env, 1, 1).unwrap();
    settings.url = url;
    let client = EngineClient::new(&settings, None).unwrap();
    let mut compared = 0usize;
    for line in lines {
        let record: Value = serde_json::from_str(line).unwrap();
        let path = PathBuf::from(record["path"].as_str().unwrap());
        let expected = record
            .get("expected")
            .unwrap_or_else(|| panic!("{}: the Python client had no answer", path.display()));
        let data = std::fs::read(&path).unwrap();
        let answer = client.process(&data, &plan, None).await.unwrap();
        assert_eq!(
            answer.status.as_str(),
            expected["status"],
            "{}",
            path.display()
        );
        assert_eq!(
            answer.decode_route.as_str(),
            expected["decode_route"],
            "{}",
            path.display()
        );
        check_detections(&answer, expected);
        check_vectors(&answer, expected);
        check_faces_and_text(&answer, expected);
        compared += 1;
    }
    assert!(compared > 0, "the expected file holds no photo");
}
