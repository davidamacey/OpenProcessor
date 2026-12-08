//! The ThumbHash decoder: the contract's example, the shapes it refuses, and random bytes.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use op_phone_core::placeholder::{Placeholder, PlaceholderError, decode};

fn example() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/openapi/library_models.json");
    let models: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let row = &models["components"]["schemas"]["PhotoRow"]["examples"][0];
    row["thumbhash"].as_str().unwrap().to_owned()
}

fn assert_consistent(p: &Placeholder) {
    assert!((1..=32).contains(&p.width) && (1..=32).contains(&p.height));
    assert_eq!(p.rgba.len(), p.width as usize * p.height as usize * 4);
}

#[test]
fn the_contract_example_decodes_to_a_consistent_picture() {
    let placeholder = decode(&example()).unwrap();
    assert_consistent(&placeholder);
    assert!(
        placeholder.rgba.iter().any(|b| *b != 0),
        "not an empty picture"
    );
}

#[test]
fn a_hash_the_servers_encoder_made_of_a_three_by_two_picture_decodes_to_about_that_aspect() {
    // The contract's example hash decodes to a square (aspect 1.0) while its row says 1.5, so the
    // aspect bar is checked on a hash made by the same crate the server encodes with.
    let (w, h) = (60_usize, 40_usize);
    let rgba: Vec<u8> = (0..w * h * 4)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let hash = STANDARD.encode(thumbhash::rgba_to_thumb_hash(w, h, &rgba));
    let placeholder = decode(&hash).unwrap();
    assert_consistent(&placeholder);
    let decoded = f64::from(placeholder.width) / f64::from(placeholder.height);
    assert!((decoded - 1.5).abs() <= 0.25, "decoded aspect {decoded}");
    let bytes = STANDARD.decode(&hash).unwrap();
    let ratio = f64::from(thumbhash::thumb_hash_to_approximate_aspect_ratio(&bytes).unwrap());
    assert!((ratio - 1.5).abs() <= 0.25, "hash aspect {ratio}");
}

#[test]
fn text_that_is_not_base64_and_bytes_that_are_not_a_thumbhash_are_refused() {
    assert_eq!(decode("not base64!"), Err(PlaceholderError::NotBase64));
    assert_eq!(
        decode("YJqGPQw7sFlslqhF*"),
        Err(PlaceholderError::NotBase64)
    );
    assert_eq!(decode(""), Err(PlaceholderError::NotThumbHash));
    assert_eq!(
        decode(&STANDARD.encode([1_u8, 2, 3])),
        Err(PlaceholderError::NotThumbHash)
    );
}

#[test]
fn ten_thousand_random_byte_strings_never_panic() {
    // xorshift64*, seeded: the same strings on every run.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let (mut decoded, mut refused) = (0, 0);
    for _ in 0..10_000 {
        let length = (next() % 40) as usize;
        let bytes: Vec<u8> = (0..length).map(|_| next().to_le_bytes()[0]).collect();
        match decode(&STANDARD.encode(&bytes)) {
            Ok(p) => {
                assert_consistent(&p);
                decoded += 1;
            }
            Err(PlaceholderError::NotThumbHash) => refused += 1,
            Err(PlaceholderError::NotBase64) => panic!("encoded text is base64"),
        }
    }
    assert!(
        decoded > 0 && refused > 0,
        "{decoded} decoded, {refused} refused"
    );
}
