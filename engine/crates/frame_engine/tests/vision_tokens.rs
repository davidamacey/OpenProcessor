//! The vision service's text to token numbers, held to the product's own numbers:
//! `tests/fixtures/vision/token_ids.json`, written by `scripts/codegen/vision_token_goldens.py`, with
//! the towers of `contracts/json/vision_spaces.json`.

use std::sync::LazyLock;

use frame_engine::front::vision::spaces::TextTower;
use frame_engine::front::vision::words::Words;
use serde_json::Value;

const GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/fixtures/vision/token_ids.json"
));
const SPACES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/vision_spaces.json"
));
const START: i64 = 49_406;
const END: i64 = 49_407;

static WORDS: LazyLock<Words> = LazyLock::new(|| Words::load().expect("the built-in tokenizer"));
static CASES: LazyLock<Vec<Value>> = LazyLock::new(|| {
    let goldens: Value = serde_json::from_str(GOLDENS).expect("the token goldens");
    goldens["cases"].as_array().expect("the cases").clone()
});

/// The text block of the first space of `encoder`.
fn tower(encoder: &str) -> TextTower {
    let spaces: Value = serde_json::from_str(SPACES).expect("the spaces file");
    let space = spaces["image_spaces"]
        .as_array()
        .expect("the image spaces")
        .iter()
        .find(|space| space["encoder"] == encoder)
        .expect("a space of the encoder");
    serde_json::from_value(space["text"].clone()).expect("a text tower")
}

/// The product's text needs the repair of a broken encoding, which the engine leaves out.
fn marked(case: &Value) -> bool {
    case["pe"]["known_difference"].as_bool().unwrap_or(false)
}

/// The engine's row and cut mark for `case` are the product's.
fn agrees(case: &Value, encoder: &str) -> bool {
    let tower = tower(encoder);
    let golden = &case[encoder];
    let ids: Vec<i64> = serde_json::from_value(golden["ids"].clone()).expect("the numbers");
    let count = golden["token_count"].as_u64().expect("a count");
    let row = WORDS
        .tokens(case["text"].as_str().expect("a text"), &tower)
        .expect("a row");
    row.ids == ids && row.truncated == (count > tower.context_length as u64)
}

#[test]
fn the_built_in_tokenizer_loads_and_marks_both_ends_of_a_text() {
    let row = WORDS.tokens("dog", &tower("mobileclip")).unwrap();
    assert_eq!(row.ids[..3], [START, 1929, END]);
    assert_eq!(row.ids.len(), 77);
}

#[test]
fn every_row_is_the_products_but_where_an_encoding_is_repaired() {
    assert!(CASES.len() >= 300, "{} cases", CASES.len());
    let wrong: Vec<(&str, &Value)> = CASES
        .iter()
        .flat_map(|case| ["pe", "mobileclip"].map(|encoder| (encoder, case)))
        // The mark is on the tower that cleans; the other has no difference to know.
        .filter(|&(encoder, case)| !(encoder == "pe" && marked(case)))
        .filter(|&(encoder, case)| !agrees(case, encoder))
        .map(|(encoder, case)| (encoder, &case["text"]))
        .collect();
    assert!(wrong.is_empty(), "{} differ: {wrong:#?}", wrong.len());
}

#[test]
fn a_marked_line_still_differs() {
    let lines: Vec<&Value> = CASES.iter().filter(|case| marked(case)).collect();
    assert!(!lines.is_empty());
    let stale: Vec<&Value> = lines
        .into_iter()
        .filter(|case| agrees(case, "pe"))
        .map(|case| &case["text"])
        .collect();
    assert!(stale.is_empty(), "the mark is stale: {stale:#?}");
}

/// Stronger than the rows: they keep 32 numbers and no case or spacing.
#[test]
fn the_cleaned_text_is_the_products_but_where_an_encoding_is_repaired() {
    let wrong: Vec<(&Value, String)> = CASES
        .iter()
        .filter_map(|case| {
            let cleaned = WORDS.cleaned(case["text"].as_str().expect("a text"));
            let same = case["pe"]["cleaned"].as_str().expect("a cleaned text") == cleaned;
            (same == marked(case)).then_some((&case["text"], cleaned))
        })
        .collect();
    assert!(wrong.is_empty(), "{} differ: {wrong:#?}", wrong.len());
}

#[test]
fn a_row_is_filled_with_the_towers_own_padding() {
    let tower = TextTower {
        model: String::new(),
        context_length: 5,
        pad_id: 7,
        clean: false,
    };
    let row = WORDS.tokens("dog", &tower).unwrap();
    assert_eq!(row.ids, [START, 1929, END, 7, 7]);
    assert!(!row.truncated);
}
