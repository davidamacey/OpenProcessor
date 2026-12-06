//! The region branch's arithmetic: the letterbox of a given box, the decode of the detector's
//! answer relative to that box, the output tensors. The expected numbers were produced once from
//! `letterbox_geometry` and `_decode_yolo_output_multi` of the Python region stage.

use bytes::Bytes;

use super::*;

fn spec(net: u32, floor: f64, output: &str) -> RegionDetectorSpec {
    RegionDetectorSpec {
        model: "region_det".into(),
        input_size: net,
        letterbox_fill: 114,
        confidence_floor: floor,
        output: output.into(),
    }
}

/// `(w, h, target, new_w, new_h, left, top, scale)` from `letterbox_geometry`.
type Geometry = (i64, i64, u32, i64, i64, i64, i64, f64);

const GEOMETRY: [Geometry; 50] = [
    (1, 1, 640, 640, 640, 0, 0, 640.0),
    (1, 500, 640, 1, 640, 319, 0, 1.28),
    (500, 1, 224, 224, 1, 0, 111, 0.448),
    (7, 3, 224, 224, 96, 0, 64, 32.0),
    (640, 640, 640, 640, 640, 0, 0, 1.0),
    (641, 640, 320, 320, 320, 0, 0, 0.499_219_968_798_751_97),
    (3, 1000, 640, 2, 640, 319, 0, 0.64),
    (1000, 3, 320, 320, 1, 0, 159, 0.32),
    (33, 17, 640, 640, 330, 0, 155, 19.393_939_393_939_394),
    (1919, 1080, 224, 224, 126, 0, 49, 0.116_727_462_219_906_2),
    (80, 60, 320, 320, 240, 0, 40, 4.0),
    (60, 80, 224, 168, 224, 28, 0, 2.8),
    (2553, 1048, 640, 640, 263, 0, 188, 0.250_685_468_076_772_44),
    (1470, 2830, 224, 116, 224, 54, 0, 0.079_151_943_462_897_53),
    (2672, 2173, 320, 320, 260, 0, 30, 0.119_760_479_041_916_17),
    (120, 1909, 224, 14, 224, 105, 0, 0.117_338_920_900_995_29),
    (1022, 2660, 320, 123, 320, 98, 0, 0.120_300_751_879_699_24),
    (214, 644, 640, 213, 640, 213, 0, 0.993_788_819_875_776_4),
    (465, 1524, 640, 195, 640, 222, 0, 0.419_947_506_561_679_8),
    (1923, 1011, 320, 320, 168, 0, 76, 0.166_406_656_266_250_65),
    (1561, 2229, 640, 448, 640, 96, 0, 0.287_124_270_973_530_7),
    (419, 2352, 224, 40, 224, 92, 0, 0.095_238_095_238_095_23),
    (1023, 55, 640, 640, 34, 0, 303, 0.625_610_948_191_593_4),
    (2996, 889, 640, 640, 190, 0, 225, 0.213_618_157_543_391_2),
    (1673, 1146, 640, 640, 438, 0, 101, 0.382_546_323_968_918_13),
    (747, 1597, 224, 105, 224, 59, 0, 0.140_262_993_112_085_15),
    (655, 296, 320, 320, 145, 0, 87, 0.488_549_618_320_610_67),
    (570, 2533, 640, 144, 640, 248, 0, 0.252_664_824_318_989_35),
    (2531, 1824, 640, 640, 461, 0, 89, 0.252_864_480_442_512_86),
    (520, 543, 320, 306, 320, 7, 0, 0.589_318_600_368_324_2),
    (9, 23, 224, 88, 224, 68, 0, 9.739_130_434_782_61),
    (859, 884, 320, 311, 320, 4, 0, 0.361_990_950_226_244_33),
    (681, 683, 640, 638, 640, 1, 0, 0.937_042_459_736_456_8),
    (1186, 1286, 640, 590, 640, 25, 0, 0.497_667_185_069_984_5),
    (816, 2210, 640, 236, 640, 202, 0, 0.289_592_760_180_995_5),
    (2778, 2564, 640, 640, 591, 0, 24, 0.230_381_569_474_442_05),
    (840, 746, 640, 640, 568, 0, 36, 0.761_904_761_904_761_9),
    (2830, 808, 640, 640, 183, 0, 228, 0.226_148_409_893_992_93),
    (1571, 1225, 320, 320, 250, 0, 35, 0.203_691_915_977_084_66),
    (90, 1481, 640, 39, 640, 300, 0, 0.432_140_445_644_834_56),
    (1701, 681, 640, 640, 256, 0, 192, 0.376_249_265_138_154_04),
    (598, 1082, 640, 354, 640, 143, 0, 0.591_497_227_356_746_8),
    (268, 1361, 640, 126, 640, 257, 0, 0.470_242_468_772_961_05),
    (1236, 2472, 320, 160, 320, 80, 0, 0.129_449_838_187_702_25),
    (2402, 15, 640, 640, 4, 0, 318, 0.266_444_629_475_437_1),
    (2443, 2778, 640, 563, 640, 38, 0, 0.230_381_569_474_442_05),
    (2900, 1386, 224, 224, 107, 0, 58, 0.077_241_379_310_344_83),
    (272, 1271, 640, 137, 640, 251, 0, 0.503_540_519_276_160_5),
    (1457, 1255, 320, 320, 276, 0, 22, 0.219_629_375_428_963_63),
    (1971, 2854, 320, 221, 320, 49, 0, 0.112_123_335_669_236_16),
];

#[test]
fn the_letterbox_of_a_given_box_equals_the_python_geometry_on_fifty_sizes() {
    for (w, h, target, new_w, new_h, left, top, scale) in GEOMETRY {
        let c = canvas(&spec(target, 0.4, "fused"), [10, 20, 10 + w, 20 + h]).expect("canvas");
        let t = i64::from(target);
        let lb = c.letterbox;
        assert_eq!(
            (lb.new_w, lb.new_h, lb.left, lb.top, lb.scale),
            (new_w, new_h, left, top, scale),
            "{w}x{h} into {target}"
        );
        assert_eq!(c.resample.roi, [10, 20, w, h], "the roi is the given box");
        assert_eq!(c.resample.size, [new_w, new_h]);
        assert_eq!(c.resample.dst_offset as i64, top * t + left);
        assert_eq!((c.resample.plane, c.resample.row_stride), (t * t, t));
        assert_eq!(c.input.shape, [1, 3, t, t]);
        assert_eq!((c.fill, c.size), (114, (w, h)));
    }
}

#[test]
fn a_rectangle_with_no_area_has_no_canvas() {
    assert!(canvas(&spec(640, 0.4, "fused"), [5, 5, 5, 9]).is_err());
}

fn answer(rows: &[[f32; 6]]) -> Vec<OutputTensor> {
    let mut values: Vec<f32> = rows.iter().flatten().copied().collect();
    values.resize(300 * 6, 0.0);
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![1, 300, 6],
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }]
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-12, "{a:?} against {b:?}");
    }
}

/// A 400 x 300 box into 640: scale 1.6, padding (0, 80).
fn crop_400_by_300() -> (RegionDetectorSpec, BoxCanvas) {
    let s = spec(640, 0.4, "fused");
    let c = canvas(&s, [0, 0, 400, 300]).expect("canvas");
    (s, c)
}

#[test]
fn a_fused_answer_is_decoded_relative_to_the_box_as_the_python_decode_does() {
    let (s, c) = crop_400_by_300();
    let found = settle(
        &answer(&[
            [100.0, 120.0, 300.0, 400.0, 0.90, 0.0],
            [10.0, 20.0, 30.0, 40.0, 0.39, 0.0], // under the floor
            [0.0, 0.0, 640.0, 640.0, 0.40, 2.0], // at the floor: kept, clamped to the box
            [500.0, 500.0, 400.0, 600.0, 0.8, 1.0], // x2 not past x1: dropped
            [50.0, 300.0, 200.0, 310.0, 0.0, 0.0], // score 0: padding
            [-30.5, 200.25, 700.0, 500.0, 0.7, 3.0],
        ]),
        &s,
        &c,
    )
    .expect("decode");
    close(
        &found.boxes.concat(),
        &[
            0.15625,
            0.083_333_333_333_333_33,
            0.46875,
            0.666_666_666_666_666_6,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.250_520_833_333_333_36,
            1.0,
            0.875,
        ],
    );
    close(
        &found.scores,
        &[
            0.899_999_976_158_142_1,
            0.400_000_005_960_464_5,
            0.699_999_988_079_071,
        ],
    );
    assert_eq!(found.classes, [0, 2, 3]);
}

#[test]
fn a_score_equal_to_the_floor_is_kept_as_the_python_decode_keeps_it() {
    let s = spec(640, 0.5, "fused");
    let c = canvas(&s, [0, 0, 400, 300]).expect("canvas");
    let rows = [
        [100.0, 120.0, 300.0, 400.0, 0.5, 0.0],
        [10.0, 20.0, 30.0, 40.0, 0.25, 0.0],
    ];
    assert_eq!(
        settle(&answer(&rows), &s, &c).expect("decode").scores,
        [0.5]
    );
}

#[test]
fn an_answer_in_zero_to_one_is_scaled_to_network_pixels_first() {
    let (s, c) = crop_400_by_300();
    let found = settle(&answer(&[[0.1, 0.2, 0.5, 0.9, 0.8, 0.0]]), &s, &c).expect("decode");
    close(
        &found.boxes.concat(),
        &[0.100_000_001_490_116_12, 0.100_000_003_973_642_99, 0.5, 1.0],
    );
}

#[test]
fn a_box_with_no_hit_is_an_empty_found_and_a_malformed_answer_is_an_error() {
    let (s, c) = crop_400_by_300();
    assert_eq!(
        settle(&answer(&[]), &s, &c).expect("decode"),
        Found::default()
    );
    let high = spec(640, 0.95, "fused");
    assert_eq!(
        settle(&answer(&[[1.0, 1.0, 200.0, 200.0, 0.9, 0.0]]), &high, &c).expect("decode"),
        Found::default(),
        "nothing clears the floor"
    );
    let mut bad = answer(&[]);
    bad[0].shape = vec![1, 300, 5];
    assert!(settle(&bad, &s, &c).is_err());
    assert!(settle(&[], &s, &c).is_err());
}

/// A raw answer: `[1, rows, cols]` float32, the rows one after another.
fn raw_answer(values: &[f32], cols: usize) -> Vec<OutputTensor> {
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![1, (values.len() / cols) as i64, cols as i64],
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }]
}

const SUPPRESSION_CASES: &str = include_str!("../../tests/golden/raw_suppression_cases.json");

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

#[test]
fn a_raw_answer_keeps_the_boxes_apply_ensemble_nms_kept_relative_to_the_box() {
    // an 800 x 800 box into 800: scale 1 and no padding, so a kept box in network pixels is the
    // box's own pixels and the relative box is that over 800, clamped, a collapsed one dropped
    let doc: serde_json::Value = serde_json::from_str(SUPPRESSION_CASES).expect("fixture");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(cases.len() >= 100);
    let mut hits = 0;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let rows = case["raw"].as_array().expect("raw");
        let cols = rows.first().map_or(7, |r| r.as_array().expect("row").len());
        let values: Vec<f32> = rows
            .iter()
            .flat_map(|r| floats(r).into_iter().map(|v| v as f32))
            .collect();
        let s = spec(800, case["conf_thres"].as_f64().expect("floor"), "raw");
        let c = canvas(&s, [0, 0, 800, 800]).expect("canvas");
        let found =
            settle(&raw_answer(&values, cols), &s, &c).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (mut boxes, mut scores, mut classes) = (Vec::new(), Vec::new(), Vec::new());
        for kept in case["kept"].as_array().expect("kept") {
            let b: Vec<f64> = floats(&kept["box"])
                .iter()
                .map(|v| (v / 800.0).clamp(0.0, 1.0))
                .collect();
            if b[2] <= b[0] || b[3] <= b[1] {
                continue;
            }
            boxes.extend(b);
            scores.push(kept["score"].as_f64().expect("score"));
            classes.push(kept["class_id"].as_i64().expect("class") as i32);
        }
        hits += scores.len();
        assert_eq!(found.classes, classes, "{name}: classes");
        assert_eq!(found.scores.len(), scores.len(), "{name}: number of boxes");
        for (a, b) in found.boxes.concat().iter().zip(&boxes) {
            assert!((a - b).abs() < 1e-6, "{name}: box {a} against {b}");
        }
        for (a, b) in found.scores.iter().zip(&scores) {
            assert!((a - b).abs() < 1e-4, "{name}: score {a} against {b}");
        }
    }
    assert!(hits > 100, "the cases keep boxes: {hits}");
}

#[test]
fn a_raw_answer_is_mapped_under_the_letterbox_of_the_given_box() {
    // 400 x 300 into 640: scale 1.6, padding (0, 80); one row, centre (320, 320), 200 x 160
    let (_, c) = crop_400_by_300();
    let s = spec(640, 0.25, "raw");
    let found = settle(
        &raw_answer(&[320.0, 320.0, 200.0, 160.0, 0.9, 0.8, 0.1], 7),
        &s,
        &c,
    )
    .expect("decode");
    close(
        &found.boxes.concat(),
        &[0.34375, 1.0 / 3.0, 0.65625, 2.0 / 3.0],
    );
    close(&found.scores, &[f64::from(0.8_f32 * 0.9_f32)]);
    assert_eq!(found.classes, [0]);
}

#[test]
fn a_badly_shaped_raw_answer_is_an_error_and_an_unknown_output_is_named_and_refused() {
    let (_, c) = crop_400_by_300();
    let raw = spec(640, 0.4, "raw");
    assert!(
        settle(&raw_answer(&[0.0; 5], 5), &raw, &c).is_err(),
        "no class column"
    );
    assert!(settle(&[], &raw, &c).is_err());
    let why = settle(&answer(&[]), &spec(640, 0.4, "weird"), &c).expect_err("unknown output");
    assert!(why.contains("weird"), "{why}");
}

fn hit(x: f64, score: f64, class: i32) -> Found {
    Found {
        boxes: vec![[x, 0.0, x + 0.5, 1.0]],
        scores: vec![score],
        classes: vec![class],
    }
}

#[test]
fn the_outputs_concatenate_the_boxes_in_order_and_count_each_given_box() {
    let per_box = [hit(0.1, 0.9, 1), Found::default(), hit(0.2, 0.7, 2)];
    let out = outputs(&per_box);
    let names: Vec<&str> = out.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "region_boxes",
            "region_scores",
            "region_classes",
            "region_counts"
        ]
    );
    assert_eq!(
        out[0].1,
        Tensor::Fp64 {
            shape: vec![2, 4],
            data: vec![0.1, 0.0, 0.6, 1.0, 0.2, 0.0, 0.7, 1.0]
        }
    );
    assert_eq!(
        out[1].1,
        Tensor::Fp64 {
            shape: vec![2],
            data: vec![0.9, 0.7]
        }
    );
    assert_eq!(
        out[2].1,
        Tensor::Int32 {
            shape: vec![2],
            data: vec![1, 2]
        }
    );
    assert_eq!(
        out[3].1,
        Tensor::Int32 {
            shape: vec![3],
            data: vec![1, 0, 1]
        }
    );
}

#[test]
fn no_given_boxes_give_empty_tensors() {
    let out = outputs(&[]);
    assert_eq!(
        out[3].1,
        Tensor::Int32 {
            shape: vec![0],
            data: vec![]
        }
    );
    assert_eq!(
        out[0].1,
        Tensor::Fp64 {
            shape: vec![0, 4],
            data: vec![]
        }
    );
}
