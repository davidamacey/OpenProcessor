//! The `derived` input: one JSON object that asks the engine to write the derived files of the
//! photo (`derived_faults` in `contracts/json/frame_engine_v1.json`),
//! `{"crops": true, "cuts": [{"box": [x1, y1, x2, y2], "max_side": M, "min_side": N, "pad": P}],
//! "dir": "projects/12/derived", "image_id": "<32 hex>", "renditions": ["grid_360"], "jpeg_class": "photo"}`, the last member
//! optional (`photo` when it is absent, else `poster` for a video's poster). Every
//! refusal is `INVALID_ARGUMENT` with `<fault>: <repr of the subject>` as its details, the first
//! fault in the contract's order winning: the text is no JSON object (`bad_derived_json`), a field
//! is unknown, missing or out of its range (`bad_derived_field`, the field named), the `dir` or the
//! image id is no key part (`bad_key`). The rule that names the files is in
//! `photo/derived_files.rs`.

use op_storage::keys::{ImageId, ProjectId};

use super::json::{self, Json};
use super::request::RequestError;
use crate::photo::derived_files::{
    Cut, DerivedRequest, JpegClass, MAX_CUT_MAX_SIDE, MAX_CUT_MIN_SIDE, MAX_PAD, RENDITIONS,
    Rendition,
};

/// The only fields a derived document has.
const FIELDS: [&str; 5] = ["crops", "cuts", "dir", "image_id", "renditions"];
/// The one field a derived document may leave out: the class of the thumbnails' JPEG settings,
/// `photo` when absent.
const JPEG_CLASS: &str = "jpeg_class";
/// The only fields of a cut.
const CUT_FIELDS: [&str; 4] = ["box", "max_side", "min_side", "pad"];
/// The most cuts one request asks for.
pub const MAX_CUTS: usize = 512;

type Fields<'a> = &'a [(String, Json)];

fn bad_field(subject: &str) -> RequestError {
    RequestError::fault("bad_derived_field", subject)
}

fn get<'a>(fields: Fields<'a>, name: &str) -> &'a Json {
    // the callers checked that every name is present
    fields
        .iter()
        .find(|(n, _)| n == name)
        .map_or(&Json::Null, |(_, v)| v)
}

/// The members of `value` as an object with every one of the `names` and no member besides them
/// and the `optional` ones, or the fault for `subject`.
fn object<'a>(
    value: &'a Json,
    names: &[&str],
    optional: &[&str],
    subject: &str,
) -> Result<Fields<'a>, RequestError> {
    let Json::Object(fields) = value else {
        return Err(bad_field(subject));
    };
    let at = |name: &str| {
        if subject.is_empty() {
            name.to_owned()
        } else {
            format!("{subject}.{name}")
        }
    };
    let known = |n: &str| names.contains(&n) || optional.contains(&n);
    if let Some((unknown, _)) = fields.iter().find(|(n, _)| !known(n)) {
        return Err(bad_field(&at(unknown)));
    }
    if let Some(missing) = names.iter().find(|n| !fields.iter().any(|(f, _)| f == *n)) {
        return Err(bad_field(&at(missing)));
    }
    Ok(fields)
}

fn side(fields: Fields<'_>, name: &str, subject: &str, bound: u32) -> Result<u32, RequestError> {
    get(fields, name)
        .int_in(0, i64::from(bound))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| bad_field(&format!("{subject}.{name}")))
}

fn cut(value: &Json, index: usize) -> Result<Cut, RequestError> {
    let subject = format!("cuts[{index}]");
    let fields = object(value, &CUT_FIELDS, &[], &subject)?;
    let box_subject = format!("{subject}.box");
    let Json::List(items) = get(fields, "box") else {
        return Err(bad_field(&box_subject));
    };
    let mut bbox = [0.0; 4];
    if items.len() != 4 {
        return Err(bad_field(&box_subject));
    }
    for (slot, item) in bbox.iter_mut().zip(items) {
        *slot = item
            .number_in(0.0, 1.0)
            .ok_or_else(|| bad_field(&box_subject))?;
    }
    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        return Err(bad_field(&box_subject));
    }
    let pad = get(fields, "pad")
        .number_in(0.0, MAX_PAD)
        .ok_or_else(|| bad_field(&format!("{subject}.pad")))?;
    Ok(Cut {
        bbox,
        pad,
        min_side: side(fields, "min_side", &subject, MAX_CUT_MIN_SIDE)?,
        max_side: side(fields, "max_side", &subject, MAX_CUT_MAX_SIDE)?,
    })
}

fn renditions(value: &Json) -> Result<Vec<Rendition>, RequestError> {
    let Json::List(items) = value else {
        return Err(bad_field("renditions"));
    };
    // more entries than there are thumbnails can only repeat one
    if items.len() > RENDITIONS.len() {
        return Err(bad_field("renditions"));
    }
    items
        .iter()
        .enumerate()
        .map(|(i, item)| match item {
            Json::Str(name) => RENDITIONS
                .iter()
                .find(|r| r.name == name)
                .copied()
                .ok_or_else(|| bad_field(&format!("renditions[{i}]"))),
            _ => Err(bad_field(&format!("renditions[{i}]"))),
        })
        .collect()
}

fn jpeg_class(fields: Fields<'_>) -> Result<JpegClass, RequestError> {
    match fields.iter().find(|(n, _)| n == JPEG_CLASS) {
        None => Ok(JpegClass::default()),
        Some((_, Json::Str(name))) => JpegClass::parse(name).ok_or_else(|| bad_field(JPEG_CLASS)),
        Some(_) => Err(bad_field(JPEG_CLASS)),
    }
}

/// `projects/<project key>/derived`, the key a positive integer without a leading zero.
fn project_of(dir: &str) -> Option<ProjectId> {
    let digits = dir.strip_prefix("projects/")?.strip_suffix("/derived")?;
    if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<i64>().ok().filter(|k| *k > 0).map(ProjectId)
}

/// What a `derived` element asks for.
///
/// # Errors
///
/// [`RequestError`] with the fault named first: `bad_derived_json`, `bad_derived_field` or
/// `bad_key`.
pub fn parse_derived(raw: &[u8]) -> Result<DerivedRequest, RequestError> {
    let document = json::parse(raw).map_err(|e| RequestError(format!("bad_derived_json: {e}")))?;
    if !matches!(document, Json::Object(_)) {
        return Err(RequestError(
            "bad_derived_json: the derived input must be a JSON object".into(),
        ));
    }
    let fields = object(&document, &FIELDS, &[JPEG_CLASS], "")?;
    let Json::Bool(crops) = get(fields, "crops") else {
        return Err(bad_field("crops"));
    };
    let Json::List(cut_items) = get(fields, "cuts") else {
        return Err(bad_field("cuts"));
    };
    if cut_items.len() > MAX_CUTS {
        return Err(bad_field("cuts"));
    }
    let cuts = cut_items
        .iter()
        .enumerate()
        .map(|(i, c)| cut(c, i))
        .collect::<Result<Vec<_>, _>>()?;
    let renditions = renditions(get(fields, "renditions"))?;
    let Json::Str(dir) = get(fields, "dir") else {
        return Err(bad_field("dir"));
    };
    let Json::Str(image_id) = get(fields, "image_id") else {
        return Err(bad_field("image_id"));
    };
    let jpeg = jpeg_class(fields)?;
    let project = project_of(dir).ok_or_else(|| RequestError::fault("bad_key", dir))?;
    let image = ImageId::parse(image_id).map_err(|_| RequestError::fault("bad_key", image_id))?;
    Ok(DerivedRequest {
        project,
        image,
        crops: *crops,
        cuts,
        renditions,
        jpeg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photo::derived_files::crop_name;

    type Patch = Box<dyn Fn(&mut serde_json::Value)>;

    const IMAGE: &str = "0123456789abcdef0123456789abcdef";

    fn doc(patch: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let mut v = serde_json::json!({
            "crops": true,
            "cuts": [{"box": [0.1, 0.2, 0.5, 0.6], "max_side": 1024, "min_side": 320, "pad": 0.6}],
            "dir": "projects/12/derived",
            "image_id": IMAGE,
            "renditions": ["grid_360", "preview_1600"],
        });
        patch(&mut v);
        v.to_string().into_bytes()
    }

    fn refusal(raw: &[u8]) -> String {
        parse_derived(raw).expect_err("refused").to_string()
    }

    #[test]
    fn a_good_document_is_read() {
        let got = parse_derived(&doc(|_| {})).expect("good");
        assert_eq!((got.project, got.image.as_str()), (ProjectId(12), IMAGE));
        assert!(got.crops);
        assert_eq!(got.cuts.len(), 1);
        assert_eq!(
            (got.cuts[0].bbox, got.cuts[0].pad, got.cuts[0].min_side),
            ([0.1, 0.2, 0.5, 0.6], 0.6, 320)
        );
        let names: Vec<_> = got.renditions.iter().map(|r| r.name).collect();
        assert_eq!(names, ["grid_360", "preview_1600"]);
        assert!(got.has_work());
    }

    #[test]
    fn a_max_side_up_to_8192_and_a_min_side_up_to_4096_are_read() {
        let got = parse_derived(&doc(|v| {
            v["cuts"][0]["max_side"] = 8192.into();
            v["cuts"][0]["min_side"] = 4096.into();
        }))
        .expect("at the bounds");
        assert_eq!((got.cuts[0].min_side, got.cuts[0].max_side), (4096, 8192));
    }

    #[test]
    fn the_names_are_crops_then_cuts_then_thumbnails() {
        let got = parse_derived(&doc(|_| {})).expect("good");
        let detected = [[0.0, 0.0, 1.0, 1.0], [0.25, 0.25, 0.75, 0.75]];
        let names = got.names(&detected);
        assert_eq!(names.len(), 5);
        assert_eq!(names[0], crop_name(detected[0], 0.0, 0, 0));
        assert_eq!(names[1], crop_name(detected[1], 0.0, 0, 0));
        assert_eq!(names[2], crop_name([0.1, 0.2, 0.5, 0.6], 0.6, 320, 1024));
        assert_eq!(&names[3..], ["grid_360.jpg", "preview_1600.jpg"]);
        let mut no_crops = got;
        no_crops.crops = false;
        assert_eq!(no_crops.names(&detected).len(), 3);
    }

    #[test]
    fn an_int_where_a_number_is_allowed_is_read_as_the_number() {
        let got = parse_derived(&doc(|v| {
            v["cuts"][0]["pad"] = 1.into();
            v["cuts"][0]["box"] = serde_json::json!([0, 0, 1, 1]);
        }))
        .expect("ints");
        assert_eq!(
            (got.cuts[0].pad, got.cuts[0].bbox),
            (1.0, [0.0, 0.0, 1.0, 1.0])
        );
    }

    #[test]
    fn a_text_that_is_no_object_is_bad_derived_json() {
        assert!(refusal(b"{").starts_with("bad_derived_json: "));
        assert!(refusal(b"").starts_with("bad_derived_json: "));
        assert_eq!(
            refusal(b"[]"),
            "bad_derived_json: the derived input must be a JSON object"
        );
        assert_eq!(refusal(b"null"), refusal(b"[]"));
        let twice = br#"{"crops": true, "crops": false}"#;
        assert!(refusal(twice).starts_with("bad_derived_json: "));
    }

    #[test]
    fn a_field_that_is_unknown_missing_or_wrong_is_bad_derived_field_naming_it() {
        let cases: [(Patch, &str); 23] = [
            (Box::new(|v| v["extra"] = 1.into()), "extra"),
            (
                Box::new(|v| drop(v.as_object_mut().unwrap().remove("crops"))),
                "crops",
            ),
            (
                Box::new(|v| drop(v.as_object_mut().unwrap().remove("dir"))),
                "dir",
            ),
            (Box::new(|v| v["crops"] = "yes".into()), "crops"),
            (Box::new(|v| v["cuts"] = serde_json::json!({})), "cuts"),
            (
                Box::new(|v| v["cuts"] = serde_json::json!(vec![0; 513])),
                "cuts",
            ),
            (
                Box::new(|v| v["cuts"][0]["extra"] = 1.into()),
                "cuts[0].extra",
            ),
            (
                Box::new(|v| drop(v["cuts"][0].as_object_mut().unwrap().remove("pad"))),
                "cuts[0].pad",
            ),
            (Box::new(|v| v["cuts"][0] = 1.into()), "cuts[0]"),
            (
                Box::new(|v| v["cuts"][0]["box"] = serde_json::json!([0, 0, 1])),
                "cuts[0].box",
            ),
            (
                Box::new(|v| v["cuts"][0]["box"] = serde_json::json!([0, 0, 1, 1.5])),
                "cuts[0].box",
            ),
            (
                Box::new(|v| v["cuts"][0]["box"] = serde_json::json!([0.5, 0, 0.5, 1])),
                "cuts[0].box",
            ),
            (
                Box::new(|v| v["cuts"][0]["box"] = serde_json::json!(["a", 0, 1, 1])),
                "cuts[0].box",
            ),
            (
                Box::new(|v| v["cuts"][0]["pad"] = 2.5.into()),
                "cuts[0].pad",
            ),
            (
                Box::new(|v| v["cuts"][0]["min_side"] = 1.5.into()),
                "cuts[0].min_side",
            ),
            (
                Box::new(|v| v["cuts"][0]["max_side"] = 8193.into()),
                "cuts[0].max_side",
            ),
            (
                Box::new(|v| v["cuts"][0]["min_side"] = 4097.into()),
                "cuts[0].min_side",
            ),
            (
                Box::new(|v| v["renditions"] = "grid_360".into()),
                "renditions",
            ),
            (
                Box::new(|v| v["renditions"][1] = "huge".into()),
                "renditions[1]",
            ),
            (
                Box::new(|v| v["renditions"] = serde_json::json!(vec!["grid_360"; 4])),
                "renditions",
            ),
            (Box::new(|v| v["image_id"] = 7.into()), "image_id"),
            (Box::new(|v| v["jpeg_class"] = "video".into()), "jpeg_class"),
            (Box::new(|v| v["jpeg_class"] = 1.into()), "jpeg_class"),
        ];
        for (patch, subject) in cases {
            assert_eq!(
                refusal(&doc(patch)),
                format!("bad_derived_field: '{subject}'"),
                "{subject}"
            );
        }
    }

    #[test]
    fn the_jpeg_class_is_optional_and_photo_without_it() {
        let class = |patch: &dyn Fn(&mut serde_json::Value)| {
            parse_derived(&doc(patch)).expect("accepted").jpeg
        };
        assert_eq!(class(&|_| ()), JpegClass::Photo);
        assert_eq!(
            class(&|v| v["jpeg_class"] = "photo".into()),
            JpegClass::Photo
        );
        assert_eq!(
            class(&|v| v["jpeg_class"] = "poster".into()),
            JpegClass::Poster
        );
    }

    #[test]
    fn a_poster_is_q90_444_and_a_photo_keeps_each_renditions_own_quality_at_420() {
        use gpu_frame::Chroma;
        assert_eq!(JpegClass::Poster.chroma(), Chroma::Yuv444);
        assert_eq!(JpegClass::Photo.chroma(), Chroma::Yuv420);
        let qualities = |class: JpegClass| RENDITIONS.map(|r| class.quality(&r));
        assert_eq!(qualities(JpegClass::Photo), [80, 85, 85]);
        assert_eq!(qualities(JpegClass::Poster), [90, 90, 90]);
    }

    #[test]
    fn a_dir_or_an_image_id_that_is_no_key_part_is_bad_key() {
        for dir in [
            "projects/12",
            "projects/12/derived/",
            "/projects/12/derived",
            "projects/0/derived",
            "projects/012/derived",
            "projects/-1/derived",
            "projects/1x/derived",
            "projects//derived",
            "projects/12/../derived",
            "other/12/derived",
            "",
            "projects/99999999999999999999/derived",
        ] {
            assert_eq!(
                refusal(&doc(|v| v["dir"] = dir.into())),
                format!("bad_key: '{dir}'"),
                "{dir}"
            );
        }
        for id in [
            "",
            "42",
            "0123456789ABCDEF0123456789ABCDEF",
            "../23456789abcdef0123456789abcdef",
            "0123456789abcdef0123456789abcde",
        ] {
            assert_eq!(
                refusal(&doc(|v| v["image_id"] = id.into())),
                format!("bad_key: '{id}'"),
                "{id}"
            );
        }
    }

    #[test]
    fn the_faults_come_in_the_contracts_order() {
        // a bad field wins over a bad key, and a bad text over both
        let both = doc(|v| {
            v["dir"] = "x".into();
            v["crops"] = 1.into();
        });
        assert_eq!(refusal(&both), "bad_derived_field: 'crops'");
        let named = &crate::wire::contract::contract().derived_faults;
        assert_eq!(
            &named[..3],
            ["bad_derived_json", "bad_derived_field", "bad_key"]
        );
    }
}
