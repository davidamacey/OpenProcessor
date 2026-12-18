//! `engine.json` schema 2 (plan 09 section 4.2, plan 29 section 3.1), read as strictly as the Python writer's Pydantic
//! models (`export/trt/engine_key.py` `EngineJson`, strict, `extra='forbid'`): the first defect in
//! field order is refused with the words of the golden file (`missing field <path>`, `unknown field
//! <path>`, `wrong type at <path>`, `invalid value at <path>`), and the key of the file's inputs is
//! the same digest the writer names the folder by.
//!
//! The words follow Pydantic 2.14's error kinds as `engine_key.py` `_kind_of_error` maps them: a
//! value of another JSON type (`*_type`) is `wrong type`, a value the type takes but a constraint,
//! a literal or a model validator refuses is `invalid value`; fields are checked in definition
//! order, then the unknown ones in document order.
//!
//! A profile is a range of input shapes ([`ShapeRange`]): a fixed shape is the range with the three
//! equal. A record of schema 1 (one `shape` per profile) is another schema, never read.

use sha2::{Digest, Sha256};

use super::strict_json::{Json, canonical, child, item, parse, shown};

/// The schema this reader takes.
pub const SCHEMA_VERSION: i64 = 2;
/// The fields of a profile that are inputs of the build (the key); the rest of a profile is measured.
const PROFILE_KEYED: [&str; 6] = ["shape_min", "shape_opt", "shape_max", "min", "opt", "max"];
/// Hex digits of the digest that name an engine's folder.
pub const KEY_LENGTH: usize = 16;

/// One defect of a document, with its path.
enum Bad {
    Missing(String),
    Unknown(String),
    WrongType(String),
    Invalid(String),
}

impl Bad {
    fn text(&self) -> String {
        match self {
            Self::Missing(p) => format!("missing field {}", shown(p)),
            Self::Unknown(p) => format!("unknown field {}", shown(p)),
            Self::WrongType(p) => format!("wrong type at {}", shown(p)),
            Self::Invalid(p) => format!("invalid value at {}", shown(p)),
        }
    }
}

type Checked<T> = Result<T, Bad>;

/// The fields of one object, taken in definition order; what is left is unknown.
struct Fields<'a> {
    path: String,
    pairs: &'a [(String, Json)],
    taken: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    fn of(value: &'a Json, path: &str) -> Checked<Self> {
        match value {
            Json::Object(pairs) => Ok(Self {
                path: path.to_owned(),
                pairs,
                taken: Vec::new(),
            }),
            _ => Err(Bad::WrongType(path.to_owned())),
        }
    }

    fn take(&mut self, name: &'static str) -> Checked<(&'a Json, String)> {
        self.taken.push(name);
        let path = child(&self.path, name);
        self.pairs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| (v, path.clone()))
            .ok_or(Bad::Missing(path))
    }

    fn done(self) -> Checked<()> {
        match self
            .pairs
            .iter()
            .find(|(k, _)| !self.taken.contains(&k.as_str()))
        {
            Some((k, _)) => Err(Bad::Unknown(child(&self.path, k))),
            None => Ok(()),
        }
    }
}

fn string(value: &Json, path: &str) -> Checked<String> {
    match value {
        Json::Str(s) => Ok(s.clone()),
        _ => Err(Bad::WrongType(path.to_owned())),
    }
}

/// A string the `ok` rule accepts.
fn shaped(value: &Json, path: &str, ok: impl Fn(&str) -> bool) -> Checked<String> {
    let s = string(value, path)?;
    if ok(&s) {
        Ok(s)
    } else {
        Err(Bad::Invalid(path.to_owned()))
    }
}

/// `Text`: printable ASCII, at least one character.
fn text(value: &Json, path: &str) -> Checked<String> {
    shaped(value, path, |s| {
        !s.is_empty() && s.bytes().all(|b| (0x20..=0x7e).contains(&b))
    })
}

/// `Sha`: 64 lowercase hex digits.
fn sha(value: &Json, path: &str) -> Checked<String> {
    shaped(value, path, |s| {
        s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Runs of ASCII digits separated by `sep`, `parts` of them.
fn dotted(s: &str, parts: usize) -> bool {
    let runs: Vec<&str> = s.split('.').collect();
    runs.len() == parts
        && runs
            .iter()
            .all(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// `YYYY-MM-DDTHH:MM:SSZ`, digits where the pattern has them.
fn timestamp(s: &str) -> bool {
    const PATTERN: &[u8] = b"dddd-dd-ddTdd:dd:ddZ";
    s.len() == PATTERN.len()
        && s.bytes().zip(PATTERN).all(|(b, p)| match p {
            b'd' => b.is_ascii_digit(),
            _ => b == *p,
        })
}

/// A strict integer (`Whole`): never a boolean, never a number with a fraction or an exponent.
fn whole(value: &Json, path: &str, min: i64) -> Checked<i64> {
    match value {
        Json::Int(i) if *i >= min => Ok(*i),
        Json::Int(_) | Json::WideInt => Err(Bad::Invalid(path.to_owned())),
        _ => Err(Bad::WrongType(path.to_owned())),
    }
}

fn boolean(value: &Json, path: &str) -> Checked<bool> {
    match value {
        Json::Bool(b) => Ok(*b),
        _ => Err(Bad::WrongType(path.to_owned())),
    }
}

/// A `Literal` of strings: anything else is an invalid value, whatever its type.
fn literal(value: &Json, path: &str, options: &[&str]) -> Checked<String> {
    match value {
        Json::Str(s) if options.contains(&s.as_str()) => Ok(s.clone()),
        _ => Err(Bad::Invalid(path.to_owned())),
    }
}

/// Every item of a list, read by `each`; `min` items at least.
fn list<T>(
    value: &Json,
    path: &str,
    min: usize,
    each: impl Fn(&Json, &str) -> Checked<T>,
) -> Checked<Vec<T>> {
    let Json::Array(items) = value else {
        return Err(Bad::WrongType(path.to_owned()));
    };
    let read = items
        .iter()
        .enumerate()
        .map(|(i, v)| each(v, &item(path, i)))
        .collect::<Checked<Vec<T>>>()?;
    if read.len() < min {
        return Err(Bad::Invalid(path.to_owned()));
    }
    Ok(read)
}

fn nullable<T>(
    value: &Json,
    path: &str,
    read: impl Fn(&Json, &str) -> Checked<T>,
) -> Checked<Option<T>> {
    match value {
        Json::Null => Ok(None),
        other => read(other, path).map(Some),
    }
}

fn whole_list(value: &Json, path: &str, min_item: i64, min_len: usize) -> Checked<Vec<i64>> {
    list(value, path, min_len, |v, p| whole(v, p, min_item))
}

/// `trt`: the TensorRT build an engine was made by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtRecord {
    /// `tensorrt.__version__`, `11.5.0.63`.
    pub version: String,
    /// `getInferLibVersion()`: major x 10000 + minor x 100 + patch.
    pub lib_version: i64,
    /// The CUDA flavour of the wheel, `cu13`.
    pub cuda: String,
}

/// `card`: the card the engine was built on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardRecord {
    /// `8.6`.
    pub compute_capability: String,
    /// The NVML name.
    pub name: String,
}

/// `build`: how the plan was made (only what the engine checks is kept).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildRecord {
    /// `fp16` or `fp32`.
    pub precision: String,
    /// Whether FP32 layers may run on TF32 tensor cores.
    pub tf32: bool,
    /// The recipe number (`RECIPE_VERSION`).
    pub recipe: i64,
}

/// One input of the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputRecord {
    /// The tensor's name.
    pub name: String,
    /// `uint8`.
    pub dtype: String,
    /// `[-1, 3, -1, -1]`.
    pub shape: Vec<i64>,
}

/// One output of the engine and the identity of the buffer it fills.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputRecord {
    /// The tensor's name.
    pub name: String,
    /// `float32`.
    pub dtype: String,
    /// `[-1, rows, C]`, `-1` where dynamic.
    pub shape: Vec<i64>,
    /// The buffer it fills: `box` or `cls`.
    pub role: String,
    /// The stride of each level, in the order the levels' rows follow each other.
    pub levels: Vec<i64>,
}

/// The input shapes `(height, width)` a profile serves: `min` and `max` bound each axis, `opt` is
/// the shape the kernels are tuned for (TensorRT developer guide, "Optimization Profiles"). A fixed
/// shape is the range with the three equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShapeRange {
    /// The smallest height and width.
    pub min: (usize, usize),
    /// The shape the kernels are tuned for.
    pub opt: (usize, usize),
    /// The largest height and width.
    pub max: (usize, usize),
}

impl ShapeRange {
    /// The range of one shape.
    #[must_use]
    pub fn fixed(shape: (usize, usize)) -> Self {
        Self {
            min: shape,
            opt: shape,
            max: shape,
        }
    }

    /// The one shape of a fixed range; `None` for a range that varies a side.
    #[must_use]
    pub fn only(&self) -> Option<(usize, usize)> {
        (self.min == self.max).then_some(self.min)
    }

    /// Whether `(h, w)` lies inside the range on both axes.
    #[must_use]
    pub fn contains(&self, (h, w): (usize, usize)) -> bool {
        (self.min.0..=self.max.0).contains(&h) && (self.min.1..=self.max.1).contains(&w)
    }
}

/// One fixed range per shape of `shapes`: the profiles of an engine built for fixed input shapes.
#[must_use]
pub fn fixed_profiles(shapes: &[(usize, usize)]) -> Vec<ShapeRange> {
    shapes.iter().copied().map(ShapeRange::fixed).collect()
}

/// `HxW..HxW (opt HxW)`: how a refusal prints the range (`ShapeRange.text` of `engine_key.py`).
impl std::fmt::Display for ShapeRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (lo, opt, hi) = (self.min, self.opt, self.max);
        write!(
            f,
            "{}x{}..{}x{} (opt {}x{})",
            lo.0, lo.1, hi.0, hi.1, opt.0, opt.1
        )
    }
}

/// One optimisation profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileRecord {
    /// `shape_min`, `shape_opt`, `shape_max`.
    pub shapes: ShapeRange,
    /// Smallest batch.
    pub min: i64,
    /// The batch the tactics were tuned for.
    pub opt: i64,
    /// Largest batch.
    pub max: i64,
    /// `getDeviceMemorySizeForProfileV2`.
    pub device_memory_bytes: i64,
    /// Each output's shape at `shape_max` and the largest batch.
    pub outputs: Vec<(String, Vec<i64>)>,
}

/// What an `engine.json` says, read and validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineRecord {
    /// The repository name.
    pub model: String,
    /// The repository version.
    pub version: i64,
    /// The family name.
    pub family: String,
    /// The publisher's checkpoint.
    pub source_sha256: String,
    /// `model.json` of the converted weights.
    pub model_json_sha256: String,
    /// `model.safetensors`.
    pub safetensors_sha256: String,
    /// The TensorRT build.
    pub trt: TrtRecord,
    /// The card.
    pub card: CardRecord,
    /// The build settings.
    pub build: BuildRecord,
    /// The inputs.
    pub inputs: Vec<InputRecord>,
    /// The outputs, in the engine's order.
    pub outputs: Vec<OutputRecord>,
    /// The profiles.
    pub profiles: Vec<ProfileRecord>,
    /// The plan's digest.
    pub plan_sha256: String,
    /// The plan's size.
    pub plan_bytes: i64,
    /// `getEngineStat(kTOTAL_WEIGHTS_SIZE)`.
    pub weights_bytes: i64,
    /// When it was built (decides between two current engines).
    pub built_at: String,
    /// The folder name the inputs of the build give.
    pub key: String,
}

fn trt_record(value: &Json, path: &str) -> Checked<TrtRecord> {
    let mut f = Fields::of(value, path)?;
    let (v, p) = f.take("version")?;
    let version = shaped(v, &p, |s| dotted(s, 4))?;
    let (v, p) = f.take("lib_version")?;
    let lib_version = whole(v, &p, 10_000)?;
    let (v, p) = f.take("cuda")?;
    let cuda = shaped(v, &p, |s| {
        s.strip_prefix("cu")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
    })?;
    f.done()?;
    Ok(TrtRecord {
        version,
        lib_version,
        cuda,
    })
}

fn card_record(value: &Json, path: &str) -> Checked<CardRecord> {
    let mut f = Fields::of(value, path)?;
    let (v, p) = f.take("compute_capability")?;
    let compute_capability = shaped(v, &p, |s| dotted(s, 2))?;
    let (v, p) = f.take("name")?;
    let name = text(v, &p)?;
    f.done()?;
    Ok(CardRecord {
        compute_capability,
        name,
    })
}

fn autocast(value: &Json, path: &str) -> Checked<()> {
    let mut f = Fields::of(value, path)?;
    for name in ["data_max", "init_max"] {
        let (v, p) = f.take(name)?;
        whole(v, &p, 1)?;
    }
    let (v, p) = f.take("nodes_to_exclude")?;
    list(v, &p, 0, text)?;
    let (v, p) = f.take("reason")?;
    text(v, &p)?;
    f.done()
}

fn build_record(value: &Json, path: &str) -> Checked<BuildRecord> {
    let mut f = Fields::of(value, path)?;
    let (v, p) = f.take("precision")?;
    let precision = literal(v, &p, &["fp16", "fp32"])?;
    let (v, p) = f.take("tf32")?;
    let tf32 = boolean(v, &p)?;
    let (v, p) = f.take("autocast")?;
    let baked_autocast = nullable(v, &p, autocast)?.is_some();
    let (v, p) = f.take("optimization_level")?;
    if whole(v, &p, 0)? > 5 {
        return Err(Bad::Invalid(p));
    }
    let (v, p) = f.take("recipe")?;
    let recipe = whole(v, &p, 1)?;
    let (v, p) = f.take("calibration_sha256")?;
    let baked_calibration = nullable(v, &p, sha)?.is_some();
    let (v, p) = f.take("tool")?;
    sha(v, &p)?;
    f.done()?;
    // an fp16 engine records its AutoCast settings and calibration; fp32 has none
    if (precision == "fp16") != (baked_autocast && baked_calibration) {
        return Err(Bad::Invalid(path.to_owned()));
    }
    Ok(BuildRecord {
        precision,
        tf32,
        recipe,
    })
}

/// The fields every IO tensor has: name, dtype, shape.
fn io_common(f: &mut Fields<'_>) -> Checked<(String, String, Vec<i64>)> {
    let (v, p) = f.take("name")?;
    let name = text(v, &p)?;
    let (v, p) = f.take("dtype")?;
    let dtype = text(v, &p)?;
    let (v, p) = f.take("shape")?;
    let shape = whole_list(v, &p, i64::MIN, 0)?;
    Ok((name, dtype, shape))
}

fn input_record(value: &Json, path: &str) -> Checked<InputRecord> {
    let mut f = Fields::of(value, path)?;
    let (name, dtype, shape) = io_common(&mut f)?;
    let (v, p) = f.take("layout")?;
    literal(v, &p, &["nchw"])?;
    f.done()?;
    Ok(InputRecord { name, dtype, shape })
}

fn output_record(value: &Json, path: &str) -> Checked<OutputRecord> {
    let mut f = Fields::of(value, path)?;
    let (name, dtype, shape) = io_common(&mut f)?;
    let (v, p) = f.take("layout")?;
    literal(v, &p, &["nrc"])?;
    let (v, p) = f.take("role")?;
    let role = text(v, &p)?;
    let (v, p) = f.take("levels")?;
    let levels = whole_list(v, &p, 1, 1)?;
    let (v, p) = f.take("sources")?;
    list(v, &p, 1, text)?;
    f.done()?;
    Ok(OutputRecord {
        name,
        dtype,
        shape,
        role,
        levels,
    })
}

fn io_records(value: &Json, path: &str) -> Checked<(Vec<InputRecord>, Vec<OutputRecord>)> {
    let mut f = Fields::of(value, path)?;
    let (v, p) = f.take("inputs")?;
    let inputs = list(v, &p, 1, input_record)?;
    let (v, p) = f.take("outputs")?;
    let outputs = list(v, &p, 1, output_record)?;
    f.done()?;
    Ok((inputs, outputs))
}

fn cut_entry(value: &Json, path: &str) -> Checked<()> {
    let mut f = Fields::of(value, path)?;
    for name in ["tensor", "buffer"] {
        let (v, p) = f.take(name)?;
        text(v, &p)?;
    }
    let (v, p) = f.take("shape")?;
    whole_list(v, &p, i64::MIN, 0)?;
    let (v, p) = f.take("dtype")?;
    text(v, &p)?;
    f.done()
}

fn output_shape(value: &Json, path: &str) -> Checked<(String, Vec<i64>)> {
    let mut f = Fields::of(value, path)?;
    let (v, p) = f.take("name")?;
    let name = text(v, &p)?;
    let (v, p) = f.take("shape")?;
    let shape = whole_list(v, &p, 1, 1)?;
    f.done()?;
    Ok((name, shape))
}

/// `Pair`: a list of exactly two strict integers, `[h, w]`.
fn pair(f: &mut Fields<'_>, name: &'static str) -> Checked<(i64, i64)> {
    let (v, p) = f.take(name)?;
    match whole_list(v, &p, i64::MIN, 0)?[..] {
        [h, w] => Ok((h, w)),
        _ => Err(Bad::Invalid(p)),
    }
}

fn profile_record(value: &Json, path: &str) -> Checked<ProfileRecord> {
    let mut f = Fields::of(value, path)?;
    let shape_min = pair(&mut f, "shape_min")?;
    let shape_opt = pair(&mut f, "shape_opt")?;
    let shape_max = pair(&mut f, "shape_max")?;
    let (v, p) = f.take("min")?;
    let min = whole(v, &p, 1)?;
    let (v, p) = f.take("opt")?;
    let opt = whole(v, &p, i64::MIN)?;
    let (v, p) = f.take("max")?;
    let max = whole(v, &p, i64::MIN)?;
    let (v, p) = f.take("device_memory_bytes")?;
    let device_memory_bytes = whole(v, &p, 0)?;
    let (v, p) = f.take("outputs")?;
    let outputs = list(v, &p, 0, output_shape)?;
    f.done()?;
    let ordered = |axis: fn(&(i64, i64)) -> i64| {
        axis(&shape_min) >= 1
            && axis(&shape_min) <= axis(&shape_opt)
            && axis(&shape_opt) <= axis(&shape_max)
    };
    if !(min <= opt && opt <= max && ordered(|s| s.0) && ordered(|s| s.1)) {
        return Err(Bad::Invalid(path.to_owned()));
    }
    // every side is at least 1 here, so each is a size
    let sized = |(h, w): (i64, i64)| (h.unsigned_abs() as usize, w.unsigned_abs() as usize);
    Ok(ProfileRecord {
        shapes: ShapeRange {
            min: sized(shape_min),
            opt: sized(shape_opt),
            max: sized(shape_max),
        },
        min,
        opt,
        max,
        device_memory_bytes,
        outputs,
    })
}

/// The fields `engine.json` has, in definition order, as each is read.
struct Document<'a> {
    fields: Fields<'a>,
}

impl Document<'_> {
    fn next<T>(
        &mut self,
        name: &'static str,
        read: impl Fn(&Json, &str) -> Checked<T>,
    ) -> Checked<T> {
        let (v, p) = self.fields.take(name)?;
        read(v, &p)
    }
}

fn record(value: &Json) -> Checked<EngineRecord> {
    let mut d = Document {
        fields: Fields::of(value, "")?,
    };
    d.next("schema_version", |v, p| whole(v, p, i64::MIN))?;
    let model = d.next("model", text)?;
    let version = d.next("version", |v, p| whole(v, p, 1))?;
    let family = d.next("family", text)?;
    let source_sha256 = d.next("source_sha256", sha)?;
    d.next("onnx_sha256", sha)?;
    let model_json_sha256 = d.next("model_json_sha256", sha)?;
    let safetensors_sha256 = d.next("safetensors_sha256", sha)?;
    let trt = d.next("trt", trt_record)?;
    let card = d.next("card", card_record)?;
    let build = d.next("build", build_record)?;
    let (inputs, outputs) = d.next("io", io_records)?;
    d.next("cut", |v, p| list(v, p, 0, cut_entry))?;
    let profiles = d.next("profiles", |v, p| list(v, p, 1, profile_record))?;
    let plan_sha256 = d.next("plan_sha256", sha)?;
    let plan_bytes = d.next("plan_bytes", |v, p| whole(v, p, 1))?;
    let weights_bytes = d.next("weights_bytes", |v, p| whole(v, p, 0))?;
    let built_at = d.next("built_at", |v, p| shaped(v, p, timestamp))?;
    d.fields.done()?;
    Ok(EngineRecord {
        model,
        version,
        family,
        source_sha256,
        model_json_sha256,
        safetensors_sha256,
        trt,
        card,
        build,
        inputs,
        outputs,
        profiles,
        plan_sha256,
        plan_bytes,
        weights_bytes,
        built_at,
        key: key_name(value),
    })
}

/// Why a document is refused: `Corrupt` with the text, or `Stale` for another schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// The document is malformed; the normative text.
    Corrupt(String),
    /// A readable document of another schema version.
    OtherSchema(i64),
}

/// The engine record of `text`.
///
/// # Errors
///
/// [`ReadError::Corrupt`] with the normative text, or [`ReadError::OtherSchema`].
pub fn read_engine_json(text: &str) -> Result<EngineRecord, ReadError> {
    let document = parse(text).map_err(ReadError::Corrupt)?;
    let Json::Object(fields) = &document else {
        return Err(ReadError::Corrupt("wrong type at $".to_owned()));
    };
    match fields.iter().find(|(k, _)| k == "schema_version") {
        None => {
            return Err(ReadError::Corrupt(
                "missing field schema_version".to_owned(),
            ));
        }
        Some((_, Json::Int(SCHEMA_VERSION))) => {}
        Some((_, Json::Int(other))) => return Err(ReadError::OtherSchema(*other)),
        Some(_) => {
            return Err(ReadError::Corrupt(
                "wrong type at schema_version".to_owned(),
            ));
        }
    }
    record(&document).map_err(|bad| ReadError::Corrupt(bad.text()))
}

/// The inputs of the build in `document` (a valid `engine.json`): `source_sha256`, `onnx_sha256`,
/// `safetensors_sha256`, `trt`, `card`, `build` without `tool`, `profiles` as [`PROFILE_KEYED`].
fn keyed(document: &Json) -> Json {
    let Json::Object(fields) = document else {
        return Json::Null;
    };
    let get = |name: &str| {
        fields
            .iter()
            .find(|(k, _)| k == name)
            .map_or(Json::Null, |(_, v)| v.clone())
    };
    let only = |value: Json, keep: &[&str]| match value {
        Json::Object(f) => Json::Object(
            f.into_iter()
                .filter(|(k, _)| keep.contains(&k.as_str()))
                .collect(),
        ),
        other => other,
    };
    let build = only(
        get("build"),
        &[
            "precision",
            "tf32",
            "autocast",
            "optimization_level",
            "recipe",
            "calibration_sha256",
        ],
    );
    let profiles = match get("profiles") {
        Json::Array(items) => {
            Json::Array(items.into_iter().map(|p| only(p, &PROFILE_KEYED)).collect())
        }
        other => other,
    };
    let mut out: Vec<(String, Json)> = ["source_sha256", "onnx_sha256", "safetensors_sha256"]
        .into_iter()
        .chain(["trt", "card"])
        .map(|name| (name.to_owned(), get(name)))
        .collect();
    out.push(("build".to_owned(), build));
    out.push(("profiles".to_owned(), profiles));
    Json::Object(out)
}

/// The SHA-256 (hex) of the canonical text of the inputs of the build.
fn key_digest(document: &Json) -> String {
    Sha256::digest(canonical(&keyed(document)).as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn key_name(document: &Json) -> String {
    let mut digest = key_digest(document);
    digest.truncate(KEY_LENGTH);
    digest
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    const GOLDEN: &str = include_str!("../../../tests/golden/trt_engine_cases.json");

    #[test]
    fn the_key_is_the_digest_of_the_canonical_text_of_the_golden_examples() {
        let golden: Value = serde_json::from_str(GOLDEN).expect("the golden file");
        let examples = golden["key_examples"].as_array().expect("examples");
        assert!(examples.len() >= 2);
        for example in examples {
            let text = serde_json::to_string(&example["engine"]).expect("a document");
            let document = parse(&text).expect("parses");
            assert_eq!(
                canonical(&keyed(&document)),
                example["canonical_text"].as_str().expect("text")
            );
            assert_eq!(
                key_digest(&document),
                example["digest"].as_str().expect("digest")
            );
            let read = read_engine_json(&text).expect("a valid engine.json");
            assert_eq!(read.key, example["key"].as_str().expect("key"));
        }
    }
}
