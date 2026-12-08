//! The stream facts of a video and the hints of a timed-metadata track, from the first ExifTool
//! pass (`-j -G1 -n -u -b`, no frame decoded).
//!
//! The tags are those of <https://exiftool.org/TagNames/QuickTime.html>: `MajorBrand`,
//! `Duration`, `Rotation` (the composite of the track's `MatrixStructure`), and per track
//! (`Track<n>:`) the visual sample description (`CompressorID`, `SourceImageWidth`,
//! `SourceImageHeight`, `VideoFrameRate`, `AVCConfiguration`, `ColorRepresentation`'s
//! `TransferCharacteristics`) and the audio sample description (`AudioFormat`). ExifTool 12.76
//! does not decode the `hvcC`, `av1C` and `esds` boxes of a track, so they are read as the bytes of
//! `Unknown_hvcC`, `Unknown_av1C` and `Unknown_esds` (`-u -b`).

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::codec::{audio_codec_string, video_bit_depth, video_codec_string};
use super::entry::EntryBoxes;
use crate::exiftool::Tags;

/// The tags of the first pass.
pub(super) const FIRST_PASS_TAGS: [&str; 21] = [
    "QuickTime:MajorBrand",
    "QuickTime:Duration",
    "TrackDuration",
    "Rotation",
    "CompressorID",
    "SourceImageWidth",
    "SourceImageHeight",
    "VideoFrameRate",
    "AVCConfiguration",
    "Unknown_hvcC",
    "Unknown_av1C",
    "TransferCharacteristics",
    "AudioFormat",
    "Unknown_esds",
    "MetaFormat",
    "HandlerType",
    "GPSDataList",
    "GPSDataList2",
    "Make",
    "Model",
    "ContentIdentifier",
];

/// Handler types of tracks that can carry text with a position (drone and dashcam subtitles).
const TEXT_HANDLERS: [&str; 3] = ["text", "sbtl", "subt"];
const MAKE_KEYS: [&str; 3] = ["Keys:Make", "UserData:Make", "QuickTime:Make"];
const MODEL_KEYS: [&str; 3] = ["Keys:Model", "UserData:Model", "QuickTime:Model"];
const CONTENT_ID_KEYS: [&str; 2] = ["Keys:ContentIdentifier", "QuickTime:ContentIdentifier"];
const HLG: i64 = 18;
const PQ: i64 = 16;

/// The bytes of a file's start [`Container::of_head`] needs to decide.
pub const HEAD_BYTES: usize = 12;

/// The container family of the file, from its major brand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    /// ISO base media (`isom`, `mp41`, `mp42`, `M4V `, ...).
    Mp4,
    /// QuickTime (`qt  `).
    Mov,
    /// 3GPP and 3GPP2 (`3gp4`, `3g2a`, ...).
    ThreeGp,
}

impl Container {
    /// The wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::ThreeGp => "3gp",
        }
    }

    /// The file extension the library lists this container under (`examples/formats/accepted.tsv`).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => ".mp4",
            Self::Mov => ".mov",
            Self::ThreeGp => ".3gp",
        }
    }

    /// The container a file's first bytes name, `None` for anything else (a photo, an audio-only
    /// brand the library does not list, a type of file the library does not take as a video).
    ///
    /// An ISO base media file (ISO/IEC 14496-12) starts with an `ftyp` box: a 4-byte size, `ftyp`,
    /// then the major brand; a HEIC or AVIF photo has the same box with a brand of its own (`heic`,
    /// `mif1`, `avif`), which no container maps. A QuickTime movie may open with its `wide`, `mdat`
    /// or `moov` atom and carry no `ftyp` (the layout QuickTime itself wrote before ISO base media,
    /// <https://developer.apple.com/documentation/quicktime-file-format>). At least [`HEAD_BYTES`]
    /// bytes are needed to decide; a shorter head is `None`.
    #[must_use]
    pub fn of_head(head: &[u8]) -> Option<Self> {
        match head.get(4..8)? {
            b"ftyp" => Self::from_brand(std::str::from_utf8(head.get(8..12)?).ok()?),
            b"moov" | b"mdat" | b"wide" => Some(Self::Mov),
            _ => None,
        }
    }

    fn from_brand(brand: &str) -> Option<Self> {
        let brand = brand.trim();
        if brand == "qt" {
            Some(Self::Mov)
        } else if brand.starts_with("3g") {
            Some(Self::ThreeGp)
        } else if brand.starts_with("iso")
            || brand.starts_with("mp4")
            || ["mp41", "mp42", "avc1", "M4V", "M4A", "M4P", "dash", "MSNV"].contains(&brand)
        {
            Some(Self::Mp4)
        } else {
            None
        }
    }
}

/// The transfer characteristics of the video, from the `colr` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    /// Anything that is neither HLG nor PQ.
    Sdr,
    /// BT.2100 HLG, ARIB STD-B67 (characteristics 18).
    Hlg,
    /// SMPTE ST 2084, BT.2100 PQ (characteristics 16).
    Pq,
}

impl Transfer {
    fn from_characteristics(value: i64) -> Self {
        match value {
            HLG => Self::Hlg,
            PQ => Self::Pq,
            _ => Self::Sdr,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Sdr => "sdr",
            Self::Hlg => "hlg",
            Self::Pq => "pq",
        }
    }
}

/// The video stream of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoStream {
    /// The sample entry (`avc1`, `hvc1`, `hev1`, ...), as read.
    pub fourcc: String,
    /// The RFC 6381 `codecs` value, `None` when it cannot be built.
    pub codec_string: Option<String>,
    /// Bits per luma sample, when known.
    pub bit_depth: Option<u8>,
    /// The transfer characteristics, `None` when the file has no `colr` box.
    pub transfer: Option<Transfer>,
}

impl VideoStream {
    /// Whether a fact the sample entry's boxes can give is still missing.
    pub(super) const fn lacks_entry_facts(&self) -> bool {
        self.codec_string.is_none() || self.bit_depth.is_none() || self.transfer.is_none()
    }

    /// Fill what ExifTool did not give from the boxes read from the file itself (`entry`); what it did give stays.
    pub(super) fn fill_from(&mut self, entry: &EntryBoxes) {
        let (avcc, hvcc, av1c) = (
            entry.avcc.as_deref(),
            entry.hvcc.as_deref(),
            entry.av1c.as_deref(),
        );
        if self.codec_string.is_none() {
            self.codec_string = video_codec_string(&self.fourcc, avcc, hvcc, av1c);
        }
        if self.bit_depth.is_none() {
            self.bit_depth = video_bit_depth(&self.fourcc, avcc, hvcc, av1c);
        }
        if self.transfer.is_none() {
            self.transfer = entry
                .transfer
                .map(|code| Transfer::from_characteristics(i64::from(code)));
        }
    }
}

/// The first audio stream of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioStream {
    /// The sample entry (`mp4a`, `ac-3`, ...), as read.
    pub fourcc: String,
    /// The RFC 6381 `codecs` value, `None` when it cannot be built.
    pub codec_string: Option<String>,
}

/// What the first pass reads of a file's streams.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Streams {
    /// The seconds the file plays: its longest video or audio track, else the movie header's duration.
    pub duration_s: Option<f64>,
    /// The coded width of the video.
    pub width: Option<u32>,
    /// The coded height of the video.
    pub height: Option<u32>,
    /// The frame rate of the video.
    pub frame_rate: Option<f64>,
    /// The clockwise rotation the display matrix asks for: 0, 90, 180 or 270.
    pub rotation_deg: Option<u16>,
    /// The container.
    pub container: Option<Container>,
    /// The video stream.
    pub video: Option<VideoStream>,
    /// The first audio stream.
    pub audio: Option<AudioStream>,
    /// Seconds from the start of the container's movie timeline to the file's presentation start (FFmpeg's
    /// `start_time`): 0 unless every audio and video track opens with an empty edit. Not read for a file that is not
    /// an ISO base media or QuickTime movie, or whose tracks the box walk could not read (`tracks/start.rs`).
    pub start_offset_s: Option<f64>,
}

/// Facts about a file's timed metadata that the second pass needs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct Hints {
    /// A track or atom that may hold timed positions: the second pass is worth running.
    pub(super) timed_metadata: bool,
    /// The file has a GoPro `gpmd` track, whose speeds ExifTool prints in m/s before 13.04 and in
    /// km/h from it (`gopro_speed_unit`); the other formats' are in km/h unless a reference says
    /// otherwise.
    pub(super) gopro: bool,
    /// Make and model.
    pub(super) device: Option<String>,
    /// The Apple content identifier that pairs a Live Photo's clip with its still.
    pub(super) content_identifier: Option<String>,
}

fn text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn first_text(tags: &Tags, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| tags.get(*k).and_then(text))
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}

/// The bytes of a `-b` tag: `base64:<data>`.
fn bytes_of(value: &Value) -> Option<Vec<u8>> {
    STANDARD
        .decode(value.as_str()?.strip_prefix("base64:")?)
        .ok()
}

/// `(track number, tag name)` of a key `Track<n>:<tag>`.
fn track_key(key: &str) -> Option<(u32, &str)> {
    let (group, tag) = key.split_once(':')?;
    Some((group.strip_prefix("Track")?.parse().ok()?, tag))
}

/// The lowest track number whose tags include `tag`.
fn first_track_with(tags: &Tags, tag: &str) -> Option<u32> {
    tags.keys()
        .filter_map(|k| track_key(k))
        .filter(|(_, name)| *name == tag)
        .map(|(n, _)| n)
        .min()
}

fn of_track<'a>(tags: &'a Tags, track: u32, tag: &str) -> Option<&'a Value> {
    tags.get(&format!("Track{track}:{tag}"))
}

fn number(value: Option<&Value>) -> Option<f64> {
    value?.as_f64().filter(|v| v.is_finite())
}

fn dimension(value: Option<&Value>) -> Option<u32> {
    let v = number(value)?;
    (v >= 1.0 && v <= f64::from(u32::MAX)).then(|| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked above"
        )]
        let n = v.round() as u32;
        n
    })
}

fn rotation(tags: &Tags) -> Option<u16> {
    let degrees = number(tags.get("Composite:Rotation"))?.round();
    [0.0, 90.0, 180.0, 270.0]
        .iter()
        .position(|d| (degrees.rem_euclid(360.0) - d).abs() < f64::EPSILON)
        .and_then(|i| u16::try_from(i * 90).ok())
}

fn video_of(tags: &Tags, track: u32) -> Option<VideoStream> {
    let fourcc = of_track(tags, track, "CompressorID").and_then(text)?;
    let avcc = of_track(tags, track, "AVCConfiguration").and_then(bytes_of);
    let hvcc = of_track(tags, track, "Unknown_hvcC").and_then(bytes_of);
    let av1c = of_track(tags, track, "Unknown_av1C").and_then(bytes_of);
    let transfer = number(of_track(tags, track, "TransferCharacteristics"))
        .map(|v| Transfer::from_characteristics(v.round() as i64));
    Some(VideoStream {
        codec_string: video_codec_string(
            &fourcc,
            avcc.as_deref(),
            hvcc.as_deref(),
            av1c.as_deref(),
        ),
        bit_depth: video_bit_depth(&fourcc, avcc.as_deref(), hvcc.as_deref(), av1c.as_deref()),
        transfer,
        fourcc,
    })
}

fn audio_of(tags: &Tags, track: u32) -> Option<AudioStream> {
    let fourcc = of_track(tags, track, "AudioFormat").and_then(text)?;
    let esds = of_track(tags, track, "Unknown_esds").and_then(bytes_of);
    Some(AudioStream {
        codec_string: audio_codec_string(&fourcc, esds.as_deref()),
        fourcc,
    })
}

fn device_of(tags: &Tags) -> Option<String> {
    let make = first_text(tags, &MAKE_KEYS);
    let model = first_text(tags, &MODEL_KEYS);
    match (make, model) {
        (Some(make), Some(model)) if model.starts_with(&make) => Some(model),
        (Some(make), Some(model)) => Some(format!("{make} {model}")),
        (one, other) => one.or(other),
    }
}

fn hints_of(tags: &Tags) -> Hints {
    let mut hints = Hints {
        device: device_of(tags),
        content_identifier: first_text(tags, &CONTENT_ID_KEYS),
        ..Hints::default()
    };
    for (key, value) in tags {
        let tag = key.rsplit_once(':').map_or(key.as_str(), |(_, t)| t);
        match tag {
            "MetaFormat" => {
                hints.timed_metadata = true;
                hints.gopro |= value.as_str() == Some("gpmd");
            }
            "GPSDataList" | "GPSDataList2" => hints.timed_metadata = true,
            "HandlerType" => {
                hints.timed_metadata |= value.as_str().is_some_and(|h| TEXT_HANDLERS.contains(&h));
            }
            _ => {}
        }
    }
    hints
}

/// The seconds a file plays. The movie header holds the length of the longest track of any kind, so a data or
/// subtitle track longer than the picture stretches it (a clip that plays 30 s can say 770 s), and the storyboard,
/// the analysis windows and the scrub bar would be laid out over time the video does not have. The length is the
/// longest `TrackDuration` of a video or an audio track (it follows the track's edit list); a file with none of
/// them gives the movie header's.
fn playing_duration(tags: &Tags) -> Option<f64> {
    let longest = tags
        .keys()
        .filter_map(|k| track_key(k))
        .filter(|(_, name)| matches!(*name, "CompressorID" | "AudioFormat"))
        .filter_map(|(n, _)| number(of_track(tags, n, "TrackDuration")))
        .filter(|d| *d > 0.0)
        .fold(None, |best: Option<f64>, d| {
            Some(best.map_or(d, |b| b.max(d)))
        });
    longest.or_else(|| number(tags.get("QuickTime:Duration")).filter(|d| *d >= 0.0))
}

/// The streams and hints of one first-pass answer.
pub(super) fn read_streams(tags: &Tags) -> (Streams, Hints) {
    let video_track = first_track_with(tags, "CompressorID");
    let audio_track = first_track_with(tags, "AudioFormat");
    let video = video_track.and_then(|t| video_of(tags, t));
    let container = match tags.get("QuickTime:MajorBrand").and_then(text) {
        Some(brand) => Container::from_brand(&brand),
        // A QuickTime movie may open with its `wide`/`mdat`/`moov` atoms and carry no `ftyp` (the layout
        // QuickTime itself wrote before ISO base media), so it has no brand: with a video track it is a MOV.
        None if video.is_some() => Some(Container::Mov),
        None => None,
    };
    let streams = Streams {
        duration_s: playing_duration(tags),
        width: video_track.and_then(|t| dimension(of_track(tags, t, "SourceImageWidth"))),
        height: video_track.and_then(|t| dimension(of_track(tags, t, "SourceImageHeight"))),
        frame_rate: video_track
            .and_then(|t| number(of_track(tags, t, "VideoFrameRate")))
            .filter(|r| *r > 0.0),
        rotation_deg: video.as_ref().and_then(|_| rotation(tags)),
        container,
        video,
        audio: audio_track.and_then(|t| audio_of(tags, t)),
        start_offset_s: None,
    };
    (streams, hints_of(tags))
}

impl Streams {
    /// The `streams` object of the `tracks` answer.
    #[must_use]
    pub fn document(&self) -> Value {
        json!({
            "duration_s": self.duration_s,
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "rotation_deg": self.rotation_deg,
            "start_offset_s": self.start_offset_s,
            "container": self.container.map(Container::name),
            "video": self.video.as_ref().map(|v| json!({
                "fourcc": v.fourcc,
                "codec_string": v.codec_string,
                "bit_depth": v.bit_depth,
                "transfer": v.transfer.map(Transfer::name),
            })),
            "audio": self.audio.as_ref().map(|a| json!({
                "fourcc": a.fourcc,
                "codec_string": a.codec_string,
            })),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(value: &Value) -> Tags {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn brands_map_to_the_three_containers() {
        for (brand, want) in [
            ("isom", Some(Container::Mp4)),
            ("mp42", Some(Container::Mp4)),
            ("M4V ", Some(Container::Mp4)),
            ("qt  ", Some(Container::Mov)),
            ("3gp4", Some(Container::ThreeGp)),
            ("3g2a", Some(Container::ThreeGp)),
            ("zzzz", None),
        ] {
            assert_eq!(Container::from_brand(brand), want, "{brand}");
        }
    }

    fn ftyp(brand: [u8; 4]) -> Vec<u8> {
        [&[0, 0, 0, 0x18][..], b"ftyp", &brand, &[0; 12]].concat()
    }

    #[test]
    fn the_first_bytes_of_a_video_name_its_container_and_those_of_a_photo_name_none() {
        for (brand, want) in [
            (b"isom", Some(Container::Mp4)),
            (b"mp42", Some(Container::Mp4)),
            (b"qt  ", Some(Container::Mov)),
            (b"3gp4", Some(Container::ThreeGp)),
            (b"heic", None),
            (b"mif1", None),
            (b"avif", None),
        ] {
            assert_eq!(Container::of_head(&ftyp(*brand)), want, "{brand:?}");
        }
        assert_eq!(Container::Mp4.extension(), ".mp4");
        assert_eq!(Container::Mov.extension(), ".mov");
        assert_eq!(Container::ThreeGp.extension(), ".3gp");
    }

    #[test]
    fn a_quicktime_movie_that_opens_with_an_atom_and_no_ftyp_is_a_mov() {
        for atom in [b"moov", b"mdat", b"wide"] {
            let head = [&[0, 0, 0, 8][..], atom, &[0; 4]].concat();
            assert_eq!(Container::of_head(&head), Some(Container::Mov));
        }
    }

    #[test]
    fn a_jpeg_a_png_and_a_head_too_short_to_decide_name_no_container() {
        let jpeg = [
            0xFF, 0xD8, 0xFF, 0xE0, 0, 0x10, b'J', b'F', b'I', b'F', 0, 1,
        ];
        let png = [
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D,
        ];
        assert_eq!(Container::of_head(&jpeg), None);
        assert_eq!(Container::of_head(&png), None);
        assert_eq!(Container::of_head(b"\0\0\0\x18ftyp"), None);
        assert_eq!(Container::of_head(&[]), None);
    }

    #[test]
    fn a_quicktime_movie_with_no_ftyp_brand_is_a_mov_when_it_has_a_video_track() {
        let clip = tags(&json!({
            "QuickTime:Duration": 1.6,
            "Track1:CompressorID": "hvc1",
            "Track1:SourceImageWidth": 1920,
            "Track1:SourceImageHeight": 1440,
        }));
        assert_eq!(read_streams(&clip).0.container, Some(Container::Mov));
        let no_video = tags(&json!({"QuickTime:Duration": 1.6, "Track2:AudioFormat": "lpcm"}));
        assert_eq!(read_streams(&no_video).0.container, None);
    }

    /// `exiftool -j -G1 -n -u` on a 30 s clip that carries a data track 770 s long: the movie header says 770 s, but
    /// the clip plays 30 s (the video and audio tracks), and every grid made from the length (previews, windows) must
    /// follow what plays.
    #[test]
    fn the_length_is_what_the_video_and_audio_tracks_play_not_the_movie_header() {
        let t = tags(&json!({
            "QuickTime:MajorBrand": "isom",
            "QuickTime:Duration": 770.032,
            "Track1:CompressorID": "avc1",
            "Track1:TrackDuration": 30,
            "Track2:AudioFormat": "mp4a",
            "Track2:TrackDuration": 30,
            "Track3:HandlerType": "sbtl",
            "Track3:TrackDuration": 27,
            "Track4:HandlerType": "meta",
            "Track4:TrackDuration": 770.032
        }));
        assert_eq!(read_streams(&t).0.duration_s, Some(30.0));
        let audio_longer = tags(&json!({
            "QuickTime:Duration": 12.0,
            "Track1:CompressorID": "avc1",
            "Track1:TrackDuration": 10.0,
            "Track2:AudioFormat": "mp4a",
            "Track2:TrackDuration": 12.0
        }));
        assert_eq!(read_streams(&audio_longer).0.duration_s, Some(12.0));
    }

    #[test]
    fn with_no_track_length_the_length_is_the_movie_headers() {
        let t = tags(&json!({
            "QuickTime:Duration": 1.6,
            "Track1:CompressorID": "hvc1"
        }));
        assert_eq!(read_streams(&t).0.duration_s, Some(1.6));
        let all_zero = tags(&json!({
            "QuickTime:Duration": 4.0,
            "Track1:CompressorID": "hvc1",
            "Track1:TrackDuration": 0
        }));
        assert_eq!(read_streams(&all_zero).0.duration_s, Some(4.0));
    }

    #[test]
    fn transfer_is_hlg_for_18_pq_for_16_and_sdr_otherwise() {
        assert_eq!(Transfer::from_characteristics(18), Transfer::Hlg);
        assert_eq!(Transfer::from_characteristics(16), Transfer::Pq);
        assert_eq!(Transfer::from_characteristics(1), Transfer::Sdr);
    }

    #[test]
    fn a_phone_clip_gives_its_facts_and_a_rotation() {
        let t = tags(&json!({
            "QuickTime:MajorBrand": "qt  ",
            "QuickTime:Duration": 12.5,
            "Composite:Rotation": 90,
            "Track1:CompressorID": "hvc1",
            "Track1:SourceImageWidth": 1920,
            "Track1:SourceImageHeight": 1080,
            "Track1:VideoFrameRate": 29.97,
            "Track1:TransferCharacteristics": 18,
            "Track2:AudioFormat": "mp4a",
            "Keys:Make": "Apple",
            "Keys:Model": "iPhone 15",
            "Keys:ContentIdentifier": "ABC-1",
            "Track3:HandlerType": "meta",
            "Track3:MetaFormat": "mebx"
        }));
        let (streams, hints) = read_streams(&t);
        assert_eq!(streams.rotation_deg, Some(90));
        assert_eq!((streams.width, streams.height), (Some(1920), Some(1080)));
        assert_eq!(streams.frame_rate, Some(29.97));
        assert_eq!(streams.container, Some(Container::Mov));
        let video = streams.video.unwrap();
        assert_eq!(
            (video.fourcc.as_str(), video.transfer),
            ("hvc1", Some(Transfer::Hlg))
        );
        assert_eq!(video.codec_string, None, "no hvcC bytes were read");
        assert_eq!(
            streams.audio.unwrap().codec_string.as_deref(),
            Some("mp4a.40.2")
        );
        assert!(hints.timed_metadata && !hints.gopro);
        assert_eq!(hints.device.as_deref(), Some("Apple iPhone 15"));
        assert_eq!(hints.content_identifier.as_deref(), Some("ABC-1"));
    }

    /// The tags of `exiftool -j -G1 -n -u -b` on an AV1 clip made by libsvtav1: `Unknown_av1C` is the box as base64.
    #[test]
    fn an_av1_clip_gives_its_codecs_value_from_the_av1c_box() {
        let t = tags(&json!({
            "QuickTime:MajorBrand": "isom",
            "Track1:CompressorID": "av01",
            "Track1:SourceImageWidth": 1920,
            "Track1:SourceImageHeight": 1080,
            "Track1:Unknown_av1C": "base64:gQgMAAoPAgAAQpVd/huAXwIEBAII"
        }));
        let video = read_streams(&t).0.video.unwrap();
        assert_eq!(video.codec_string.as_deref(), Some("av01.0.08M.08"));
        assert_eq!(video.bit_depth, Some(8));
    }

    /// An iPhone clip: ExifTool answers the compressor and nothing of the entry's boxes (`hvcC`, `colr`), so the
    /// facts come from the boxes read in the file. The `hvcC` is a Main 10 stream at level 5.1 as Apple writes it.
    #[test]
    fn the_entry_boxes_fill_what_exiftool_did_not_give_and_keep_what_it_did() {
        let mut hvcc = vec![0u8; 23];
        hvcc[..2].copy_from_slice(&[1, 0x02]);
        hvcc[2..6].copy_from_slice(&[0x20, 0, 0, 0]);
        hvcc[6] = 0xb0;
        hvcc[12] = 153;
        hvcc[17] = 0xfa;
        let entry = EntryBoxes {
            hvcc: Some(hvcc),
            transfer: Some(18),
            ..EntryBoxes::default()
        };
        let mut video = VideoStream {
            fourcc: "hvc1".into(),
            codec_string: None,
            bit_depth: None,
            transfer: None,
        };
        assert!(video.lacks_entry_facts());
        video.fill_from(&entry);
        assert_eq!(video.codec_string.as_deref(), Some("hvc1.2.4.L153.B0"));
        assert_eq!(
            (video.bit_depth, video.transfer),
            (Some(10), Some(Transfer::Hlg))
        );
        assert!(!video.lacks_entry_facts());
        let mut given = VideoStream {
            fourcc: "hvc1".into(),
            codec_string: Some("hvc1.1.6.L90.B0".into()),
            bit_depth: Some(8),
            transfer: Some(Transfer::Sdr),
        };
        given.fill_from(&entry);
        assert_eq!(given.codec_string.as_deref(), Some("hvc1.1.6.L90.B0"));
        assert_eq!(given.transfer, Some(Transfer::Sdr));
    }

    #[test]
    fn a_file_with_no_timed_track_has_no_hint_and_a_gopro_track_is_marked() {
        let plain = tags(&json!({"Track1:HandlerType": "vide", "Track2:HandlerType": "soun"}));
        assert!(!hints_of(&plain).timed_metadata);
        let gopro = tags(&json!({"Track3:MetaFormat": "gpmd"}));
        assert!(hints_of(&gopro).gopro);
        let drone = tags(&json!({"Track3:HandlerType": "sbtl"}));
        assert!(hints_of(&drone).timed_metadata);
    }

    #[test]
    fn a_rotation_that_is_not_a_right_angle_is_unknown() {
        let video = |r: f64| tags(&json!({"Track1:CompressorID": "avc1", "Composite:Rotation": r}));
        assert_eq!(read_streams(&video(270.0)).0.rotation_deg, Some(270));
        assert_eq!(read_streams(&video(-90.0)).0.rotation_deg, Some(270));
        assert_eq!(read_streams(&video(45.0)).0.rotation_deg, None);
    }

    #[test]
    fn a_file_without_streams_answers_nulls() {
        let (streams, _) = read_streams(&Tags::new());
        assert_eq!(streams, Streams::default());
        assert!(streams.document()["video"].is_null());
    }
}
