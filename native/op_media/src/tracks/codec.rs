//! The RFC 6381 `codecs` value of a video's streams, built from the bytes of the sample
//! description's configuration boxes. Pure functions: a value that cannot be built is `None`,
//! never a guess.
//!
//! - AVC: `avc1.PPCCLL`, the profile, the constraint flags and the level of the `avcC` box
//!   (ISO/IEC 14496-15, section 5.3.3.1; RFC 6381 section 3.3).
//! - HEVC: ISO/IEC 14496-15 Annex E, `<entry>.<space><profile>.<compatibility>.<tier><level>.<constraints>`
//!   from the `hvcC` box (section 8.3.3.1).
//! - AV1: `av01.<profile>.<level><tier>.<bit depth>`, the four mandatory fields of the codecs parameter
//!   string of the AV1 Codec ISO Media File Format Binding, section 5 (the `av1C` box is its section 2.3.3;
//!   <https://aomediacodec.github.io/av1-isobmff/>). The optional fields (monochrome, chroma subsampling,
//!   colour description) are left out: the specification gives each a default, and browsers read the short form.
//! - AAC: `mp4a.<object type indication in hex>.<audio object type>` from the `esds` box
//!   (RFC 6381 section 3.3; the MP4 registration authority's object type list).

use std::fmt::Write;

/// The video sample entries whose `codecs` value starts with the entry itself and an `avcC`
/// derived tail.
const AVC_ENTRIES: [&str; 4] = ["avc1", "avc2", "avc3", "avc4"];
const HEVC_ENTRIES: [&str; 2] = ["hvc1", "hev1"];
const AV1_ENTRY: &str = "av01";
/// The `avcC` profiles that only allow 8-bit luma: Baseline, Main, Extended and High.
const AVC_EIGHT_BIT_PROFILES: [u8; 4] = [66, 77, 88, 100];
const AAC_OBJECT_TYPE_INDICATION: u8 = 0x40;
const DEFAULT_AAC: &str = "mp4a.40.2";

/// The `codecs` value of the video stream of sample entry `fourcc` whose configuration box is
/// `avcc`, `hvcc` or `av1c`; `None` for an entry this does not know (`ProRes`, ...) or a box that is
/// too short or of another version.
#[must_use]
pub fn video_codec_string(
    fourcc: &str,
    avcc: Option<&[u8]>,
    hvcc: Option<&[u8]>,
    av1c: Option<&[u8]>,
) -> Option<String> {
    if AVC_ENTRIES.contains(&fourcc) {
        avc_codec_string(fourcc, avcc?)
    } else if HEVC_ENTRIES.contains(&fourcc) {
        hevc_codec_string(fourcc, hvcc?)
    } else if fourcc == AV1_ENTRY {
        av1_codec_string(av1c?)
    } else {
        None
    }
}

/// The bit depth of the luma samples: from the `hvcC` or `av1C` box, or, for AVC, only where the
/// profile fixes it to 8.
#[must_use]
pub fn video_bit_depth(
    fourcc: &str,
    avcc: Option<&[u8]>,
    hvcc: Option<&[u8]>,
    av1c: Option<&[u8]>,
) -> Option<u8> {
    if AVC_ENTRIES.contains(&fourcc) {
        let profile = *avcc.filter(|c| avc_box_ok(c))?.get(1)?;
        AVC_EIGHT_BIT_PROFILES.contains(&profile).then_some(8)
    } else if HEVC_ENTRIES.contains(&fourcc) {
        let config = hvcc.filter(|c| hevc_box_ok(c))?;
        Some((config.get(17)? & 0x07) + 8)
    } else if fourcc == AV1_ENTRY {
        av1_bit_depth(av1c.filter(|c| av1_box_ok(c))?)
    } else {
        None
    }
}

fn avc_box_ok(config: &[u8]) -> bool {
    config.len() >= 4 && config[0] == 1
}

fn hevc_box_ok(config: &[u8]) -> bool {
    config.len() >= 18 && config[0] == 1
}

/// `marker(1) = 1` and `version(7) = 1`, then the three bytes this reads (section 2.3.3).
fn av1_box_ok(config: &[u8]) -> bool {
    config.len() >= 4 && config[0] == 0x81
}

/// 8, 10 or 12: `high_bitdepth` and `twelve_bit` of the third byte (section 5, the `DD` field).
fn av1_bit_depth(config: &[u8]) -> Option<u8> {
    let flags = *config.get(2)?;
    Some(match (flags & 0x40 != 0, flags & 0x20 != 0) {
        (false, _) => 8,
        (true, false) => 10,
        (true, true) => 12,
    })
}

fn av1_codec_string(config: &[u8]) -> Option<String> {
    if !av1_box_ok(config) {
        return None;
    }
    let profile = config[1] >> 5;
    let level = config[1] & 0x1f;
    let tier = if config[2] & 0x80 == 0 { 'M' } else { 'H' };
    Some(format!(
        "{AV1_ENTRY}.{profile}.{level:02}{tier}.{:02}",
        av1_bit_depth(config)?
    ))
}

fn avc_codec_string(entry: &str, config: &[u8]) -> Option<String> {
    avc_box_ok(config).then(|| {
        format!(
            "{entry}.{:02X}{:02X}{:02X}",
            config[1], config[2], config[3]
        )
    })
}

fn hevc_codec_string(entry: &str, config: &[u8]) -> Option<String> {
    if !hevc_box_ok(config) {
        return None;
    }
    let space = match config[1] >> 6 {
        0 => "",
        1 => "A",
        2 => "B",
        _ => "C",
    };
    let profile = config[1] & 0x1f;
    let tier = if config[1] & 0x20 == 0 { 'L' } else { 'H' };
    let compatibility = u32::from_be_bytes([config[2], config[3], config[4], config[5]]);
    let constraints = &config[6..12];
    let used = constraints
        .iter()
        .rposition(|b| *b != 0)
        .map_or(1, |last| last + 1);
    let mut text = format!(
        "{entry}.{space}{profile}.{:X}.{tier}{}",
        compatibility.reverse_bits(),
        config[12]
    );
    for byte in &constraints[..used] {
        let _ = write!(text, ".{byte:X}");
    }
    Some(text)
}

/// The `codecs` value of the audio stream of sample entry `fourcc`; `esds` is the bytes of its
/// `esds` box when it has one. `mp4a` is `mp4a.40.2` (AAC-LC) unless the box says another object
/// type; the other entries browsers play are named as RFC 6381 names them.
#[must_use]
pub fn audio_codec_string(fourcc: &str, esds: Option<&[u8]>) -> Option<String> {
    match fourcc {
        "mp4a" => Some(
            esds.and_then(aac_from_esds)
                .unwrap_or_else(|| DEFAULT_AAC.to_owned()),
        ),
        "ac-3" | "ec-3" | "alac" => Some(fourcc.to_owned()),
        "Opus" => Some("opus".to_owned()),
        "fLaC" => Some("flac".to_owned()),
        _ => None,
    }
}

/// `mp4a.<OTI>[.<audio object type>]` of an `esds` box: version and flags, then the
/// `ES_Descriptor` (tag 3) holding the `DecoderConfigDescriptor` (tag 4) whose first byte is the
/// object type indication and whose `DecoderSpecificInfo` (tag 5) starts with the 5-bit audio
/// object type (ISO/IEC 14496-1, section 7.2.6).
fn aac_from_esds(esds: &[u8]) -> Option<String> {
    let mut reader = Descriptors::new(esds.get(4..)?);
    let (tag, _) = reader.next()?;
    if tag != 3 {
        return None;
    }
    reader.skip(2)?;
    let flags = reader.byte()?;
    if flags & 0x80 != 0 {
        reader.skip(2)?;
    }
    if flags & 0x40 != 0 {
        let url = usize::from(reader.byte()?);
        reader.skip(url)?;
    }
    if flags & 0x20 != 0 {
        reader.skip(2)?;
    }
    let (tag, _) = reader.next()?;
    if tag != 4 {
        return None;
    }
    let indication = reader.byte()?;
    reader.skip(12)?;
    if indication != AAC_OBJECT_TYPE_INDICATION {
        return Some(format!("mp4a.{indication:02X}"));
    }
    let (tag, length) = reader.next()?;
    if tag != 5 || length == 0 {
        return None;
    }
    let first = reader.byte()?;
    let mut object_type = first >> 3;
    if object_type == 31 {
        object_type = 32 + (((first & 0x07) << 3) | (reader.byte()? >> 5));
    }
    Some(format!("mp4a.40.{object_type}"))
}

/// A cursor over MPEG-4 descriptors: a tag byte and a length of one to four bytes of 7 bits each.
struct Descriptors<'a> {
    rest: &'a [u8],
}

impl<'a> Descriptors<'a> {
    fn new(rest: &'a [u8]) -> Self {
        Self { rest }
    }

    fn byte(&mut self) -> Option<u8> {
        let (first, rest) = self.rest.split_first()?;
        self.rest = rest;
        Some(*first)
    }

    fn skip(&mut self, count: usize) -> Option<()> {
        self.rest = self.rest.get(count..)?;
        Some(())
    }

    fn next(&mut self) -> Option<(u8, usize)> {
        let tag = self.byte()?;
        let mut length = 0_usize;
        for _ in 0..4 {
            let byte = self.byte()?;
            length = (length << 7) | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                return Some((tag, length));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `hvcC` header of a Main 10 stream at level 4.0, as ffmpeg's libx265 writes it:
    /// version 1; profile space 0, tier 0, profile 2; compatibility `0x2000_0000` (bit 2 set,
    /// stored most significant bit first); constraint flags `90 00 00 00 00 00`; level 30; the
    /// spatial segmentation, parallelism and chroma fields; luma bit depth 10 stored as 2.
    const MAIN10: [u8; 23] = [
        1, 0x02, 0x20, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 30, 0xf0, 0, 0xfc, 0xfd, 0xfa, 0xfa, 0, 0,
        0x0f, 4,
    ];

    #[test]
    fn hevc_follows_annex_e_for_the_main_10_header() {
        // Annex E: profile 2; the compatibility flags reversed bit by bit, 0x20000000 -> 0x4;
        // tier L (0) and level 30; the constraint bytes with trailing zeros left out: 90.
        assert_eq!(
            video_codec_string("hvc1", None, Some(&MAIN10), None).as_deref(),
            Some("hvc1.2.4.L30.90")
        );
        assert_eq!(video_bit_depth("hvc1", None, Some(&MAIN10), None), Some(10));
    }

    /// Reference vectors: the first 13 bytes of an `hvcC` box (version, profile space, tier and
    /// profile, the 32 compatibility flags, the 6 constraint bytes, the level) and the `codecs`
    /// value the reference implementations give them:
    /// - GPAC `rfc_6381_get_codec_hevc` (`src/media_tools/isom_tools.c`) and FFmpeg
    ///   `set_hevc_codec_str` (`libavformat/codecstring.c`, FFmpeg 8.0): compatibility flags
    ///   bit-reversed in hex, tier letter and decimal level, constraint bytes in hex with trailing
    ///   zero bytes dropped but the first always written.
    /// - FFmpeg 6.1.1's HLS muxer does not derive the string: it writes the fixed text
    ///   `hvc1.<profile>.4.L<level>.B01` (seen: a Main stream gives `hvc1.1.4.L30.B01`), so it is
    ///   no reference for the middle fields.
    /// - Apple's HLS authoring specification shows `hvc1.2.4.L123.B0` for iPhone Main 10 video,
    ///   which is the `iphone` row.
    const VECTORS: [([u8; 13], &str); 4] = [
        // `hev1_sdr.mp4` (libx265, Main, 8-bit): compatibility 0x60000000 -> 6, constraints 90.
        (
            [1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 30],
            "hvc1.1.6.L30.90",
        ),
        // `hevc_hlg.mp4` (libx265, Main 10): compatibility 0x20000000 -> 4.
        (
            [1, 0x02, 0x20, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 30],
            "hvc1.2.4.L30.90",
        ),
        // iPhone HEVC: Main 10, level 5.1 (153), constraint byte B0.
        (
            [1, 0x02, 0x20, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 153],
            "hvc1.2.4.L153.B0",
        ),
        // Main 4:4:4-style header with two constraint bytes: 9E 08, trailing zeros dropped.
        (
            [1, 0x04, 0x08, 0, 0, 0, 0x9e, 0x08, 0, 0, 0, 0, 120],
            "hvc1.4.10.L120.9E.8",
        ),
    ];

    #[test]
    fn hevc_matches_the_reference_vectors() {
        for (head, expected) in VECTORS {
            let mut config = [0_u8; 23];
            config[..13].copy_from_slice(&head);
            config[17] = 0xf8;
            assert_eq!(
                video_codec_string("hvc1", None, Some(&config), None).as_deref(),
                Some(expected),
                "{head:02x?}"
            );
        }
    }

    #[test]
    fn hev1_is_kept_as_read() {
        assert_eq!(
            video_codec_string("hev1", None, Some(&MAIN10), None).as_deref(),
            Some("hev1.2.4.L30.90")
        );
    }

    #[test]
    fn hevc_tier_space_and_empty_constraints() {
        // Main profile, high tier, level 93, compatibility 0x6000_0000 (profiles 1 and 2), no
        // constraint bits: the first constraint byte is always written, as GPAC's
        // `rfc_6381_get_codec_hevc` and FFmpeg's `set_hevc_codec_str` write it.
        let mut config = [0_u8; 23];
        config[0] = 1;
        config[1] = 0x20 | 1;
        config[2] = 0x60;
        config[12] = 93;
        config[17] = 0xf8;
        assert_eq!(
            video_codec_string("hvc1", None, Some(&config), None).as_deref(),
            Some("hvc1.1.6.H93.0")
        );
        assert_eq!(video_bit_depth("hvc1", None, Some(&config), None), Some(8));
        config[1] |= 0x40; // profile space 1 is written A
        assert_eq!(
            video_codec_string("hvc1", None, Some(&config), None).as_deref(),
            Some("hvc1.A1.6.H93.0")
        );
    }

    #[test]
    fn avc_is_the_profile_flags_and_level_in_hex() {
        // High profile (100), no constraint flags, level 1.0 (10): the box ffmpeg wrote for the
        // portrait fixture.
        let config = [1_u8, 0x64, 0x00, 0x0a, 0xff, 0xe1, 0x00, 0x18];
        assert_eq!(
            video_codec_string("avc1", Some(&config), None, None).as_deref(),
            Some("avc1.64000A")
        );
        assert_eq!(
            video_codec_string("avc3", Some(&config), None, None).as_deref(),
            Some("avc3.64000A")
        );
        assert_eq!(video_bit_depth("avc1", Some(&config), None, None), Some(8));
        let high10 = [1_u8, 110, 0, 31];
        assert_eq!(
            video_codec_string("avc1", Some(&high10), None, None).as_deref(),
            Some("avc1.6E001F")
        );
        assert_eq!(video_bit_depth("avc1", Some(&high10), None, None), None);
    }

    /// The `av1C` box libsvtav1 wrote for the 1080p Main profile clip of the video set (ffprobe: profile Main,
    /// level 8, yuv420p): marker and version `0x81`, profile 0 and level index 8, tier 0 and 8-bit samples.
    const AV1_MAIN_8: [u8; 4] = [0x81, 0x08, 0x0c, 0x00];

    /// The AV1 binding, section 5: `av01.P.LLT.DD`, the level index in two digits, `M` or `H` for the tier and the
    /// bit depth in two digits (8, 10 or 12 from `high_bitdepth` and `twelve_bit`).
    #[test]
    fn av1_is_the_profile_level_tier_and_bit_depth() {
        assert_eq!(
            video_codec_string("av01", None, None, Some(&AV1_MAIN_8)).as_deref(),
            Some("av01.0.08M.08")
        );
        assert_eq!(
            video_bit_depth("av01", None, None, Some(&AV1_MAIN_8)),
            Some(8)
        );
        // Main profile 0, level index 13 (5.1), high tier, 10-bit.
        let ten_bit_high = [0x81_u8, 0x0d, 0xcc, 0x00];
        assert_eq!(
            video_codec_string("av01", None, None, Some(&ten_bit_high)).as_deref(),
            Some("av01.0.13H.10")
        );
        assert_eq!(
            video_bit_depth("av01", None, None, Some(&ten_bit_high)),
            Some(10)
        );
        // Professional profile 2, level index 4, main tier, 12-bit (`high_bitdepth` and `twelve_bit`).
        let twelve_bit = [0x81_u8, 0x44, 0x60, 0x00];
        assert_eq!(
            video_codec_string("av01", None, None, Some(&twelve_bit)).as_deref(),
            Some("av01.2.04M.12")
        );
        assert_eq!(
            video_bit_depth("av01", None, None, Some(&twelve_bit)),
            Some(12)
        );
    }

    #[test]
    fn an_av1_box_that_cannot_be_read_gives_no_value() {
        assert_eq!(video_codec_string("av01", None, None, None), None);
        assert_eq!(
            video_codec_string("av01", None, None, Some(&AV1_MAIN_8[..3])),
            None
        );
        assert_eq!(
            video_codec_string("av01", None, None, Some(&[0x01, 0x08, 0x0c, 0x00])),
            None
        );
        assert_eq!(
            video_bit_depth("av01", None, None, Some(&AV1_MAIN_8[..3])),
            None
        );
    }

    #[test]
    fn a_box_that_cannot_be_read_gives_no_value() {
        assert_eq!(
            video_codec_string("avc1", Some(&[1, 0x64]), None, None),
            None
        );
        assert_eq!(
            video_codec_string("avc1", Some(&[2, 0x64, 0, 10]), None, None),
            None
        );
        assert_eq!(video_codec_string("avc1", None, None, None), None);
        assert_eq!(
            video_codec_string("hvc1", None, Some(&MAIN10[..12]), None),
            None
        );
        assert_eq!(
            video_codec_string("av01", Some(&[1, 2, 3, 4]), None, None),
            None
        );
        assert_eq!(video_bit_depth("hvc1", None, None, None), None);
    }

    /// The `esds` box ffmpeg wrote for AAC-LC: `ES_Descriptor`, `DecoderConfigDescriptor` with object
    /// type 0x40, `DecoderSpecificInfo` `12 08` (audio object type 00010 = 2).
    const ESDS_LC: [u8; 46] = [
        0, 0, 0, 0, 3, 0x80, 0x80, 0x80, 0x25, 0, 2, 0, 4, 0x80, 0x80, 0x80, 0x17, 0x40, 0x15, 0,
        0, 0, 0, 1, 0x0f, 0xef, 0, 1, 0x0f, 0xef, 5, 0x80, 0x80, 0x80, 5, 0x12, 8, 0x56, 0xe5, 0,
        6, 0x80, 0x80, 0x80, 1, 2,
    ];

    #[test]
    fn aac_is_read_from_the_esds_object_types() {
        assert_eq!(
            audio_codec_string("mp4a", Some(&ESDS_LC)).as_deref(),
            Some("mp4a.40.2")
        );
        // HE-AAC: audio object type 5 = 00101 -> first byte 0x29
        let mut he = ESDS_LC;
        he[35] = 0x29;
        assert_eq!(
            audio_codec_string("mp4a", Some(&he)).as_deref(),
            Some("mp4a.40.5")
        );
        // MP3 in MP4: object type indication 0x6B
        let mut mp3 = ESDS_LC;
        mp3[17] = 0x6b;
        assert_eq!(
            audio_codec_string("mp4a", Some(&mp3)).as_deref(),
            Some("mp4a.6B")
        );
    }

    #[test]
    fn mp4a_without_a_readable_esds_is_aac_lc_and_other_entries_have_their_own_names() {
        assert_eq!(
            audio_codec_string("mp4a", None).as_deref(),
            Some("mp4a.40.2")
        );
        assert_eq!(
            audio_codec_string("mp4a", Some(&[0, 0, 0])).as_deref(),
            Some("mp4a.40.2")
        );
        assert_eq!(audio_codec_string("ac-3", None).as_deref(), Some("ac-3"));
        assert_eq!(audio_codec_string("Opus", None).as_deref(), Some("opus"));
        assert_eq!(audio_codec_string("fLaC", None).as_deref(), Some("flac"));
        assert_eq!(audio_codec_string("sowt", None), None);
    }
}
