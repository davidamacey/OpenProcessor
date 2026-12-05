//! The configuration boxes of a video's first sample entry, read from the file's own boxes.
//!
//! ExifTool (13.25) lists the boxes inside the video sample entry of an ISO base media file (`hvcC`, `av1C`,
//! `colr`) but not those of an Apple QuickTime movie: an iPhone `.mov` answers `CompressorID` and no
//! `Unknown_hvcC` and no `TransferCharacteristics`, so 158 of 228 videos of one library (4K HEVC) had no `codecs`
//! value and an HLG clip read as SDR. This walks the boxes down to the entry (ISO/IEC 14496-12: a box is a
//! 4-byte size and a 4-byte type, a size of 1 is followed by an 8-byte size, a size of 0 runs to the end of
//! the container; `moov` / `trak` / `mdia` / `minf` / `stbl` / `stsd`) and reads only headers and the
//! few small boxes it wants, by seeking: no sample table and no media data is read.
//!
//! The first `vide` track is read. The entry's own fields are 78 bytes after its header
//! (`VisualSampleEntry`, section 12.1.3); its child boxes follow.

use std::io::SeekFrom;
use std::path::Path;

use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

/// The most boxes looked at in one container: a file of more is not one this reads.
const MAX_BOXES: usize = 10_000;
/// The largest configuration box taken: an `hvcC` with its parameter sets is a few KiB.
const MAX_BOX_BYTES: u64 = 64 * 1024;
/// `SampleEntry` (8 bytes) and `VisualSampleEntry` (70 bytes) before the child boxes.
const ENTRY_FIELDS: u64 = 78;
const VIDEO_HANDLER: &[u8; 4] = b"vide";

/// What the first video sample entry holds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryBoxes {
    /// The `avcC` box body.
    pub avcc: Option<Vec<u8>>,
    /// The `hvcC` box body.
    pub hvcc: Option<Vec<u8>>,
    /// The `av1C` box body.
    pub av1c: Option<Vec<u8>>,
    /// The transfer characteristics of the `colr` box (`nclc` or `nclx`).
    pub transfer: Option<u16>,
}

/// One box: where its body starts and where it ends.
#[derive(Debug, Clone, Copy)]
struct Boxed {
    kind: [u8; 4],
    body: u64,
    end: u64,
}

/// The boxes of `[start, end)`, in file order; a malformed size ends the list.
async fn boxes(file: &mut File, start: u64, end: u64) -> std::io::Result<Vec<Boxed>> {
    let mut found = Vec::new();
    let mut at = start;
    while at + 8 <= end && found.len() < MAX_BOXES {
        file.seek(SeekFrom::Start(at)).await?;
        let mut head = [0u8; 8];
        file.read_exact(&mut head).await?;
        let size = u64::from(u32::from_be_bytes([head[0], head[1], head[2], head[3]]));
        let kind = [head[4], head[5], head[6], head[7]];
        let (header, size) = match size {
            0 => (8, end - at),
            1 => {
                let mut large = [0u8; 8];
                file.read_exact(&mut large).await?;
                (16, u64::from_be_bytes(large))
            }
            n => (8, n),
        };
        if size < header || at + size > end {
            break;
        }
        found.push(Boxed {
            kind,
            body: at + header,
            end: at + size,
        });
        at += size;
    }
    Ok(found)
}

async fn child(file: &mut File, parent: Boxed, kind: &[u8; 4]) -> std::io::Result<Option<Boxed>> {
    Ok(boxes(file, parent.body, parent.end)
        .await?
        .into_iter()
        .find(|b| &b.kind == kind))
}

async fn body(file: &mut File, of: Boxed) -> std::io::Result<Option<Vec<u8>>> {
    let length = of.end - of.body;
    if length > MAX_BOX_BYTES {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(of.body)).await?;
    let mut bytes = vec![0u8; usize::try_from(length).unwrap_or(0)];
    file.read_exact(&mut bytes).await?;
    Ok(Some(bytes))
}

/// The `stsd` of the first `vide` track of `moov`.
async fn video_stsd(file: &mut File, moov: Boxed) -> std::io::Result<Option<Boxed>> {
    for trak in boxes(file, moov.body, moov.end).await? {
        if &trak.kind != b"trak" {
            continue;
        }
        let Some(mdia) = child(file, trak, b"mdia").await? else {
            continue;
        };
        let Some(hdlr) = child(file, mdia, b"hdlr").await? else {
            continue;
        };
        // version and flags (4), pre_defined (4), then the handler type
        let Some(handler) = body(file, hdlr).await? else {
            continue;
        };
        if handler.get(8..12) != Some(VIDEO_HANDLER) {
            continue;
        }
        let Some(minf) = child(file, mdia, b"minf").await? else {
            return Ok(None);
        };
        let Some(stbl) = child(file, minf, b"stbl").await? else {
            return Ok(None);
        };
        return child(file, stbl, b"stsd").await;
    }
    Ok(None)
}

/// The transfer characteristics of a `colr` body: `nclc` and `nclx` both hold three 16-bit codes
/// (primaries, transfer, matrix) after the type.
fn transfer_of(colr: &[u8]) -> Option<u16> {
    matches!(colr.get(..4)?, b"nclc" | b"nclx")
        .then(|| colr.get(6..8).map(|b| u16::from_be_bytes([b[0], b[1]])))?
}

/// The configuration boxes of the first video sample entry of the file at `path`; `None` when the file
/// has no video entry this can read.
///
/// # Errors
///
/// An I/O error of the file (including one that ends in the middle of a box).
pub async fn read_entry_boxes(path: &Path) -> std::io::Result<Option<EntryBoxes>> {
    let mut file = File::open(path).await?;
    let length = file.metadata().await?.len();
    let Some(moov) = boxes(&mut file, 0, length)
        .await?
        .into_iter()
        .find(|b| &b.kind == b"moov")
    else {
        return Ok(None);
    };
    let Some(stsd) = video_stsd(&mut file, moov).await? else {
        return Ok(None);
    };
    // version and flags (4), entry count (4), then the first entry
    let Some(entry) = boxes(&mut file, stsd.body + 8, stsd.end)
        .await?
        .into_iter()
        .next()
    else {
        return Ok(None);
    };
    let mut found = EntryBoxes::default();
    for config in boxes(&mut file, entry.body + ENTRY_FIELDS, entry.end).await? {
        match &config.kind {
            b"avcC" => found.avcc = body(&mut file, config).await?,
            b"hvcC" => found.hvcc = body(&mut file, config).await?,
            b"av1C" => found.av1c = body(&mut file, config).await?,
            b"colr" => {
                found.transfer = body(&mut file, config).await?.and_then(|b| transfer_of(&b));
            }
            _ => {}
        }
    }
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = u32::try_from(body.len() + 8)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    /// An iPhone-shaped movie: `mdat` first, then `moov` with an audio track and a video track whose `hvc1`
    /// entry holds `hvcC`, `dvvC`, `colr nclc` (HLG) and `amve`, as the owner's clips lay them out.
    fn iphone_movie() -> Vec<u8> {
        let hvcc = [1u8, 0x22, 0x20, 0, 0, 0, 0xb0];
        let mut entry_body = vec![0u8; usize::try_from(ENTRY_FIELDS).unwrap()];
        entry_body.extend(make(b"hvcC", &hvcc));
        entry_body.extend(make(b"dvvC", &[1, 0, 0x10, 0x4d]));
        entry_body.extend(make(b"colr", b"nclc\x00\x09\x00\x12\x00\x09"));
        entry_body.extend(make(b"amve", &[0; 8]));
        let mut stsd_body = vec![0, 0, 0, 0, 0, 0, 0, 1];
        stsd_body.extend(make(b"hvc1", &entry_body));
        let stbl = make(b"stbl", &make(b"stsd", &stsd_body));
        let handler = |kind: &[u8; 4]| {
            let mut hdlr = vec![0u8; 8];
            hdlr.extend_from_slice(kind);
            make(b"hdlr", &hdlr)
        };
        let track = |kind: &[u8; 4], minf: Vec<u8>| {
            let mut mdia = handler(kind);
            mdia.extend(make(b"minf", &minf));
            make(b"trak", &make(b"mdia", &mdia))
        };
        let mut moov = track(b"soun", make(b"stbl", &make(b"stsd", &[0; 8])));
        moov.extend(track(b"vide", stbl));
        let mut file = make(b"mdat", &[7u8; 100]);
        file.extend(make(b"moov", &moov));
        file
    }

    #[tokio::test]
    async fn the_video_entry_of_an_apple_movie_gives_its_boxes_and_its_transfer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("iphone.mov");
        std::fs::write(&path, iphone_movie()).unwrap();
        let found = read_entry_boxes(&path).await.unwrap().unwrap();
        assert_eq!(
            found.hvcc.as_deref(),
            Some(&[1u8, 0x22, 0x20, 0, 0, 0, 0xb0][..])
        );
        assert_eq!((found.avcc, found.av1c), (None, None));
        assert_eq!(found.transfer, Some(18), "HLG");
    }

    /// A real movie written by ffmpeg (the portrait fixture of the tracks reader): its `avcC` is High profile, level 1.0.
    #[tokio::test]
    async fn a_real_movie_gives_its_avcc() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/tracks/avc_portrait.mov"
        ));
        let found = read_entry_boxes(path).await.unwrap().unwrap();
        assert_eq!(
            found.avcc.as_deref().map(|b| &b[..4]),
            Some(&[1u8, 0x64, 0x00, 0x0a][..])
        );
    }

    #[tokio::test]
    async fn a_file_with_no_moov_or_no_video_track_gives_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let none = dir.path().join("none.mp4");
        std::fs::write(&none, make(b"mdat", &[1, 2, 3])).unwrap();
        assert_eq!(read_entry_boxes(&none).await.unwrap(), None);
        let audio = dir.path().join("audio.mp4");
        let track = make(
            b"trak",
            &make(
                b"mdia",
                &make(b"hdlr", &[0, 0, 0, 0, 0, 0, 0, 0, b's', b'o', b'u', b'n']),
            ),
        );
        std::fs::write(&audio, make(b"moov", &track)).unwrap();
        assert_eq!(read_entry_boxes(&audio).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_box_that_claims_more_than_the_file_ends_the_walk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cut.mov");
        let mut bytes = make(b"moov", &[0; 40]);
        bytes[3] = 0xff; // a size larger than the file
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(read_entry_boxes(&path).await.unwrap(), None);
    }

    #[test]
    fn transfer_is_the_second_code_of_nclc_and_nclx() {
        assert_eq!(transfer_of(b"nclc\x00\x01\x00\x01\x00\x01"), Some(1));
        assert_eq!(transfer_of(b"nclx\x00\x09\x00\x10\x00\x09\x80"), Some(16));
        assert_eq!(transfer_of(b"prof\x00\x09\x00\x10"), None);
        assert_eq!(transfer_of(b"nclc\x00"), None);
    }
}
