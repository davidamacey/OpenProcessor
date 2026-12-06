//! The configuration boxes of a video's first sample entry, read with `mp4-atom`.
//!
//! ExifTool (13.25) lists the boxes inside the video sample entry of an ISO base media file (`hvcC`, `av1C`,
//! `colr`) but not those of an Apple QuickTime movie: an iPhone `.mov` answers `CompressorID` and no
//! `Unknown_hvcC` and no `TransferCharacteristics`, so 158 of 228 videos of one library (4K HEVC) had no `codecs`
//! value and an HLG clip read as SDR. This reads the entry from the file's own boxes.
//!
//! The crate is `mp4-atom` 0.17.1 (MIT OR Apache-2.0, <https://docs.rs/mp4-atom/0.17.1/mp4_atom/>), which decodes
//! ISO/IEC 14496-12 atoms: its docs say to read a [`Header`] first and read or skip the payload by `kind`, so a
//! large `mdat` is never loaded. The top-level atoms and the children of `moov` are walked by their headers and
//! skipped by seeking; only a `trak` of at most [`MAX_TRAK_BYTES`] is decoded (`Trak::read_atom`), and the first
//! with the `vide` handler gives its first sample entry (`Stsd::codecs`): `avc1`/`avc3`, `hvc1`/`hev1` or `av01`
//! with their `avcC`, `hvcC` or `av1C` and the `colr` boxes. A `trak` the crate cannot decode (a data track of a
//! maker) is passed over. The configuration is handed on as the bytes of the box body, which the byte builders of
//! [`super::codec`] already read, so ExifTool's and this reader's answers are built by the same code.
//!
//! The crate has no read of a `colr` as a transfer code; its `Colr::Nclx` and `Colr::Nclc` both hold
//! `transfer_characteristics`, and that is what is used. An unknown box inside the entry (Apple's `dvvC`, `amve`)
//! is logged by the crate and ignored.

use std::io::SeekFrom;
use std::path::Path;

use mp4_atom::{
    AsyncReadAtom, AsyncReadFrom, Atom, Av1c, Avcc, Codec, Colr, FourCC, Header, Hvcc, Trak,
};
use tokio::fs::File;
use tokio::io::{AsyncSeekExt, BufReader};

/// The largest `trak` decoded: its sample tables are decoded with it, so a track of a very long clip is passed
/// over (the facts stay as ExifTool gave them).
const MAX_TRAK_BYTES: usize = 24 * 1024 * 1024;
/// The most children of `moov` looked at: a file of more is not one this reads.
const MAX_CHILDREN: usize = 1_000;
/// The most top-level atoms looked at before `moov` is found.
const MAX_TOP_LEVEL: usize = 10_000;

const MOOV: FourCC = FourCC::new(b"moov");
const TRAK: FourCC = FourCC::new(b"trak");
const VIDEO: FourCC = FourCC::new(b"vide");

/// What the first video sample entry holds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryBoxes {
    /// The `avcC` box body.
    pub avcc: Option<Vec<u8>>,
    /// The `hvcC` box body.
    pub hvcc: Option<Vec<u8>>,
    /// The `av1C` box body.
    pub av1c: Option<Vec<u8>>,
    /// The transfer characteristics of the entry's first `colr` box (`nclc` or `nclx`).
    pub transfer: Option<u16>,
}

/// The reason the boxes could not be read.
pub type EntryError = mp4_atom::Error;

fn body_of<T: Atom>(config: &T) -> Result<Vec<u8>, EntryError> {
    let mut bytes = Vec::new();
    config.encode_body(&mut bytes)?;
    Ok(bytes)
}

fn transfer_of(colr: &[Colr]) -> Option<u16> {
    colr.iter().find_map(|c| match c {
        Colr::Nclx {
            transfer_characteristics,
            ..
        }
        | Colr::Nclc {
            transfer_characteristics,
            ..
        } => Some(*transfer_characteristics),
        _ => None,
    })
}

fn entry_of(
    avcc: Option<&Avcc>,
    hvcc: Option<&Hvcc>,
    av1c: Option<&Av1c>,
    colr: &[Colr],
) -> Result<EntryBoxes, EntryError> {
    Ok(EntryBoxes {
        avcc: avcc.map(body_of).transpose()?,
        hvcc: hvcc.map(body_of).transpose()?,
        av1c: av1c.map(body_of).transpose()?,
        transfer: transfer_of(colr),
    })
}

/// The boxes of the first sample entry of a decoded track; `None` for a codec this does not read.
fn entry_of_codec(codec: &Codec) -> Result<Option<EntryBoxes>, EntryError> {
    Ok(Some(match codec {
        Codec::Avc1(c) => entry_of(Some(&c.avcc), None, None, &c.colr)?,
        Codec::Avc3(c) => entry_of(Some(&c.avcc), None, None, &c.colr)?,
        Codec::Hvc1(c) => entry_of(None, Some(&c.hvcc), None, &c.colr)?,
        Codec::Hev1(c) => entry_of(None, Some(&c.hvcc), None, &c.colr)?,
        Codec::Av01(c) => entry_of(None, None, Some(&c.av1c), &c.colr)?,
        _ => return Ok(None),
    }))
}

/// Where the next box starts after the one whose header was just read at the reader's position.
async fn skip_body(file: &mut BufReader<File>, header: &Header) -> std::io::Result<()> {
    let Some(size) = header.size else {
        return Ok(());
    };
    file.seek(SeekFrom::Current(i64::try_from(size).unwrap_or(i64::MAX)))
        .await
        .map(|_| ())
}

/// The first video entry among the children of the `moov` whose header was just read.
async fn video_entry(
    file: &mut BufReader<File>,
    moov: &Header,
) -> Result<Option<EntryBoxes>, EntryError> {
    let start = file.stream_position().await?;
    let end = moov
        .size
        .map_or(u64::MAX, |size| start.saturating_add(size as u64));
    for _ in 0..MAX_CHILDREN {
        if file.stream_position().await? >= end {
            break;
        }
        let Some(header) = <Option<Header> as AsyncReadFrom>::read_from(file).await? else {
            break;
        };
        let Some(size) = header.size else {
            break;
        };
        if header.kind != TRAK || size > MAX_TRAK_BYTES {
            skip_body(file, &header).await?;
            continue;
        }
        // the whole body is read before it is decoded, so a track the crate refuses leaves the reader at the next box
        let Ok(trak) = Trak::read_atom(&header, file).await else {
            continue;
        };
        if trak.mdia.hdlr.handler == VIDEO {
            return match trak.mdia.minf.stbl.stsd.codecs.first() {
                Some(codec) => entry_of_codec(codec),
                None => Ok(None),
            };
        }
    }
    Ok(None)
}

/// The configuration boxes of the first video sample entry of the file at `path`; `None` when the file has no
/// `moov`, no video track or a codec this does not read.
///
/// # Errors
///
/// [`EntryError`] for a file that cannot be read or a box that ends the file short.
pub async fn read_entry_boxes(path: &Path) -> Result<Option<EntryBoxes>, EntryError> {
    let mut file = BufReader::new(File::open(path).await?);
    for _ in 0..MAX_TOP_LEVEL {
        let Some(header) = <Option<Header> as AsyncReadFrom>::read_from(&mut file).await? else {
            return Ok(None);
        };
        if header.kind == MOOV {
            return video_entry(&mut file, &header).await;
        }
        if header.size.is_none() {
            return Ok(None);
        }
        skip_body(&mut file, &header).await?;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use mp4_atom::{
        Av01, Av1c, Avc1, Avcc, Encode, Hdlr, Hvc1, Mdia, Minf, Moov, Stbl, Stsd, Visual,
    };

    use super::*;

    fn track(handler: [u8; 4], codecs: Vec<Codec>) -> Trak {
        Trak {
            mdia: Mdia {
                hdlr: Hdlr {
                    handler: FourCC::new(&handler),
                    name: String::new(),
                },
                minf: Minf {
                    stbl: Stbl {
                        stsd: Stsd { codecs },
                        ..Stbl::default()
                    },
                    ..Minf::default()
                },
                ..Mdia::default()
            },
            ..Trak::default()
        }
    }

    fn movie(tracks: Vec<Trak>) -> Vec<u8> {
        // `mdat` first, as a phone writes it, then `moov`
        let mut file = Vec::new();
        mp4_atom::Mdat {
            data: vec![7u8; 100],
        }
        .encode(&mut file)
        .unwrap();
        Moov {
            trak: tracks,
            ..Moov::default()
        }
        .encode(&mut file)
        .unwrap();
        file
    }

    fn write(name: &str, bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        (dir, path)
    }

    /// An iPhone-shaped movie: an audio track, then a video track whose `hvc1` entry holds an `hvcC` and a
    /// `colr nclc` of HLG (transfer 18).
    #[tokio::test]
    async fn the_video_entry_of_an_apple_movie_gives_its_boxes_and_its_transfer() {
        let hvcc = Hvcc {
            general_profile_idc: 2,
            general_level_idc: 153,
            bit_depth_luma_minus8: 2,
            ..Hvcc::new()
        };
        let video = Codec::Hvc1(Hvc1 {
            hvcc: hvcc.clone(),
            colr: vec![Colr::Nclc {
                colour_primaries: 9,
                transfer_characteristics: 18,
                matrix_coefficients: 9,
            }],
            ..Hvc1::default()
        });
        let (_dir, path) = write(
            "iphone.mov",
            &movie(vec![track(*b"soun", vec![]), track(*b"vide", vec![video])]),
        );
        let found = read_entry_boxes(&path).await.unwrap().unwrap();
        assert_eq!(found.hvcc, Some(body_of(&hvcc).unwrap()));
        assert_eq!((found.avcc, found.av1c), (None, None));
        assert_eq!(found.transfer, Some(18), "HLG");
    }

    #[tokio::test]
    async fn avc_and_av1_entries_give_their_own_box() {
        let avcc = Avcc {
            configuration_version: 1,
            avc_profile_indication: 0x64,
            avc_level_indication: 0x0a,
            length_size: 4,
            ..Avcc::default()
        };
        let avc = Codec::Avc1(Avc1 {
            visual: Visual::default(),
            avcc: avcc.clone(),
            ..Avc1::default()
        });
        let (_dir, path) = write("avc.mp4", &movie(vec![track(*b"vide", vec![avc])]));
        let found = read_entry_boxes(&path).await.unwrap().unwrap();
        assert_eq!(found.avcc, Some(body_of(&avcc).unwrap()));
        assert_eq!(found.transfer, None);
        let av1c = Av1c {
            seq_level_idx_0: 8,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            ..Av1c::default()
        };
        let av1 = Codec::Av01(Av01 {
            av1c: av1c.clone(),
            colr: vec![Colr::Nclx {
                colour_primaries: 1,
                transfer_characteristics: 16,
                matrix_coefficients: 1,
                full_range_flag: false,
            }],
            ..Av01::default()
        });
        let (_dir, path) = write("av1.mp4", &movie(vec![track(*b"vide", vec![av1])]));
        let found = read_entry_boxes(&path).await.unwrap().unwrap();
        assert_eq!(found.av1c, Some(body_of(&av1c).unwrap()));
        assert_eq!(found.transfer, Some(16), "PQ");
    }

    #[tokio::test]
    async fn a_file_with_no_moov_or_no_video_track_gives_nothing() {
        let (_dir, none) = write(
            "none.mp4",
            &[&[0, 0, 0, 11], b"mdat".as_slice(), &[1, 2, 3]].concat(),
        );
        assert_eq!(read_entry_boxes(&none).await.unwrap(), None);
        let (_dir, audio) = write("audio.mp4", &movie(vec![track(*b"soun", vec![])]));
        assert_eq!(read_entry_boxes(&audio).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_movie_cut_short_in_its_moov_gives_nothing() {
        let mut bytes = movie(vec![track(*b"vide", vec![])]);
        bytes.truncate(bytes.len() - 6);
        let (_dir, path) = write("cut.mov", &bytes);
        assert_eq!(read_entry_boxes(&path).await.unwrap(), None);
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
}
