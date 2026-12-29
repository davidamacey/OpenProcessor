//! How much of a file its reader may cost. A container is a list of counts and places that its writer
//! chose: a file of a few bytes can claim millions of samples, or send a reader round in circles. What is
//! asked of a file is therefore bounded before it is done, and for a clip that another app sent more
//! tightly than for a video of the product's own library.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::VideoError;

/// The bounds of one file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading {
    /// The most samples of a track.
    pub(crate) samples: usize,
    /// The largest `moov` or `moof` decoded.
    pub(crate) index_bytes: u64,
    /// The most tracks.
    pub(crate) tracks: usize,
    /// The most [work](Work) the head of a Matroska file takes, and the most between two frames.
    pub(crate) head_work: u64,
    pub(crate) frame_work: u64,
    /// The file is a clip, whose caller knows nothing of it: one that breaks off gives the frames before
    /// the break, and what cannot be shown right is refused.
    pub(crate) clip: bool,
}

impl Reading {
    /// A video of the product's library. A two-hour 60 fps video has a table of a few tens of megabytes.
    pub(crate) const VIDEO: Self = Self {
        samples: 8 * 1024 * 1024,
        index_bytes: 256 * 1024 * 1024,
        tracks: usize::MAX,
        head_work: 1 << 28,
        frame_work: 1 << 28,
        clip: false,
    };

    /// A clip: at most an hour, which at 240 frames a second is 864,000 of them, in at most 200 MB.
    pub(crate) const CLIP: Self = Self {
        samples: 864_000,
        index_bytes: 16 * 1024 * 1024,
        tracks: 64,
        head_work: 1 << 23,
        frame_work: 1 << 26,
        clip: true,
    };

    /// The bounds of a file of `len` bytes: a reader that goes straight through one takes a few steps for
    /// each element, which is two bytes at least.
    pub(crate) fn of_length(self, len: u64) -> Self {
        let most = len.saturating_mul(16).saturating_add(1 << 20);
        Self {
            head_work: self.head_work.min(most),
            frame_work: self.frame_work.min(most),
            ..self
        }
    }
}

/// The bytes that count as one more step of [`Work`].
const STEP_BYTES: usize = 16;
const BUFFER_BYTES: usize = 8 * 1024;

/// What a reader may still do: every read and every seek is a step, and so are the bytes of a large read.
#[derive(Debug, Clone, Default)]
pub(crate) struct Work(Arc<AtomicU64>);

impl Work {
    /// Allows `steps` from here on.
    pub(crate) fn allow(&self, steps: u64) {
        self.0.store(steps, Ordering::Relaxed);
    }

    fn take(&self, steps: u64) -> io::Result<()> {
        // one thread reads a file: nothing comes between the two
        let left = self.0.load(Ordering::Relaxed).saturating_sub(steps);
        self.0.store(left, Ordering::Relaxed);
        if left == 0 {
            return Err(io::Error::other("the reader gave up"));
        }
        Ok(())
    }

    /// An error when nothing is left. `matroska-demuxer` takes an error of its reader for the end of the
    /// file, so its caller has to ask.
    pub(crate) fn check(&self) -> Result<(), VideoError> {
        if self.0.load(Ordering::Relaxed) == 0 {
            return Err(VideoError::Container(
                "the file is made of too many small parts, or leads round in circles".into(),
            ));
        }
        Ok(())
    }
}

/// A buffered file whose reader does no more than its [`Work`] allows.
#[derive(Debug)]
pub(crate) struct BoundedFile {
    file: File,
    len: u64,
    at: u64,
    buffer: Vec<u8>,
    /// Where the buffer starts in the file.
    from: u64,
    work: Work,
    /// A byte of the file the reader is shown another in place of.
    instead: Option<(u64, u8)>,
}

impl BoundedFile {
    pub(crate) fn new(file: File, work: Work) -> io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            at: 0,
            buffer: Vec::new(),
            from: 0,
            work,
            instead: None,
        })
    }

    /// Shows `byte` at `place`. For the start of a file: a large read is shown the file as it is.
    pub(crate) fn show(&mut self, place: u64, byte: u8) {
        self.instead = Some((place, byte));
        self.buffer.clear();
    }

    fn fill(&mut self) -> io::Result<()> {
        self.buffer.resize(BUFFER_BYTES, 0);
        let got = self.file.read_at(&mut self.buffer, self.at)?;
        self.buffer.truncate(got);
        self.from = self.at;
        if let Some((place, byte)) = self.instead
            && let Some(shown) = place
                .checked_sub(self.from)
                .and_then(|i| self.buffer.get_mut(usize::try_from(i).ok()?))
        {
            *shown = byte;
        }
        Ok(())
    }

    /// The buffered bytes from the current place on.
    fn buffered(&self) -> &[u8] {
        let since = self.at.checked_sub(self.from);
        let since = since.and_then(|since| usize::try_from(since).ok());
        since
            .and_then(|since| self.buffer.get(since..))
            .unwrap_or_default()
    }
}

impl Read for BoundedFile {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        self.work.take(1 + (out.len() / STEP_BYTES) as u64)?;
        let got = if out.len() >= BUFFER_BYTES {
            self.file.read_at(out, self.at)?
        } else {
            if self.buffered().is_empty() {
                self.fill()?;
            }
            let ready = self.buffered();
            let got = ready.len().min(out.len());
            out[..got].copy_from_slice(&ready[..got]);
            got
        };
        self.at += got as u64;
        Ok(got)
    }
}

impl Seek for BoundedFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.work.take(1)?;
        let place = match to {
            SeekFrom::Start(place) => Some(place),
            SeekFrom::End(by) => self.len.checked_add_signed(by),
            SeekFrom::Current(by) => self.at.checked_add_signed(by),
        };
        // the bound of a place in a file, as the system has it
        let place = place.filter(|&place| i64::try_from(place).is_ok());
        self.at = place.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.at)
    }
}

/// The tables of a track that are as long as its samples are many.
const TABLES: [&[u8; 4]; 10] = [
    b"stts", b"ctts", b"stsc", b"stsz", b"stz2", b"stco", b"co64", b"stss", b"sdtp", b"sbgp",
];
/// The most bytes of a clip's `moov` that are neither a table of samples nor left out: a part of eight
/// bytes becomes a value of several hundred once it is decoded.
const MAX_HEADER_BYTES: usize = 1024 * 1024;

/// Makes the body of a clip's `moov` safe to decode: the parts that say nothing of the frames (titles,
/// covers) become free space, and the rest is refused when it is larger than any header.
pub(crate) fn lighten(moov: &mut [u8]) -> Result<(), VideoError> {
    let mut bytes = 0;
    walk(moov, &mut bytes);
    if bytes > MAX_HEADER_BYTES {
        return Err(VideoError::Container(format!(
            "the moov has {bytes} bytes beside its tables, more than the {MAX_HEADER_BYTES} read of a clip"
        )));
    }
    Ok(())
}

/// Adds the bytes of the parts of `boxes` that stay to `bytes`. A box that is not in order ends the walk:
/// the decoder refuses it.
fn walk(boxes: &mut [u8], bytes: &mut usize) {
    let mut at = 0_usize;
    while let Some((start, end)) = extent(boxes, at) {
        let kind = boxes.get_mut(at + 4..at + 8);
        let Some(kind) = kind.and_then(|kind| <&mut [u8; 4]>::try_from(kind).ok()) else {
            return;
        };
        match &*kind {
            b"trak" | b"mdia" | b"minf" | b"stbl" => {
                if let Some(inside) = boxes.get_mut(start..end) {
                    walk(inside, bytes);
                }
            }
            b"udta" | b"meta" => *kind = *b"free",
            kind if TABLES.contains(&kind) => {}
            _ => *bytes += end - at,
        }
        at = end;
    }
}

/// Where the content of the box at `at` starts and ends.
fn extent(boxes: &[u8], at: usize) -> Option<(usize, usize)> {
    let size = u32::from_be_bytes(*boxes.get(at..)?.first_chunk()?);
    let (head, size) = match size {
        0 => (8, boxes.len() - at),
        1 => {
            let long = u64::from_be_bytes(*boxes.get(at + 8..)?.first_chunk()?);
            (16, usize::try_from(long).ok()?)
        }
        size => (8, size as usize),
    };
    let end = at.checked_add(size)?;
    (size >= head && end <= boxes.len()).then_some((at + head, end))
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;

    fn file(bytes: &[u8]) -> File {
        let mut file = tempfile::tempfile().expect("a file");
        file.write_all(bytes).expect("written");
        file
    }

    fn boxed(kind: [u8; 4], content: &[u8]) -> Vec<u8> {
        let size = (content.len() as u32 + 8).to_be_bytes();
        [&size[..], &kind, content].concat()
    }

    #[test]
    fn a_file_reads_as_it_is_from_every_place() {
        let bytes: Vec<u8> = (0..3 * BUFFER_BYTES).map(|i| (i % 251) as u8).collect();
        let work = Work::default();
        work.allow(10_000);
        let mut read = BoundedFile::new(file(&bytes), work).expect("a file");
        for (place, length) in [
            (0, 5),
            (5, 100),
            (8190, 10),
            (3, 2),
            (100, 2 * BUFFER_BYTES),
            (20_000, 7),
        ] {
            let mut out = vec![0; length];
            let at = read.seek(SeekFrom::Start(place as u64)).expect("a place");
            read.read_exact(&mut out).expect("there");
            assert_eq!(out, bytes[place..place + length], "{at}");
        }
        assert_eq!(read.stream_position().ok(), Some(20_007));
        let end = read.seek(SeekFrom::End(0)).expect("the end");
        assert_eq!(end, bytes.len() as u64);
        assert_eq!(read.read(&mut [0; 4]).ok(), Some(0));
        assert!(read.seek(SeekFrom::Current(-(end as i64) - 1)).is_err());
        assert!(read.seek(SeekFrom::Start(u64::MAX)).is_err());
    }

    #[test]
    fn a_reader_ends_when_its_work_is_done_and_says_so() {
        let work = Work::default();
        work.allow(4);
        let mut read = BoundedFile::new(file(&[1; 100]), work.clone()).expect("a file");
        let turns = std::iter::from_fn(|| read.rewind().ok()).take(100).count();
        assert_eq!(turns, 3);
        assert!(matches!(work.check(), Err(VideoError::Container(_))));
        work.allow(10);
        assert!(work.check().is_ok() && read.rewind().is_ok());
        let large = read.read(&mut [0; 100 * STEP_BYTES]);
        assert!(large.is_err(), "its bytes are work too");
    }

    #[test]
    fn a_byte_is_shown_as_another_wherever_the_read_starts() {
        let work = Work::default();
        work.allow(100);
        let mut read = BoundedFile::new(file(&[7; 10]), work).expect("a file");
        let mut out = [0; 10];
        read.read_exact(&mut out).expect("there");
        read.show(4, 9);
        for start in [0, 3, 4, 5] {
            read.seek(SeekFrom::Start(start)).expect("a place");
            let mut rest = vec![0; 10 - start as usize];
            read.read_exact(&mut rest).expect("there");
            out = [7; 10];
            out[4] = 9;
            assert_eq!(rest, out[start as usize..]);
        }
    }

    #[test]
    fn a_title_becomes_free_space_and_tables_do_not_count() {
        let table = boxed(*b"stsz", &vec![0; 2 * MAX_HEADER_BYTES]);
        let track = |rest: &[u8]| {
            let stbl = boxed(*b"stbl", &[&table, rest].concat());
            boxed(*b"trak", &boxed(*b"mdia", &boxed(*b"minf", &stbl)))
        };
        let cover = boxed(*b"udta", &vec![1; 2 * MAX_HEADER_BYTES]);
        let mut whole = [track(&[]), cover.clone()].concat();
        lighten(&mut whole).expect("nothing of it is large");
        let free = whole.len() - cover.len() + 4;
        assert_eq!(whole[free..free + 4], *b"free");
        let mut heavy = track(&boxed(*b"stsd", &vec![0; MAX_HEADER_BYTES]));
        assert!(matches!(lighten(&mut heavy), Err(VideoError::Container(_))));
        // what is not in order is left for the decoder
        for wrong in [
            &[0, 0, 0, 4, b't', b'r', b'a', b'k'][..],
            &[0, 0, 0],
            &[0, 0, 0, 1, 0, 0, 0, 0],
        ] {
            let mut same = wrong.to_vec();
            assert!(lighten(&mut same).is_ok());
            assert_eq!(same, wrong);
        }
    }
}
