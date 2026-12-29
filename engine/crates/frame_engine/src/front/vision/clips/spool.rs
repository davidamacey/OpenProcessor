//! The scratch file a clip is written to while it arrives. The decoder reads a file, so the bytes are
//! on disk for the length of the call and no longer: the file has a random name with no part from the
//! caller, only this process may read it, and it goes with the value that holds it, however the call
//! ends. What a killed process left behind goes at the next start.

use std::fmt::Write as _;
use std::fs;
use std::io::{self, ErrorKind, Write as _};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use op_vision_proto::reason::Reason;
use op_vision_server::refusal::Refusal;
use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, TempPath};

use super::shares::{NoShare, Share, Shares};

/// What every scratch file is named by, before its random part: only these are emptied at the start.
const PREFIX: &str = "op-clip-";
const RANDOM_BYTES: usize = 24;
/// The most bytes of clips on disk at once, counted when a clip is announced.
pub const MAX_HELD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// The hint of a clip that found no room.
const ROOM_RETRY: Duration = Duration::from_secs(10);

/// Why a clip is not taken.
#[derive(Debug, thiserror::Error)]
pub enum SpoolFault {
    /// The clips on disk leave no room for it.
    #[error("no room for another clip")]
    Full,
    /// The clips of this caller take their part of the room.
    #[error("no room for another clip of this caller")]
    Own,
    /// The chunks are not in order, or do not add up to the announced size.
    #[error("the chunks do not make the announced clip")]
    Sequence,
    /// The clip is not the announced one.
    #[error("the checksum of the clip is another")]
    Checksum,
    /// The disk failed.
    #[error("the scratch file: {0}")]
    Disk(io::Error),
}

impl From<io::Error> for SpoolFault {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            ErrorKind::StorageFull | ErrorKind::QuotaExceeded => Self::Full,
            _ => Self::Disk(e),
        }
    }
}

impl SpoolFault {
    /// What the caller is told.
    #[must_use]
    pub fn refusal(&self) -> Refusal {
        match self {
            Self::Full => Refusal::new(Reason::MemoryBudget).retry_after(ROOM_RETRY),
            Self::Own => Refusal::new(Reason::ClientInFlightLimit).retry_after(ROOM_RETRY),
            Self::Sequence => Refusal::new(Reason::ClipSequence),
            Self::Checksum => Refusal::new(Reason::ClipChecksum),
            Self::Disk(e) => {
                tracing::error!("a clip could not be kept while it arrived: {}", e.kind());
                Refusal::new(Reason::EngineFault)
            }
        }
    }
}

/// The folder of the scratch files and the room they share.
#[derive(Debug)]
pub struct Spool {
    dir: PathBuf,
    /// The bytes of the clips on disk, those announced and still on their way included.
    room: Shares,
}

impl Spool {
    /// The spool in `dir`, which is made when it is missing, at most `most` bytes on disk at once. The
    /// scratch files an earlier process left are removed, and nothing else.
    ///
    /// # Errors
    ///
    /// The folder cannot be made, read or written.
    pub fn open(dir: &Path, most: u64) -> io::Result<Self> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let ours = entry.file_name().to_string_lossy().starts_with(PREFIX);
            if ours && entry.file_type()?.is_file() {
                fs::remove_file(entry.path())?;
            }
        }
        let spool = Self {
            dir: dir.to_owned(),
            room: Shares::new(most),
        };
        // a folder that cannot be written shows at the start, not at the first clip
        spool.file()?;
        Ok(spool)
    }

    /// The folder, under which every [`Clip`] is.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The room that is taken.
    #[cfg(test)]
    pub fn held(&self) -> u64 {
        self.room.held()
    }

    /// A clip of `size` bytes that `client` is about to send. Its whole room is taken before the first
    /// write.
    ///
    /// # Errors
    ///
    /// [`SpoolFault::Full`] when the room is taken, [`SpoolFault::Own`] when `client` has its part of it,
    /// [`SpoolFault::Disk`] when no file can be made.
    pub fn begin(&self, client: &str, size: u64) -> Result<Upload, SpoolFault> {
        let room = self.room.take(client, size).map_err(|none| match none {
            NoShare::All => SpoolFault::Full,
            NoShare::Own => SpoolFault::Own,
        })?;
        Ok(Upload {
            file: self.file()?,
            hash: Sha256::new(),
            announced: size,
            received: 0,
            room,
        })
    }

    /// A new file only this user may read (`tempfile` makes it with mode 600 and `O_EXCL`).
    fn file(&self) -> io::Result<NamedTempFile> {
        tempfile::Builder::new()
            .prefix(PREFIX)
            .rand_bytes(RANDOM_BYTES)
            .tempfile_in(&self.dir)
    }
}

/// A clip on its way. Dropped, its file is gone.
#[derive(Debug)]
pub struct Upload {
    // before the room: the bytes are off the disk when their room is free
    file: NamedTempFile,
    hash: Sha256,
    announced: u64,
    received: u64,
    room: Share,
}

impl Upload {
    /// The announced size of the clip.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.announced
    }

    /// Writes the next chunk, which starts at `offset` of the clip. Blocks on the disk.
    ///
    /// # Errors
    ///
    /// [`SpoolFault::Sequence`] for an empty chunk, one at another place, or one byte more than the
    /// announced size, before anything of it is written; [`SpoolFault::Disk`].
    pub fn write(&mut self, offset: i64, data: &[u8]) -> Result<(), SpoolFault> {
        let length = data.len() as u64;
        let in_place = u64::try_from(offset) == Ok(self.received);
        if length == 0 || !in_place || length > self.announced - self.received {
            return Err(SpoolFault::Sequence);
        }
        self.file.write_all(data)?;
        self.hash.update(data);
        self.received += length;
        Ok(())
    }

    /// The whole clip, once every byte came and their SHA-256 is `sha256`, 64 lowercase digits.
    ///
    /// # Errors
    ///
    /// [`SpoolFault::Sequence`] for a clip shorter than announced, [`SpoolFault::Checksum`] for another
    /// clip.
    pub fn finish(self, sha256: &str) -> Result<Clip, SpoolFault> {
        if self.received != self.announced {
            return Err(SpoolFault::Sequence);
        }
        let digest = self.hash.finalize().iter().fold(
            String::with_capacity(sha256.len()),
            |mut text, byte| {
                // writing to a `String` does not fail
                let _ = write!(text, "{byte:02x}");
                text
            },
        );
        if digest != sha256 {
            return Err(SpoolFault::Checksum);
        }
        Ok(Clip {
            path: self.file.into_temp_path(),
            _room: self.room,
        })
    }
}

/// A clip that arrived whole. Dropped, its file is gone.
#[derive(Debug)]
pub struct Clip {
    path: TempPath,
    _room: Share,
}

impl AsRef<Path> for Clip {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    const MOST: u64 = 200;

    fn spool() -> (tempfile::TempDir, Spool) {
        let dir = tempfile::tempdir().expect("a folder");
        let spool = Spool::open(&dir.path().join("clips"), MOST).expect("a spool");
        (dir, spool)
    }

    fn sha256(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn files(spool: &Spool) -> Vec<PathBuf> {
        let entries = fs::read_dir(spool.dir()).expect("the folder");
        entries.map(|e| e.expect("an entry").path()).collect()
    }

    fn empty(spool: &Spool) {
        assert_eq!(files(spool), [] as [PathBuf; 0]);
        assert_eq!(spool.held(), 0);
    }

    #[test]
    fn a_whole_clip_is_read_back_and_goes_with_its_value() {
        let (_dir, spool) = spool();
        let mut upload = spool.begin("a", 5).expect("room");
        upload.write(0, b"abc").expect("a chunk");
        upload.write(3, b"de").expect("a chunk");
        let clip = upload.finish(&sha256(b"abcde")).expect("whole");
        assert_eq!(fs::read(&clip).expect("read"), b"abcde");
        assert_eq!(spool.held(), 5);
        drop(clip);
        empty(&spool);
    }

    #[test]
    fn a_file_is_private_and_its_name_is_not_known_before() {
        let (_dir, spool) = spool();
        let folder = fs::metadata(spool.dir()).expect("the folder");
        assert_eq!(folder.permissions().mode() & 0o777, 0o700);
        let uploads = [1, 1].map(|size| spool.begin("a", size).expect("room"));
        let files = files(&spool);
        assert_eq!(files.len(), uploads.len());
        for file in &files {
            let mode = fs::metadata(file).expect("a file").permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
            let name = file.file_name().expect("a name").to_string_lossy();
            assert_eq!(name.len(), PREFIX.len() + RANDOM_BYTES, "{name}");
        }
    }

    #[test]
    fn a_chunk_out_of_place_or_over_the_size_is_refused_before_it_is_written() {
        let (_dir, spool) = spool();
        for (offset, data) in [
            (0, &b""[..]),
            (1, b"a"),
            (-1, b"a"),
            (3, b"defg"),
            (0, b"abc"),
        ] {
            let mut upload = spool.begin("a", 6).expect("room");
            upload.write(0, b"abc").expect("the first");
            let refused = upload.write(offset, data);
            assert!(
                matches!(refused, Err(SpoolFault::Sequence)),
                "{offset} {data:?}: {refused:?}"
            );
            let on_disk = fs::metadata(upload.file.path()).expect("a file").len();
            assert_eq!(on_disk, 3);
            drop(upload);
            empty(&spool);
        }
    }

    #[test]
    fn a_clip_that_is_short_or_another_is_refused_and_gone() {
        let (_dir, spool) = spool();
        let mut short = spool.begin("a", 4).expect("room");
        short.write(0, b"abc").expect("a chunk");
        let refused = short.finish(&sha256(b"abc"));
        assert!(matches!(refused, Err(SpoolFault::Sequence)), "{refused:?}");
        empty(&spool);
        let mut other = spool.begin("a", 3).expect("room");
        other.write(0, b"abc").expect("a chunk");
        let refused = other.finish(&sha256(b"abd"));
        assert!(matches!(refused, Err(SpoolFault::Checksum)), "{refused:?}");
        empty(&spool);
    }

    #[test]
    fn the_room_is_counted_before_a_byte_is_written() {
        let (_dir, spool) = spool();
        let first = spool.begin("a", 90).expect("room");
        assert_eq!(spool.held(), 90);
        let own = spool.begin("a", 11);
        assert!(matches!(own, Err(SpoolFault::Own)), "{own:?}");
        let second = spool.begin("b", 100).expect("its part");
        for size in [11, u64::MAX] {
            let refused = spool.begin("c", size);
            assert!(matches!(refused, Err(SpoolFault::Full)), "{refused:?}");
        }
        assert_eq!(files(&spool).len(), 2, "a refused clip has no file");
        drop(first);
        assert!(spool.begin("c", 90).is_ok());
        drop(second);
        empty(&spool);
        assert_eq!(SpoolFault::Full.refusal().reason(), Reason::MemoryBudget);
        let own = SpoolFault::Own.refusal();
        assert_eq!(own.reason(), Reason::ClientInFlightLimit);
    }

    #[test]
    fn a_panic_leaves_no_file() {
        let (_dir, spool) = spool();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut upload = spool.begin("a", 3).expect("room");
            upload.write(0, b"abc").expect("a chunk");
            let _clip = upload.finish(&sha256(b"abc")).expect("whole");
            panic!("a task that fails");
        }));
        assert!(ended.is_err());
        empty(&spool);
    }

    #[test]
    fn a_start_removes_the_scratch_files_and_nothing_else() {
        let dir = tempfile::tempdir().expect("a folder");
        let left = dir.path().join(format!("{PREFIX}left"));
        let other = dir.path().join("a_photo.jpg");
        let folder = dir.path().join(format!("{PREFIX}folder"));
        fs::write(&left, b"left").expect("written");
        fs::write(&other, b"other").expect("written");
        fs::create_dir(&folder).expect("made");
        Spool::open(dir.path(), MOST).expect("a spool");
        assert!(!left.exists());
        assert!(other.exists() && folder.exists());
    }

    #[test]
    fn a_folder_that_is_a_file_is_an_error_at_the_start() {
        let dir = tempfile::tempdir().expect("a folder");
        let file = dir.path().join("file");
        fs::write(&file, b"").expect("written");
        assert!(Spool::open(&file, MOST).is_err());
    }
}
