//! A pool of long-lived ExifTool processes read by path.
//!
//! Each process is `exiftool -stay_open True -@ -`, the documented way to avoid paying ExifTool's
//! start-up per file (<https://exiftool.org/exiftool_pod.html>, `-stay_open`). One read is one
//! request on one process, framed with `-execute<n>` and answered up to `{ready<n>}` (see
//! [`ExifToolPool::read`]). A request is `-j`, `-G1` (the family 1 group of each key, so the EXIF,
//! XMP, IPTC and QuickTime copies of a tag are told apart), `-fast` unless the file is a QuickTime
//! container, and one `-<tag>` per wanted tag; `-n` is given once at start-up as `-common_args`.
//!
//! A process that fails or exceeds the read bound is killed and reaped, and the next read starts a
//! replacement. A read that finds every process busy waits, but only up to a bound and only behind
//! a bounded number of other waiting reads; past either it is refused with
//! [`ExifToolError::Busy`], so a flood of photos pushes back on the caller instead of queueing
//! without limit. The pool is per server process: several processes each hold their own.

mod child;
mod settings;

use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::sync::{Semaphore, TryAcquireError};
use tokio::time::timeout;

use child::{Child, ChildError, MAX_OUTPUT};
pub use settings::{
    BIN_KEY, ExifToolSettings, MAX_WAITING_KEY, POOL_SIZE_KEY, QUEUE_WAIT_KEY, READ_TIMEOUT_KEY,
    TRACKS_POOL_SIZE_KEY, TRACKS_TIMEOUT_BASE_KEY, TRACKS_TIMEOUT_PER_GB_KEY, TracksSettings,
};

/// The most one embedded-document read (`-ee3`) may print: a long action-camera clip has tens of
/// thousands of timed fixes, each a few hundred bytes of JSON.
pub const EMBEDDED_MAX_OUTPUT: usize = 256 * 1024 * 1024;

/// The tags of one file as ExifTool printed them (`-j -G1 -n`), the first row of its answer.
pub type Tags = Map<String, Value>;

/// Why a read did not give tags. The messages never carry ExifTool's own text: it can hold a
/// coordinate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExifToolError {
    /// The pool could not start a process (the program is missing, is not ExifTool 12.15 or newer,
    /// or did not answer). `binary` is the value of `OP_EXIFTOOL_BIN`.
    Start {
        /// The program that was tried.
        binary: String,
    },
    /// The process did not answer in time and was killed; a timeout is not retried.
    Timeout,
    /// The process died, closed its output or answered more than 16 MiB, twice in a row.
    Failed,
    /// ExifTool printed nothing: it found no file or could not open it.
    EmptyOutput,
    /// ExifTool's answer was not a JSON list of one object per file, twice in a row.
    BadOutput,
    /// The path cannot be sent: it is empty, holds a line break or a NUL byte, or starts with `-`
    /// or `#`, which ExifTool would read as an option or a comment.
    InvalidPath,
    /// A tag assignment of a write holds a line break or a NUL byte, which would split it into
    /// two arguments.
    InvalidArgument,
    /// ExifTool wrote no file: it refused the request (an unknown tag, an existing output file).
    NotCreated,
    /// Every process is busy and the read may not wait (any longer).
    Busy(Busy),
    /// The pool was closed.
    Closed,
}

/// Why a read was refused for load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Busy {
    /// `OP_EXIFTOOL_MAX_WAITING` reads were already waiting.
    QueueFull,
    /// No process became free within `OP_EXIFTOOL_QUEUE_WAIT_S`.
    WaitedTooLong,
}

impl std::fmt::Display for ExifToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Start { binary } => write!(
                f,
                "exiftool could not be started from {BIN_KEY}={binary:?} (missing, not ExifTool 12.15 or newer, or no answer to -ver; setpriv from util-linux is also needed)"
            ),
            Self::Timeout => write!(f, "exiftool did not answer within {READ_TIMEOUT_KEY}"),
            Self::Failed => write!(f, "exiftool died or answered too much, twice"),
            Self::EmptyOutput => write!(f, "exiftool printed nothing for the file"),
            Self::BadOutput => write!(f, "exiftool's answer was not the expected JSON, twice"),
            Self::InvalidPath => write!(f, "the path cannot be sent to exiftool"),
            Self::InvalidArgument => write!(f, "a tag assignment cannot be sent to exiftool"),
            Self::NotCreated => write!(f, "exiftool did not create the file"),
            Self::Busy(Busy::QueueFull) => {
                write!(
                    f,
                    "exiftool is busy and {MAX_WAITING_KEY} reads already wait"
                )
            }
            Self::Busy(Busy::WaitedTooLong) => {
                write!(f, "no exiftool process became free within {QUEUE_WAIT_KEY}")
            }
            Self::Closed => write!(f, "the exiftool pool is closed"),
        }
    }
}

impl std::error::Error for ExifToolError {}

/// The pool. Share it between tasks behind an `Arc`.
pub struct ExifToolPool {
    settings: ExifToolSettings,
    /// Processes between reads. The processes are this server process's own resource, not shared
    /// state; the lock is held only to move one in or out.
    idle: Mutex<Vec<Child>>,
    /// One permit per process the pool may have running.
    processes: Semaphore,
    /// One permit per read that may be running or waiting.
    admission: Semaphore,
    /// The ExifTool version the processes answered to `-ver` at start (one binary, one version).
    version: (u32, u32),
}

impl ExifToolPool {
    /// Start `settings.pool_size` processes now, so a missing or wrong ExifTool fails at start-up
    /// and not at the first photo. Call it from the runtime's own threads (see the module
    /// documentation of the child process).
    ///
    /// # Errors
    ///
    /// [`ExifToolError::Start`] when a process cannot start; the ones already started are killed.
    pub async fn start(settings: ExifToolSettings) -> Result<Self, ExifToolError> {
        let mut started = Vec::with_capacity(settings.pool_size);
        for _ in 0..settings.pool_size {
            started.push(Self::spawn(&settings).await?);
        }
        let version = started.first().map_or((0, 0), Child::version);
        Ok(Self {
            version,
            processes: Semaphore::new(settings.pool_size),
            admission: Semaphore::new(settings.pool_size + settings.max_waiting),
            idle: Mutex::new(started),
            settings,
        })
    }

    async fn spawn(settings: &ExifToolSettings) -> Result<Child, ExifToolError> {
        Child::start(settings.binary.as_os_str())
            .await
            .map_err(|_| ExifToolError::Start {
                binary: settings.binary.display().to_string(),
            })
    }

    /// The version of the ExifTool the pool runs, `(major, minor)` of `exiftool -ver` (`(0, 0)` for a
    /// pool of no process). Some tags change meaning between versions (GoPro `GPSSpeed`, 13.04).
    #[must_use]
    pub fn version(&self) -> (u32, u32) {
        self.version
    }

    /// How many processes the pool runs: the most reads it serves at once.
    #[must_use]
    pub fn pool_size(&self) -> usize {
        self.settings.pool_size
    }

    /// Read the tags `tags` (for example `EXIF:Orientation`) of the file at `path`.
    ///
    /// The request is `-j`, `-G1`, `-fast` (not for a QuickTime container), one `-<tag>` per tag
    /// and the path, then `-execute<n>`; the answer is the first object of the JSON list ExifTool prints, an empty map for an empty list.
    /// A process that dies or garbles its answer is replaced and the read tried once more on the
    /// fresh process; a timeout is not retried. If the future is dropped while a read runs, the
    /// process of that read is killed with it.
    ///
    /// # Errors
    ///
    /// See [`ExifToolError`].
    pub async fn read(&self, path: &Path, tags: &[&str]) -> Result<Tags, ExifToolError> {
        let request = request_lines(path, tags)?;
        self.run(&request, self.settings.read_timeout, MAX_OUTPUT)
            .await
    }

    /// Every tag of the file at `path`, for a check that nothing is left in it: `-a` lists a tag
    /// that occurs more than once, `-u` the tags ExifTool cannot name, and `-fast` is not given, so
    /// a trailer after the picture is read too (<https://exiftool.org/exiftool_pod.html>, `-a`,
    /// `-u`, `-fast`). Keys are `Group1:Tag`.
    ///
    /// # Errors
    ///
    /// See [`ExifToolError`].
    pub async fn read_everything(&self, path: &Path) -> Result<Tags, ExifToolError> {
        let request = request_lines_everything(path)?;
        self.run(&request, self.settings.read_timeout, MAX_OUTPUT)
            .await
    }

    /// [`ExifToolPool::read`] with ExifTool's `-struct` option: a structure tag is returned as one
    /// nested JSON object (<https://exiftool.org/struct.html#Read>). Flattened (the default) the
    /// fields of a list of structures are separate lists, and a field a list item lacks drops out
    /// of its list, so the items can no longer be told apart (a region list with an unnamed region
    /// pairs a name with the wrong area).
    ///
    /// # Errors
    ///
    /// See [`ExifToolPool::read`].
    pub async fn read_structured(&self, path: &Path, tags: &[&str]) -> Result<Tags, ExifToolError> {
        let request = request_lines_structured(path, tags)?;
        self.run(&request, self.settings.read_timeout, MAX_OUTPUT)
            .await
    }

    /// Create a new XMP file at `out` from the tag assignments `assignments` alone (each
    /// `<tag>=<value>` or `<tag><=<file>`), with no source file: ExifTool's `-o` creates "certain
    /// types of files from scratch" when no file is given and the output name has an XMP
    /// extension (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>). ExifTool never overwrites
    /// an existing output file, so `out` must not exist. The write is tried once: a process that
    /// died may have made the file already, so the caller repeats it with a fresh `out`.
    ///
    /// # Errors
    ///
    /// [`ExifToolError::InvalidPath`] or [`ExifToolError::InvalidArgument`] for what cannot be
    /// sent, [`ExifToolError::NotCreated`] when ExifTool did not report the file created, else
    /// as [`ExifToolPool::read`].
    pub async fn write_new_xmp(
        &self,
        out: &Path,
        assignments: &[String],
    ) -> Result<(), ExifToolError> {
        let request = request_lines_write(out, assignments)?;
        self.run_with(
            &request,
            self.settings.read_timeout,
            MAX_OUTPUT,
            1,
            !leaves_process_changed(assignments),
            parse_created,
        )
        .await
    }

    /// Write a copy of the file at `source` to `out` with the tag assignments `assignments` applied
    /// (each `-<tag>=<value>`, `-<tag>=` to delete a tag, or `-<group>:all=` to delete a group):
    /// ExifTool's `-o` writes the changed file to a new name and leaves the source untouched
    /// (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>). ExifTool never overwrites an existing
    /// output file, so `out` must not exist. The write is tried once, as for
    /// [`ExifToolPool::write_new_xmp`].
    ///
    /// # Errors
    ///
    /// [`ExifToolError::InvalidPath`] or [`ExifToolError::InvalidArgument`] for what cannot be
    /// sent, [`ExifToolError::NotCreated`] when ExifTool did not report the file created (a format
    /// it cannot write, an existing `out`), else as [`ExifToolPool::read`].
    pub async fn write_copy(
        &self,
        source: &Path,
        out: &Path,
        assignments: &[String],
    ) -> Result<(), ExifToolError> {
        let mut request = request_lines_write(out, assignments)?;
        request.push(path_argument(source)?.to_vec());
        self.run_with(
            &request,
            self.settings.read_timeout,
            MAX_OUTPUT,
            1,
            !leaves_process_changed(assignments),
            parse_copy_made,
        )
        .await
    }

    /// Read `tags` of the file at `path` like [`ExifToolPool::read`], but within `bound` instead
    /// of `OP_EXIFTOOL_READ_TIMEOUT_S`, and with `-u` and `-b`: a tag ExifTool does not decode (for
    /// example the `hvcC` and `esds` boxes of a video track) is answered as `base64:<bytes>`, so
    /// the caller can read its bytes.
    ///
    /// # Errors
    ///
    /// See [`ExifToolError`].
    pub async fn read_binary(
        &self,
        path: &Path,
        tags: &[&str],
        bound: Duration,
    ) -> Result<Tags, ExifToolError> {
        let request = request_lines_binary(path, tags)?;
        self.run(&request, bound, MAX_OUTPUT).await
    }

    /// Read the one binary `tag` (a picture embedded in a RAW, for example `SubIFD:JpgFromRaw`) of
    /// the file at `path` as [`ExifToolPool::read_binary`] does, within `bound`, with an answer of up
    /// to `max_output` bytes (the base64 text of the picture) instead of the 16 MiB of a plain read.
    ///
    /// # Errors
    ///
    /// See [`ExifToolError`].
    pub async fn read_picture(
        &self,
        path: &Path,
        tag: &str,
        bound: Duration,
        max_output: usize,
    ) -> Result<Tags, ExifToolError> {
        let request = request_lines_binary(path, &[tag])?;
        self.run(&request, bound, max_output).await
    }

    /// Read the timed metadata of the video at `path` (`-ee3`, the documented way to extract
    /// embedded documents, <https://exiftool.org/exiftool_pod.html#ee-NUM>): `tags` of every
    /// embedded document, within `bound`, with no `-fast`.
    ///
    /// The keys are `Doc<n>:<tag>` for the n-th embedded document (a metadata sample), and
    /// `Doc<n>:Copy<m>:<tag>` where one sample holds several values of a tag (`-a` allows the
    /// duplicates and group family 4 numbers them: a GoPro sample holds about 18 fixes). The
    /// answer may be up to [`EMBEDDED_MAX_OUTPUT`] bytes.
    ///
    /// # Errors
    ///
    /// See [`ExifToolError`].
    pub async fn read_embedded(
        &self,
        path: &Path,
        tags: &[&str],
        bound: Duration,
    ) -> Result<Tags, ExifToolError> {
        let request = request_lines_embedded(path, tags)?;
        self.run(&request, bound, EMBEDDED_MAX_OUTPUT).await
    }

    async fn run(
        &self,
        request: &[Vec<u8>],
        bound: Duration,
        max_output: usize,
    ) -> Result<Tags, ExifToolError> {
        self.run_with(request, bound, max_output, 2, true, parse_answer)
            .await
    }

    /// One request on a process, tried up to `attempts` times on fresh processes, its answer
    /// turned into a value by `parse`. The process goes back to the pool when `reuse` is true, else
    /// it is stopped after the request.
    async fn run_with<T>(
        &self,
        request: &[Vec<u8>],
        bound: Duration,
        max_output: usize,
        attempts: usize,
        reuse: bool,
        parse: fn(&[u8]) -> Result<T, ExifToolError>,
    ) -> Result<T, ExifToolError> {
        let lines: Vec<&[u8]> = request.iter().map(Vec::as_slice).collect();
        let _admitted = self.admission.try_acquire().map_err(|e| match e {
            TryAcquireError::NoPermits => ExifToolError::Busy(Busy::QueueFull),
            TryAcquireError::Closed => ExifToolError::Closed,
        })?;
        let _process = match timeout(self.settings.queue_wait, self.processes.acquire()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => return Err(ExifToolError::Closed),
            Err(_) => return Err(ExifToolError::Busy(Busy::WaitedTooLong)),
        };
        let mut last = ExifToolError::Failed;
        for _ in 0..attempts {
            let mut child = self.checkout().await?;
            match child.execute(&lines, bound, max_output).await {
                Ok(answer) => match parse(&answer) {
                    Ok(parsed) => {
                        self.release(child, reuse).await;
                        return Ok(parsed);
                    }
                    Err(clean @ (ExifToolError::EmptyOutput | ExifToolError::NotCreated)) => {
                        self.release(child, reuse).await;
                        return Err(clean);
                    }
                    Err(error) => last = error,
                },
                Err(ChildError::Timeout) => {
                    child.discard().await;
                    tracing::warn!("exiftool read timed out; the process was killed");
                    return Err(ExifToolError::Timeout);
                }
                Err(_) => last = ExifToolError::Failed,
            }
            child.discard().await;
            tracing::warn!(error = %last, "exiftool read failed; the process was replaced");
        }
        Err(last)
    }

    /// A running process: an idle one, else a new one (the pool never has more than its size, the
    /// permit the caller holds says so).
    async fn checkout(&self) -> Result<Child, ExifToolError> {
        loop {
            let candidate = self
                .idle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop();
            let Some(mut child) = candidate else {
                return Self::spawn(&self.settings).await;
            };
            if child.has_exited() {
                child.discard().await;
            } else {
                return Ok(child);
            }
        }
    }

    async fn release(&self, child: Child, reuse: bool) {
        if reuse {
            self.give_back(child).await;
        } else {
            child.quit().await;
        }
    }

    async fn give_back(&self, child: Child) {
        if self.processes.is_closed() {
            child.quit().await;
        } else {
            self.idle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(child);
        }
    }

    /// Stop the pool: new and waiting reads get [`ExifToolError::Closed`], each idle process is
    /// asked to quit and reaped (killed after five seconds), and a process still in a read is
    /// reaped when that read ends.
    pub async fn close(&self) {
        self.processes.close();
        self.admission.close();
        let idle = std::mem::take(&mut *self.idle.lock().unwrap_or_else(PoisonError::into_inner));
        for child in idle {
            child.quit().await;
        }
    }
}

/// Containers whose date and location tags can sit after the media data: `-fast` stops ExifTool
/// before them (<https://exiftool.org/exiftool_pod.html>, `-fast`), so a read of one leaves it out.
const QUICKTIME_EXTENSIONS: [&str; 4] = ["mov", "mp4", "m4v", "3gp"];

fn is_quicktime(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        QUICKTIME_EXTENSIONS
            .iter()
            .any(|q| e.eq_ignore_ascii_case(q))
    })
}

/// The path as a request argument, or [`ExifToolError::InvalidPath`].
fn path_argument(path: &Path) -> Result<&[u8], ExifToolError> {
    let bytes = path.as_os_str().as_bytes();
    let unsafe_start = matches!(bytes.first(), Some(b'-' | b'#'));
    if bytes.is_empty() || unsafe_start || bytes.iter().any(|b| matches!(b, b'\n' | b'\r' | 0)) {
        return Err(ExifToolError::InvalidPath);
    }
    Ok(bytes)
}

/// A request: `options`, one `-<tag>` per tag and the path.
fn request(path: &Path, options: &[&str], tags: &[&str]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    let bytes = path_argument(path)?;
    let mut lines: Vec<Vec<u8>> = options.iter().map(|o| o.as_bytes().to_vec()).collect();
    lines.extend(tags.iter().map(|tag| format!("-{tag}").into_bytes()));
    lines.push(bytes.to_vec());
    Ok(lines)
}

/// The lines of [`ExifToolPool::read_everything`]: every tag of every group, unknown and repeated
/// ones included, and no `-fast`, which would stop before a trailer.
fn request_lines_everything(path: &Path) -> Result<Vec<Vec<u8>>, ExifToolError> {
    request(path, &["-j", "-G1", "-a", "-u"], &["all"])
}

/// The lines of one read.
fn request_lines(path: &Path, tags: &[&str]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    let options: &[&str] = if is_quicktime(path) {
        &["-j", "-G1"]
    } else {
        &["-j", "-G1", "-fast"]
    };
    request(path, options, tags)
}

/// The lines of [`ExifToolPool::read_structured`]: a read with `-struct`, so a structure tag such
/// as `XMP-mwg-rs:RegionInfo` comes back as one nested object instead of one list per field.
fn request_lines_structured(path: &Path, tags: &[&str]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    let options: &[&str] = if is_quicktime(path) {
        &["-j", "-G1", "-struct"]
    } else {
        &["-j", "-G1", "-struct", "-fast"]
    };
    request(path, options, tags)
}

/// The lines of [`ExifToolPool::read_binary`]: a QuickTime container, so no `-fast`.
fn request_lines_binary(path: &Path, tags: &[&str]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    request(path, &["-j", "-G1", "-u", "-b"], tags)
}

/// The lines of [`ExifToolPool::read_embedded`]: `-ee3` extracts the timed documents, `-a` keeps
/// every value of a tag, `-G3:4` names each key by document and by copy.
fn request_lines_embedded(path: &Path, tags: &[&str]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    request(path, &["-j", "-G3:4", "-a", "-ee3"], tags)
}

/// The lines of [`ExifToolPool::write_new_xmp`]: `-o <out>` then the assignments. No `-j`: a
/// write prints a one-line summary, not JSON.
fn request_lines_write(out: &Path, assignments: &[String]) -> Result<Vec<Vec<u8>>, ExifToolError> {
    let out = path_argument(out)?;
    let mut lines = vec![b"-o".to_vec(), out.to_vec()];
    let mut previous = "";
    for assignment in assignments {
        let bytes = assignment.as_bytes();
        let source_of_tags = assignment == "@" && previous.eq_ignore_ascii_case("-tagsFromFile");
        if bytes.iter().any(|b| matches!(b, b'\n' | b'\r' | 0))
            || !(assignment.starts_with('-') || source_of_tags)
        {
            return Err(ExifToolError::InvalidArgument);
        }
        lines.push(bytes.to_vec());
        previous = assignment;
    }
    Ok(lines)
}

/// Whether a write leaves its process changed for the reads after it: it assigns a structure
/// (`Tag={...}` or `Tag=[...]`), which makes a process stop printing the flattened fields of structure
/// tags (`XMP-mwg-rs:RegionType` and the like, measured with ExifTool 12.76 in `-stay_open` mode, and
/// `-struct0` does not undo it), or it names a tag of the `MWG:` group, whose first use loads the
/// Metadata Working Group module and from then on adds its `MWG:` composite tags to every read of
/// that process (measured with ExifTool 12.76), which the read-back of an allow-list copy would take
/// for tags of the file. A pool process that did is stopped after the write instead of being reused.
fn leaves_process_changed(assignments: &[String]) -> bool {
    assignments
        .iter()
        .any(|a| a.contains("={") || a.contains("=[") || a.starts_with("-MWG:"))
}

/// ExifTool prints `    1 image files created` when it made the one file.
fn parse_created(answer: &[u8]) -> Result<(), ExifToolError> {
    let text = String::from_utf8_lossy(answer);
    if text.lines().any(|l| l.trim() == "1 image files created") {
        Ok(())
    } else {
        Err(ExifToolError::NotCreated)
    }
}

/// ExifTool prints `    1 image files copied` and not `created` when `-o` made a copy of a source in
/// which no tag needed a change, for example a delete of a group the file does not hold
/// (observed with ExifTool 12.76); the file at `out` exists all the same, so a copy is made on
/// either summary.
fn parse_copy_made(answer: &[u8]) -> Result<(), ExifToolError> {
    let text = String::from_utf8_lossy(answer);
    if text
        .lines()
        .any(|l| matches!(l.trim(), "1 image files created" | "1 image files copied"))
    {
        Ok(())
    } else {
        Err(ExifToolError::NotCreated)
    }
}

/// The first object of ExifTool's JSON list.
fn parse_answer(answer: &[u8]) -> Result<Tags, ExifToolError> {
    if answer.iter().all(u8::is_ascii_whitespace) {
        return Err(ExifToolError::EmptyOutput);
    }
    match serde_json::from_slice::<Value>(answer) {
        Ok(Value::Array(rows)) => match rows.into_iter().next() {
            None => Ok(Tags::new()),
            Some(Value::Object(tags)) => Ok(tags),
            Some(_) => Err(ExifToolError::BadOutput),
        },
        _ => Err(ExifToolError::BadOutput),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_quicktime_container_is_a_video_row_of_the_accepted_formats_table() {
        let videos = op_config::formats::extensions_of(op_config::formats::Kind::Video);
        for extension in QUICKTIME_EXTENSIONS {
            assert!(
                videos.contains(&format!(".{extension}").as_str()),
                "{extension} is not a video row of examples/formats/accepted.tsv"
            );
        }
    }

    #[test]
    fn a_write_request_is_the_output_then_the_assignments_and_nothing_that_splits() {
        let lines = request_lines_write(
            Path::new("/scratch/out.xmp"),
            &[
                "-XMP-dc:Title=x".to_owned(),
                "-XMP-dc:Subject=#y".to_owned(),
            ],
        )
        .unwrap();
        let text: Vec<&[u8]> = lines.iter().map(Vec::as_slice).collect();
        assert_eq!(
            text,
            [
                &b"-o"[..],
                b"/scratch/out.xmp",
                b"-XMP-dc:Title=x",
                b"-XMP-dc:Subject=#y"
            ]
        );
        for bad in [
            "-XMP-dc:Title=a\nb",
            "-XMP-dc:Title=a\rb",
            "-XMP-dc:Title=a\0b",
            "XMP-dc:Title=x",
        ] {
            assert_eq!(
                request_lines_write(Path::new("/s/o.xmp"), &[bad.to_owned()]),
                Err(ExifToolError::InvalidArgument)
            );
        }
        assert_eq!(
            request_lines_write(Path::new("-o.xmp"), &[]),
            Err(ExifToolError::InvalidPath)
        );
    }

    #[test]
    fn a_tags_from_file_source_is_the_one_bare_argument_a_write_may_carry() {
        let lines = request_lines_write(
            Path::new("/scratch/out.jpg"),
            &[
                "-all=".to_owned(),
                "-tagsFromFile".to_owned(),
                "@".to_owned(),
                "-Orientation".to_owned(),
            ],
        )
        .unwrap();
        let text: Vec<&[u8]> = lines.iter().map(Vec::as_slice).collect();
        assert_eq!(
            text,
            [
                &b"-o"[..],
                b"/scratch/out.jpg",
                b"-all=",
                b"-tagsFromFile",
                b"@",
                b"-Orientation"
            ]
        );
        for bad in [
            vec!["@".to_owned()],
            vec!["-all=".to_owned(), "@".to_owned()],
            vec!["-tagsFromFile".to_owned(), "@x".to_owned()],
            vec!["-tagsFromFile".to_owned(), "x".to_owned()],
        ] {
            assert_eq!(
                request_lines_write(Path::new("/s/o.jpg"), &bad),
                Err(ExifToolError::InvalidArgument),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_full_read_back_scans_the_whole_file_and_lists_unknown_and_duplicate_tags() {
        let lines = |path: &str| -> Vec<String> {
            request_lines_everything(Path::new(path))
                .unwrap()
                .into_iter()
                .map(|l| String::from_utf8(l).unwrap())
                .collect()
        };
        assert_eq!(
            lines("/s/a.jpg"),
            ["-j", "-G1", "-a", "-u", "-all", "/s/a.jpg"]
        );
        assert_eq!(
            request_lines_everything(Path::new("-x.jpg")),
            Err(ExifToolError::InvalidPath)
        );
    }

    #[test]
    fn a_copy_request_is_the_output_the_assignments_and_last_the_source() {
        let mut lines =
            request_lines_write(Path::new("/scratch/out.jpg"), &["-GPS:all=".to_owned()]).unwrap();
        lines.push(path_argument(Path::new("/photos/a.jpg")).unwrap().to_vec());
        let text: Vec<&[u8]> = lines.iter().map(Vec::as_slice).collect();
        assert_eq!(
            text,
            [
                &b"-o"[..],
                b"/scratch/out.jpg",
                b"-GPS:all=",
                b"/photos/a.jpg"
            ]
        );
        assert_eq!(
            path_argument(Path::new("-a.jpg")),
            Err(ExifToolError::InvalidPath)
        );
    }

    #[test]
    fn a_structured_read_adds_struct_and_keeps_the_rest_of_a_read() {
        let lines = |path: &str| -> Vec<String> {
            request_lines_structured(Path::new(path), &["XMP-mwg-rs:RegionInfo"])
                .unwrap()
                .into_iter()
                .map(|l| String::from_utf8(l).unwrap())
                .collect()
        };
        assert_eq!(
            lines("/s/a.jpg"),
            [
                "-j",
                "-G1",
                "-struct",
                "-fast",
                "-XMP-mwg-rs:RegionInfo",
                "/s/a.jpg"
            ]
        );
        assert_eq!(
            lines("/s/a.mov"),
            ["-j", "-G1", "-struct", "-XMP-mwg-rs:RegionInfo", "/s/a.mov"]
        );
        assert_eq!(
            request_lines_structured(Path::new("-x.jpg"), &[]),
            Err(ExifToolError::InvalidPath)
        );
    }

    #[test]
    fn a_write_that_assigns_a_structure_or_loads_a_module_retires_its_process() {
        let plain = ["-XMP-dc:Title={braces in a title}".to_owned()];
        assert!(
            leaves_process_changed(&plain),
            "a value that opens with a brace is read as a structure"
        );
        assert!(leaves_process_changed(&[
            "-XMP-mwg-rs:RegionInfo={RegionList=[]}".to_owned()
        ]));
        assert!(leaves_process_changed(&["-MWG:Keywords=a".to_owned()]));
        assert!(leaves_process_changed(&["-MWG:Description=a".to_owned()]));
        assert!(!leaves_process_changed(&[
            "-XMP-dc:Title=Sunset {x}".to_owned()
        ]));
        assert!(!leaves_process_changed(&["-XMP-dc:Subject=a".to_owned()]));
    }

    #[test]
    fn a_copy_with_nothing_to_change_is_still_a_made_copy() {
        // `exiftool -o out` prints "copied" and not "created" when no tag of the source needed a
        // change (a clip that holds no place, asked to drop its place): the file at `out` exists.
        assert_eq!(parse_copy_made(b"    1 image files copied\n"), Ok(()));
        assert_eq!(parse_copy_made(b"    1 image files created\n"), Ok(()));
        for other in [&b""[..], b"    0 image files copied\n", b"Error: no\n"] {
            assert_eq!(parse_copy_made(other), Err(ExifToolError::NotCreated));
        }
        assert_eq!(
            parse_created(b"    1 image files copied\n"),
            Err(ExifToolError::NotCreated)
        );
    }

    #[test]
    fn only_the_created_summary_is_a_written_file() {
        assert_eq!(parse_created(b"    1 image files created\n"), Ok(()));
        for other in [&b""[..], b"    0 image files created\n", b"Error: no\n"] {
            assert_eq!(parse_created(other), Err(ExifToolError::NotCreated));
        }
    }
}
