"""The one way the product runs ffmpeg: hardened, bounded, and killed with its job.

ffmpeg reads untrusted files (a library folder holds whatever the person put there) in a container
that holds the database and queue secrets, so every run goes through this module:

* :func:`input_args` is the only builder of an input. It forces the ``mov`` demuxer family with
  ``-f`` and allows only the ``file`` protocol with ``-protocol_whitelist`` (ffmpeg-protocols,
  "Protocol Options"; ffmpeg-formats, "mov": ``enable_drefs`` is off by default and never set), so a
  text file saved as ``x.mp4`` is not read by the ``hls`` or ``concat`` demuxer, which would open the
  ``http://`` and ``file://`` URLs it names.
* :func:`concat_input_args` is the only other one: the concat demuxer, over a list file a job wrote in its own
  scratch folder that names only that folder's part files (``-safe 1``: relative names of the portable character
  set; ffmpeg-formats, "concat"), so no library file is ever read through the concat demuxer.
* :func:`probe_stream_args` and :func:`probe_packet_args` read a file with ``ffprobe`` (:data:`FFPROBE`, from the
  same pinned build) through :func:`input_args`; :func:`probe` runs it like ffmpeg and keeps its JSON.
* :func:`run` starts ffmpeg through ``src/clients/hardened_child.py`` (``setpriv --pdeathsig TERM``,
  its own session, a scrubbed environment of :func:`child_env`, no standard input, bounded pipes,
  the whole group ended on a timeout, a cancel or an error). Its stdout (``-progress pipe:1``) is
  read line by line for the encoded seconds.
* ffmpeg's stderr names server paths: it is returned to the caller for the job log and never served;
  what is served is a :data:`FailureReason` from :func:`classify`.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Literal

from src.clients.hardened_child import (
    STDERR_KEEP_BYTES,
    ChildUnavailableError,
    RunResult,
    launch_prefix,
    run_command,
    scrubbed_env,
)


if TYPE_CHECKING:
    from pathlib import Path


FFMPEG: Final = '/opt/ffmpeg/ffmpeg'
FFPROBE: Final = '/opt/ffmpeg/ffprobe'
BASE_FLAGS: Final = ('-nostdin', '-hide_banner', '-loglevel', 'error', '-progress', 'pipe:1')
PROBE_FLAGS: Final = ('-hide_banner', '-loglevel', 'error', '-of', 'json=c=1')
PROBE_STDOUT_BYTES: Final = 256 * 1024 * 1024
"""The most JSON one ffprobe run may print (a two-hour 60 fps video with sound is about 150 MB of packets)."""
_STREAM_ENTRIES: Final = (
    'stream=index,codec_type,codec_name,codec_tag_string,profile,level,pix_fmt,field_order,width,height,'
    'time_base,has_b_frames,extradata:stream_side_data=side_data_type,rotation:format=start_time'
)
_PACKET_ENTRIES: Final = (
    'packet=stream_index,pts,dts,duration,flags,pos,size,data_hash:packet_side_data=side_data_type'
)
#: A part name the concat list may hold: ``-safe 1`` takes only relative names of the portable character set.
PART_NAME: Final = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]*$')
_LIST_LINE: Final = re.compile(r"^file '([^'/]+)'$")
#: ``mov`` is the demuxer of the family ``mov,mp4,m4a,3gp,3g2,mj2``: every stored container reads with it.
INPUT_FORMAT: Final = 'mov'
PROTOCOL_WHITELIST: Final = 'file'

_ENV_PREFIXES: Final = ('NVIDIA_', 'CUDA_')
_ENV_NAMES: Final = ('PATH', 'LD_LIBRARY_PATH')

FailureReason = Literal[
    'source_unreadable',
    'unsupported_input',
    'out_of_space',
    'timeout',
    'encoder_unavailable',
    'cancelled',
]

# ffmpeg's own words, matched only to choose a reason: the text itself is never served.
_OUT_OF_SPACE = ('No space left on device', 'Disk quota exceeded')
_ENCODER = (
    'Unknown encoder',
    'No NVENC capable devices found',
    'OpenEncodeSessionEx failed',
    'Cannot load libcuda',
    'Cannot load libnvcuvid',
    'Failed to initialise CUDA',  # uk-ok: ffmpeg's own stderr text
    'CUDA_ERROR_NO_DEVICE',
    'Error while opening encoder',
    'Encoder not found',
)
_FILTER_GRAPH = (
    'Error initializing complex filters',
    'Error initializing filter',
    'Error reinitializing filters',
    'Error opening filters',
    'Error configuring filter graph',
    'Error parsing filtergraph',
    'Error binding filtergraph',
    'Failed to configure input pad',
    'Failed to configure output pad',
    'Impossible to convert between the formats supported by the filter',
    'Cannot find a matching stream for unlabeled input pad',
    'Failed to inject frame into filter network',
    'No such filter:',
)
_UNREADABLE = (
    'No such file or directory',
    'Permission denied',
    'Input/output error',
    'Is a directory',
    'Stale file handle',
)


class FfmpegUnavailableError(RuntimeError):
    """ffmpeg or ``setpriv`` cannot be executed here: the api image is wrong, not the file."""


class InputRefusedError(ValueError):
    """The input cannot be built into a safe argv; ``reason`` is the failure to store."""

    reason: FailureReason = 'unsupported_input'


def input_args(container: str | None, src: Path) -> list[str]:
    """``-protocol_whitelist file -f mov -i <src>``: the only way an argv names an input.

    Raises:
        InputRefusedError: ``container`` is null (the scan could not read the file as a video) or
            ``src`` is not an absolute path (a relative one could read as an option or a protocol).
    """
    if not container:
        raise InputRefusedError('the scan stored no container for this video')
    if not src.is_absolute():
        raise InputRefusedError('the input must be an absolute path')
    return ['-protocol_whitelist', PROTOCOL_WHITELIST, '-f', INPUT_FORMAT, '-i', str(src)]


def concat_input_args(list_path: Path, scratch: Path) -> list[str]:
    """``-f concat -safe 1 -protocol_whitelist file -i <list>``: the concat demuxer over a list of part files.

    The list must lie in ``scratch`` (the job's own folder) and hold only ``file '<name>'`` lines whose names are
    files of that folder; any other directive (``inpoint``, ``ffconcat``, an option) is refused.

    Raises:
        InputRefusedError: the list is outside ``scratch``, or names anything but a part file inside it.
    """
    folder = scratch.resolve()
    if list_path.resolve().parent != folder:
        raise InputRefusedError('the concat list must lie in the job scratch folder')
    lines = [line for line in list_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not lines:
        raise InputRefusedError('the concat list names no part')
    for line in lines:
        found = _LIST_LINE.match(line)
        if found is None or not PART_NAME.match(found.group(1)):
            raise InputRefusedError('the concat list holds a line that is not a part file')
        if not (folder / found.group(1)).is_file():
            raise InputRefusedError('the concat list names a file the scratch folder does not hold')
    return [
        '-f',
        'concat',
        '-safe',
        '1',
        '-protocol_whitelist',
        PROTOCOL_WHITELIST,
        '-i',
        str(list_path),
    ]


def probe_stream_args(container: str | None, src: Path) -> list[str]:
    """ffprobe's streams (with the codec extradata as a hexdump: ``-show_data``) and the file's start time.

    Raises:
        InputRefusedError: as :func:`input_args`.
    """
    return ['-show_data', '-show_entries', _STREAM_ENTRIES, *input_args(container, src)]


def probe_packet_args(container: str | None, src: Path) -> list[str]:
    """ffprobe's packets of every stream, each with its payload's SHA-256 (``-show_data_hash sha256``).

    Raises:
        InputRefusedError: as :func:`input_args`.
    """
    return [
        '-show_data_hash', 'sha256', '-show_entries', _PACKET_ENTRIES, *input_args(container, src),
    ]  # fmt: skip


def _command(program: str, flags: tuple[str, ...], argv: list[str]) -> list[str]:
    try:
        prefix = launch_prefix()
    except ChildUnavailableError as exc:
        raise FfmpegUnavailableError(str(exc)) from exc
    if shutil.which(program) is None:
        raise FfmpegUnavailableError(f'{program} is not installed in this image')
    return [*prefix, program, *flags, *argv]


def command_line(argv: list[str]) -> list[str]:
    """The whole command of a run: ``setpriv --pdeathsig TERM -- ffmpeg <base flags> <argv>``.

    Raises:
        FfmpegUnavailableError: ``setpriv`` is not installed or ffmpeg is not executable.
    """
    return _command(FFMPEG, BASE_FLAGS, argv)


def child_env() -> dict[str, str]:
    """The child's environment: ``PATH``, ``LD_LIBRARY_PATH`` and the GPU variables, nothing else
    (no database, queue or storage setting reaches a process that parses untrusted files)."""
    return scrubbed_env(_ENV_NAMES, _ENV_PREFIXES)


def _progress_seconds(line: bytes) -> float | None:
    """``out_time_us=<n>`` of ffmpeg's ``-progress`` output as seconds; other lines are ignored."""
    key, _, value = line.strip().partition(b'=')
    if key != b'out_time_us':
        return None
    try:
        microseconds = int(value)
    except ValueError:  # "N/A" before the first frame
        return None
    return microseconds / 1_000_000 if microseconds >= 0 else None


def run(
    argv: list[str],
    *,
    timeout_s: float,
    on_progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RunResult:
    """Run ffmpeg with ``argv`` and wait at most ``timeout_s`` seconds.

    ``on_progress`` gets the encoded seconds at each progress line; ``cancelled`` is asked at each
    wake-up (at the latest every half second). A timeout, a cancel or any exception raised by a
    callback ends the child's whole process group before this returns.

    Raises:
        FfmpegUnavailableError: ffmpeg or ``setpriv`` cannot be executed.
    """

    def on_line(line: bytes) -> None:
        seconds = _progress_seconds(line)
        if seconds is not None and on_progress is not None:
            on_progress(seconds)

    command = command_line(argv)
    try:
        return run_command(
            command,
            env=child_env(),
            timeout_s=timeout_s,
            cancelled=cancelled,
            on_stdout_line=on_line,
            stderr_keep_bytes=STDERR_KEEP_BYTES,
        )
    except ChildUnavailableError as exc:
        raise FfmpegUnavailableError(f'ffmpeg could not start: {exc}') from exc


def probe(
    argv: list[str], *, timeout_s: float, cancelled: Callable[[], bool] | None = None
) -> RunResult:
    """Run ffprobe with ``argv`` (from :func:`probe_stream_args` or :func:`probe_packet_args`) in the same hardened
    child as ffmpeg; its JSON is in ``stdout`` (``stdout_truncated`` past :data:`PROBE_STDOUT_BYTES`).

    Raises:
        FfmpegUnavailableError: ffprobe or ``setpriv`` cannot be executed.
    """
    command = _command(FFPROBE, PROBE_FLAGS, argv)
    try:
        return run_command(
            command,
            env=child_env(),
            timeout_s=timeout_s,
            cancelled=cancelled,
            collect_stdout_bytes=PROBE_STDOUT_BYTES,
            stderr_keep_bytes=STDERR_KEEP_BYTES,
        )
    except ChildUnavailableError as exc:
        raise FfmpegUnavailableError(f'ffprobe could not start: {exc}') from exc


def classify(returncode: int, stderr_tail: str, timed_out: bool, cancelled: bool) -> FailureReason:
    """The closed failure reason of a run that did not succeed (ffmpeg's text is only matched).

    Raises:
        ValueError: the run succeeded.
    """
    if cancelled:
        return 'cancelled'
    if timed_out:
        return 'timeout'
    if returncode == 0:
        raise ValueError('a run that succeeded has no failure reason')
    if any(marker in stderr_tail for marker in _OUT_OF_SPACE):
        return 'out_of_space'
    if any(marker in stderr_tail for marker in _ENCODER):
        return 'encoder_unavailable'
    if any(marker in stderr_tail for marker in _UNREADABLE):
        return 'source_unreadable'
    return 'unsupported_input'


def failed_in_filter_graph(stderr_tail: str) -> bool:
    """Whether ffmpeg's words name its filter graph (a graph that would not build or run) as the failure.
    :func:`classify` files such a run under ``unsupported_input``, which says the input is at fault; a caller
    that builds the graph itself (the render) tells the two apart with this."""
    return any(marker in stderr_tail for marker in _FILTER_GRAPH)
