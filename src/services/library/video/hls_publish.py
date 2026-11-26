"""Publish an HLS version to a bucket while ffmpeg is still writing it.

ffmpeg writes ordinary files, so with the store on a bucket it writes the folder in the scratch root
(``RootedStore.reserve_path``) and this module uploads each file once it is whole (``commit``). A segment
is whole when ffmpeg's own progress playlist (``ffmpeg.m3u8``) lists it: the muxer is run with
``-hls_flags temp_file``, which writes a segment as ``<name>.tmp`` and renames it only when it is complete
(ffmpeg-formats, "hls"), and the file is checked on disk before it is sent. ``init.mp4`` goes with the
first segment, and the VOD playlist (RFC 8216, https://www.rfc-editor.org/rfc/rfc8216) is published when
the first segment is, so a player that gets a playlist can already get its first parts; a later segment
that is not there yet answers 503 and the player asks again (``prepared_files``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, NamedTuple

from src.domain import video_keys


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.library.video.job_common import Store

INIT_NAME: Final = 'init.mp4'
INDEX_NAME: Final = 'index.m3u8'
_EXTINF: Final = re.compile(r'#EXTINF:([0-9]+(?:\.[0-9]+)?)')


class Listed(NamedTuple):
    """One segment a playlist lists: its file name and its duration in seconds."""

    name: str
    seconds: float


def listed_segments(playlist_text: str) -> list[Listed]:
    """The segments a playlist lists: an ``#EXTINF`` counts only when its segment line follows."""
    found: list[Listed] = []
    pending: float | None = None
    for raw in playlist_text.splitlines():
        line = raw.strip()
        match = _EXTINF.match(line)
        if match:
            pending = float(match.group(1))
        elif line and not line.startswith('#') and pending is not None:
            found.append(Listed(line, pending))
            pending = None
    return found


def read_text(path: Path) -> str:
    """The text of a file that may not be there yet (``''`` then)."""
    try:
        return path.read_text(encoding='utf-8', errors='replace')
    except FileNotFoundError:
        return ''


class HlsPublisher:
    """Uploads the files of one attempt's scratch folder as ffmpeg completes them.

    Called from the thread that reads ffmpeg's output and, once ffmpeg has ended, from the job's own
    thread; never from two threads at once. ``seconds`` and ``size_bytes`` are what is published.
    """

    def __init__(self, store: Store, folder: str, out_dir: Path, vod_playlist: bytes) -> None:
        self._store = store
        self._folder = folder
        self._out_dir = out_dir
        self._vod = vod_playlist
        self._progress_path = out_dir / video_keys.FFMPEG_PLAYLIST
        self.count = 0
        self.seconds = 0.0
        self.size_bytes = 0

    def __call__(self, _encoded_s: float) -> None:
        self.publish()

    def measure(self, _encoded_s: float) -> tuple[float, int]:
        """What a progress write records: the seconds and bytes a player can already get."""
        return self.seconds, self.size_bytes

    def publish(self, *, final: bool = False) -> None:
        """Upload every segment the progress playlist lists and that is on disk.

        Raises:
            FileNotFoundError: ``final`` and a listed segment is not on disk (ffmpeg ended, so it
                never will be).
        """
        for entry in listed_segments(read_text(self._progress_path))[self.count :]:
            if not (self._out_dir / entry.name).is_file():
                if final:
                    raise FileNotFoundError(f'ffmpeg listed {entry.name} and did not write it')
                return
            first = self.count == 0
            if first:
                self._send(INIT_NAME)
            self._send(entry.name)
            self.count += 1
            self.seconds += entry.seconds
            if first:
                self._store.write_atomic(video_keys.hls_file(self._folder, INDEX_NAME), self._vod)

    def _send(self, name: str) -> None:
        key = video_keys.hls_file(self._folder, name)
        size = (self._out_dir / name).stat().st_size
        self._store.commit(key, key)
        self.size_bytes += size
