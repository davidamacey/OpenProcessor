"""Music files of a library: where they are stored and the starter set fetched on first use.

A track is a file under ``projects/<slug>/library/music/`` (the rooted store, the ``projects`` root
the other per-project artefacts use). The starter set is a manifest (``starter_tracks.json``) of
public-domain recordings whose licence was read on the source page; a file is fetched once, and a
byte that differs from the manifest's size or SHA-1 refuses the file (fail closed: no track the
manifest does not describe ever reaches a render).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final, Protocol
from urllib.parse import quote

import httpx

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.core.logging import get_logger
from src.domain.storage_keys import make_key


logger = get_logger(__name__)


class AtomicWriter(Protocol):
    """The part of the rooted store a fetch writes with."""

    def write_atomic(self, key: str, data: bytes) -> None: ...


MANIFEST: Final = Path(__file__).with_name('starter_tracks.json')
STARTER_PREFIX: Final = 'starter-'
FETCH_TIMEOUT_S: Final = 120.0
"""One bound for connect, read and write of the starter download (httpx timeouts are per operation)."""
MAX_REDIRECTS: Final = 3
"""The hops a download may take (the archive answers with one, to the node that holds the file)."""
_CHUNK: Final = 64 * 1024


class StarterFetchError(RuntimeError):
    """A starter file could not be fetched or is not the file the manifest names."""


@dataclass(frozen=True)
class StarterTrack:
    slug: str
    title: str
    artist: str
    mood: str
    licence: str
    licence_url: str
    source_page: str
    url: str
    sha1: str
    size_bytes: int
    duration_s: float

    @property
    def file_name(self) -> str:
        """``starter-<slug>.mp3``: the name that marks a stored file as a starter track."""
        return f'{STARTER_PREFIX}{self.slug}.mp3'


@cache
def starter_tracks() -> tuple[StarterTrack, ...]:
    """The tracks of ``starter_tracks.json``, in file order."""
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    base = manifest['download_base'].rstrip('/')
    return tuple(
        StarterTrack(
            slug=row['slug'],
            title=row['title'],
            artist=row['artist'],
            mood=row['mood'],
            licence=manifest['licence'],
            licence_url=manifest['licence_url'],
            source_page=manifest['source_page'],
            url=f'{base}/{quote(row["file"])}',
            sha1=row['sha1'],
            size_bytes=row['size_bytes'],
            duration_s=float(row['duration_s']),
        )
        for row in manifest['tracks']
    )


def music_key(project_slug: str, file_name: str) -> str:
    """``projects/<slug>/library/music/<file name>``."""
    return make_key('projects', project_slug, 'library', 'music', file_name)


def starter_for_key(storage_key: str) -> StarterTrack | None:
    """The starter track a stored file name stands for, or ``None`` for an uploaded track."""
    name = storage_key.rsplit('/', 1)[-1]
    return next((t for t in starter_tracks() if t.file_name == name), None)


def _redirect_target(track: StarterTrack, response: httpx.Response) -> httpx.URL:
    """Where an archive download redirects to (it hands the file to a storage node): https only, and
    the manifest's own host or one of its subdomains, so a redirect cannot take the request elsewhere."""
    target = response.url.join(response.headers['location'])
    home = httpx.URL(track.url).host
    if target.scheme != 'https' or not (target.host == home or target.host.endswith(f'.{home}')):
        raise StarterFetchError(f'{track.slug}: the source redirected to {target.host}')
    return target


def _download(track: StarterTrack, client: httpx.Client) -> bytes:
    url = httpx.URL(track.url)
    try:
        for _hop in range(MAX_REDIRECTS + 1):
            with client.stream('GET', url) as response:
                if response.is_redirect:
                    url = _redirect_target(track, response)
                    continue
                if response.status_code != httpx.codes.OK:
                    raise StarterFetchError(
                        f'{track.slug}: the source answered {response.status_code}'
                    )
                data = bytearray()
                for chunk in response.iter_bytes(_CHUNK):
                    data += chunk
                    if len(data) > track.size_bytes:
                        raise StarterFetchError(f'{track.slug}: more bytes than the manifest lists')
                return bytes(data)
    except httpx.HTTPError as exc:
        raise StarterFetchError(f'{track.slug}: {type(exc).__name__}') from exc
    raise StarterFetchError(f'{track.slug}: more than {MAX_REDIRECTS} redirects')


@dataclass(frozen=True)
class BeatGrid:
    """The beat and downbeat times (seconds in the track) of an analysed track."""

    beats: list[float]
    downbeats: list[float]


def read_grid(beats_key: str) -> BeatGrid:
    """The beat grid of a stored beats file. A file that cannot be read gives an empty grid: the editor
    then places its cuts by duration only, and the render does not need the grid at all."""
    try:
        path = build_rooted_store(storage_root_paths()).local_path_for(beats_key)
        document = json.loads(path.read_text(encoding='utf-8'))
        return BeatGrid(
            [float(b) for b in document['beats']],
            [float(b) for b in document.get('downbeats', [])],
        )
    except (RootNotConfiguredError, ValueError, OSError, KeyError, TypeError):
        logger.warning('beats_unreadable', key=beats_key)
        return BeatGrid([], [])


def fetch_starter(
    track: StarterTrack, store: AtomicWriter, key: str, *, client: httpx.Client | None = None
) -> None:
    """Download ``track`` into the store at ``key``, checking size and SHA-1 before it is kept.

    Raises:
        StarterFetchError: the answer is not 200, is larger than the manifest's size, or its bytes
            do not hash to the manifest's SHA-1. Nothing is stored in any of these cases.
    """
    if client is None:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=False) as owned:
            data = _download(track, owned)
    else:
        data = _download(track, client)
    if (
        len(data) != track.size_bytes
        or hashlib.sha1(data, usedforsecurity=False).hexdigest() != track.sha1
    ):
        raise StarterFetchError(f'{track.slug}: the file is not the one the manifest names')
    store.write_atomic(key, data)
