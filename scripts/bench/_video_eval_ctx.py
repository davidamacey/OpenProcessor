"""The video kit's run context and its reading of the library."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import API_PREFIX, Api, paged, refuse


if TYPE_CHECKING:
    from collections.abc import Callable

    from scripts.bench._video_set_v_input import Cue as SrtCue, SetV

from scripts.bench._video_eval_names import ROUTE_BUCKETS, ROUTE_PHOTO, ROUTE_TIMELINE, ROUTE_VIDEO


class Fetcher(Protocol):
    """What the API serves that is not JSON, and the engine's metrics text; paths are project-relative."""

    def get_text(self, path: str) -> str: ...
    def get_file(self, path: str, dest: Path) -> Path: ...
    def get_url_text(self, url: str) -> str: ...


class HttpFetcher:
    """``Fetcher`` over HTTP with a timeout on every call."""

    def __init__(
        self,
        base_url: str,
        project: str,
        timeout: float = 60.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout, headers=headers)
        self._prefix = f'{API_PREFIX}/projects/{project}'

    def _path(self, path: str) -> str:
        return (
            path if path.startswith(API_PREFIX) else self._prefix + path
        )  # a served url is absolute

    def get_text(self, path: str) -> str:
        r = self._client.get(self._path(path))
        r.raise_for_status()
        return r.text

    def get_file(self, path: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._client.stream('GET', self._path(path)) as r, dest.open('wb') as out:
            r.raise_for_status()
            for chunk in r.iter_bytes():
                out.write(chunk)
        return dest

    def get_url_text(self, url: str) -> str:
        # a url the API served carries the key; any other address never gets it
        own = url.startswith(str(self._client.base_url))
        r = self._client.get(url) if own else httpx.get(url, timeout=self._client.timeout)
        r.raise_for_status()
        return r.text


class HttpOt:
    """GET on the wave stack's own OpenTranscribe (bearer token); the status and the body, with a timeout."""

    def __init__(self, base_url: str, token: str, timeout: float = 60.0) -> None:
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout, headers={'Authorization': f'Bearer {token}'}
        )

    def get(self, path: str) -> tuple[int, str]:
        r = self._client.get(path)
        return r.status_code, r.text


Cue = tuple[str, int, int, int, int]  # sheet, x, y, w, h


@dataclass
class Ctx:
    """Everything a row reads; the clock, the load and the ffmpeg steps are injectable for tests."""

    api: Any
    fetch: Fetcher
    set_v: SetV | None
    work: Path
    ffmpeg: str = 'ffmpeg'
    ffprobe: str | None = None
    timing: bool = False
    measurements: dict[str, Any] = field(default_factory=dict)
    engine_metrics_urls: tuple[str, ...] = ()
    gpus: tuple[int, ...] = ()
    precision: str = 'fp16'
    with_photo_ingest: bool = False
    out: Path | None = None
    one_card: dict[str, float] | None = None
    repo_root: Path = Path(__file__).resolve().parents[2]
    gpu_processes: Callable[[], dict[int, list[int]]] | None = None
    engine_pids: Callable[[], set[int]] | None = None
    compose_project: str | None = None
    licence_yes: bool = False
    transcribe_url: str | None = None
    transcribe: Any = None
    transcribe_files: dict[str, str] = field(default_factory=dict)
    ot_stopped: bool = False
    rescan: Callable[[], None] | None = None
    clock: Callable[[], float] = time.monotonic
    load_average: Callable[[], float] = lambda: os.getloadavg()[0]
    frame_checks: Callable[[Path, Path, float, float, float], rub.PosterMeasure] | None = None
    storyboard_cues: Callable[[str], list[Cue]] | None = None
    sleep: Callable[[float], None] = time.sleep
    project: str = ''
    ingest_root: str | None = None
    ingest_host_root: Path | None = None
    run_ffmpeg: Callable[[list[str]], None] | None = None
    run_ffprobe: Callable[[list[str]], str] | None = None
    answers: Path | None = None
    store_root: Path | None = None
    truth: Path | None = None
    ref_api: Any = None
    reference_map: Path | None = None
    vtt_cues: Callable[[str], list[SrtCue]] | None = None
    owner_session: Callable[[], Any] | None = None

    def probe(self, argv: list[str]) -> str:
        """ffprobe's stdout for ``argv``: the injected step, else the kit's ffprobe (see ``rub.ffprobe_of``)."""
        if self.run_ffprobe is not None:
            return self.run_ffprobe(argv)
        return rub.run_ffprobe(rub.ffprobe_of(self.ffmpeg, self.ffprobe), argv)

    def need_set_v(self) -> SetV:
        if self.set_v is None:
            refuse('this row needs --set-v (the manifest of video set V)')
        return self.set_v


def library_tiles(api: Api) -> list[dict[str, Any]]:
    """Every tile of the library, bucket by bucket (the timeline's own paging), with ``collapse_stacks=false``:
    the timeline shows a stack of near-copies once, and set V holds each motion photo and Live still twice (it
    is a copy of a Commons still that is a photo of its own), so the default list hides about a third of them."""
    buckets = api.get(ROUTE_BUCKETS, collapse_stacks='false')
    keys = [b['key'] for b in buckets['buckets']]
    if buckets.get('undated_count'):
        keys.append('undated')
    tiles: list[dict[str, Any]] = []
    for key in keys:
        tiles.extend(paged(api, ROUTE_TIMELINE, 'photos', bucket=key, collapse_stacks='false'))
    return tiles


@dataclass(frozen=True)
class Item:
    """A registered item: its tile, the manifest-facing file name and (for a video) its detail."""

    image_id: str
    name: str
    tile: dict[str, Any]
    detail: dict[str, Any]


def library_items(
    api: Api, tiles: list[dict[str, Any]], set_v: SetV | None = None
) -> dict[str, Item]:
    """The items by file name, as ``SetV.key_of`` names them (a name set V holds in several folders is told
    apart by the folder the detail serves); a video's detail is read from the video route, a photo's from the
    photo route."""
    items: dict[str, Item] = {}
    for tile in tiles:
        route = ROUTE_VIDEO if tile.get('media_kind') == 'video' else ROUTE_PHOTO
        detail = api.get(route.format(tile['image_id']))
        name = detail['file_name']
        if set_v is not None:
            name = set_v.key_of(name, detail.get('folder', ''))
        items[name] = Item(tile['image_id'], name, tile, detail)
    return items


def video_count(tiles: list[dict[str, Any]]) -> int:
    return sum(1 for t in tiles if t.get('media_kind') == 'video')
