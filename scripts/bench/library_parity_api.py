"""The served side of the metadata parity harness, read from the library routes of a running API.

The harness compares files on disk (relative to ``--root``) with what the product serves. This module
finds each file's media id itself: photos through the timeline buckets and the photo detail
(``folder`` and ``file_name``), videos through the tracks list (``image_id``) and the video detail.
A photo is matched through its storage key (``source/<root name>/<relative path>``): the key's root
name maps to a host folder (:class:`SourceHosts`), and the file is scored when that path lies under
``--root``. A video detail serves only a file name, so a video is matched to a local file by the end
of its path; a name that matches two local files, or none, stops the run with the names, never a guess.

Served dump per relative path: ``{"read", "effective"}`` for a photo (``GET {L}/media/{id}/metadata``)
and ``{"read": {"taken_utc"}, "track": [...]}`` for a video (``GET {L}/videos/{id}`` serves the UTC of
media time 0, ``GET {L}/tracks/{id}`` the points).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.validation.ch4_live_api import LiveApi
from src.config.storage import SOURCE_ROOT_NAME
from src.domain.storage_keys import parse_key


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

SOURCE_KEY_ROOT: Final = 'source'

PAGE: Final = 500
FAILURE_PAGE: Final = 500  # the failures route's own page size
MAX_PAGES: Final = 10_000
MAX_TRACK_PAGES: Final = 1000
TRACK_POINTS_PAGE: Final = 2000  # `TrackQuery.limit` maximum


class ApiParityError(RuntimeError):
    """The served library cannot be matched to the files on disk (named, never scored around)."""


class NotUnderRootError(ApiParityError):
    """A served file has no counterpart under --root (the library holds photos from other folders)."""


class SourceHosts:
    """The host folder of each ``source`` key root name: ``source_root`` is the host source root
    (``OP_SOURCE_ROOT_HOST``, mounted in the stack as the source root), each alias a ``--source-alias``."""

    def __init__(self, source_root: Path, aliases: Mapping[str, Path]) -> None:
        self._hosts = {**aliases, SOURCE_ROOT_NAME: source_root}

    @staticmethod
    def parse_aliases(entries: Sequence[str]) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for entry in entries:
            name, sep, folder = entry.partition('=')
            if not sep or not name or not folder:
                raise ApiParityError(f'--source-alias {entry!r} must be NAME=DIR')
            out[name] = Path(folder)
        return out

    def relative(self, folder_key: str, root: Path) -> str:
        """The path of the file with key ``folder_key`` relative to ``root`` on the host.

        Raises :class:`NotUnderRootError` for a name that is no ``source`` key or a file outside ``root``,
        and :class:`ApiParityError` for an alias that has no host folder.
        """
        try:
            parsed = parse_key(folder_key)
        except ValueError as exc:
            raise NotUnderRootError(f'{folder_key!r} is no storage key: {exc}') from exc
        if parsed.root != SOURCE_KEY_ROOT or len(parsed.parts) < 2:
            raise NotUnderRootError(f'{folder_key!r} is not a photo under a source root')
        name, *rest = parsed.parts
        if name not in self._hosts:
            raise ApiParityError(
                f'the library serves a photo under the source alias {name!r} that has no host folder: '
                f'pass --source-alias {name}=DIR'
            )
        host = self._hosts[name].joinpath(*rest)
        try:
            return host.relative_to(root).as_posix()
        except ValueError as exc:
            raise NotUnderRootError(f'{host} is not under {root}') from exc


def match_local(local: Iterable[str], folder: str, file_name: str) -> str:
    """The one relative path of ``local`` that ends with ``folder/file_name``."""
    tail = f'{folder.strip("/")}/{file_name}' if folder.strip('/') else file_name
    found = [p for p in local if p == tail or p.endswith(f'/{tail}')]
    if len(found) != 1:
        if found:
            raise ApiParityError(f'{tail!r} matches {len(found)} files under --root: {found[:3]}')
        raise NotUnderRootError(f'{tail!r} matches no file under --root')
    return found[0]


def _pages(
    get: Callable[[str], dict[str, Any]], url: str, key: str, cursor_key: str = 'next_cursor'
) -> Iterable[dict[str, Any]]:
    sep = '&' if '?' in url else '?'
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        page = get(f'{url}{sep}limit={PAGE}' + (f'&cursor={cursor}' if cursor else ''))
        yield from page[key]
        cursor = page.get(cursor_key)
        if not cursor:
            return
    raise ApiParityError(f'{url} has more than {MAX_PAGES} pages')


def read_ingest_failures(api: LiveApi, project: str, run_id: str) -> list[dict[str, Any]]:
    """Every failure (``path``, ``error``, ``error_kind``) of the ingest run ``run_id``, paged from
    ``GET /curation/projects/{project}/ingest/bulk/{run_id}/failures``."""
    url = f'{curation_api_prefix()}/projects/{project}/ingest/bulk/{run_id}/failures'
    found: list[dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        page = api.get(f'{url}?offset={len(found)}&limit={FAILURE_PAGE}')
        found += page['items']
        if not page['items'] or len(found) >= page['total']:
            return found
    raise ApiParityError(f'{url} has more than {MAX_PAGES} pages')


class ApiSource:
    """Build the served dump from the routes of the library ``project``."""

    def __init__(
        self, api: LiveApi, project: str, local: Iterable[str], hosts: SourceHosts, root: Path
    ) -> None:
        self._api = api
        self._hosts = hosts
        self._root = root
        self._lib = f'{curation_api_prefix()}/projects/{project}/library'
        self._local = sorted(local)
        self.left_out = 0  # served files with no file under --root: not scored, counted

    @classmethod
    def connect(
        cls,
        base: str,
        project: str,
        local: Iterable[str],
        hosts: SourceHosts,
        root: Path,
        headers: dict[str, str] | None = None,
    ) -> ApiSource:
        return cls(LiveApi(base, headers=headers), project, local, hosts, root)

    def _get(self, path: str) -> dict[str, Any]:
        answer: dict[str, Any] = self._api.get(path)
        return answer

    def photo_ids(self) -> list[str]:
        """Every photo of the timeline: each month bucket, then the undated one."""
        buckets = self._get(f'{self._lib}/timeline/buckets?granularity=month')
        keys = [b['key'] for b in buckets['buckets'] if b['count']]
        if buckets['undated_count']:
            keys.append('undated')
        ids: list[str] = []
        for key in keys:
            ids += [
                t['image_id']
                for t in _pages(self._get, f'{self._lib}/timeline/photos?bucket={key}', 'photos')
            ]
        return ids

    def photos(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for image_id in self.photo_ids():
            detail = self._get(f'{self._lib}/photos/{image_id}')
            try:
                rel = self._hosts.relative(f'{detail["folder"]}/{detail["file_name"]}', self._root)
            except NotUnderRootError:
                self.left_out += 1
                continue
            meta = self._get(f'{self._lib}/media/{image_id}/metadata')
            # the keywords a person sees on the photo are the detail's, not the capture block's
            effective = {**meta['effective'], 'keywords': detail['keywords']}
            out[rel] = {'read': meta['read'], 'effective': effective}
        return out

    def photo_index(self, limit: int) -> dict[str, str]:
        """``{relative path: image_id}`` of the first ``limit`` photos of the timeline that lie under
        ``--root``, in path order of what was found (a photo of another folder is skipped)."""
        found: dict[str, str] = {}
        for image_id in self.photo_ids():
            detail = self._get(f'{self._lib}/photos/{image_id}')
            try:
                rel = self._hosts.relative(f'{detail["folder"]}/{detail["file_name"]}', self._root)
            except NotUnderRootError:
                continue
            found[rel] = image_id
            if len(found) >= limit:
                break
        return dict(sorted(found.items()))

    def videos(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for card in _pages(self._get, f'{self._lib}/tracks', 'tracks'):
            if not card.get('image_id'):
                continue
            video = self._get(f'{self._lib}/videos/{card["image_id"]}')
            try:
                rel = match_local(self._local, '', video['file_name'])
            except NotUnderRootError:
                self.left_out += 1
                continue
            out[rel] = {
                'read': {'taken_utc': video['start_utc']},
                'track': self._points(card['track_id']),
            }
        return out

    def apply_gpx_geotag(self, gpx_name: str, taken_from: str, taken_to: str) -> int:
        """Place the photos with no position and a capture time in the window from the track the
        library holds for the GPX file ``gpx_name`` (a GPX beside the photos is a track after the
        scan): what a person does with "geotag from this track", in the camera's own time. Returns
        the photos placed; a queued job or a missing track stops the run."""
        found = [
            card
            for card in _pages(self._get, f'{self._lib}/tracks', 'tracks')
            if card.get('file_name') == gpx_name and not card.get('image_id')
        ]
        if not found:
            raise ApiParityError(
                f'the library holds no track from a file named {gpx_name!r}: load the folder that '
                'holds it and wait for its metadata scan'
            )
        placed = 0
        for card in found:
            answer = self._api.post(
                f'{self._lib}/tracks/{card["track_id"]}/geotag',
                {
                    'selection': {
                        'filter': {
                            'has_location': False,
                            'taken_from': taken_from,
                            'taken_to': taken_to,
                        }
                    },
                    'camera_offset_minutes': 0,
                    'dry_run': False,
                },
            )
            if answer.get('job_id'):
                raise ApiParityError(
                    f'the geotag of {gpx_name!r} was queued as job {answer["job_id"]}: '
                    'use fewer photos than one inline edit takes'
                )
            placed += answer['n_media']
        return placed

    def _points(self, track_id: str) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        url = f'{self._lib}/tracks/{track_id}?limit={TRACK_POINTS_PAGE}'
        for _ in range(MAX_TRACK_PAGES):
            page = self._get(url)
            points += page['points']
            cursor = page.get('next_points_cursor')
            if not cursor:
                return points
            url = f'{self._lib}/tracks/{track_id}?limit={TRACK_POINTS_PAGE}&points_cursor={cursor}'
        raise ApiParityError(f'track {track_id} has more than {MAX_TRACK_PAGES} pages')
