"""The served side of the metadata parity harness, read from the library routes of a running API.

The harness compares files on disk (relative to ``--root``) with what the product serves. This module
finds each file's media id itself: photos through the timeline buckets and the photo detail
(``folder`` and ``file_name``), videos through the tracks list (``video_id``) and the video detail.
A served file is matched to a local one by the end of its path (``folder/file_name``); a name that
matches two local files, or none, stops the run with the names, never a guess.

Served dump per relative path: ``{"read", "effective"}`` for a photo (``GET {L}/media/{id}/metadata``)
and ``{"read": {"taken_utc"}, "track": [...]}`` for a video (``GET {L}/videos/{id}`` serves the UTC of
media time 0, ``GET {L}/tracks/{id}`` the points).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.validation.ch4_live_api import LiveApi


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

PAGE: Final = 500
MAX_PAGES: Final = 10_000
MAX_TRACK_PAGES: Final = 1000
TRACK_POINTS_PAGE: Final = 2000  # `TrackQuery.limit` maximum


class ApiParityError(RuntimeError):
    """The served library cannot be matched to the files on disk (named, never scored around)."""


class NotUnderRootError(ApiParityError):
    """A served file has no counterpart under --root (the library holds photos from other folders)."""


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


class ApiSource:
    """Build the served dump from the routes of the library ``project``."""

    def __init__(self, api: LiveApi, project: str, local: Iterable[str]) -> None:
        self._api = api
        self._lib = f'{curation_api_prefix()}/projects/{project}/library'
        self._local = sorted(local)
        self.left_out = 0  # served files with no file under --root: not scored, counted

    @classmethod
    def connect(cls, base: str, project: str, local: Iterable[str]) -> ApiSource:
        return cls(LiveApi(base), project, local)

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
                rel = match_local(self._local, detail['folder'], detail['file_name'])
            except NotUnderRootError:
                self.left_out += 1
                continue
            meta = self._get(f'{self._lib}/media/{image_id}/metadata')
            out[rel] = {'read': meta['read'], 'effective': meta['effective']}
        return out

    def videos(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for card in _pages(self._get, f'{self._lib}/tracks', 'tracks'):
            if not card.get('video_id'):
                continue
            video = self._get(f'{self._lib}/videos/{card["video_id"]}')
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
