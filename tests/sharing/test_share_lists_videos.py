"""Videos in the share lists (plan 15 section 4.12): an item says what it is, where its viewer plays it, and whether the
burned picture it needs is ready (``picture_pending``, Q17).

Offline: the item wire of a video, ``picture_pending`` from the copy state of the page, and the page's copy read
(:func:`src.services.privacy.outbound.page_copies`) with the repository, the box reader and the job start stood in for.
That a hidden or trashed video is not listed is the rule's own SQL: ``tests/sharing/test_where_shared.py`` (``-m db``,
pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.db.repos.share_reads import TileRow
from src.domain import redaction
from src.domain.privacy_display import PrivacyValues
from src.schemas.curation.privacy_display import RedactBox
from src.services.privacy import outbound
from src.services.privacy.redact_boxes import PhotoRedaction
from src.services.sharing import views


pytestmark = pytest.mark.usefixtures('outbound_covers_on')

PROJECT = uuid.uuid4()
BASE = '/curation/s/abc'
BOX = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
NOW = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.UTC)
SCOPE: Any = SimpleNamespace(details='keep', allow_download=True, source=None, role='viewer')


def _tile(media_kind: str, duration: float | None) -> TileRow:
    return TileRow(
        1,
        uuid.UUID(int=1),
        'k',
        640,
        480,
        None,
        None,
        None,
        None,
        False,
        False,
        media_kind,
        duration,
    )


def _item(media_kind: str, *, download: bool = True) -> Any:
    scope: Any = SimpleNamespace(**{**vars(SCOPE), 'allow_download': download})
    duration = 42.5 if media_kind == 'video' else None
    return views._photo(_tile(media_kind, duration), scope, BASE, 'full', None)


def test_a_photo_item_says_photo_and_keeps_its_picture_urls() -> None:
    item = _item('photo')
    assert (item.media_kind, item.duration_s, item.playback_url) == ('photo', None, None)
    assert item.download_url == f'{BASE}/photos/{item.image_id}/download?c=k'
    assert item.picture_pending is False


def test_a_video_item_carries_its_length_a_playback_address_and_a_download_under_videos() -> None:
    item = _item('video')
    assert (item.media_kind, item.duration_s) == ('video', 42.5)
    assert item.playback_url == f'{BASE}/videos/{item.image_id}/playback'
    assert item.download_url == f'{BASE}/videos/{item.image_id}/download'
    assert item.thumbnail_url == f'{BASE}/photos/{item.image_id}/thumbnail?c=k'  # the poster
    assert item.preview_url == f'{BASE}/photos/{item.image_id}/preview?c=k'


def test_a_video_of_a_share_that_allows_no_download_has_no_download_address() -> None:
    assert _item('video', download=False).download_url is None


@pytest.mark.asyncio
async def test_a_picture_that_is_pending_or_failed_is_marked_and_a_ready_or_unneeded_one_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[int, outbound.Copy] = {
        1: outbound.Pending(redaction.PENDING_RENDER),
        2: outbound.Failed(redaction.FAILURE_RENDER),
        3: outbound.Ready(uuid.UUID(int=3)),
        4: outbound.Pending(redaction.PENDING_ANALYSIS),
    }

    async def page_for(_project: Any, keys: Any, sends: str) -> dict[int, outbound.Copy]:
        assert sends == 'share'
        assert list(keys) == [1, 2, 3, 4, 5]
        return sent  # the photo 5 needs no copy: it is not in the answer

    monkeypatch.setattr(views.outbound, 'page_for', page_for)
    tiles = [(k, _item('photo')) for k in (1, 2, 3, 4, 5)]
    marked = await views._with_pending(_scope(), tiles)
    assert [p.picture_pending for p in marked] == [True, True, False, True, False]


def _scope() -> Any:
    return SimpleNamespace(**{**vars(SCOPE), 'project_id': PROJECT})


# --- the copy state of a page (Q17) ---------------------------------------------------------------------------

STYLES = 'face=blur;plate=show'


def _source(key: int) -> PhotoSource:
    return PhotoSource(key, f'{key:032x}', 'store/x', 10, 'ab' * 8, 'cd' * 32, 640, 480)


class Page:
    """One page of photos 1 to 4 with the copy repository, the boxes and the job start stood in for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: dict[tuple[int, str], CopyRow] = {}
        self.boxes: dict[int, PhotoRedaction] = {
            1: PhotoRedaction((BOX,)),
            2: PhotoRedaction((BOX,)),
            3: PhotoRedaction(()),
            4: PhotoRedaction((), pending=True),
        }
        self.policy: Any = SimpleNamespace(
            actions=PrivacyValues(face_shares='blur'), revision=3, plate_mode='raw'
        )
        self.started: list[dict[str, Any]] = []
        self.made: list[list[tuple[int, str]]] = []
        monkeypatch.setattr(
            outbound,
            'copies',
            SimpleNamespace(copy_states=self._states, create_missing=self._create),
        )
        monkeypatch.setattr(outbound.privacy_policies, 'read_policy', self._read_policy)
        monkeypatch.setattr(outbound.settings, 'read_values', self._library)
        monkeypatch.setattr(outbound, 'faces_on', lambda _v: True)
        monkeypatch.setattr(outbound.photo_reads, 'photo_sources_by_key', self._sources)
        monkeypatch.setattr(outbound, 'redact_for_photos', self._redact)
        monkeypatch.setattr(outbound, 'start_job', self._start)

    async def _read_policy(self, *_a: Any) -> Any:
        return self.policy

    async def _library(self, *_a: Any) -> Any:
        return SimpleNamespace()

    async def _sources(self, _s: Any, _p: Any, keys: Any) -> dict[int, PhotoSource]:
        return {k: _source(k) for k in keys}

    async def _redact(self, _s: Any, _p: Any, keys: Any, _styles: Any) -> dict[int, PhotoRedaction]:
        return {k: self.boxes[k] for k in keys}

    async def _states(self, *_a: Any, **kw: Any) -> dict[tuple[int, str], CopyRow]:
        assert (kw['part'], kw['privacy_revision'], kw['styles']) == ('pictures', 3, STYLES)
        return self.rows

    async def _create(self, _s: Any, _p: Any, wanted: Any, **_kw: Any) -> list[CopyRow]:
        self.made.append(list(wanted))
        out = []
        for n, (key, digest) in enumerate(wanted, start=100):
            row = _row(key, digest, 'pending', n)
            self.rows[(key, digest)] = row
            out.append(row)
        return out

    async def _start(self, _s: Any, kind: str, _p: Any, **kw: Any) -> None:
        self.started.append({'kind': kind, **kw})

    async def ask(self, keys: list[int] | None = None) -> dict[int, outbound.Copy]:
        return await outbound.page_copies(
            None,  # type: ignore[arg-type]
            PROJECT,
            keys or [1, 2, 3, 4],
            'share',
            outbound.Outbox(),
        )

    def digest_of(self, key: int) -> str:
        return redaction.box_digest(
            outbound.content_id(_source(key)),
            STYLES,
            redaction.REDACTION_VERSION,
            outbound.covered(self.boxes[key].boxes),
        )


def _row(key: int, digest: str, state: str, copy_key: int, reason: str | None = None) -> CopyRow:
    return CopyRow(
        copy_key, uuid.UUID(int=copy_key), key, 'pictures', 3, STYLES, digest,
        redaction.REDACTION_VERSION, state, reason, None, None, NOW,
    )  # fmt: skip


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> Page:
    return Page(monkeypatch)


@pytest.mark.asyncio
async def test_a_page_with_every_style_show_asks_for_nothing(page: Page) -> None:
    page.policy.actions = PrivacyValues()
    assert await page.ask() == {}
    assert page.made == []
    assert page.started == []


@pytest.mark.asyncio
async def test_the_missing_copies_of_a_page_are_made_and_asked_for_in_one_job(page: Page) -> None:
    got = await page.ask()
    assert got == {
        1: outbound.Pending(redaction.PENDING_RENDER),
        2: outbound.Pending(redaction.PENDING_RENDER),
        4: outbound.Pending(redaction.PENDING_ANALYSIS),
    }  # 3 holds no box: it needs no copy; 4 is not settled: nothing is made for it
    assert page.made == [sorted([(1, page.digest_of(1)), (2, page.digest_of(2))])]
    assert len(page.started) == 1
    assert page.started[0]['kind'] == 'privacy_redact'
    assert page.started[0]['params'] == {'copy_keys': [100, 101]}


@pytest.mark.asyncio
async def test_a_second_ask_for_the_same_page_joins_the_first(page: Page) -> None:
    await page.ask()
    page.made.clear()
    page.started.clear()
    again = await page.ask()
    assert again[1] == outbound.Pending(redaction.PENDING_RENDER)
    assert page.made == []
    assert page.started == []


@pytest.mark.asyncio
async def test_a_ready_copy_is_ready_and_a_failed_one_is_failed_and_neither_starts_a_job(
    page: Page,
) -> None:
    page.rows[(1, page.digest_of(1))] = _row(1, page.digest_of(1), 'ready', 7)
    page.rows[(2, page.digest_of(2))] = _row(
        2, page.digest_of(2), 'failed', 8, redaction.FAILURE_RENDER
    )
    got = await page.ask()
    assert got[1] == outbound.Ready(uuid.UUID(int=7))
    assert got[2] == outbound.Failed(redaction.FAILURE_RENDER)
    assert page.made == []
    assert page.started == []


@pytest.mark.asyncio
async def test_a_copy_of_an_older_box_revision_is_not_the_photos_copy(page: Page) -> None:
    page.rows[(1, 'f' * 64)] = _row(1, 'f' * 64, 'ready', 7)  # the boxes moved since
    got = await page.ask([1])
    assert got == {1: outbound.Pending(redaction.PENDING_RENDER)}
    assert len(page.started) == 1


@pytest.mark.asyncio
async def test_a_page_of_more_than_the_jobs_cap_is_asked_for_in_jobs_of_that_cap(
    page: Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(outbound, 'MAX_COPIES', 1)
    await page.ask([1, 2])
    assert [s['params']['copy_keys'] for s in page.started] == [[100], [101]]
    assert page.started[0]['idempotency_key'] != page.started[1]['idempotency_key']


# --- the copy state read for a zip (page_state): the same reads, no job started --------------------------


@pytest.mark.asyncio
async def test_a_zip_reads_the_state_and_makes_the_rows_but_starts_no_job(page: Page) -> None:
    state = await outbound.page_state(None, PROJECT, [1, 2, 3, 4], 'share_file', create=True)  # type: ignore[arg-type]
    assert page.started == []  # the zip job makes the pictures itself
    assert state.pending == {1: 100, 2: 101}
    assert set(state.made) == {100, 101}
    assert state.copies[4] == outbound.Pending(redaction.PENDING_ANALYSIS)


@pytest.mark.asyncio
async def test_the_start_of_a_zip_creates_nothing(page: Page) -> None:
    state = await outbound.page_state(None, PROJECT, [1, 2], 'share', create=False)  # type: ignore[arg-type]
    assert page.made == []
    assert state.pending == {}
    assert state.copies == {
        1: outbound.Pending(redaction.PENDING_RENDER),
        2: outbound.Pending(redaction.PENDING_RENDER),
    }


@pytest.mark.asyncio
async def test_a_copy_left_pending_by_an_earlier_ask_is_one_the_zip_job_makes(page: Page) -> None:
    page.rows[(1, page.digest_of(1))] = _row(1, page.digest_of(1), 'pending', 5)
    state = await outbound.page_state(None, PROJECT, [1], 'share', create=True)  # type: ignore[arg-type]
    assert state.pending == {1: 5}
    assert state.made == ()
