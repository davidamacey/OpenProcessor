"""``copy_for``: when a send may use a burned copy, and what it does when there is none yet (plan 15 section 4.10).

The repository, the box reader and the job start are stood in for; the order of the answers is the test."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.domain import redaction
from src.domain.privacy_display import PrivacyValues
from src.schemas.curation.privacy_display import RedactBox
from src.services.privacy import outbound
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


pytestmark = pytest.mark.usefixtures('outbound_covers_on')

PROJECT = uuid.uuid4()
PHOTO = PhotoSource(7, 'a' * 32, 'store/x', 10, 'ab' * 8, 'cd' * 32, 640, 480)
BOX = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
NOW = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.UTC)


class FakeCopies:
    """Rows by key; ``used_at`` moves only the way the SQL moves it."""

    def __init__(self) -> None:
        self.rows: dict[tuple[Any, ...], CopyRow] = {}
        self.now = NOW
        self.touches = 0
        self.statements: list[str] = []

    async def get_or_create(self, _s: Any, _p: Any, **key: Any) -> tuple[CopyRow, bool]:
        self.statements.append('get_or_create')
        k = tuple(sorted(key.items()))
        if k in self.rows:
            return self.rows[k], False
        row = CopyRow(
            len(self.rows) + 1, uuid.uuid4(), key['photo_key'], key['part'], key['privacy_revision'],
            key['styles'], key['box_digest'], key['recipe'], 'pending', None, None, None, self.now,
        )  # fmt: skip
        self.rows[k] = row
        return row, True

    def _set(self, row: CopyRow, **changes: Any) -> CopyRow:
        new = dataclasses.replace(row, **changes)
        for k, v in self.rows.items():
            if v.copy_key == row.copy_key:
                self.rows[k] = new
        return new

    def _current(self, key: int) -> CopyRow:
        return next(v for v in self.rows.values() if v.copy_key == key)

    async def touch_used(self, _s: Any, _p: Any, copy_key: int) -> None:
        row = self._current(copy_key)
        if row.state == 'ready' and row.used_at < self.now - dt.timedelta(hours=1):
            self.touches += 1
            self._set(row, used_at=self.now)

    async def restart(self, _s: Any, _p: Any, copy_key: int, *, after_s: float) -> int | None:
        row = self._current(copy_key)
        if row.state in ('pending', 'failed') and row.used_at < self.now - dt.timedelta(
            seconds=after_s
        ):
            self._set(row, state='pending', reason=None, used_at=self.now)
            return int(self.now.timestamp())
        return None

    def finish(self, key: int, **changes: Any) -> None:
        self._set(self._current(key), **changes)


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.copies = FakeCopies()
        self.policy: Any = SimpleNamespace(
            actions=PrivacyValues(face_shares='blur'), revision=3, plate_mode='raw'
        )
        self.redaction = PhotoRedaction((BOX,), pending=False)
        self.started: list[dict[str, Any]] = []
        self.library = SimpleNamespace(faces_enabled=True)
        monkeypatch.setattr(outbound, 'copies', self.copies)
        monkeypatch.setattr(outbound.privacy_policies, 'read_policy', self._policy)
        monkeypatch.setattr(outbound.settings, 'read_values', self._library)
        monkeypatch.setattr(outbound, 'faces_on', lambda values: values.faces_enabled)
        monkeypatch.setattr(outbound, 'redact_for_photos', self._boxes)
        monkeypatch.setattr(outbound, 'start_job', self._start)

    async def _policy(self, _s: Any, _p: Any) -> Any:
        return self.policy

    async def _library(self, _s: Any, _p: Any) -> Any:
        return self.library

    async def _boxes(self, _s: Any, _p: Any, keys: Any, styles: Any) -> Any:
        self.asked_styles = dict(styles)
        return dict.fromkeys(keys, self.redaction)

    async def _start(self, _s: Any, kind: str, _p: Any, **kw: Any) -> None:
        self.started.append({'kind': kind, **kw})

    async def ask(self, sends: str = 'share', photo: PhotoSource = PHOTO) -> outbound.Copy:
        return await outbound.copy_for(None, PROJECT, photo, sends, outbound.Outbox())  # type: ignore[arg-type]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


@pytest.mark.asyncio
async def test_every_style_show_sends_as_today_and_reads_no_box(world: World) -> None:
    world.policy.actions = PrivacyValues()
    world.redaction = None  # type: ignore[assignment]  # asking for the boxes would raise
    assert await world.ask() == outbound.UNREDACTED
    assert world.copies.rows == {}


@pytest.mark.asyncio
async def test_a_project_with_no_privacy_row_sends_as_today(world: World) -> None:
    world.policy = None
    assert await world.ask() == outbound.UNREDACTED


@pytest.mark.asyncio
async def test_an_analysis_that_has_not_settled_is_pending_before_the_boxes_and_starts_nothing(
    world: World,
) -> None:
    world.redaction = PhotoRedaction((), pending=True)
    assert await world.ask() == outbound.Pending(redaction.PENDING_ANALYSIS)
    assert world.copies.rows == {}
    assert world.started == []


@pytest.mark.asyncio
async def test_a_settled_photo_with_no_box_of_a_styled_subject_sends_as_today(world: World) -> None:
    world.redaction = PhotoRedaction((), pending=False)
    assert await world.ask() == outbound.UNREDACTED
    assert world.copies.rows == {}


@pytest.mark.asyncio
async def test_a_missing_copy_is_one_row_and_one_job_and_a_second_call_joins_it(
    world: World,
) -> None:
    assert await world.ask() == outbound.Pending(redaction.PENDING_RENDER)
    assert await world.ask() == outbound.Pending(redaction.PENDING_RENDER)
    (row,) = world.copies.rows.values()
    assert row.privacy_revision == 3
    assert row.styles == 'face=blur;plate=show'
    assert len(world.started) == 1
    job = world.started[0]
    assert job['kind'] == 'privacy_redact'
    assert job['params'] == {'copy_keys': [row.copy_key]}
    assert job['idempotency_key'] == f'outbound:{row.copy_id.hex}'


@pytest.mark.asyncio
async def test_a_ready_copy_is_served_and_its_use_is_noted_at_most_once_an_hour(
    world: World,
) -> None:
    await world.ask()
    (row,) = world.copies.rows.values()
    world.copies.finish(row.copy_key, state='ready')
    assert await world.ask() == outbound.Ready(row.copy_id)
    assert world.copies.touches == 0  # asked within the hour of its making
    world.copies.now += dt.timedelta(minutes=61)
    assert await world.ask() == outbound.Ready(row.copy_id)
    assert await world.ask() == outbound.Ready(row.copy_id)
    assert world.copies.touches == 1


@pytest.mark.asyncio
async def test_a_failed_copy_is_reported_and_tried_again_only_after_an_hour(world: World) -> None:
    await world.ask()
    (row,) = world.copies.rows.values()
    world.copies.finish(row.copy_key, state='failed', reason=redaction.FAILURE_RENDER)
    assert await world.ask() == outbound.Failed(redaction.FAILURE_RENDER)
    world.copies.now += dt.timedelta(minutes=59)
    assert await world.ask() == outbound.Failed(redaction.FAILURE_RENDER)
    assert len(world.started) == 1
    world.copies.now += dt.timedelta(minutes=2)
    assert await world.ask() == outbound.Pending(redaction.PENDING_RENDER)
    assert len(world.started) == 2
    assert world.started[1]['idempotency_key'].startswith(f'outbound:{row.copy_id.hex}:')
    assert world.started[1]['idempotency_key'] != world.started[0]['idempotency_key']


@pytest.mark.asyncio
async def test_a_copy_whose_job_never_ended_it_is_started_again_after_an_hour(world: World) -> None:
    await world.ask()
    world.copies.now += dt.timedelta(minutes=61)
    assert await world.ask() == outbound.Pending(redaction.PENDING_RENDER)
    assert len(world.started) == 2


@pytest.mark.asyncio
async def test_a_changed_revision_a_changed_box_or_a_changed_file_is_a_new_key(
    world: World,
) -> None:
    await world.ask()
    world.policy = SimpleNamespace(
        actions=PrivacyValues(face_shares='blur'), revision=4, plate_mode='raw'
    )
    await world.ask()
    world.redaction = PhotoRedaction(
        (RedactBox(kind='face', style='blur', box=[0.2, 0.2, 0.4, 0.4]),), False
    )
    await world.ask()
    await world.ask(photo=dataclasses.replace(PHOTO, content_sha256='ef' * 32))
    assert len(world.copies.rows) == 4
    assert len(world.started) == 4


@pytest.mark.asyncio
async def test_the_stricter_of_shares_and_exports_covers_a_share_download(world: World) -> None:
    world.policy.actions = PrivacyValues(face_shares='show', face_exports='hide')
    assert await world.ask('share') == outbound.UNREDACTED
    assert await world.ask('share_file') == outbound.Pending(redaction.PENDING_RENDER)
    (row,) = world.copies.rows.values()
    assert row.styles == 'face=hide;plate=show'
    assert world.asked_styles == {'face': 'cover'}


@pytest.mark.asyncio
@pytest.mark.parametrize('sends', ['share', 'share_file', 'export'])
async def test_with_covering_parked_every_send_is_the_plain_picture_and_starts_no_job(
    world: World, monkeypatch: pytest.MonkeyPatch, sends: str
) -> None:
    monkeypatch.setattr(redaction, 'OUTBOUND_COVERS_ENABLED', False)
    world.policy.actions = PrivacyValues(
        face_shares='blur', plate_shares='hide', face_exports='hide', plate_exports='blur'
    )
    world.redaction = None  # type: ignore[assignment]  # asking for the boxes would raise
    assert await world.ask(sends) == outbound.UNREDACTED
    state = await outbound.page_state(
        fake_session(),
        PROJECT,
        [PHOTO.photo_key],
        sends,  # type: ignore[arg-type]
        create=True,
    )
    assert state == outbound.PageState({}, {}, ())
    assert world.copies.rows == {}
    assert world.started == []


@pytest.mark.asyncio
async def test_a_switched_off_feature_is_not_covered(world: World) -> None:
    world.library = SimpleNamespace(faces_enabled=False)
    assert await world.ask() == outbound.UNREDACTED


@pytest.mark.asyncio
async def test_a_plate_mode_of_off_leaves_the_plate_alone(world: World) -> None:
    world.policy = SimpleNamespace(
        actions=PrivacyValues(plate_shares='hide'), revision=1, plate_mode='off'
    )
    assert await world.ask() == outbound.UNREDACTED
