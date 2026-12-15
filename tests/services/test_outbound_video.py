"""The video part of the burned copies: ``video_copy_for`` and the byte-range check (plan 15 sections 4.10, 4.11).

The copy repository, the privacy row and the Q13 reads are stood in for. A video's key holds the samples of the whole
video (every page of Q13) and its ledger stamp (Q18); a byte-range request checks the row, the privacy revision and
the stamp only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.db.repos.redact_box_reads import FRAMES_PER_PAGE, VideoRow
from src.domain import redaction
from src.domain.privacy_display import PrivacyValues
from src.domain.redaction_track import FaceBox
from src.domain.video_burn import BURN_RECIPE, ledger_stamp
from src.domain.wire_ids import to_wire
from src.services.privacy import outbound
from tests._fake_args import fake_session


pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('outbound_covers_on')]

PROJECT = uuid.uuid4()
VIDEO = PhotoSource(9, 'b' * 32, 'store/v', 10, 'ab' * 8, 'cd' * 32, 1920, 1080, media_kind='video')
LEDGER = [('face_detector', 4, 'done', dt.datetime(2026, 12, 1, tzinfo=dt.UTC))]
NOW = dt.datetime(2026, 12, 13, tzinfo=dt.UTC)


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: dict[tuple[Any, ...], CopyRow] = {}
        self.started: list[dict[str, Any]] = []
        self.states = {'face_detector': 'done', 'video_object_reads': 'done'}
        self.times = [i * 0.5 for i in range(20)]
        self.faces = [
            FaceBox(2.0, (0.4, 0.4, 0.5, 0.5), 1, 7),
            FaceBox(2.5, (0.42, 0.4, 0.52, 0.5), 2, 7),
        ]
        self.ledger = list(LEDGER)
        self.policy = SimpleNamespace(
            actions=PrivacyValues(face_shares='blur'), revision=3, plate_mode='raw'
        )
        monkeypatch.setattr(outbound, 'copies', SimpleNamespace(
            get_or_create=self._get_or_create, touch_used=self._noop, restart=self._restart,
            by_copy_id=self._by_id, ledger_rows=self._ledger,
        ))  # fmt: skip
        monkeypatch.setattr(outbound.privacy_policies, 'read_policy', self._policy)
        monkeypatch.setattr(outbound.settings, 'read_values', self._library)
        monkeypatch.setattr(outbound, 'faces_on', lambda _values: True)
        monkeypatch.setattr(outbound, 'start_job', self._start)
        monkeypatch.setattr(outbound.reads, 'video_rows', self._videos)
        monkeypatch.setattr(outbound.reads, 'ledger_states', self._states)
        monkeypatch.setattr(outbound.reads, 'frame_times', self._frame_times)
        monkeypatch.setattr(outbound.reads, 'frame_faces', self._frame_faces)
        monkeypatch.setattr(outbound.reads, 'video_tracks', self._tracks)
        monkeypatch.setattr(outbound.reads, 'best_stills', self._stills)

    async def _noop(self, *_a: Any, **_k: Any) -> None:
        return None

    async def _restart(self, *_a: Any, **_k: Any) -> None:
        return None

    async def _get_or_create(self, _s: Any, _p: Any, **key: Any) -> tuple[CopyRow, bool]:
        k = tuple(sorted(key.items()))
        if k in self.rows:
            return self.rows[k], False
        row = CopyRow(
            len(self.rows) + 1, uuid.uuid4(), key['photo_key'], key['part'], key['privacy_revision'],
            key['styles'], key['box_digest'], key['recipe'], 'pending', None, None, None, NOW,
            key.get('ledger_stamp'),
        )  # fmt: skip
        self.rows[k] = row
        return row, True

    async def _by_id(self, _s: Any, _p: Any, copy_id: uuid.UUID) -> CopyRow | None:
        return next((r for r in self.rows.values() if r.copy_id == copy_id), None)

    async def _ledger(self, _s: Any, _p: Any, _key: int) -> list[Any]:
        return self.ledger

    async def _policy(self, _s: Any, _p: Any) -> Any:
        return self.policy

    async def _library(self, _s: Any, _p: Any) -> Any:
        return SimpleNamespace()

    async def _start(self, _s: Any, kind: str, _p: Any, **kw: Any) -> None:
        self.started.append({'kind': kind, **kw})

    async def _videos(self, _s: Any, _p: Any, keys: Any) -> dict[int, VideoRow]:
        return {k: VideoRow(1.0, 0.5, (1920, 1080)) for k in keys}

    async def _states(self, _s: Any, _p: Any, keys: Any, _kinds: Any) -> dict[int, dict[str, str]]:
        return dict.fromkeys(keys, self.states)

    async def _frame_times(
        self, _s: Any, _p: Any, _k: int, *, from_s: float, cap: int
    ) -> list[float]:
        return [t for t in self.times if t >= from_s][:cap]

    async def _frame_faces(
        self, _s: Any, _p: Any, _k: int, *, from_s: float, to_s: float, cap: int
    ) -> list[Any]:
        return [f for f in self.faces if from_s <= f.t_s <= to_s][:cap]

    async def _tracks(self, *_a: Any, **_k: Any) -> list[Any]:
        return []

    async def _stills(self, *_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def send(self, *, original_may_go: bool) -> outbound.Copy | outbound.Original:
        return await outbound.video_send_for(
            fake_session(),
            PROJECT,
            VIDEO,
            'share',
            outbound.Outbox(),
            original_may_go=original_may_go,
        )

    async def ask(self) -> outbound.Copy:
        return await outbound.video_copy_for(
            fake_session(), PROJECT, VIDEO, 'share', outbound.Outbox()
        )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def test_an_unsettled_analysis_is_pending_and_starts_nothing(world: World) -> None:
    world.states = {'face_detector': 'running'}
    assert await world.ask() == outbound.Pending('waiting_for_analysis')
    assert world.started == []
    assert world.rows == {}


async def test_a_video_with_no_covered_box_is_sent_as_today(world: World) -> None:
    world.faces = []
    assert await world.ask() is outbound.UNREDACTED


async def test_a_new_key_makes_a_video_row_and_starts_the_burn(world: World) -> None:
    assert await world.ask() == outbound.Pending('rendering')
    (row,) = world.rows.values()
    assert (row.part, row.recipe, row.privacy_revision) == ('video', BURN_RECIPE, 3)
    assert row.ledger_stamp == ledger_stamp(LEDGER)
    (started,) = world.started
    assert started['kind'] == 'privacy_video_burn'
    assert started['params'] == {'copy_keys': [row.copy_key], 'image_id': VIDEO.image_id}
    assert started['idempotency_key'] == f'outbound:{to_wire(row.copy_id)}'


async def test_a_moved_face_or_a_new_ledger_row_is_a_new_key(world: World) -> None:
    await world.ask()
    world.faces[1] = dataclasses.replace(world.faces[1], box=(0.6, 0.4, 0.7, 0.5))
    await world.ask()
    assert len(world.rows) == 2
    world.ledger = [*LEDGER, ('video_object_reads', 5, 'done', NOW)]
    await world.ask()
    assert len(world.rows) == 3


async def test_the_key_holds_the_faces_of_every_page(world: World) -> None:
    world.times = [i * 0.5 for i in range(FRAMES_PER_PAGE + 10)]
    late = FaceBox(world.times[FRAMES_PER_PAGE + 5], (0.1, 0.1, 0.2, 0.2), 3, None)
    world.faces = [*world.faces, late]
    key = await outbound.video_key(fake_session(), PROJECT, VIDEO, 'face=blur;plate=show')
    assert key is not None
    assert sorted(len(t.samples) for t in key.tracks) == [1, 2]


async def test_the_byte_range_check_holds_the_row_the_revision_the_styles_and_the_stamp(
    world: World,
) -> None:
    await world.ask()
    ((k, row),) = world.rows.items()
    world.rows[k] = row = dataclasses.replace(row, state='ready')

    async def check(photo_key: int = VIDEO.photo_key, copy_id: uuid.UUID = row.copy_id) -> bool:
        return await outbound.video_file_current(
            fake_session(), PROJECT, photo_key, copy_id, 'share'
        )

    assert await check()
    assert not await check(photo_key=VIDEO.photo_key + 1)
    assert not await check(copy_id=uuid.uuid4())
    world.ledger = [*LEDGER, ('video_object_reads', 5, 'done', NOW)]
    assert not await check()
    world.ledger = list(LEDGER)
    world.policy.revision = 4
    assert not await check()
    world.policy.revision = 3
    world.policy.actions = PrivacyValues(
        face_shares='hide'
    )  # the styles the send needs are not the copy's
    assert not await check()
    world.policy.actions = PrivacyValues(face_shares='blur')
    world.rows[k] = dataclasses.replace(row, state='pending')
    assert not await check()


async def test_a_video_with_nothing_to_cover_gets_a_share_copy_when_the_original_may_not_go(
    world: World,
) -> None:
    world.faces = []
    sent = await world.send(original_may_go=True)
    assert sent == outbound.Pending('rendering')  # not the original: a style is blur
    (row,) = world.rows.values()
    assert (row.part, row.styles) == ('video', 'face=blur;plate=show')
    assert world.started[0]['kind'] == 'privacy_video_burn'


async def test_the_original_goes_only_while_every_style_is_show_and_the_share_allows_it(
    world: World,
) -> None:
    world.policy.actions = PrivacyValues()
    sent = await world.send(original_may_go=True)
    assert sent is outbound.ORIGINAL
    assert world.rows == {}
    again = await world.send(original_may_go=False)
    assert again == outbound.Pending('rendering')
    (row,) = world.rows.values()
    assert row.styles == 'face=show;plate=show'
    assert world.started[0]['kind'] == 'privacy_video_burn'


async def test_with_covering_parked_a_video_is_the_original_or_a_share_copy_with_nothing_drawn(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redaction, 'OUTBOUND_COVERS_ENABLED', False)
    assert await outbound.original_allowed(fake_session(), PROJECT, 'share')
    assert await world.send(original_may_go=True) is outbound.ORIGINAL
    assert world.rows == {}
    assert await world.send(original_may_go=False) == outbound.Pending('rendering')
    (row,) = world.rows.values()
    assert row.styles == 'face=show;plate=show'
    assert await world.ask() == outbound.UNREDACTED  # not the whole-copy ask: nothing to burn


async def test_a_redaction_is_never_answered_with_the_original(world: World) -> None:
    sent = await world.send(original_may_go=True)
    assert sent == outbound.Pending('rendering')
    (row,) = world.rows.values()
    assert row.styles == 'face=blur;plate=show'
    assert row.box_digest  # the digest holds the covered samples
