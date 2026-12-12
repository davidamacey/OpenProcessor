"""The ``pose`` reprocess scope and the ``not_run`` selector of the open-vocabulary status (plan 13 card VC5).

Offline: the database layer and the engine are faked, so what is proved is the scopes' own rules: the ``pose`` scope
selects only the photos whose ledger row says ``stage_off``, reads only the photos that still wait, replaces only the
pose model's detections; ``not_run`` selects the photos the open-vocabulary pass has not run on and nothing a status
names. The statements are ``tests/db/test_rerun_plans.py`` and ``tests/db/test_staged_analysis_plans.py`` (pending the
wave run).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import EngineUnavailableError
from src.db.repos import rerun_reads
from src.domain.staged_analysis import LEDGER_KIND, STAGE_OFF_REASON
from src.services.curation import engine_detect, reprocess_pose, reprocess_targets
from src.services.curation.ingest_pose_items import PoseOrigin
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessScopeResult,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import ReprocessTargetsError, validate_targets


PROJECT = uuid.uuid4()
ORIGIN = PoseOrigin('pose_model', {'model': 'pose_model'})


def _photos(*keys: int) -> list[Any]:
    return [SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key=f'k/{k}') for k in keys]


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(reprocess_targets, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(reprocess_targets, 'project_tx', tx)
    monkeypatch.setattr(reprocess_targets, 'current_project_id', lambda: PROJECT)


# --- the selection -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_pose_scope_selects_only_the_stage_off_rows_of_the_pose_kind(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    asked: list[str] = []

    async def off_page(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        asked.append(kind)
        return _photos(2, 5) if after < 2 else []

    monkeypatch.setattr(reprocess_targets, 'photos_stage_off', off_page)
    photos = await reprocess_targets.photos_for_filter(ReprocessFilter(analysis_skipped=['pose']))
    assert [p.photo_key for p in photos] == [2, 5]
    assert asked == [LEDGER_KIND['pose']] == ['pose']


def test_a_pose_request_is_accepted_and_its_filter_is_an_image_selector() -> None:
    request = ReprocessRequest(
        targets=ReprocessTargets(filter=ReprocessFilter(analysis_skipped=['pose'])),
        scopes=['pose'],
    )
    assert request.scopes == ['pose']
    assert reprocess_targets.has_image_selector(request.targets.filter)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_not_run_selects_the_photos_with_no_row_or_a_stage_off_one(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    asked: list[str] = []

    async def not_run(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        asked.append(kind)
        return _photos(3) if after < 3 else []

    monkeypatch.setattr(reprocess_targets, 'photos_not_run', not_run)
    photos = await reprocess_targets.photos_for_filter(
        ReprocessFilter(open_vocab_status=['not_run'])
    )
    assert [p.photo_key for p in photos] == [3]
    assert asked == ['open_vocab']


@pytest.mark.asyncio
async def test_a_status_selector_never_returns_the_rows_a_stage_left_off(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    seen: list[str | None] = []

    async def page(
        _s: Any, _p: Any, kind: str, states: Any, *, after: int, limit: int, except_reason: Any
    ) -> list:
        seen.append(except_reason)
        return []

    monkeypatch.setattr(reprocess_targets, 'photos_in_ledger_states', page)
    await reprocess_targets.photos_for_filter(ReprocessFilter(open_vocab_status=['skipped_gate']))
    assert seen == [STAGE_OFF_REASON]


def test_not_run_cannot_be_combined_with_a_status() -> None:
    mixed = ReprocessFilter(open_vocab_status=['not_run', 'pending'])
    with pytest.raises(ReprocessTargetsError, match='not_run'):
        validate_targets(ReprocessTargets(filter=mixed))
    assert (
        validate_targets(ReprocessTargets(filter=ReprocessFilter(open_vocab_status=['not_run'])))
        == 'filter'
    )


@pytest.mark.asyncio
async def test_the_statements_bind_the_reasons_they_need_and_no_other() -> None:
    seen: list[dict[str, Any]] = []

    class Session:
        async def execute(self, _statement: Any, params: dict[str, Any]) -> list:
            seen.append(params)
            return []

    session: Any = Session()
    await rerun_reads.photos_not_run(session, PROJECT, 'open_vocab', after=0, limit=5)
    await rerun_reads.photos_in_ledger_states(
        session,
        PROJECT,
        'open_vocab',
        ['skipped'],
        after=0,
        limit=5,
        except_reason=STAGE_OFF_REASON,
    )
    assert [p['stage_off'] for p in seen[:1]] == ['stage_off']
    assert seen[1]['except_reason'] == 'stage_off'
    text = str(rerun_reads.NOT_RUN_PAGE)
    assert 'NOT EXISTS' in text
    assert "NOT (l.state = 'skipped' AND l.reason = :stage_off)" in text


# --- the run ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chunk_reads_only_the_photos_whose_row_still_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def waiting(_scope: str, photos: Any) -> list:
        return [p for p in photos if p.photo_key in {1, 3}]

    read: list[int] = []

    async def pose_image(_service: Any, photo: Any) -> int:
        read.append(photo.photo_key)
        return 2

    monkeypatch.setattr(reprocess_pose, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_pose, 'pose_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    await reprocess_pose.pose_chunk(object(), _photos(1, 2, 3), res)  # type: ignore[arg-type]
    assert read == [1, 3]
    assert (res.queued, res.failed) == (2, 0)
    assert res.detail['already_done'] == 1
    assert res.detail['created'] == 4


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_read_counts_failed_and_the_next_one_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def waiting(_scope: str, photos: Any) -> list:
        return list(photos)

    async def pose_image(_service: Any, photo: Any) -> int:
        if photo.photo_key == 1:
            raise ValueError('not readable')
        return 1

    monkeypatch.setattr(reprocess_pose, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_pose, 'pose_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    await reprocess_pose.pose_chunk(object(), _photos(1, 2), res)  # type: ignore[arg-type]
    assert (res.queued, res.failed) == (1, 1)


@pytest.mark.asyncio
async def test_an_engine_that_is_down_stops_the_pass_and_counts_no_photo_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def waiting(_scope: str, photos: Any) -> list:
        return list(photos)

    async def pose_image(_service: Any, _photo: Any) -> int:
        raise EngineUnavailableError('down')

    monkeypatch.setattr(reprocess_pose, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_pose, 'pose_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    with pytest.raises(EngineUnavailableError):
        await reprocess_pose.pose_chunk(object(), _photos(1), res)  # type: ignore[arg-type]
    assert res.failed == 0


@pytest.mark.asyncio
async def test_one_photo_is_written_through_the_ingest_path_replacing_only_the_pose_models_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = SimpleNamespace()
    ctx = SimpleNamespace(width=40, height=30, image_id='i1')
    calls: dict[str, Any] = {}

    async def file_for(key: str) -> Any:
        return SimpleNamespace(key=key)

    async def pose_file(_service: Any, _file: Any) -> Any:
        return SimpleNamespace(items=[item], origin=ORIGIN, width=40, height=30, decode_route='gpu')

    async def context(*_a: Any, **_k: Any) -> Any:
        return ctx

    async def frame(*_a: Any, **_k: Any) -> str:
        return 'frame'

    async def index(_service: Any, got: Any, items: list, **kw: Any) -> Any:
        calls.update(kw, items=items, ctx=got)
        return SimpleNamespace(
            result=SimpleNamespace(status='success', error=None), created_ids=['a', 'b']
        )

    monkeypatch.setattr(reprocess_pose.photo_path_keys, 'kept_location', lambda key: key)
    monkeypatch.setattr(reprocess_pose, 'photo_file_for_key', file_for)
    monkeypatch.setattr(reprocess_pose, 'pose_file', pose_file)
    monkeypatch.setattr(reprocess_pose, 'reprocess_context', context)
    monkeypatch.setattr(reprocess_pose, 'frame_for_items', frame)
    monkeypatch.setattr(reprocess_pose, 'index_items', index)
    made = await reprocess_pose.pose_image(object(), _photos(1)[0])  # type: ignore[arg-type]
    assert made == 2
    assert calls['replaces'] == Replaces(pose_model='pose_model')
    assert calls['pose'] is ORIGIN
    assert calls['items'] == [item]
    assert ctx.gpu_frame == 'frame'


def test_the_engine_detect_module_offers_the_pose_read() -> None:
    assert callable(engine_detect.pose_file)
