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
from src.domain.content_ref import PhotoFile
from src.domain.staged_analysis import LEDGER_KIND, STAGE_OFF_REASON
from src.services.curation import engine_detect, reprocess_box_models, reprocess_targets
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_box_models import BoxModelOrigin
from src.services.curation.ingest_items import IngestItemsMixin
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessScopeResult,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import ReprocessTargetsError, validate_targets
from tests._fake_args import fake_as


PROJECT = uuid.uuid4()
ORIGIN = BoxModelOrigin('pose', 'pose_model', {'model': 'pose_model'})
PERSON = ((0.25, 0.25, 0.75, 0.75), 0.8, 0, (0.4, 0.4, 0.9, 0.6, 0.6, 0.8))
OTHER = ((0.1, 0.1, 0.2, 0.3), 0.6, 0, (0.15, 0.15, 0.9, 0.12, 0.2, 0.8))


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
    assert reprocess_targets.has_image_selector(fake_as(ReprocessFilter, request.targets.filter))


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

    async def pose_image(_service: Any, photo: Any, _scope: str) -> int:
        read.append(photo.photo_key)
        return 2

    monkeypatch.setattr(reprocess_box_models, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_box_models, 'box_model_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    await reprocess_box_models.box_model_chunk(
        fake_as(CurationIngestService, object()), 'pose', _photos(1, 2, 3), res
    )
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

    async def pose_image(_service: Any, photo: Any, _scope: str) -> int:
        if photo.photo_key == 1:
            raise ValueError('not readable')
        return 1

    monkeypatch.setattr(reprocess_box_models, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_box_models, 'box_model_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    await reprocess_box_models.box_model_chunk(
        fake_as(CurationIngestService, object()), 'pose', _photos(1, 2), res
    )
    assert (res.queued, res.failed) == (1, 1)


@pytest.mark.asyncio
async def test_an_engine_that_is_down_stops_the_pass_and_counts_no_photo_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def waiting(_scope: str, photos: Any) -> list:
        return list(photos)

    async def pose_image(_service: Any, _photo: Any, _scope: str) -> int:
        raise EngineUnavailableError('down')

    monkeypatch.setattr(reprocess_box_models, 'waiting_photos', waiting)
    monkeypatch.setattr(reprocess_box_models, 'box_model_image', pose_image)
    res = ReprocessScopeResult(scope='pose')
    with pytest.raises(EngineUnavailableError):
        await reprocess_box_models.box_model_chunk(
            fake_as(CurationIngestService, object()), 'pose', _photos(1), res
        )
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

    async def pose_file(_service: Any, _file: Any, image_id: str) -> Any:
        calls['image_id'] = image_id
        return SimpleNamespace(
            items=[item], origin=ORIGIN, width=40, height=30, decode_route='gpu', frame='frame'
        )

    async def context(*_a: Any, **_k: Any) -> Any:
        return ctx

    async def index(_service: Any, got: Any, items: list, **kw: Any) -> Any:
        calls.update(kw, items=items, ctx=got)
        return SimpleNamespace(
            result=SimpleNamespace(status='success', error=None), created_ids=['a', 'b']
        )

    monkeypatch.setattr(reprocess_box_models.photo_path_keys, 'kept_location', lambda key: key)
    monkeypatch.setattr(reprocess_box_models, 'photo_file_for_key', file_for)
    monkeypatch.setattr(reprocess_box_models, 'pose_file', pose_file)
    monkeypatch.setattr(reprocess_box_models, 'reprocess_context', context)
    monkeypatch.setattr(reprocess_box_models, 'index_items', index)
    made = await reprocess_box_models.box_model_image(
        fake_as(CurationIngestService, object()), _photos(1)[0], 'pose'
    )
    assert made == 2
    assert calls['replaces'] == Replaces(box_models=('pose_model',))
    assert calls['box_models'] == (ORIGIN,)
    assert calls['items'] == [item]
    assert ctx.gpu_frame == 'frame', 'the products come from the pose call, not a second decode'
    assert calls['image_id'] == 'i1'


def test_the_engine_detect_module_offers_the_pose_read() -> None:
    assert callable(engine_detect.pose_file)


def _service(*, embeds: bool) -> Any:
    from src.domain import frame_engine_wire as wire

    async def resolved(_groups: Any) -> list[None]:
        return [None]

    recipe = SimpleNamespace(
        runs=lambda b: b == 'embed_crops' and embeds,
        crop_embed=wire.CropEmbedSpec('pe_crop', 224, 32),
    )
    service = SimpleNamespace(
        recipe=recipe,
        later_detectors=(),
        resolve_classes=resolved,
        frame_engine=object(),
        policy=IngestPolicy(),
    )
    service.filter_detections = IngestItemsMixin.filter_detections.__get__(service)
    return service


@pytest.fixture
def one_call(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``pose_file`` against an engine that answers two people; what the one call asked is in the dict."""
    from curation.engine_answer import engine_answer
    from src.domain import frame_engine_wire as wire

    seen: dict[str, Any] = {'calls': 0}
    spec = wire.PoseSpec('pose_model', 640, 114)

    async def ready(_service: Any) -> None:
        return None

    async def pose_spec(**_k: Any) -> wire.PoseSpec:
        return spec

    async def call(_pool: Any, file: Any, plan: Any, boxes: Any = None, **kw: Any) -> Any:
        seen.update(calls=seen['calls'] + 1, plan=plan, derived=kw['derived'], boxes=boxes)
        return engine_answer(plan, 640, 480, poses=[PERSON, OTHER], derived=kw['derived'])

    monkeypatch.setattr(engine_detect, 'require_ready_engine', ready)
    monkeypatch.setattr(engine_detect, 'pose_spec', pose_spec)
    monkeypatch.setattr(engine_detect, 'call_engine', call)
    monkeypatch.setattr(engine_detect, 'resolve_class_name', lambda *_a: 'person', raising=False)
    from src.services.curation import ingest_pose_items

    monkeypatch.setattr(ingest_pose_items, 'resolve_class_name', lambda _m, _i: 'person')
    return seen


@pytest.mark.asyncio
async def test_the_pose_read_is_one_plan_with_the_crops_and_their_vectors(
    one_call: dict[str, Any],
) -> None:
    file = SimpleNamespace(key='k/1')
    found = await engine_detect.pose_file(_service(embeds=True), fake_as(PhotoFile, file), 'a' * 32)
    assert one_call['calls'] == 1
    plan = one_call['plan']
    assert plan.branches == ('pose', 'embed_crops')
    assert plan.crops == 'inline'
    assert one_call['boxes'] is None
    assert (one_call['derived'].image_id, one_call['derived'].crops) == ('a' * 32, True)
    assert len(found.items) == 2
    frame = found.frame
    assert frame.crop_embeddings is not None
    assert frame.crop_embeddings.shape[0] == 2
    assert frame.blur_sums.shape == (3, 3)
    assert [frame.det_of[id(i)] for i in found.items] == [0, 1]
    assert frame.storage_key == 'k/1'


@pytest.mark.asyncio
async def test_the_pose_read_without_the_crop_vector_stage_still_cuts_the_crops_and_the_blur(
    one_call: dict[str, Any],
) -> None:
    file: Any = SimpleNamespace(key='k/2')
    found = await engine_detect.pose_file(_service(embeds=False), file, 'b' * 32)
    assert one_call['plan'].branches == ('pose',)
    assert one_call['plan'].crops == 'inline'
    assert found.frame.crop_embeddings is None
    assert found.frame.blur_sums.shape == (3, 3)
