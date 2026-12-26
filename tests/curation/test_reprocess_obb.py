"""The ``obb`` reprocess scope (plan 34 card J7): the photos stored while the stage was off, waiting, or before the
stage existed are sent to the rotated-box model, and only that model's detections are replaced.

Offline: the database layer and the engine are faked. The statements are ``tests/db/test_rerun_plans.py`` and
``tests/db/test_absent_analysis_plans.py`` (pending the wave run). The scope's shared rules (only waiting photos, a
failed photo, an engine that is down) are proved for ``pose`` in ``test_reprocess_pose.py``; here what differs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.content_ref import PhotoFile
from src.domain.staged_analysis import ANALYSIS_SCOPES, LEDGER_KIND
from src.services.curation import engine_detect, reprocess_box_models
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_box_models import BoxModelOrigin
from src.services.curation.ingest_items import IngestItemsMixin
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.processing_backfill import backfill_steps
from src.services.curation.reprocess_models import ReprocessRequest, ReprocessScopeResult
from src.utils import class_names
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from src.domain.processing_choice import ChoiceKind


ORIGIN = BoxModelOrigin('obb', 'obb_model', {'model': 'obb_model'})
BOX = ((0.5, 0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.5), (0.25, 0.25, 0.75, 0.75), 0.9, 0)
OTHER = ((0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.2), (0.1, 0.1, 0.2, 0.2), 0.5, 0)


def _photos(*keys: int) -> list[Any]:
    return [SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key=f'k/{k}') for k in keys]


def test_the_scope_is_one_the_reprocess_route_takes_and_its_ledger_kind_is_the_stages() -> None:
    assert 'obb' in ANALYSIS_SCOPES
    assert LEDGER_KIND['obb'] == 'obb'
    request = ReprocessRequest.model_validate(
        {'targets': {'filter': {'analysis_absent': ['obb']}}, 'scopes': ['obb']}
    )
    assert request.scopes == ['obb']


@pytest.mark.parametrize('kind', ['library', 'workspace'])
def test_turning_the_stage_on_offers_every_photo_without_a_run_the_old_ones_included(
    kind: ChoiceKind,
) -> None:
    """A photo stored before the stage existed has no ledger row at all, so ``absent`` is needed beside
    ``pending`` and ``skipped``."""
    [step] = backfill_steps(['obb'], kind)
    assert step.suggested_reprocess is not None
    flt = step.suggested_reprocess.targets.filter
    assert (flt.analysis_pending, flt.analysis_skipped, flt.analysis_absent) == (
        ['obb'], ['obb'], ['obb'],
    )  # fmt: skip
    assert step.suggested_reprocess.scopes == ['obb']


def test_a_photo_with_no_ledger_row_needs_nothing_else_before_the_model_reads_it() -> None:
    from src.db.repos.absent_analysis import BASIS

    assert BASIS[LEDGER_KIND['obb']] == 'TRUE'


@pytest.mark.asyncio
async def test_a_run_is_refused_while_the_model_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import reprocess
    from src.services.curation.reprocess_targets import ReprocessTargetsError

    async def installed(stage: str) -> bool:
        return stage != 'obb'

    monkeypatch.setattr(reprocess, 'stage_model_installed', installed)
    with pytest.raises(ReprocessTargetsError, match='rotated-box model is not installed'):
        await reprocess.refuse_missing_models(['obb'])
    await reprocess.refuse_missing_models(['pose', 'classify'])


@pytest.mark.asyncio
async def test_one_photo_is_written_through_the_ingest_path_replacing_only_the_obb_models_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = SimpleNamespace(width=40, height=30, image_id='i1')
    calls: dict[str, Any] = {}

    async def file_for(key: str) -> Any:
        return SimpleNamespace(key=key)

    async def obb_file(_service: Any, _file: Any, image_id: str) -> Any:
        return SimpleNamespace(
            items=['box'], origin=ORIGIN, width=40, height=30, decode_route='gpu', frame='frame'
        )

    async def context(*_a: Any, **_k: Any) -> Any:
        return ctx

    async def index(_service: Any, _ctx: Any, items: list, **kw: Any) -> Any:
        calls.update(kw, items=items)
        return SimpleNamespace(
            result=SimpleNamespace(status='success', error=None), created_ids=['a']
        )

    async def waiting(scope: str, photos: Any) -> list:
        calls['waited_for'] = scope
        return list(photos)

    monkeypatch.setattr(reprocess_box_models.photo_path_keys, 'kept_location', lambda key: key)
    monkeypatch.setattr(reprocess_box_models, 'photo_file_for_key', file_for)
    monkeypatch.setattr(reprocess_box_models, 'obb_file', obb_file)
    monkeypatch.setattr(reprocess_box_models, 'reprocess_context', context)
    monkeypatch.setattr(reprocess_box_models, 'index_items', index)
    monkeypatch.setattr(reprocess_box_models, 'waiting_photos', waiting)
    res = ReprocessScopeResult(scope='obb')
    await reprocess_box_models.box_model_chunk(
        fake_as(CurationIngestService, object()), 'obb', _photos(1), res
    )
    assert calls['waited_for'] == 'obb'
    assert calls['replaces'] == Replaces(box_models=('obb_model',))
    assert calls['box_models'] == (ORIGIN,)
    assert calls['items'] == ['box']
    assert (res.queued, res.failed, res.detail['created']) == (1, 0, 1)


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


async def _obb_file(
    monkeypatch: pytest.MonkeyPatch, rows: list[Any], *, embeds: bool
) -> tuple[Any, dict[str, Any]]:
    """``obb_file`` over one stored photo whose model answers ``rows``, and what the engine was asked."""
    from curation.engine_answer import engine_answer
    from src.domain import frame_engine_wire as wire

    seen: dict[str, Any] = {}

    async def ready(_service: Any) -> None:
        return None

    async def spec(**_k: Any) -> wire.ObbSpec:
        return wire.ObbSpec('obb_model', 1024, 114)

    async def call(_pool: Any, _file: Any, plan: Any, boxes: Any = None, **kw: Any) -> Any:
        seen.update(plan=plan, derived=kw['derived'], caller=kw['caller'], boxes=boxes)
        return engine_answer(plan, 640, 480, rotated=rows, derived=kw['derived'])

    monkeypatch.setattr(engine_detect, 'require_ready_engine', ready)
    monkeypatch.setattr(engine_detect, 'obb_spec', spec)
    monkeypatch.setattr(engine_detect, 'call_engine', call)
    monkeypatch.setattr(class_names, 'get_class_names', lambda _m: {0: 'plane', 1: 'ship'})

    file = fake_as(PhotoFile, SimpleNamespace(key='k/1'))
    return await engine_detect.obb_file(_service(embeds=embeds), file, 'a' * 32), seen


@pytest.mark.parametrize('embeds', [True, False])
@pytest.mark.asyncio
async def test_the_obb_read_is_one_plan_that_cuts_the_crops_of_the_upright_bounds(
    monkeypatch: pytest.MonkeyPatch, embeds: bool
) -> None:
    from src.domain import frame_engine_wire as wire

    found, seen = await _obb_file(monkeypatch, [BOX, OTHER], embeds=embeds)

    plan = seen['plan']
    assert plan.branches == (('obb', 'embed_crops') if embeds else ('obb',))
    assert (plan.crops, seen['boxes'], seen['caller']) == ('inline', None, 'obb_file')
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert (seen['derived'].image_id, seen['derived'].crops) == ('a' * 32, True)
    assert [i.extra_fields['obb'] for i in found.items] == [
        pytest.approx(BOX[0]), pytest.approx(OTHER[0]),
    ]  # fmt: skip
    assert found.origin.stage == 'obb'
    assert found.frame.blur_sums.shape == (3, 3)
    assert (found.frame.crop_embeddings is not None) is embeds
    assert [found.frame.det_of[id(i)] for i in found.items] == [0, 1]


@pytest.mark.asyncio
async def test_two_rows_for_one_upright_box_are_one_item_with_its_own_crop_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found, _seen = await _obb_file(monkeypatch, [(*BOX[:2], 0.4, 1), BOX], embeds=True)
    [item] = found.items
    assert (item.score, item.proposal_name) == (pytest.approx(0.9), 'plane')
    assert found.frame.det_of[id(item)] == 1
