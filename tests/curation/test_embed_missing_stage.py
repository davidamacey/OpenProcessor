"""The auto-label run's ``embed_missing`` stage: first in the run, limited to
the run's scope, skipped when nothing is missing, cancellable at its boundary."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.item_filter import ItemFilter
from src.services.curation.autolabel import embed_stage
from src.services.curation.autolabel.embed_stage import run_embed_missing_stage, stage_request
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from fastapi.testclient import TestClient


PHOTOS = [SimpleNamespace(image_id=f'{n:032x}', photo_key=n) for n in range(1, 4)]


class Stage:
    """The stage's seams: what the plan resolves to and what each embedded chunk does."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, photos: list[Any] | None = None) -> None:
        self.photos = PHOTOS if photos is None else photos
        self.chunks: list[list[str]] = []
        self.fail = False
        self.requests: list[Any] = []
        monkeypatch.setattr(embed_stage, 'plan_reprocess', self.plan)
        monkeypatch.setattr(embed_stage, 'embed_image_chunk', self.embed)
        monkeypatch.setattr(embed_stage, 'CHUNK', 2)

    async def plan(self, request: Any) -> Any:
        self.requests.append(request)
        spec = EmbedSpec(parts=['crop'], only_missing=True) if self.photos else None
        return SimpleNamespace(photos=self.photos, embed=spec)

    async def embed(self, _route: Any, photos: list[Any], _spec: Any, res: Any) -> None:
        self.chunks.append([p.image_id for p in photos])
        if self.fail:
            res.failed += len(photos)
            return
        res.queued += len(photos)
        res.add_count('crop_written', len(photos))


@pytest.mark.asyncio
async def test_the_stage_embeds_the_photos_of_its_scope_in_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = Stage(monkeypatch)
    out = await run_embed_missing_stage(
        class_id=3,
        cluster_uid=None,
        item_filter=None,
        route=fake_as(GpuEmbedRoute, object()),
    )
    assert out == {'images': 3, 'images_failed': 0, 'embedded': 3}
    assert stage.chunks == [[PHOTOS[0].image_id, PHOTOS[1].image_id], [PHOTOS[2].image_id]]
    [request] = stage.requests
    assert request.targets.filter.class_id == 3


@pytest.mark.asyncio
async def test_the_item_filter_narrows_the_scope_further(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = Stage(monkeypatch)
    await run_embed_missing_stage(
        class_id=None,
        cluster_uid=None,
        item_filter={'class_names': ['dog']},
        route=fake_as(GpuEmbedRoute, object()),
    )
    [request] = stage.requests
    assert request.targets.filter.class_names == ['dog']


@pytest.mark.asyncio
async def test_nothing_missing_is_skipped_without_building_an_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Stage(monkeypatch, photos=[])

    def _no_pool(*_: Any, **__: Any) -> None:
        raise AssertionError('an encoder must not be built when nothing is missing')

    monkeypatch.setattr('src.services.serving_router.open_routed_pool', _no_pool)
    out = await run_embed_missing_stage(class_id=None, cluster_uid=None, item_filter=None)
    assert out == {'skipped': True, 'reason': 'nothing to embed'}


@pytest.mark.asyncio
async def test_cancel_at_the_stage_boundary_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    class Cancelled:
        def update(self, **_: Any) -> None:
            return None

        def raise_if_cancelled(self) -> None:
            raise asyncio.CancelledError

    stage = Stage(monkeypatch)
    with pytest.raises(asyncio.CancelledError):
        await run_embed_missing_stage(
            class_id=None,
            cluster_uid=None,
            item_filter=None,
            progress=Cancelled(),
            route=fake_as(GpuEmbedRoute, object()),
        )
    assert stage.chunks == []


@pytest.mark.asyncio
async def test_an_embed_failure_is_reported_and_does_not_fail_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = Stage(monkeypatch)
    stage.fail = True
    out = await run_embed_missing_stage(
        class_id=None,
        cluster_uid=None,
        item_filter=None,
        route=fake_as(GpuEmbedRoute, object()),
    )
    assert out['embedded'] == 0
    assert out['images_failed'] == 3
    assert out['status'] == 'error'


@pytest.mark.asyncio
async def test_the_vlm_selection_and_counts_honor_the_item_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.autolabel_record_fakes import AutolabelRecord
    from src.services.curation.autolabel.selection import resolve_vlm_selection

    AutolabelRecord().install(monkeypatch)

    async def select(flt: ItemFilter | None) -> Any:
        return await resolve_vlm_selection(
            class_id=None,
            cluster_uid=None,
            classifier_confidence_skip_vlm=0.8,
            item_filter=flt,
            max_vlm_crops=0,
            scope_override=None,
        )

    selection = await select(ItemFilter(class_names=['car']))
    assert 's.class_id = ANY' in selection.where.where
    assert 's.class_id = ANY' in selection.scope.where
    plain = await select(None)
    assert 's.class_id = ANY' not in plain.where.where
    assert 's.class_id = ANY' not in plain.scope.where


def test_the_stage_request_selects_only_vectorless_items_in_scope() -> None:
    request = stage_request(3, None, ItemFilter(class_names=['car']))
    flt = request.targets.filter
    assert flt is not None
    assert (flt.class_id, flt.class_names) == (3, ['car'])
    assert flt.embedding_state == ['not_selected', 'deferred', 'failed']
    assert request.embed.only_missing is True
    assert request.dry_run is False


def test_the_stage_request_scopes_to_the_cluster_uid() -> None:
    uid = uuid.uuid4()
    flt = stage_request(None, uid, ItemFilter()).targets.filter
    assert flt is not None
    assert flt.cluster_uids == [uid]


@pytest.mark.asyncio
async def test_the_vlm_selection_scopes_to_the_cluster_uid(monkeypatch: pytest.MonkeyPatch) -> None:
    from curation.autolabel_record_fakes import AutolabelRecord
    from src.services.curation.autolabel.selection import resolve_vlm_selection

    uid = uuid.uuid4()
    AutolabelRecord().install(monkeypatch)
    selection = await resolve_vlm_selection(
        class_id=None,
        cluster_uid=uid,
        classifier_confidence_skip_vlm=0.8,
        item_filter=None,
        max_vlm_crops=0,
        scope_override=None,
    )
    for where in (selection.where, selection.scope):
        assert where is not None
        assert 'm.cluster_uid = ANY' in where.where
        assert [str(uid)] in where.params.values()


@pytest.mark.usefixtures('packs', 'job_dir')
def test_start_carries_the_scope_and_embed_flag_in_the_job_trigger(client: TestClient) -> None:
    r = client.post(
        '/curation/projects/default/pipeline/auto_label/start',
        params={'embed_missing': 'true', 'class_name': 'car', 'min_area': '0.1', 'class_id': 3},
    )
    assert r.status_code == 202, r.text
    args = r.json()['args']
    assert args['embed_missing'] is True
    assert args['class_id'] == 3
    assert args['item_filter'] == {'class_names': ['car'], 'min_area': 0.1}
