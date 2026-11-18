"""The ``embed`` scope as embed-missing: item-unit selection, only the missing,
cluster placement of a newly embedded item, dry run equal to the applied run."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from curation.reprocess_fixtures import (
    FakePE,
    FakeTriton,
    docs,
    images_index,
    item,
    jpeg_bytes,
    make_fake,
    make_service,
    servable_root,
)
from src.services.curation import reprocess_embed
from src.services.curation.reprocess import apply_reprocess
from src.services.curation.reprocess_models import (
    EmbedOptions,
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import ReprocessTargetsError, validate_targets


if TYPE_CHECKING:
    from pathlib import Path

BOX = (0.1, 0.1, 0.5, 0.5)


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, FakePE, Any]:
    root = servable_root(tmp_path, monkeypatch)
    path = root / 'a.jpg'
    path.write_bytes(jpeg_bytes())
    p = str(path)
    items = [
        item(
            'car', image_path=p, bbox_norm=BOX, proposal_name='car', embedding_state='not_selected'
        ),
        item(
            'dog', image_path=p, bbox_norm=BOX, proposal_name='dog', embedding_state='not_selected'
        ),
        item(
            'have',
            image_path=p,
            bbox_norm=BOX,
            proposal_name='car',
            embedding_state='embedded',
            pe_embedding=[9.0, 9.0, 9.0],
        ),
        item('bad', image_path=p, bbox_norm=BOX, proposal_name='dog', embedding_state='failed'),
        item(
            'human',
            image_path=p,
            bbox_norm=BOX,
            class_source='human',
            class_id=1,
            class_name='widget',
            class_validated=True,
            cluster_partition_id='old-partition',
            cluster_uid='old-cluster',
            embedding_state='deferred',
        ),
    ]
    fake = make_fake(
        items, [{'image_id': 'img-1', 'image_path': p, 'pe_embedding': [0.5, 0.5, 0.5]}]
    )
    pe = FakePE()
    return fake, pe, make_service(fake, FakeTriton([]), pe)


def _req(filt: ReprocessFilter | None = None, *, crops: list[str] | None = None, **kw: Any) -> Any:
    only_missing = kw.pop('only_missing', True)
    dry_run = kw.pop('dry_run', False)
    return ReprocessRequest(
        targets=ReprocessTargets(filter=filt, crop_ids=crops, **kw),
        scopes=['embed'],
        embed=EmbedOptions(only_missing=only_missing),
        dry_run=dry_run,
    )


def _factory(service: Any) -> Any:
    async def build() -> Any:
        return service

    return build


@pytest.mark.asyncio
async def test_a_class_filter_embeds_only_that_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, pe, service = _world(tmp_path, monkeypatch)
    resp = await apply_reprocess(
        fake,
        _req(ReprocessFilter(class_names=['car'], embedding_state=['not_selected'])),
        service_factory=_factory(service),
    )
    assert pe.crop_calls == 1
    after = docs(fake)
    assert after['car']['embedding_state'] == 'embedded'
    assert after['car']['pe_embedding'] == [0.0, 0.0, 1.0]
    for untouched in ('dog', 'bad', 'human'):
        assert 'pe_embedding' not in after[untouched], untouched
    assert resp.scopes[0].detail['crop_written'] == 1


@pytest.mark.asyncio
async def test_only_missing_skips_an_item_that_already_has_a_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, pe, service = _world(tmp_path, monkeypatch)
    await apply_reprocess(fake, _req(crops=['car', 'have']), service_factory=_factory(service))
    assert pe.crop_calls == 1
    assert docs(fake)['have']['pe_embedding'] == [9.0, 9.0, 9.0]  # kept
    assert pe.frame_calls == 0  # only-missing leaves the frame vector alone
    assert fake.docs(images_index())['img-1']['pe_embedding'] == [0.5, 0.5, 0.5]


@pytest.mark.asyncio
async def test_without_only_missing_the_selection_is_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, pe, service = _world(tmp_path, monkeypatch)
    resp = await apply_reprocess(
        fake, _req(crops=['car', 'have'], only_missing=False), service_factory=_factory(service)
    )
    assert resp.scopes[0].detail['crop_written'] == 2
    assert pe.crop_calls == 1  # both items carry one box: the photo's plan embeds it once
    assert docs(fake)['have']['pe_embedding'] == [0.0, 0.0, 1.0]


@pytest.mark.asyncio
async def test_failed_items_are_retried_without_touching_the_rest_of_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, pe, service = _world(tmp_path, monkeypatch)
    await apply_reprocess(
        fake, _req(ReprocessFilter(embedding_state=['failed'])), service_factory=_factory(service)
    )
    assert pe.crop_calls == 1
    assert docs(fake)['bad']['embedding_state'] == 'embedded'
    assert docs(fake)['car']['embedding_state'] == 'not_selected'


@pytest.mark.asyncio
async def test_a_locked_item_is_embedded_but_its_class_fields_never_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _, service = _world(tmp_path, monkeypatch)
    before = dict(docs(fake)['human'])
    await apply_reprocess(fake, _req(crops=['human']), service_factory=_factory(service))
    after = docs(fake)['human']
    assert after['embedding_state'] == 'embedded'
    assert {k for k in after if after[k] != before.get(k)} == {'pe_embedding', 'embedding_state'}


def _fake_placement(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import uuid

    from src.services.clustering.assign import Placement

    partition, cluster = uuid.uuid4(), uuid.uuid4()
    placed: list[str] = []

    async def place(item_ids: Any, _vectors: Any) -> list[Placement]:
        placed.extend(item_ids)
        return [Placement(i, partition, cluster, 'assigned', 0.9, 0.2) for i in item_ids]

    monkeypatch.setattr(reprocess_embed, 'place_vectors', place)
    return placed


@pytest.mark.asyncio
async def test_a_newly_embedded_unplaced_item_is_placed_like_an_ingested_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed = _fake_placement(monkeypatch)
    fake, _, service = _world(tmp_path, monkeypatch)
    await apply_reprocess(fake, _req(crops=['car', 'human']), service_factory=_factory(service))
    car = docs(fake)['car']
    assert car['cluster_state'] == 'assigned'
    assert car['cluster_assigned_by'] == 'incremental'
    assert car['cluster_uid']
    assert car['cluster_partition_id']
    assert 'cluster_id' not in car
    assert placed == ['car']  # the item that already has a placement keeps it
    assert docs(fake)['human']['cluster_uid'] == 'old-cluster'
    assert docs(fake)['human']['cluster_partition_id'] == 'old-partition'


@pytest.mark.asyncio
async def test_nothing_is_placed_when_the_project_turned_automatic_clustering_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed = _fake_placement(monkeypatch)
    fake, _, service = _world(tmp_path, monkeypatch)

    async def automatic_off() -> Any:
        return SimpleNamespace(clustering=SimpleNamespace(automatic=False))

    monkeypatch.setattr('src.services.curation.reprocess_images.get_ingest_policy', automatic_off)
    await apply_reprocess(fake, _req(crops=['car']), service_factory=_factory(service))
    assert placed == []
    assert 'cluster_uid' not in docs(fake)['car']


@pytest.mark.asyncio
async def test_dry_run_counts_equal_the_applied_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _, service = _world(tmp_path, monkeypatch)
    filt = ReprocessFilter(origin=['detector'])
    dry = await apply_reprocess(
        fake,
        ReprocessRequest(
            targets=ReprocessTargets(filter=filt),
            scopes=['embed'],
            embed=EmbedOptions(only_missing=True),
            dry_run=True,
        ),
        service_factory=_factory(service),
    )
    planned = dry.scopes[0].detail
    assert (
        planned['to_embed'] == 3
    )  # car, dog, bad; 'have' has a vector, 'human' is not detector-made
    assert planned['without_vector'] == 3
    assert planned['estimated_vector_kb'] == 3 * 1024 * 4 // 1000
    assert planned['region_boxes_to_embed'] == 0  # none of these items has a box
    applied = await apply_reprocess(
        fake,
        _req(filt),
        service_factory=_factory(service),
    )
    assert applied.scopes[0].detail['crop_written'] == planned['to_embed']


@pytest.mark.asyncio
async def test_a_cap_embeds_only_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, pe, service = _world(tmp_path, monkeypatch)
    req = ReprocessRequest(
        targets=ReprocessTargets(
            filter=ReprocessFilter(embedding_state=['not_selected', 'failed', 'deferred']),
            limit=2,
            sample='random',
            seed=3,
        ),
        scopes=['embed'],
        embed=EmbedOptions(only_missing=True),
        dry_run=False,
    )
    resp = await apply_reprocess(fake, req, service_factory=_factory(service))
    assert resp.scopes[0].detail['crop_written'] == 2
    assert pe.crop_calls == 1  # the two items carry one box: the photo's plan embeds it once


def test_limit_and_sample_apply_to_a_filter_only() -> None:
    with pytest.raises(ReprocessTargetsError):
        validate_targets(ReprocessTargets(crop_ids=['a'], limit=2), embedding=DEFAULT_WRITE_FIELDS)
    with pytest.raises(ReprocessTargetsError):
        validate_targets(
            ReprocessTargets(filter=ReprocessFilter(source='s'), sample='random'),
            embedding=DEFAULT_WRITE_FIELDS,
        )
    with pytest.raises(ReprocessTargetsError):
        validate_targets(
            ReprocessTargets(filter=ReprocessFilter(conf_min=0.9, conf_max=0.1)),
            embedding=DEFAULT_WRITE_FIELDS,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('crops', [['have'], ['car', 'have'], ['bad', 'dog', 'human']])
async def test_dry_run_image_count_equals_the_applied_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crops: list[str]
) -> None:
    fake, _, service = _world(tmp_path, monkeypatch)
    dry = await apply_reprocess(
        fake, _req(crops=crops, dry_run=True), service_factory=_factory(service)
    )
    planned = dry.scopes[0].detail
    applied = await apply_reprocess(fake, _req(crops=crops), service_factory=_factory(service))
    assert applied.scopes[0].queued == planned['images_to_embed']
    assert applied.scopes[0].detail['crop_written'] == planned['to_embed']
