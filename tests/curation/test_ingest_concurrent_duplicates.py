"""Identical content ingested concurrently is stored once (#358).

The content lookup runs before the write, so two requests carrying the same
bytes can both miss it. These tests hold every claim until each copy's lookup
has run, which is the race the live campaign hit, and the first claim's answer
until the next copy has met its claim, and check that the claim refuses the
second copy (the ``image_contents`` claim, then the images doc ``create``): one
images doc, its items only, its crops only, and the losing copy told to come
back (``incomplete_write``), then answered ``duplicate`` of the stored image.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file, offline_files

from curation.ingest_fakes import _jpeg_bytes, _make_service
from curation.occ_fakes import FakeIngestOpenSearch
from src.config import get_curation_config
from src.services.curation import ingest_index
from src.services.curation.ingest_writer import IngestWriter
from src.services.near_duplicates import content_key, ingest_claim
from src.services.near_duplicates.content_key import content_image_id, content_imohash


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.ingest import CurationIngestService


pytestmark = pytest.mark.usefixtures('offline_photos')


def _hold_writes_until_lookups(
    os_fake: FakeIngestOpenSearch, n_lookups: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every bulk waits until ``n_lookups`` content lookups have run: no copy can
    see another copy's claim or write, as when they land after the lookups."""
    looked_up = asyncio.Event()
    count = 0
    real_resolve, real_bulk = content_key.resolve_many_bound, os_fake.bulk

    async def resolve_many_bound(entries: Any) -> Any:
        nonlocal count
        found = await real_resolve(entries)
        count += 1
        if count >= n_lookups:
            looked_up.set()
        return found

    async def bulk(**kw: Any) -> Any:
        await asyncio.wait_for(looked_up.wait(), timeout=10)
        return await real_bulk(**kw)

    monkeypatch.setattr(content_key, 'resolve_many_bound', resolve_many_bound)
    os_fake.bulk = bulk


def _hold_the_race(shared_id: str, n_copies: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The interleaving of the race, pinned: no copy claims before every copy's lookup has run (so
    every lookup misses), and the first copy to claim ``shared_id`` gets its answer only after
    another copy's claim has met it and read its state (so the holder has claimed and not written
    yet). The pin is on the claims and that read, never on a bulk: commit groups split a request's
    photos at their own pace and the coalescing writer may put another photo in the holder's flush,
    so nothing else orders the copies."""
    looked_up, holder_read = asyncio.Event(), asyncio.Event()
    lookups = 0
    first_claimed = False
    real_resolve, real_claim, real_states = (
        content_key.resolve_many_bound,
        ingest_claim.claim_and_mark_in_session,
        ingest_index.holders_completeness,
    )

    async def resolve_many_bound(entries: Any) -> Any:
        nonlocal lookups
        found = await real_resolve(entries)
        lookups += 1
        if lookups >= n_copies:
            looked_up.set()
        return found

    async def claim(session: Any, project_id: Any, photos: Any) -> Any:
        nonlocal first_claimed
        await asyncio.wait_for(looked_up.wait(), timeout=10)
        outcomes = await real_claim(session, project_id, photos)
        if not first_claimed and any(p.claim and p.claim.image_id == shared_id for p in photos):
            first_claimed = True
            await asyncio.wait_for(holder_read.wait(), timeout=10)
        return outcomes

    async def holders_completeness(*args: Any, **kwargs: Any) -> Any:
        states = await real_states(*args, **kwargs)
        if shared_id in states:
            holder_read.set()
        return states

    monkeypatch.setattr(content_key, 'resolve_many_bound', resolve_many_bound)
    monkeypatch.setattr(ingest_claim, 'claim_and_mark_in_session', claim)
    monkeypatch.setattr(ingest_index, 'holders_completeness', holders_completeness)


def _cache_in(svc: CurationIngestService, tmp_path: Path) -> Path:
    cache = tmp_path / 'crops'
    svc.config = dataclasses.replace(svc.config, crop_cache_dir=cache)
    return cache


def _assert_stored_once(os_fake: FakeIngestOpenSearch, cache: Path) -> None:
    hashes = [d['imohash'] for d in os_fake.images.values()]
    assert len(hashes) == len(set(hashes)), 'the same content is stored as two images'
    assert {d['image_id'] for d in os_fake.items.values()} <= set(os_fake.images)
    assert {p.stem for p in (cache / 'default').glob('*.jpg')} == set(os_fake.items)


@pytest.mark.asyncio
async def test_same_content_in_two_concurrent_batches_is_stored_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, os_fake, _ = _make_service()
    cache = _cache_in(svc, tmp_path)
    shared, only_a, only_b = (_jpeg_bytes(seed=s) for s in (1, 2, 3))
    _hold_the_race(content_image_id(content_imohash(shared)), 2, monkeypatch)

    batch_a, batch_b = await asyncio.gather(
        svc.ingest_batch(offline_files([shared, only_a]), ['/a/copy.jpg', '/a/two.jpg']),
        svc.ingest_batch(offline_files([shared, only_b]), ['/b/copy.jpg', '/b/three.jpg']),
    )

    assert len(os_fake.images) == 3
    _assert_stored_once(os_fake, cache)
    assert len(os_fake.items) == 3
    results = [*batch_a.results, *batch_b.results]
    assert batch_a.summary.successful + batch_b.summary.successful == 3
    assert batch_a.summary.crops_indexed + batch_b.summary.crops_indexed == 3
    # The losing copy met a holder that had claimed and not written yet: it is not told
    # ``duplicate`` of an image that may not exist, it is told to come back (``incomplete_write``),
    # and the file sent again is the duplicate it is.
    (loser,) = [r for r in results if r.status == 'failed']
    assert loser.error_kind == 'incomplete_write'
    (kept,) = [r for r in results if r.status == 'success' and r.imohash == loser.imohash]
    assert {batch_a.summary.failed + batch_b.summary.failed} == {1}
    again = await svc.ingest_batch(offline_files([shared]), ['/c/copy.jpg'])
    assert [r.status for r in again.results] == ['duplicate']
    assert again.results[0].image_id == kept.image_id
    assert kept.image_id in os_fake.images
    assert len(os_fake.images) == 3


@pytest.mark.asyncio
async def test_a_losing_copy_with_other_boxes_leaves_no_items_or_crops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inference on the same bytes need not give the same boxes (another batch
    shape, another kernel): the losing copy's own items and crops must not stay."""
    svc, os_fake, triton = _make_service()
    cache = _cache_in(svc, tmp_path)
    boxes = iter([(0.05, 0.05, 0.6, 0.6, 0.9, 1), (0.1, 0.1, 0.7, 0.7, 0.9, 1)])
    real_infer = triton.infer

    async def infer(model_name: str, inputs: list, outputs: list) -> Any:
        triton.detections = [next(boxes)]
        return await real_infer(model_name, inputs, outputs)

    triton.infer = infer
    data = _jpeg_bytes(seed=7)
    _hold_the_race(content_image_id(content_imohash(data)), 2, monkeypatch)

    first, second = await asyncio.gather(
        svc.ingest_one(offline_file(data), '/a/copy.jpg'),
        svc.ingest_one(offline_file(data), '/b/copy.jpg'),
    )

    assert sorted([first.status, second.status]) == ['failed', 'success']
    winner = first if first.status == 'success' else second
    loser = second if winner is first else first
    assert loser.error_kind == 'incomplete_write'  # sent again, it is the duplicate it is
    assert len(os_fake.images) == 1
    assert len(os_fake.items) == 1
    assert winner.crops_created == 1
    _assert_stored_once(os_fake, cache)
    assert (await svc.ingest_one(offline_file(data), '/b/copy.jpg')).status == 'duplicate'


@pytest.mark.asyncio
async def test_an_in_batch_copy_follows_a_representative_that_lost() -> None:
    """Another process stored the images doc and no content row names it yet: the
    batch's representative loses the create, and its in-batch copy is answered
    from it instead of being decoded and detected again."""
    svc, os_fake, triton = _make_service()
    data = _jpeg_bytes(seed=11)
    image_id = content_image_id(content_imohash(data))
    os_fake.images[image_id] = {'image_id': image_id, 'image_path': '/elsewhere/x.jpg'}

    batch = await svc.ingest_batch(offline_files([data, data]), ['/b/x.jpg', '/b/x-copy.jpg'])

    assert set(os_fake.images) == {image_id}
    assert os_fake.items == {}
    assert (batch.summary.successful, batch.summary.duplicates) == (0, 2)
    assert [r.image_id for r in batch.results] == [image_id, image_id]
    assert triton.batch_sizes == [1]


def _unit_args(image_id: str | None, crop_ids: list[str]) -> tuple[Any, ...]:
    image_doc = {'image_id': image_id} if image_id else None
    return image_doc, [{'crop_id': c, 'image_id': image_id or 'x'} for c in crop_ids]


@pytest.mark.asyncio
async def test_the_writer_refuses_a_second_images_doc_and_drops_its_items() -> None:
    os_fake = FakeIngestOpenSearch()
    writer = IngestWriter(os_fake)
    cfg = get_curation_config()
    kw = {'images_index': cfg.images_index, 'items_index': cfg.items_index, 'guards': ()}

    first, second = await asyncio.gather(
        writer.write(*_unit_args('img', ['a1']), **kw),  # type: ignore[arg-type]
        writer.write(*_unit_args('img', ['b1', 'b2']), **kw),  # type: ignore[arg-type]
    )

    assert set(os_fake.images) == {'img'}
    assert set(os_fake.items) == {'a1'}
    assert writer.bulk_sizes == [5]
    assert (first.images_indexed, first.created, first.duplicate) == (1, 1, False)
    assert (second.images_indexed, second.created, second.duplicate) == (0, 0, True)
    assert second.refused == []
