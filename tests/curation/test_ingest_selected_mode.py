"""Ingest under a selective embedding policy: stored always, embedded by choice."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file, offline_files

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.services.curation.ingest_policy import DetectFilter, EmbeddingPolicy, IngestPolicy


if TYPE_CHECKING:
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


# class 0 and 1 of a registry-aligned model: gadget / widget, plus an unlabeled
# low-confidence box (below the 0.5 floor, so it stays an unclassed proposal).
DETECTIONS = [
    (0.05, 0.05, 0.40, 0.40, 0.95, 0),
    (0.50, 0.05, 0.90, 0.40, 0.90, 1),
    (0.05, 0.50, 0.30, 0.90, 0.30, 0),
]


def _service(policy: IngestPolicy) -> Any:
    from curation.ingest_fakes import FakeClassRegistry, _FakeClassEntry

    registry = FakeClassRegistry([_FakeClassEntry(0, 'gadget'), _FakeClassEntry(1, 'widget')])
    svc, os_fake, _ = _make_service(detections=DETECTIONS, registry=registry)
    svc.policy = policy
    return svc, os_fake


def _by_score(record: Record) -> dict[float, tuple[int, dict[str, Any]]]:
    """Each detection by its score: its item key and its row."""
    return {
        round(d['confidence'], 2): (record.items[d['crop_id']][0], d) for d in record.detections
    }


@pytest.mark.asyncio
async def test_selected_mode_embeds_only_chosen_classes_and_stores_the_rest(
    record_rows: Record,
) -> None:
    svc, _os = _service(
        IngestPolicy(embedding=EmbeddingPolicy(mode='selected', classes=['widget']))
    )
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')

    assert result.n_crops == 3
    assert (result.n_embedded, result.n_not_embedded) == (1, 2)
    assert result.n_embed_failed == 0, 'a policy skip is not an encoder failure'

    rows = _by_score(record_rows)
    widget, gadget, unclassed = rows[0.9][0], rows[0.95][0], rows[0.3][0]
    assert list(record_rows.vectors_of('item_space')) == [widget]
    assert record_rows.gaps_of('item_space') == {gadget: 'not_selected', unclassed: 'not_selected'}


@pytest.mark.asyncio
async def test_selected_mode_still_embeds_an_unclassed_item_above_the_minimum(
    record_rows: Record,
) -> None:
    svc, _os = _service(
        IngestPolicy(
            embedding=EmbeddingPolicy(mode='selected', min_confidence=0.2, max_per_image=3)
        )
    )
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    unclassed = _by_score(record_rows)[0.3]
    assert unclassed[0] in record_rows.vectors_of('item_space')
    # below the floor: the row keeps the detector's own label as lineage, the item gets no class
    assert unclassed[1]['class_name'] == 'gadget'
    assert record_rows.opinions[unclassed[1]['crop_id']] == []
    assert len(record_rows.vectors_of('item_space')) == 3  # every item embedded, classed or not


@pytest.mark.asyncio
async def test_lazy_mode_stores_everything_deferred(record_rows: Record) -> None:
    svc, _os = _service(IngestPolicy(embedding=EmbeddingPolicy(mode='lazy')))
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    assert (result.n_embedded, result.n_not_embedded) == (0, 3)
    assert result.n_embed_failed == 0
    assert not any(c['plan'].runs('embed_crops') for c in svc.frame_engine.calls)
    assert record_rows.vectors_of('item_space') == {}
    assert set(record_rows.gaps_of('item_space').values()) == {'not_selected'}
    assert len(record_rows.gaps_of('item_space')) == 3
    assert len(record_rows.vectors_of('frame_space')) == 1  # frame vector stays on


@pytest.mark.asyncio
async def test_default_policy_embeds_everything() -> None:
    svc, _ = _service(IngestPolicy())
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    assert (result.n_embedded, result.n_not_embedded, result.n_filtered) == (3, 0, 0)


@pytest.mark.asyncio
async def test_detect_filter_drops_before_storing_and_counts_in_batch(
    record_rows: Record,
) -> None:
    svc, _os = _service(IngestPolicy(detect=DetectFilter(exclude_classes=['gadget'])))
    batch = await svc.ingest_batch(
        offline_files([_jpeg_bytes(seed=1), _jpeg_bytes(seed=2)]), ['/tmp/a.jpg', '/tmp/b.jpg']
    )
    assert batch.summary.crops_indexed == 2  # the widget on each image
    assert batch.summary.n_filtered == 4  # both gadget boxes on each image
    assert [r.n_filtered for r in batch.results] == [2, 2]
    assert len(record_rows.detections) == 2
    assert {d['class_name'] for d in record_rows.detections} == {'widget'}
