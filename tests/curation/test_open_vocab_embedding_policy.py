"""Items the full-image SAM 3 pass writes follow the project's embedding policy,
can be selected by origin, and are embedded later like any other detection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from curation.open_vocab_fixtures import (
    FakeSegmenter,
    StatefulRegistry,
    cand,
    image_doc,
    ingested_world,
    make_set,
    mirror_record,
)
from curation.reprocess_fixtures import docs
from src.domain.item_filter import ItemFilter
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.open_vocab_run import run_open_vocab_image
from src.services.curation.reprocess import apply_reprocess
from src.services.curation.reprocess_models import (
    EmbedOptions,
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> StatefulRegistry:
    reg = StatefulRegistry()
    monkeypatch.setattr('src.services.curation.open_vocab_run.get_class_registry', lambda: reg)
    return reg


async def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: IngestPolicy) -> Any:
    fake, service, (image_id,) = await ingested_world(tmp_path, monkeypatch)
    service.policy = policy
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]
    await run_open_vocab_image(
        fake, service, image_id, image_doc(fake, image_id), make_set(), revision=1, segment=seg
    )
    return fake, service, image_id


@pytest.mark.asyncio
async def test_an_open_vocab_item_is_embedded_under_the_default_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    _fake, _service, image_id = await _run(tmp_path, monkeypatch, IngestPolicy())
    (cid,) = record_rows.item_ids_of(image_id)
    item_key, _photo = record_rows.items[cid]
    assert item_key in record_rows.vectors_of('item_space')
    assert item_key not in record_rows.gaps_of('item_space')


@pytest.mark.asyncio
async def test_a_lazy_project_stores_the_item_without_a_vector_then_embeds_it_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
    written_vectors: Any,
) -> None:
    fake, service, image_id = await _run(
        tmp_path, monkeypatch, IngestPolicy(embedding=EmbeddingPolicy(mode='lazy'))
    )
    (cid,) = record_rows.item_ids_of(image_id)
    item_key, _photo = record_rows.items[cid]
    assert item_key not in record_rows.vectors_of('item_space')
    assert record_rows.gaps_of('item_space')[item_key] == 'not_selected'
    # the embed scope still selects from the search index (lane S8d moves it): the document
    # ingest wrote for a lazy project said ``deferred``
    mirror_record(fake, record_rows, image_id)
    docs(fake)[cid]['embedding_state'] = 'deferred'

    async def factory() -> Any:
        return service

    resp = await apply_reprocess(
        fake,
        ReprocessRequest(
            targets=ReprocessTargets(
                filter=ReprocessFilter(origin=['sam3'], embedding_state=['deferred'])
            ),
            scopes=['embed'],
            embed=EmbedOptions(only_missing=True),
            dry_run=False,
        ),
        service_factory=factory,
    )
    assert resp.scopes[0].detail['crop_written'] == 1
    (after,) = docs(fake).values()
    assert set(written_vectors.crops) == {cid}  # the vector goes to the record
    assert after['class_source'] == 'open_vocab_target'  # embedding never touches the class


def test_origin_sam3_means_the_item_carries_a_prompt_set() -> None:
    from curation.query_fakes import matches
    from src.services.curation.item_filter import item_filter_clauses

    query = {
        'bool': {
            'filter': item_filter_clauses(
                ItemFilter(origin=['sam3']), embedding=DEFAULT_WRITE_FIELDS
            )
        }
    }
    assert matches({'open_vocab_set': 'street'}, query)
    assert not matches({'proposal_name': 'car'}, query)
