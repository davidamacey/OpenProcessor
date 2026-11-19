"""``crop_rank_in_image`` holds the largest-first rank of an item in its photo; the API serves up
to 500 items per image, so a new index maps it wide enough (a ``byte`` stops at 127 and a photo
with more objects failed to index)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.clients.curation_opensearch.bodies_core import _items_body
from src.clients.curation_opensearch.ensure_overlay_fields import ensure_items_quality_fields


# Signed integer maxima of the OpenSearch numeric field types (the numeric field types page).
INTEGER_TYPE_MAX = {'byte': 127, 'short': 32767, 'integer': 2**31 - 1, 'long': 2**63 - 1}
MOST_ITEMS_PER_IMAGE = 500


class _PutMappingRecorder:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.indices = self

    async def put_mapping(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        return {'acknowledged': True}


def _holds_rank(field_type: str, rank: int) -> bool:
    return rank <= INTEGER_TYPE_MAX[field_type]


def test_the_items_body_maps_the_rank_as_short() -> None:
    assert _items_body()['mappings']['properties']['crop_rank_in_image'] == {'type': 'short'}


@pytest.mark.parametrize('rank', [127, 128, MOST_ITEMS_PER_IMAGE])
def test_the_items_body_accepts_every_rank_the_api_serves(rank: int) -> None:
    field_type = _items_body()['mappings']['properties']['crop_rank_in_image']['type']
    assert _holds_rank(field_type, rank)


def test_the_quality_migration_puts_the_same_type_as_the_body() -> None:
    client = _PutMappingRecorder()
    asyncio.run(ensure_items_quality_fields(client))  # type: ignore[arg-type]
    put = client.bodies[0]['properties']['crop_rank_in_image']
    assert put == _items_body()['mappings']['properties']['crop_rank_in_image']


def test_a_type_conflict_log_names_the_field_and_the_way_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opensearchpy.exceptions import RequestError

    from src.clients.curation_opensearch import mapping_put

    class _Conflict:
        indices: Any

        def __init__(self) -> None:
            self.indices = self

        async def put_mapping(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
            raise RequestError(
                400, 'illegal_argument_exception', 'cannot be changed from type [byte] to [short]'
            )

    logged: list[tuple[str, dict[str, Any]]] = []

    class _Log:
        def info(self, event: str, **kw: Any) -> None:
            logged.append((event, kw))

        error = info

    monkeypatch.setattr(mapping_put, 'logger', _Log())
    asyncio.run(
        mapping_put.put_properties(_Conflict(), 'idx', {'crop_rank_in_image': {'type': 'short'}})  # type: ignore[arg-type]
    )
    ((event, kw),) = logged
    assert event == 'curation_mapping_migration_failed'
    assert kw['fields'] == ['crop_rank_in_image']
    assert 're-ingest' in kw['hint']
