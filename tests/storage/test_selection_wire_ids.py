"""The selection reads hand out wire ids (32 lowercase hex), the only spelling ``to_uuid`` takes back."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import selection_reads
from src.domain.wire_ids import to_uuid


pytestmark = pytest.mark.asyncio

CROP = uuid.UUID('12345678-1234-5678-1234-567812345678')


class _Session:
    async def execute(self, _statement: Any, _params: Any = None) -> list[SimpleNamespace]:
        return [SimpleNamespace(crop_id=CROP)]


def _where() -> FilterSql:
    return FilterSql(where='', params={})


@pytest.mark.parametrize('sample', [None, 'largest', 'random'])
async def test_a_selection_answers_wire_ids(sample: str | None) -> None:
    ids = await selection_reads.selection_crop_ids(
        cast('Any', _Session()), uuid.uuid4(), _where(), limit=10, sample=cast('Any', sample)
    )
    assert ids == [CROP.hex]
    assert [to_uuid(i) for i in ids] == [CROP]


async def test_the_proposal_queue_answers_wire_ids() -> None:
    ids = await selection_reads.proposal_crop_ids(
        cast('Any', _Session()), uuid.uuid4(), _where(), 'sidecar', limit=10
    )
    assert ids == [CROP.hex]
