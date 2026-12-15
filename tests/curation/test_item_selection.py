"""``ItemSelection``: ids or a filter, capped by the largest boxes or a seeded sample."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from src.db.repos.selection_reads import parse_crop_ids
from src.services.curation.item_selection import ItemSelection, resolve_selection
from tests._fake_args import fake_session


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'crop_ids': ['a'], 'filter': {}},
        {'crop_ids': ['a'], 'limit': 3},
        {'filter': {'class_names': ['car']}, 'sample': 'random'},
        {'filter': {}},
        {'filter': {'bogus': 1}},
    ],
)
def test_malformed_selections_are_refused(body: dict) -> None:
    with pytest.raises(ValidationError):
        ItemSelection(**body)


@pytest.mark.asyncio
async def test_explicit_ids_are_deduplicated_and_keep_order() -> None:
    sel = ItemSelection(crop_ids=['b', 'a', 'b'])
    assert await resolve_selection(fake_session(object()), uuid.uuid4(), sel) == ['b', 'a']


def test_only_uuids_name_an_item_and_repeats_collapse() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    assert parse_crop_ids([b.hex, 'not-an-id', str(a), a.hex, b.hex]) == [b, a]
