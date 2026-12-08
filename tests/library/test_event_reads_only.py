"""The notable-only conjunct of the events list statements (the plans run in the wave)."""

from __future__ import annotations

import uuid

from src.db.repos import library_event_reads as reads
from src.schemas.curation.library_create import EventsQuery


def test_the_list_is_narrowed_to_the_given_keys_only_when_they_are_given() -> None:
    assert 'ev_only' not in reads._list_where(['s.x'], kind=None, after=None, only=None)
    assert 'd.entity_key = ANY(:ev_only)' in reads._list_where(
        ['s.x'], kind=None, after=None, only=[3, 1]
    )


def test_the_keys_are_bound_sorted_and_once() -> None:
    bound = reads._list_params(uuid.uuid4(), {}, None, None, [3, 1, 3])
    assert bound['ev_only'] == [1, 3]
    assert 'ev_only' not in reads._list_params(uuid.uuid4(), {}, None, None, None)


def test_the_events_query_asks_for_the_notable_ones_by_default() -> None:
    assert EventsQuery().notable is True
    assert EventsQuery(notable=False).notable is False
