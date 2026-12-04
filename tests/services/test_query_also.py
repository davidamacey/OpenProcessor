"""``ListSpec.also``: the conjuncts of another rule (the share rule) the one query builder appends (chapter 15, L-SV).

The offline tests read the built list; the database test (``-m db``, pending the wave run) pages a seeded
library through it. Every existing caller sets no ``also`` and gets the list it always got.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.library_filter import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import SHOWN
from src.services.library import query
from src.services.library.query import Also


SCOPE = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
RULE = Also(("s.media_kind = 'photo'", 's.photo_key <> :xe1'), {'xe1': 7})


def _spec(also: Also | None = None, order: str = 'taken') -> query.ListSpec:
    return query.ListSpec(LibraryFilterSpec(), order, also=also)


def test_a_list_with_no_also_is_the_list_it_always_was() -> None:
    plain = query.build(SCOPE, query.ListSpec(LibraryFilterSpec()))
    assert plain == query.build(SCOPE, _spec(None))
    assert 'xe1' not in plain.params


def test_the_conjuncts_of_also_are_appended_after_the_views_and_their_values_are_bound() -> None:
    plain = query.build(SCOPE, _spec())
    built = query.build(SCOPE, _spec(RULE))
    assert built.where == (*plain.where, *RULE.where)
    assert built.params == {**plain.params, 'xe1': 7}
    assert (built.sort, built.segments, built.joins) == (plain.sort, plain.segments, plain.joins)


def test_a_value_name_the_list_already_binds_is_refused_not_overwritten() -> None:
    first = next(iter(query.build(SCOPE, _spec()).params), None)
    clash = Also(('TRUE',), {first: 1} if first else {'flt1': 1})
    with pytest.raises(ValueError, match='already bound'):
        query.build(SCOPE, query.ListSpec(LibraryFilterSpec(favourite=True), also=clash))


def test_a_list_with_also_is_never_counted_from_the_summary() -> None:
    assert query.summary_vis_of(SCOPE, _spec()) == (SHOWN,)
    assert query.summary_vis_of(SCOPE, _spec(RULE)) is None
    assert query.hidden_of(SCOPE, _spec(RULE)) is None


# --- against a database ------------------------------------------------------------------------------


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    import sys
    from pathlib import Path

    for directory in ('library', 'db'):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / directory))
    from _exclusion_worlds import make_world

    return make_world(pg)


async def _walk(world: dict[str, Any], spec: query.ListSpec, limit: int) -> list[int]:
    from src.db.session import async_session_factory, project_tx

    keys: list[int] = []
    cursor = None
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await query.library_scope(session, world['project'])
        while True:
            page = await query.page_keys(session, scope, spec, cursor=cursor, limit=limit)
            keys.extend(page.photo_keys)
            if page.next_cursor is None:
                return keys
            cursor = page.next_cursor


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_list_with_also_holds_exactly_the_photos_that_pass_the_conjuncts_across_pages(
    world: dict[str, Any],
) -> None:
    everything = await _walk(world, _spec(), 3)
    assert sorted(everything) == sorted(world['keys'])
    left_out = world['keys'][2]
    also = Also(('s.photo_key <> :xe1',), {'xe1': left_out})
    got = await _walk(world, _spec(also), 3)
    assert got == [k for k in everything if k != left_out]  # same order, three to a page
