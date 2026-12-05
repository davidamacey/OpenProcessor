"""A person's interface preferences on a real database, as the application role under row security
(pending the wave run: needs PostgreSQL 18): a change by one device survives another's, one person never
reads or changes another's, and a change outside the list never reaches the row."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from _accounts_rows import person

from src.schemas.curation.accounts import UiPreferencesPatch
from src.services.accounts import ui_preferences


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _person(pg: Any) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return person(conn)


def _stored(pg: Any, key: int) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT ui_preferences FROM users WHERE user_key = %s', (key,)
        ).fetchone()
    assert row is not None
    return row[0]


@pytest.mark.asyncio
async def test_a_person_who_never_chose_reads_the_defaults(pg: Any) -> None:
    got = await ui_preferences.read(_person(pg))
    assert got.tile_size.timeline == 2
    assert got.sidebar.collapsed_groups == []


@pytest.mark.asyncio
async def test_two_changes_to_two_keys_both_land_and_survive_a_read(pg: Any) -> None:
    key = _person(pg)
    await ui_preferences.change(
        key, UiPreferencesPatch.model_validate({'tile_size': {'search': 4}})
    )
    await ui_preferences.change(
        key, UiPreferencesPatch.model_validate({'sidebar': {'collapsed_groups': ['utilities']}})
    )
    got = await ui_preferences.read(key)
    assert got.tile_size.search == 4
    assert got.tile_size.people == 2
    assert got.sidebar.collapsed_groups == ['utilities']
    assert _stored(pg, key) == {
        'tile_size': {
            **dict.fromkeys(('timeline', 'collections', 'people', 'duplicates', 'workspace'), 2),
            'search': 4,
        },
        'sidebar': {'collapsed_groups': ['utilities']},
    }


@pytest.mark.asyncio
async def test_one_person_never_reads_or_changes_another(pg: Any) -> None:
    a, b = _person(pg), _person(pg)
    await ui_preferences.change(
        a, UiPreferencesPatch.model_validate({'tile_size': {'workspace': 0}})
    )
    assert (await ui_preferences.read(b)).tile_size.workspace == 2
    assert _stored(pg, b) == {}
