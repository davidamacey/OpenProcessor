"""A region typed by a name GeoNames lists as an alternate name is read as the region (database tier).

"Algarve" is not the GeoNames name of any first-level region, but the Faro district (``PT.09``) is what a person
means by it; the alias table (loaded by ``places install``) holds the name, and the understanding reads it through
the table's key like the region's own name. An alias that names two regions the library holds asks, as any
ambiguous name does.
"""

from __future__ import annotations

from typing import Any

import pytest
from _exclusion_worlds import _analyser, _sql

from src.db.session import async_session_factory
from src.domain.place_rows import AliasRow
from src.schemas.curation.library_understand import UnderstandQuery
from src.services.library import understand


def _region(world: dict[str, Any], photo: int, geonames_id: int, country: str, admin1: str) -> None:
    pg = world['pg']
    _sql(
        pg,
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, admin1_name, '
        "lat, lon, dataset_version) VALUES (%s, 'Tounn', 'Tounn', %s, %s, %s, 37.0, -8.0, 'test') "
        'ON CONFLICT (geonames_id) DO NOTHING',
        geonames_id, country, admin1, f'Region {country} {admin1}',
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, admin1) '
        'VALUES (%s, %s, %s, %s, %s, %s)',
        photo, world['project'], _analyser(pg, 'capture_parser'), geonames_id, country, admin1,
    )  # fmt: skip


def _alias(
    world: dict[str, Any], name: str, country: str, admin1: str, source: str = 'geonames'
) -> None:
    _sql(
        world['pg'],
        'INSERT INTO geo_place_aliases (key_name, country_code, admin1_code, name, source) '
        'VALUES (lower(%s), %s, %s, %s, %s) ON CONFLICT DO NOTHING',
        name, country, admin1, name, source,
    )  # fmt: skip


async def _chips(world: dict[str, Any], sentence: str) -> Any:
    from _memories_world import bound

    async with bound(world), async_session_factory()() as session:
        return await understand.understand(session, world['project'], UnderstandQuery(q=sentence))


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_name_no_region_is_called_gives_no_chip_until_the_alias_is_held(
    world: dict[str, Any],
) -> None:
    _region(world, world['keys'][0], 990_100_001, 'PT', '09')
    answer = await _chips(world, 'Algarve')
    assert [c.chip_id for c in answer.chips] == []
    _alias(world, 'Algarve', 'PT', '09', 'curated')
    answer = await _chips(world, 'Algarve')
    assert [(c.kind, c.chip_id, c.filter.place) for c in answer.chips] == [
        ('place', 'place:admin1:PT.09', ['admin1:PT.09'])
    ]
    assert [c.label for c in answer.chips] == ['Algarve (Region PT 09, Portugal)']


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_alias_of_a_region_the_library_does_not_hold_gives_no_chip(
    world: dict[str, Any],
) -> None:
    _region(world, world['keys'][0], 990_100_002, 'PT', '14')
    _alias(world, 'Algarve', 'PT', '09', 'curated')
    assert [c.chip_id for c in (await _chips(world, 'Algarve')).chips] == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_alias_of_two_held_regions_asks_as_any_ambiguous_name_does(
    world: dict[str, Any],
) -> None:
    _region(world, world['keys'][0], 990_100_003, 'PT', '09')
    _region(world, world['keys'][1], 990_100_004, 'ES', '07')
    _alias(world, 'Sunland', 'PT', '09')
    _alias(world, 'Sunland', 'ES', '07')
    answer = await _chips(world, 'Sunland')
    assert len(answer.chips) == 1
    chip = answer.chips[0]
    options = {chip.chip_id, *(a.chip_id for a in chip.alternatives)}
    assert options == {'place:admin1:PT.09', 'place:admin1:ES.07'}


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_loader_replaces_the_table_whole_and_builds_the_key_by_the_parsers_fold(
    world: dict[str, Any],
) -> None:
    from src.db.repos import library_places as repo

    async def load(rows: list[AliasRow]) -> None:
        async with async_session_factory()() as session, session.begin():
            await repo.replace_aliases(session, rows)

    await load(
        [
            AliasRow('PT', '09', 'Distrito de Faro', 'geonames'),
            AliasRow('FR', '75', 'Île-de-France', 'geonames'),
        ]
    )
    rows = _sql(
        world['pg'],
        'SELECT key_name, country_code, admin1_code, source FROM geo_place_aliases ORDER BY 1',
    )
    assert rows == [
        ('distrito de faro', 'PT', '09', 'geonames'),
        ('ile de france', 'FR', '75', 'geonames'),
    ]
    await load(
        [
            AliasRow('PT', '09', 'Algarve', 'curated'),
            AliasRow('PT', '09', 'ALGARVE', 'geonames'),
            AliasRow('PT', '09', '--', 'geonames'),
        ]
    )
    rows = _sql(world['pg'], 'SELECT key_name, source FROM geo_place_aliases ORDER BY 1')
    assert rows == [('algarve', 'curated')]
