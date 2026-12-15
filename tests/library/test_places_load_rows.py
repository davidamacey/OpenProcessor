"""The rows the place loader reads are the rows the repository writes (no database).

A live ``places install`` once crashed in ``replace_aliases``: the loader built three-field alias rows and the
repository read four. The repository took ``Sequence[Sequence[Any]]``, so nothing but a load could tell. Here the
loader's read step runs on small GeoNames-shaped files and each list it returns goes to the repository function that
writes it, through a session that records the lists bound to the statement.
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from typing import TYPE_CHECKING, Any

from src.db.repos import library_places as repo
from src.domain.place_rows import AliasRow, GeoRow, ShapeRow
from src.services.library import places_load
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from pathlib import Path

PORTUGAL = 2264397
FARO = 2268337


class RecordingSession:
    """A session that keeps the values bound to each statement and runs none."""

    def __init__(self) -> None:
        self.bound: list[dict[str, Any]] = []

    async def execute(self, _statement: object, params: dict[str, Any] | None = None) -> None:
        if params is not None:
            self.bound.append(params)


def _zip(member: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr(member, text)
    return buffer.getvalue()


def _fields(**at: str) -> list[str]:
    fields = [''] * 19
    fields[:19] = ['1', 'Faro', 'Faro', '', '37.0', '-7.9', 'P', 'PPLA', 'PT', '', '09', '', '', '']
    fields += ['60000', '', '', 'Europe/Lisbon', '2024-01-01']
    for index, value in at.items():
        fields[int(index)] = value
    return fields[:19]


def _data_set(directory: Path) -> Path:
    """A GeoNames download in miniature: one town, one region with an alternate name, one country ring, and a
    curated file with one name GeoNames lacks."""
    (directory / 'manifest.json').write_text(json.dumps({'dataset_version': 'v1'}), 'utf-8')
    (directory / 'cities500.zip').write_bytes(_zip('cities500.txt', '\t'.join(_fields()) + '\n'))
    (directory / 'admin1CodesASCII.txt').write_text(f'PT.09\tFaro\tFaro\t{FARO}\n', 'utf-8')
    (directory / 'admin2Codes.txt').write_text('', 'utf-8')
    country = [''] * 17
    country[0], country[16] = 'PT', str(PORTUGAL)
    (directory / 'countryInfo.txt').write_text('\t'.join(country) + '\n', 'utf-8')
    ring = [[-9, 37], [-7, 37], [-7, 39], [-9, 39], [-9, 37]]
    shape = json.dumps({'type': 'Polygon', 'coordinates': [ring]})
    shapes = f'geoNameId\tgeoJSON\n{PORTUGAL}\t{shape}\n'
    (directory / 'shapes_all_low.zip').write_bytes(_zip('shapes_all_low.txt', shapes))
    alternate = '\t'.join(['9', str(FARO), '', 'Distrito de Faro', '', '', '', '', '', ''])
    (directory / 'alternateNamesV2.zip').write_bytes(_zip('alternateNamesV2.txt', alternate + '\n'))
    entry = {'country': 'PT', 'admin1': '09', 'name': 'Algarve', 'note': 'a test name'}
    curated = directory / 'curated.json'
    curated.write_text(json.dumps({'aliases': [entry]}), 'utf-8')
    return curated


def test_the_alias_rows_the_loader_reads_are_the_four_fields_the_repository_binds(
    tmp_path: Path,
) -> None:
    _version, _towns, _shapes, aliases = places_load._read(tmp_path, _data_set(tmp_path))
    assert aliases == [
        AliasRow('PT', '09', 'Algarve', 'curated'),
        AliasRow('PT', '09', 'Distrito de Faro', 'geonames'),
    ]
    session = RecordingSession()
    asyncio.run(repo.replace_aliases(fake_session(session), aliases))  # the session is a recorder
    assert session.bound == [
        {
            'countries': ['PT', 'PT'],
            'admin1': ['09', '09'],
            'names': ['Algarve', 'Distrito de Faro'],
            'sources': ['curated', 'geonames'],
        }
    ]


def test_the_town_and_shape_rows_the_loader_reads_are_the_columns_the_repository_binds(
    tmp_path: Path,
) -> None:
    _version, towns, shapes, _aliases = places_load._read(tmp_path, _data_set(tmp_path))
    assert [type(t) for t in towns] == [GeoRow]
    assert [type(s) for s in shapes] == [ShapeRow]
    session = RecordingSession()
    asyncio.run(repo.upsert_geo_places(fake_session(session), towns))  # the session is a recorder
    asyncio.run(repo.replace_country_shapes(fake_session(session), shapes))  # as above
    towns_bound, shapes_bound = session.bound
    assert towns_bound['names'] == ['Faro']
    assert towns_bound['admin1_names'] == ['Faro']
    assert towns_bound['versions'] == [towns[0].version]
    assert shapes_bound['ids'] == [PORTUGAL]
    assert shapes_bound['codes'] == ['PT']
    assert shapes_bound['versions'] == [towns[0].version]


def test_the_town_upsert_writes_a_row_only_when_a_column_differs() -> None:
    """A reload of the same data set must not rewrite 227k unchanged towns (1.36M updates and 826 MB of
    WAL over two days, audit 2026-12-05): the ``DO UPDATE`` carries a ``WHERE ... IS DISTINCT FROM`` over
    every column it sets, so a row that is already equal is neither updated nor logged."""
    import re

    from src.db.models.library import GeoPlace

    sql = re.sub(r'\s+', ' ', repo._UPSERT_GEO.text)
    set_part, _, guard = sql.partition(' WHERE ')
    assert guard, 'the DO UPDATE has no WHERE guard'
    columns = [c.name for c in GeoPlace.__table__.columns if c.name != 'geonames_id']
    assert sorted(re.findall(r'(\w+) = excluded\.\1', set_part)) == sorted(columns)
    match = re.fullmatch(r'\(([^)]*)\) IS DISTINCT FROM \(([^)]*)\)', guard.strip())
    assert match, guard
    assert sorted(
        c.strip().removeprefix('geo_places.') for c in match.group(1).split(',')
    ) == sorted(columns)
    assert sorted(c.strip().removeprefix('excluded.') for c in match.group(2).split(',')) == sorted(
        columns
    )
