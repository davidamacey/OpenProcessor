"""The edits of an OpenProcessor sidecar, imported into a library, against a real PostgreSQL (pending the
wave run).

The import writes ``import`` claims through the gallery act path; the fold serves them over the file's
values, a person's later edit beats them, and the sidecar of the library's own export is ignored.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from _metadata_world import Shot, state, world

from src.services.library.metadata import sidecar_import, text


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

FROM_ANOTHER_LIBRARY = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'


def _edits(origin: str) -> dict[str, Any]:
    return {
        'origin': origin,
        'taken_local': '2020-01-02T03:04:05',
        'offset_minutes': 120,
        'lat': 48.5,
        'lon': -122.25,
        'altitude_m': 12.5,
        'title': 'Sunset',
        'caption': 'Line one\nline two',
        'keywords': [],
    }


def test_the_imported_edits_are_the_served_values_over_the_file(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import', [Shot()])
        done = await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        )
        return w, done

    w, done = asyncio.run(scenario())
    assert (done.imported, done.own_export) == (1, 0)
    row = state(pg, w.keys[0])
    assert row['taken_local'] == dt.datetime.fromisoformat('2020-01-02T03:04:05')
    assert row['taken_utc'] == dt.datetime.fromisoformat('2020-01-02T01:04:05')
    assert (row['lat'], row['lon']) == (48.5, -122.25)
    assert (row['title'], row['caption']) == ('Sunset', 'Line one\nline two')


def test_a_person_edit_made_later_beats_the_import(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-human', [Shot()])
        await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        )
        await text.edit_text(w.project, w.keys, title='Mine')
        return w

    w = asyncio.run(scenario())
    assert state(pg, w.keys[0])['title'] == 'Mine'
    assert state(pg, w.keys[0])['caption'] == 'Line one\nline two'


def test_a_library_does_not_import_its_own_export(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-own', [Shot(title='file title')])
        done = await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(str(w.project))}
        )
        return w, done

    w, done = asyncio.run(scenario())
    assert (done.imported, done.own_export) == (0, 1)
    row = state(pg, w.keys[0])
    assert row['title'] == 'file title'
    assert row['taken_local'] == dt.datetime.fromisoformat('2019-06-14T18:22:05')
