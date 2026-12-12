"""The photo viewer serves the uploaded file name, a capture-date name, never a hash (database tier, pending the
wave run).

The offline rules are ``tests/library/test_file_names.py``; this reads the served ``file_name`` of
``read_photo_detail`` for a phone photo whose ``source_identifier`` is the local-reference hash.
"""

from __future__ import annotations

import re
from typing import Any

import pytest


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

HASH = 'cd' * 32


def test_a_phone_photo_is_served_under_its_uploaded_name_else_a_date_name_never_a_hash(
    pg: Any,
) -> None:
    import asyncio

    import psycopg
    from db._library_gf_seed import library_photos, library_project

    from src.db.session import async_session_factory, project_tx
    from src.services.library.photo_detail import read_photo_detail

    project = library_project(pg, 'file-name')

    async def scenario() -> list[str]:
        named, unnamed = await library_photos(project, 2)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE photos SET source_identifier = %s, source = %s, '
                'client_metadata = \'{"file_name": "IMG_1234.HEIC"}\'::jsonb WHERE photo_key = %s',
                (HASH, 'phone', named),
            )
            conn.execute(
                'UPDATE photos SET source_identifier = %s, source = %s WHERE photo_key = %s',
                (HASH[::-1], 'phone', unnamed),
            )
            conn.execute(
                "UPDATE photo_state SET taken_local = '2026-12-06 13:15:42' WHERE photo_key = %s",
                (unnamed,),
            )
        served: list[str] = []
        for key in (named, unnamed):
            async with async_session_factory()() as session, project_tx(session, project):
                detail = await read_photo_detail(session, project, 'store', key)
            assert detail is not None
            served.append(detail.file_name)
        return served

    named, unnamed = asyncio.run(scenario())
    assert named == 'IMG_1234.HEIC'
    assert unnamed == 'Photo 2026-12-06 13.15'
    assert re.fullmatch(r'[0-9a-f]{64}', unnamed) is None
