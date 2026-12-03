"""A print document of the library world, so every ``{L}/prints`` route of the sweep answers a real row.

The document is a contact sheet of the world's second and third photos, laid out by the real layout
(``layout_job.lay_out``, the arithmetic of ``src/domain``) and stored as a draft at revision 0, with the two
photos as its members and one finished PDF output whose file is in the store. Its source names a fourth photo
that is not on the page, so the candidates of a slot are not empty. The photos are not the world's first one
(the trash route takes it) nor the stack's pick, and are marked processed so the print rule lets them be
printed.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import psycopg

from curation.cross_project_leak._library_memory_rows import _analyser, _processed
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import bind_project
from src.config.storage import storage_root_paths
from src.db.session import async_session_factory
from src.domain.storage_keys import store_kind_key
from src.schemas.curation.library_prints import ContactSheetOptions, PrintSource
from src.services.library.prints import layout_job
from src.services.projects.registry import get_project_registry


PRINT_TITLE = 'Sweep print'
PRINT_FILE = 'sweep-print.pdf'
PRINT_BYTES = b'%PDF-1.4 sweep'
ON_PAGE = (1, 2)
"""The positions in the world's photos of the two the document prints; the source also holds the third after them."""
SPARE = 3
PROFILE = 'office'
PAGE_SIZE = 'a4_portrait'


def _source(image_ids: list[str]) -> PrintSource:
    return PrintSource.model_validate({'selection': {'image_ids': image_ids}})


async def _laid(project: uuid.UUID, slug: str, image_ids: list[str]) -> layout_job.Laid:
    record = get_project_registry().get(slug)
    assert record is not None
    with bind_project(record):
        async with async_session_factory()() as session:
            return await layout_job.lay_out(
                session,
                project,
                kind='contact_sheet',
                source=_source([image_ids[i] for i in ON_PAGE]),
                options=ContactSheetOptions(kind='contact_sheet'),
                profile_id=PROFILE,
                page_size_id=PAGE_SIZE,
                title=PRINT_TITLE,
            )


def seed_print_world(
    conninfo: str, project: uuid.UUID, slug: str, keys: list[int], image_ids: list[str]
) -> dict[str, str]:
    """Write the document with its members and output; the wire id of the document and the ids of the
    first page and its first photo place (what the candidates route asks for)."""
    printable = [keys[i] for i in (*ON_PAGE, SPARE)]
    with psycopg.connect(conninfo, autocommit=True) as conn:
        _processed(conn, project, printable, _analyser(conn))
    laid = asyncio.run(_laid(project, slug, image_ids))
    page = laid.layout['pages'][0]
    with psycopg.connect(conninfo, autocommit=True) as conn:
        (project_key,) = conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (project,)
        ).fetchone()  # type: ignore[misc]
    store_key = store_kind_key(str(project_key), 'exports', 'prints', PRINT_FILE)
    build_rooted_store(storage_root_paths()).write_atomic(store_key, PRINT_BYTES)
    source = _source([image_ids[i] for i in (*ON_PAGE, SPARE)])
    with psycopg.connect(conninfo, autocommit=True) as conn:
        key, print_id = conn.execute(
            'INSERT INTO print_documents (project_id, kind, title, source_kind, source_body, profile_id, '
            'page_size_id, options, layout, revision, state, n_photos) VALUES (%s, %s, %s, %s, %s, %s, %s, '
            "%s, %s, 0, 'draft', %s) RETURNING print_key, print_id",
            (
                project, 'contact_sheet', laid.title, 'selection', source.model_dump_json(exclude_none=True),
                PROFILE, PAGE_SIZE, ContactSheetOptions(kind='contact_sheet').model_dump_json(),
                json.dumps(laid.layout), len(laid.photo_keys),
            ),
        ).fetchone()  # type: ignore[misc]  # fmt: skip
        conn.execute(
            'INSERT INTO print_members (print_key, photo_key, project_id) '
            'SELECT %s, k, %s FROM unnest(%s::bigint[]) AS k',
            (key, project, list(laid.photo_keys)),
        )
        conn.execute(
            'INSERT INTO print_outputs (project_id, print_key, layout_revision, media, status, '
            'output_key_store, size_bytes, page_count, report) '
            "VALUES (%s, %s, 0, 'pdf', 'done', %s, %s, 1, %s)",
            (project, key, store_key, len(PRINT_BYTES), json.dumps({'warnings': []})),
        )
    slot: Any = page['slots'][0]
    return {
        'print_id': str(print_id),
        'print_page_id': str(page['page_id']),
        'print_slot_id': str(slot['slot_id']),
    }
