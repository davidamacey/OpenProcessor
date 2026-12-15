"""The library world of the isolation sweep: one project of kind ``library`` beside the three workspaces.

A library route (``{L}`` = ``/curation/projects/{project}/library/...``) is swept against this
project; a workspace project answers it ``409 project_not_library``. The library holds photos with
their ``photo_state`` rows (written by the one writer, through ``insert_photos``), one album entity, the rule, phones,
zip, look-up, finding and locked photo of ``_library_running_rows.py``,
one smart album, one operation, one memory and one event (``_library_memory_rows.py``), a stack
(``_library_stack_rows.py``), one music track and one render of the memory (``_library_world_create.py``),
one print document with its output file (``_library_print_rows.py``), a car with a read plate on the second
photo (``_library_vehicle_rows.py``),
so every ``{L}`` path parameter names a real row of it. Route lanes
add only their rows to the sweep tables, never a second world.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from integration.ingest_fakes import jpeg_bytes

from curation.cross_project_leak._library_memory_rows import seed_memory_and_event
from curation.cross_project_leak._library_print_rows import seed_print_world
from curation.cross_project_leak._library_running_rows import seed_running_world
from curation.cross_project_leak._library_share_rows import seed_share_rows, sharing_witness
from curation.cross_project_leak._library_stack_rows import seed_library_stack
from curation.cross_project_leak._library_today_rows import (
    seed_calendar_album,
    seed_first_photo_before_june,
    seed_memories_profile,
    seed_processed_photo,
    seed_surfaced_today,
)
from curation.cross_project_leak._library_vehicle_rows import seed_vehicle_world
from curation.cross_project_leak._library_world_create import seed_create_rows
from curation.cross_project_leak._pg_rows import seed_flat_rows
from curation.cross_project_leak._route_bodies import route_params
from src.domain.wire_ids import to_wire
from tests._fake_args import one_row


LIBRARY_SLUG = 'shelf'
LIBRARY_PHOTOS = 8
EDITED_NAME = 'IMG_E0.jpg'


@dataclass(frozen=True)
class LibraryWorld:
    """The seeded library: its project id and the wire ids each ``{L}`` path parameter takes."""

    project: uuid.UUID
    image_ids: tuple[str, ...]
    album_id: str
    smart_album_id: str
    op_id: str
    keyword_id: str = ''
    memory_id: str = ''
    event_id: str = ''
    track_id: str = ''
    render_id: str = ''
    group_id: str = ''
    stack_revision: int = 0
    settings_revision: int = 0
    calendar_album_id: str = ''
    print_id: str = ''
    print_page_id: str = ''
    print_slot_id: str = ''
    rule_id: str = ''
    device_id: str = ''
    sync_device_id: str = ''
    export_id: str = ''
    lookup_job_id: str = ''
    ask_job_id: str = ''
    finding_id: str = ''
    failed_job_id: str = ''
    locked_image_id: str = ''
    move_in_image_id: str = ''
    partner_id: str = ''
    link_id: str = ''
    new_partner_user_id: str = ''
    owner_user_key: int = 0
    vehicle_id: str = ''
    vehicle_item: str = ''

    def params(self) -> dict[str, str]:
        """The path parameters of every ``{L}`` route, mapped once (``role`` names a file role), and the
        values a request names. ``member_image_id`` is the second photo: held by the memory and left
        alone by the routes that trash or take out the first. The third and fourth photos are the stack's
        (``stack_pick_image_id`` is the fourth), the last two are the ones a new stack joins. The fifth is
        processed and taken into the memory by hand. ``calendar_album_id`` is the album of a calendar entry:
        the routes of such an album read it as their ``smart_album_id``. A parameter the world holds no row for
        (a queue, a stage, an import source, a rule, a device, an export, a finding) takes the value the
        workspace sweep gives it (``route_params``): well formed, and a row nobody owns."""
        return {
            **route_params(LIBRARY_SLUG),
            'image_id': self.image_ids[0],
            'photo_id': self.image_ids[0],
            'member_image_id': self.image_ids[1],
            'stack_pick_image_id': self.image_ids[3],
            'new_stack_image_id': self.image_ids[4],
            'new_stack_other_image_id': self.image_ids[5],
            'stack_revision': str(self.stack_revision),
            'settings_revision': str(self.settings_revision),
            'group_id': self.group_id,
            'memory_id': self.memory_id,
            'event_id': self.event_id,
            'album_id': self.album_id,
            'smart_album_id': self.smart_album_id,
            'calendar_album_id': self.calendar_album_id,
            'op_id': self.op_id,
            'role': 'edited',
            'keyword_id': self.keyword_id,
            'track_id': self.track_id,
            'render_id': self.render_id,
            'print_id': self.print_id,
            'print_page_id': self.print_page_id,
            'print_slot_id': self.print_slot_id,
            'rule_id': self.rule_id,
            'device_id': self.device_id,
            'sync_device_id': self.sync_device_id,
            'export_id': self.export_id,
            'job_id': self.lookup_job_id,
            'ask_job_id': self.ask_job_id,
            'finding_id': self.finding_id,
            'locked_image_id': self.locked_image_id,
            'move_in_image_id': self.move_in_image_id,
            'partner_id': self.partner_id,
            'link_id': self.link_id,
            'new_partner_user_id': self.new_partner_user_id,
            'vehicle_id': self.vehicle_id,
            'vehicle_item': self.vehicle_item,
        }


async def _create_library() -> uuid.UUID:
    from src.services.projects.lifecycle import create_vector_tables
    from src.services.projects.records import new_project_for, record_from_row
    from src.services.projects.registry import get_project_registry
    from src.services.projects.store import create_with_default_spaces, run_repo

    row = await run_repo(
        'seed the library world',
        create_with_default_spaces,
        new_project_for(LIBRARY_SLUG, display_name='Shelf', status='active', kind='library'),
    )
    await create_vector_tables(record_from_row(row))
    await get_project_registry().refresh_strict()
    return uuid.UUID(str(row.id))


async def _photos(project: uuid.UUID) -> list[int]:
    import os

    from src.db.repos.photos import NewPhoto, insert_photos
    from src.db.session import async_session_factory, project_tx

    folder = Path(os.environ['OP_SOURCE_ROOT']) / LIBRARY_SLUG
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(LIBRARY_PHOTOS):
        (folder / f'{i}.jpg').write_bytes(jpeg_bytes(i))
    (folder / EDITED_NAME).write_bytes(jpeg_bytes(99))
    new = [
        NewPhoto(
            uuid.uuid4().hex, os.urandom(16), os.urandom(32),
            f'source/source_root/{LIBRARY_SLUG}/{i}.jpg', 10, 300, 200, 1, 'gpu', 'upload',
        )
        for i in range(LIBRARY_PHOTOS)
    ]  # fmt: skip
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await insert_photos(session, project, new)
    return sorted(stored.values())


def _rows(conninfo: str, project: uuid.UUID, keys: list[int]) -> dict[str, Any]:
    rule = {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    with psycopg.connect(conninfo, autocommit=True) as conn:
        seed_flat_rows(conn, project, LIBRARY_SLUG)
        image_ids = [
            to_wire(r[0])
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE photo_key = ANY(%s) ORDER BY photo_key', (keys,)
            )
        ]
        conn.execute(
            "UPDATE photo_state SET taken_local = TIMESTAMP '2019-06-14 18:22:05' + photo_key * "
            "interval '1 hour', lat = 38.7, lon = -9.1 WHERE photo_key = ANY(%s)",
            (keys[:-1],),
        )
        conn.execute(
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
            "SELECT photo_key, project_id, 'edited', %s, 1 FROM photos WHERE photo_key = %s",
            (f'source/source_root/{LIBRARY_SLUG}/{EDITED_NAME}', keys[0]),
        )
        album_key, album_id = one_row(
            conn.execute(
                "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') "
                'RETURNING entity_key, entity_id',
                (project,),
            )
        )
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, member_count, '
            "revision, updated_at) VALUES (%s, %s, 'album', 'shelf-album', 'active', 1, 1, now())",
            (album_key, project),
        )
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
            "VALUES (%s, %s, 'photo', %s, 'human')",
            (album_key, project, keys[0]),
        )
        (smart_album_id,) = one_row(
            conn.execute(
                'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, revision) '
                "VALUES (%s, 'shelf-smart', 'smart_album', %s, 1, 1) RETURNING smart_album_id",
                (project, json.dumps(rule)),
            )
        )
        # lane L-M2: a keyword the keyword routes act on
        keyword_key, keyword_id = one_row(
            conn.execute(
                "INSERT INTO entities (project_id, kind) VALUES (%s, 'keyword') "
                'RETURNING entity_key, entity_id',
                (project,),
            )
        )
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, path, state, '
            "member_count, revision, updated_at) VALUES (%s, %s, 'keyword', 'shelf-keyword', "
            "'shelf-keyword', 'shelf-keyword', 'active', 0, 1, now())",
            (keyword_key, project),
        )
        (op_id,) = one_row(
            conn.execute(
                'INSERT INTO label_operations (project_id, kind, status, params, created_by) '
                "VALUES (%s, 'trash', 'written', '{}', 'sweep') RETURNING id",
                (project,),
            )
        )
        memory_key, memory_id, event_id = seed_memory_and_event(conn, project)
        created = seed_create_rows(conn, project, LIBRARY_SLUG, memory_key)
        seed_surfaced_today(conn, project, memory_key)
        seed_processed_photo(conn, project, keys[4])
        seed_first_photo_before_june(conn, keys[4])
        calendar_album_id = seed_calendar_album(conn, project)
        running = seed_running_world(conn, project, LIBRARY_SLUG, keys, image_ids)
        group_id, stack_revision, settings_revision = seed_library_stack(conn, project, keys)
        shared = seed_share_rows(conn, project)
    vehicle = seed_vehicle_world(conninfo, project, keys[1])
    return {
        'image_ids': tuple(image_ids),
        'album_id': str(album_id),
        'smart_album_id': str(smart_album_id),
        'op_id': str(op_id),
        'keyword_id': str(keyword_id),
        'memory_id': memory_id,
        'event_id': event_id,
        'group_id': group_id,
        'stack_revision': stack_revision,
        'settings_revision': settings_revision,
        'calendar_album_id': calendar_album_id,
        **running,
        **created,
        **shared,
        **vehicle,
    }


def seed_library_world(conninfo: str) -> LibraryWorld:
    """Create the library project, register it and seed its rows (``conninfo``: the superuser's).

    Runs after the leak environment is built, so the three workspaces' seeders never see it."""
    project = asyncio.run(_create_library())
    keys = asyncio.run(_photos(project))
    asyncio.run(seed_memories_profile(project))
    rows = _rows(conninfo, project, keys)
    rows.update(seed_print_world(conninfo, project, LIBRARY_SLUG, keys, list(rows['image_ids'])))
    return LibraryWorld(project=project, **rows)


def library_rows(conninfo: str, project: uuid.UUID) -> tuple[int, ...]:
    """The library's witness of a write: its photos and the sum of their revisions, its entities and
    memberships, its smart albums and the sum of their revisions, its operations, claims, timelines, music tracks
    and renders, the hand decisions on calendar albums (each kind of decision on its own, since a pin turns into an add), the albums kept as add-only, the memories opened and the
    views of its photos, its print documents, their revisions, those waiting for a layout their outputs, and the partner shares and links (``sharing_witness``)."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        row = conn.execute(
            'SELECT (SELECT count(*) FROM photo_state WHERE project_id = %(p)s), '
            '(SELECT coalesce(sum(revision), 0) FROM photo_state WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM entity_state WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM membership_state WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM smart_albums WHERE project_id = %(p)s), '
            '(SELECT coalesce(sum(revision), 0) FROM smart_albums WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM label_operations WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM claims WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM memory_timelines WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM music_tracks WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM renders WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM smart_album_overrides WHERE project_id = %(p)s), '
            "(SELECT count(*) FROM smart_album_overrides WHERE project_id = %(p)s AND decision = 'added'), "
            "(SELECT count(*) FROM smart_album_overrides WHERE project_id = %(p)s AND decision = 'removed'), "
            "(SELECT count(*) FROM smart_albums WHERE project_id = %(p)s AND mode = 'add_only'), "
            '(SELECT count(*) FROM memory_surfaced WHERE project_id = %(p)s AND opened_at IS NOT NULL), '
            '(SELECT coalesce(sum(shown_count + opened_count), 0) FROM photo_exposure '
            'WHERE project_id = %(p)s), '
            '(SELECT count(*) FROM print_documents WHERE project_id = %(p)s), '
            '(SELECT coalesce(sum(revision), 0) FROM print_documents WHERE project_id = %(p)s), '
            "(SELECT count(*) FROM print_documents WHERE project_id = %(p)s AND state = 'laying_out'), "
            '(SELECT count(*) FROM print_outputs WHERE project_id = %(p)s)',
            {'p': project},
        ).fetchone()
        assert row is not None
        return (*(int(v) for v in row), *sharing_witness(conn, project))


__all__ = ['LIBRARY_SLUG', 'LibraryWorld', 'library_rows', 'seed_library_world']
