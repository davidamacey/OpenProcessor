"""The running half of the library world: a rule, the phones, a finished zip and a look-up, a finding of the
health check and a photo in the locked folder, so every route of those groups answers a real row of the library.

- a rule (an enabled automation that sets a favourite), written by the service that saves one;
- two phones registered with the key of ``_library_actors.PHONE_KEY_ID``: the first is the one the routes of
  ``/phone/devices/{device_id}`` report and forget, the second the one the feed, the acknowledgements and the backup
  checks name (the forget runs before the acknowledgement's delete, so they cannot share one);
- a zip export: a finished ``library_zip`` job and its file under the project's key in the store;
- a finished look-up of the second photo;
- an open finding of the health check;
- the world's seventh photo in the locked folder (the move out takes it) and its eighth beside it (the move in
  takes that one).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from curation.cross_project_leak._library_actors import PHONE_KEY_ID
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import bind_project
from src.config.storage import storage_root_paths
from src.db.session import async_session_factory
from src.domain.storage_keys import store_kind_key
from src.schemas.curation.library_tidy import Automation
from src.services.library import automations, health_report
from src.services.projects.registry import get_project_registry


RULE_TITLE = 'Sweep rule'
ZIP_BYTES = b'PK\x05\x06' + b'\x00' * 18
LOOKUP_ANSWER = 'a beach at sunset'
ACTION = {'kind': 'set_favourite'}
FILTER = {'match': 'all', 'rules': [{'field': 'archived', 'op': 'is', 'value': False}]}


def rule_body(title: str = RULE_TITLE) -> dict[str, Any]:
    """The wire body of the world's rule (also what the sweep saves and previews)."""
    return {
        'title': title,
        'enabled': True,
        'trigger': {'kind': 'ingested'},
        'filter': FILTER,
        'actions': [ACTION],
    }


async def _put_rule(project: uuid.UUID, slug: str) -> str:
    record = get_project_registry().get(slug)
    assert record is not None
    rule_id = str(uuid.uuid4())
    with bind_project(record):
        async with async_session_factory()() as session:
            await automations.put_automation(
                session, project, rule_id, Automation.model_validate(rule_body())
            )
    return rule_id


def _device(conn: Any, project: uuid.UUID, name: str) -> str:
    (device_id,) = conn.execute(
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, gen_random_uuid(), %s, %s, 'ios', '18.2', '1.0.0') RETURNING device_id",
        (project, PHONE_KEY_ID, name),
    ).fetchone()
    return str(device_id)


def _job(
    conn: Any, project: uuid.UUID, kind: str, params: dict[str, Any], result: dict[str, Any]
) -> str:
    (job_id,) = conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, params, result, '
        "started_at, finished_at) VALUES (%s, %s, 'library', 'completed', interval '1 hour', 'sweep', %s, %s, "
        'now(), now()) RETURNING id',
        (project, kind, json.dumps(params), json.dumps(result)),
    ).fetchone()
    return str(job_id)


def _zip(conn: Any, project: uuid.UUID) -> str:
    """A finished zip job and its file: the job's id is the export id, the file lies under the project's key."""
    (project_key,) = conn.execute(
        'SELECT lock_key FROM projects WHERE id = %s', (project,)
    ).fetchone()
    export_id = uuid.uuid4()
    key = store_kind_key(str(project_key), 'exports', 'library_zip', f'{export_id}.zip')
    build_rooted_store(storage_root_paths()).write_atomic(key, ZIP_BYTES)
    conn.execute(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by, params, result, '
        "started_at, finished_at) VALUES (%s, %s, 'library_zip', 'library', 'completed', interval '1 hour', "
        "'sweep', %s, %s, now(), now())",
        (
            export_id,
            project,
            json.dumps({'n_photos': 1, 'location': 'drop', 'sidecars': False}),
            json.dumps({'key': key, 'size_bytes': len(ZIP_BYTES)}),
        ),
    )
    return str(export_id)


def _failed_job(conn: Any, project: uuid.UUID) -> str:
    """A failed job of the ``library`` queue, which the clear of that queue's failed jobs removes."""
    (job_id,) = conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, params, '
        "started_at, finished_at) VALUES (%s, 'library_zip', 'library', 'failed', interval '1 hour', 'sweep', "
        "'{}', now() - interval '2 minutes', now() - interval '1 minute') RETURNING id",
        (project,),
    ).fetchone()
    return str(job_id)


def _finding(conn: Any, project: uuid.UUID) -> str:
    (key,) = conn.execute(
        'INSERT INTO library_health_findings (project_id, kind, path, detail) '
        "VALUES (%s, 'unknown_file', 'source/sweep/unknown.jpg', '{}') RETURNING finding_key",
        (project,),
    ).fetchone()
    return health_report.finding_id(int(key))


def seed_running_world(
    conninfo_conn: Any, project: uuid.UUID, slug: str, keys: list[int], image_ids: list[str]
) -> dict[str, str]:
    """The rows above, written on a superuser connection; the wire ids the sweep's requests name."""
    rule_id = asyncio.run(_put_rule(project, slug))
    conn = conninfo_conn
    # the person the sweep acts as holds a PIN and is active: a forgotten phone's key is ended and a PIN read
    # both open a transaction as that person
    conn.execute(
        "UPDATE users SET pin_hash = %s, state = 'active' WHERE user_key = 1", ('sweep-pin',)
    )
    conn.execute(
        'UPDATE photo_state SET locked = true, hidden = true, locked_at = now() WHERE photo_key = %s',
        (keys[6],),
    )
    return {
        'rule_id': rule_id,
        'device_id': _device(conn, project, 'Sweep phone'),
        'sync_device_id': _device(conn, project, 'Sweep phone, second'),
        'export_id': _zip(conn, project),
        'lookup_job_id': _job(
            conn,
            project,
            'library_lookup',
            {'image_id': image_ids[1]},
            {'answer': LOOKUP_ANSWER, 'model_label': 'sweep model'},
        ),
        'ask_job_id': _job(
            conn, project, 'library_search_ask', {'question': 'sweep'}, {'state': 'off'}
        ),
        'finding_id': _finding(conn, project),
        'failed_job_id': _failed_job(conn, project),
        'locked_image_id': image_ids[6],
        'move_in_image_id': image_ids[7],
    }
