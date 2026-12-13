"""The vehicle half of the library world: one car on a photo, with one plate read on it, so every route of the
plate groups (a vehicle by its plate text, the readings of a photo and their edits) answers a real row.

The rows are the ones the plate pass writes: an item with its detection (a car, a large box in the photo), a
machine box inside it with a text read by the line reader, folded by the one writer of the record
(``prepare_region_write`` and ``apply``), so ``box_state`` holds the plate text the vehicle routes group by. The
car is on the world's second photo (``member_image_id``): the sweep's trash routes take the first before the plate
routes run, and the plate edits write that photo's claims.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg

from src.db.repos.privacy_policies import put_policy
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.domain.privacy_display import PrivacyValues
from src.domain.wire_ids import to_wire
from src.services.record.apply import apply
from src.services.record.context import fold_context


READ_TEXT = 'SWEEP123'
VEHICLE_ID = READ_TEXT
CAR_BOX = '{0.1,0.1,0.9,0.9}'
READ_BOX = (0.4, 0.6, 0.6, 0.7)
DRAWN_BOX = [0.2, 0.2, 0.3, 0.25]
"""A plate a person draws: inside the car's box and clear of the machine plate."""
DIGEST = 'd' * 64


def _analyser(conn: Any, kind: str, name: str) -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        (kind, name, '1', DIGEST),
    )
    return conn.execute(
        'SELECT analyser_id FROM analysers WHERE kind = %s AND name = %s AND version = %s '
        'AND config_sha256 = %s',
        (kind, name, '1', DIGEST),
    ).fetchone()[0]


def _car(conn: Any, project: uuid.UUID, photo_key: int) -> tuple[int, uuid.UUID, int, int]:
    """``(item_key, crop_id, detector, reader)``: the car item and the analysers that found and read it."""
    detector = _analyser(conn, 'detector', 'sweep-cars')
    reader = _analyser(conn, 'text_reader', 'sweep-plates')
    crop = uuid.uuid4()
    item_key = conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) RETURNING item_key',
        (project, photo_key, crop),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
        'confidence) VALUES (%s, %s, %s, %s, %s::real[], %s, 0.9)',
        (project, photo_key, item_key, detector, CAR_BOX, 'car'),
    )
    return item_key, crop, detector, reader


async def _read_plate(project: uuid.UUID, item_key: int, detector: int, reader: int) -> None:
    texts = [{'reader': 'line_reader', 'analyser_id': reader, 'text': READ_TEXT, 'confidence': 0.9}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session,
            [RegionItemResult(item_key, detector, [NewBox(READ_BOX, 'accepted', texts=texts)])],
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


def turn_plate_text_off(project: uuid.UUID) -> None:
    """The library's plate reading goes from its default (on) to ``off``: the policy row the settings route writes."""

    async def put() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await put_policy(
                session,
                project,
                plate_mode='off',
                raw_retention_days=None,
                actions=PrivacyValues(),
                expected_revision=0,
                by='sweep',
            )

    asyncio.run(put())


def seed_vehicle_world(conninfo: str, project: uuid.UUID, photo_key: int) -> dict[str, str]:
    """A car with a read plate on the photo; the world's ``vehicle_id`` and ``vehicle_item`` (the car's wire id).

    The reading is made by the writer the plate pass uses and is checked to have folded into the plate text the
    vehicle routes group by, so a change of the fold fails here and not as a sweep that answers 404."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        item_key, crop, detector, reader = _car(conn, project, photo_key)
    asyncio.run(_read_plate(project, item_key, detector, reader))
    with psycopg.connect(conninfo, autocommit=True) as conn:
        folded = conn.execute(
            'SELECT text_fold FROM box_state WHERE item_key = %s AND box_id = %s', (item_key, 'b1')
        ).fetchone()
    assert folded == (VEHICLE_ID,), f'the plate did not fold to {VEHICLE_ID}: {folded}'
    return {'vehicle_id': VEHICLE_ID, 'vehicle_item': to_wire(crop)}


__all__ = ['DRAWN_BOX', 'READ_TEXT', 'seed_vehicle_world', 'turn_plate_text_off']
