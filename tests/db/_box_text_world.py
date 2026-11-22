"""The six-item project of the box-row tests: items with the boxes of :data:`BOXES`, one plate
read twice, and the text copies of its fragment search.

Shared by ``test_region_row_pages`` (the boxes page) and ``test_crop_page_box_text`` (the crops
list), which read the same rows through different statements.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
from _item_read_support import new_project, seed_items

from src.config import DetectionProfile
from src.db.repos.text_search import put_box_text
from src.db.session import async_session_factory, project_tx
from src.domain.region_text import fold


PROFILE = DetectionProfile(
    name='primary',
    detector_model='det',
    detector_version='1',
    assigns_class=True,
    input_size=640,
    confidence_floor=0.25,
)
PLATE = 'ABC-1234'

# (box_id, state, detector, score, text) per item, in item order k1..k6.
BOXES: list[list[tuple[str, str, str, float, str | None]]] = [
    [('b1', 'accepted', 'det_a', 0.5, None), ('b2', 'accepted', 'det_b', 0.9, None)],
    [('b1', 'accepted', 'det_b', 0.2, None), ('b2', 'accepted', 'det_a', 0.9, PLATE)],
    [('b1', 'rejected', 'det_a', 0.4, None), ('b2', 'rejected', 'det_b', 0.4, None)],
    [('b1', 'false_positive', 'det_a', 0.3, None), ('b2', 'accepted', 'det_a', 0.6, 'XYZ-9876')],
    [('b1', 'accepted', 'det_a', 0.7, None), ('b2', 'rejected', 'det_a', 0.1, PLATE)],
    [('b1', 'accepted', 'det_a', 0.9, None)],
]


def seed_box_world(pg_env: Any) -> tuple[Any, uuid.UUID, list[int]]:
    """``(server, project, item keys ascending)``: six items with the boxes of :data:`BOXES`; the
    third item's status is ``verify_rejected``. The box texts are copied by :func:`copy_texts`."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(BOXES))
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, boxes in zip(keys, BOXES, strict=True):
            for ordinal, (box_id, state, detector, score, text) in enumerate(boxes):
                conn.execute(
                    'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, '
                    'detector, text, text_fold, ordinal) VALUES (%s, %s, %s, %s::real[], %s, %s, '
                    '%s, %s, %s, %s)',
                    (
                        project, key, box_id, [0.1, 0.1, 0.2, 0.3], state, score, detector, text,
                        fold(text, PROFILE.text_confusables) if text else None, ordinal,
                    ),
                )  # fmt: skip
        conn.execute(
            "UPDATE item_state SET region_status = 'verify_rejected' WHERE item_key = %s",
            (keys[2],),
        )
        conn.execute(
            "UPDATE item_state SET region_status = 'detected' WHERE item_key = %s", (keys[5],)
        )
        conn.execute('ANALYZE box_state')
    return pg_env, project, keys


async def copy_texts(project: uuid.UUID, keys: list[int]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_box_text(session, keys)
