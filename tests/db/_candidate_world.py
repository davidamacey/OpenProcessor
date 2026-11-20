"""Eight items for the training-cohort tests: what each of the five modes selects is known.

Item ``k0..k7`` (ascending keys): ``k0`` a blind spot; ``k1`` verified with a rejected low box and an
accepted segmenter box (class 1, the others class 2); ``k2`` a low-confidence hit; ``k3`` a
high-confidence hit; ``k4`` both hits; ``k5`` a human region over a chain; ``k6`` a kept false
positive; ``k7`` in the frozen holdout, otherwise a blind spot and a human correction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from _item_read_support import new_project, seed_items
from _storage_seed import analyser

from src.config import DetectionProfile


if TYPE_CHECKING:
    import uuid

PROFILE = DetectionProfile(
    name='primary',
    detector_model='det',
    detector_version='1',
    assigns_class=True,
    input_size=640,
    confidence_floor=0.25,
)
SEG = PROFILE.segmenter_name

# Per item: (verified, chain, region_label_source, holdout, boxes of (id, state, detector, score)).
ITEMS: list[tuple[bool | None, list[str], str | None, bool, list[tuple[str, str, str, float]]]] = [
    (True, ['det:miss', f'{SEG}:hit'], None, False,
     [('b1', 'accepted', SEG, 0.9), ('b2', 'accepted', 'other', 0.9)]),
    (True, ['det:hit'], None, False,
     [('b1', 'rejected', 'det', 0.3), ('b2', 'accepted', SEG, 0.9)]),
    (True, ['det:hit'], None, False, [('b1', 'accepted', 'det', 0.4)]),
    (True, ['det:hit'], None, False, [('b1', 'accepted', 'det', 0.9)]),
    (None, ['det:hit', f'{SEG}:hit'], None, False, [('b1', 'accepted', 'det', 0.9)]),
    (None, ['det:hit'], 'human', False, [('b1', 'accepted', 'det', 0.9)]),
    (None, [], None, False,
     [('b1', 'false_positive', 'det', 0.3), ('b2', 'accepted', 'det', 0.9)]),
    (True, ['det:miss', f'{SEG}:hit'], 'human', True, [('b1', 'accepted', SEG, 0.9)]),
]  # fmt: skip


def build_world(pg_env: Any) -> tuple[Any, uuid.UUID, list[int]]:
    """``(server, project, item keys ascending)`` for :data:`ITEMS`."""
    import psycopg

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(ITEMS))
        det = analyser(conn)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, (verified, chain, source, holdout, boxes) in zip(keys, ITEMS, strict=True):
            conn.execute(
                'UPDATE item_state SET holdout = %s, region_label_source = %s, class_id = %s '
                'WHERE item_key = %s',
                (holdout, source, 1 if key == keys[1] else 2, key),
            )
            conn.execute(
                'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, '
                'verified, detector_chain) VALUES (%s, %s, %s, %s, %s, %s)',
                (key, project, det, 'detected', verified, chain),
            )
            for ordinal, (box_id, state, detector, score) in enumerate(boxes):
                conn.execute(
                    'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, '
                    'detector, ordinal) VALUES (%s, %s, %s, %s::real[], %s, %s, %s, %s)',
                    (project, key, box_id, [0.1, 0.1, 0.2, 0.3], state, score, detector, ordinal),
                )
        conn.execute('ANALYZE box_state')
    return pg_env, project, keys
