"""The record rows (photos, items, item state, boxes, capture, counts) each project owns, so the
routes that read the record are reached with real rows and a foreign id names a row that exists.

Rows are written as the superuser past row-level security, in the shapes ``tests/db`` seeds.
Every wire id embeds the project slug through ``uuid5``, so it differs per project and is
greppable.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
from db._item_read_support import fill_item_summary

from curation.cross_project_leak._constants import (
    AUDIT_ITEM,
    CLASS_NAMES,
    EMBED_DIM,
    OPINION_ITEM,
    POOL_ITEMS,
    PROPOSAL_ITEM,
    RECORD_ITEMS,
    WRITE_ITEMS,
    crop_wire_id,
    image_id,
)


if TYPE_CHECKING:
    from pathlib import Path

BOX = '{0.1,0.1,0.5,0.5}'
#: Item number to (class id, class source, label source, validated); item 2 has no class.
ITEM_STATES: dict[int, tuple[int | None, str | None, str | None, bool]] = {
    1: (1, 'human', 'human', True),
    2: (None, None, None, False),
    3: (1, 'human', 'human', True),
    4: (1, 'vlm', 'vlm', False),
    **dict.fromkeys((*WRITE_ITEMS, *POOL_ITEMS), (None, None, None, False)),
}
#: Image number to the file the seed wrote under the source root (``_seeded_files._seed_files``).
IMAGE_FILES = {1: 'img-0001', 2: 'lab-0001'}
#: The photo of image 1 has a position (the map reads it).
LOCATION = (10.0, 20.0)
IMAGE_WIDTH, IMAGE_HEIGHT = 300, 200  # what ``jpeg_bytes`` makes


def _photo(conn: Any, project: uuid.UUID, slug: str, n: int, root: Path) -> int:
    name = f'{slug}-{IMAGE_FILES[n]}.jpg'
    data = (root / 'images' / slug / name).read_bytes()
    sha = hashlib.sha256(data).digest()
    row = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, '
        'size_bytes, width, height, frame, decode_route, source) '
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, 'gpu', 'camera') RETURNING photo_key",
        (
            project,
            uuid.UUID(hex=image_id(slug, n)),
            sha[:16],
            sha,
            f'source/source_root/{slug}/{name}',
            len(data),
            IMAGE_WIDTH,
            IMAGE_HEIGHT,
        ),
    ).fetchone()
    assert row is not None
    return row[0]


def _item(conn: Any, project: uuid.UUID, slug: str, photo_key: int, n: int) -> int:
    class_id, class_source, label_source, validated = ITEM_STATES[n]
    crop_id = uuid.UUID(hex=crop_wire_id(slug, n))
    row = conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) RETURNING item_key',
        (project, photo_key, crop_id),
    ).fetchone()
    assert row is not None
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, class_id, class_source, label_source, '
        'class_validated, region_revision, created_at, updated_at) '
        "VALUES (%s, %s, %s, %s, %s::real[], 0.16, %s, 'detector', 0, %s, %s, %s, %s, 0, now(), now())",
        (
            row[0],
            project,
            photo_key,
            crop_id,
            BOX,
            n,
            class_id,
            class_source,
            label_source,
            validated,
        ),
    )
    return row[0]


def _machine_rows(
    conn: Any, project: uuid.UUID, slug: str, analyser: int, items: dict[int, int]
) -> None:
    """What the fold reads of the machine for each item the writes act on, so a write that folds an
    item again keeps its box and class: the detector's row (the box, and its own class unless the
    item is the proposal), the VLM's class for the items that have one (a suggestion to dismiss, an
    audit candidate), the probe's class that disagrees with it, and the VLM's proposal of a class
    that does not exist yet."""
    for n in (*RECORD_ITEMS, *WRITE_ITEMS):
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
            'confidence) SELECT %s, photo_key, item_key, %s, %s::real[], %s, 0.9 FROM items '
            'WHERE item_key = %s',
            (
                project,
                analyser,
                BOX,
                None if n == PROPOSAL_ITEM else f'{slug}_detector_class',
                items[n],
            ),
        )
    for n in (OPINION_ITEM, AUDIT_ITEM):
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, class_name, '
            "class_id_hint, outcome, confidence, confidence_cat) VALUES (%s, %s, 'vlm', %s, %s, 1, "
            "'matched', 0.9, 'high')",
            (items[n], project, analyser, CLASS_NAMES[slug]),
        )
    conn.execute(
        'INSERT INTO probe_predictions (item_key, project_id, analyser_id, class_name, confidence) '
        'VALUES (%s, %s, %s, %s, 0.9)',
        (items[OPINION_ITEM], project, analyser, f'{slug}_probe_class'),
    )
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        "proposed_class) VALUES (%s, %s, 'vlm', %s, 'new_class_pending', %s)",
        (items[PROPOSAL_ITEM], project, analyser, f'{slug}-proposal'),
    )
    conn.execute(
        'UPDATE item_state SET needs_new_class = true WHERE item_key = %s', (items[PROPOSAL_ITEM],)
    )


def _registry_rows(conn: Any, project: uuid.UUID, slug: str) -> None:
    """The two classes of the project's registry in PostgreSQL (the fold resolves a class name
    against these rows; the search-side fake registry holds the same two): without them a VLM
    opinion names a class that does not exist and gives the item no suggestion."""
    for class_id, name in ((1, CLASS_NAMES[slug]), (2, f'{slug}_second')):
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            'VALUES (%s, %s, %s, %s)',
            (project, class_id, name, name),
        )
    conn.execute(
        'INSERT INTO project_class_former_names (project_id, class_id, name_key, name, source) '
        "VALUES (%s, 2, %s, %s, 'rename')",
        (project, f'{slug}_old', f'{slug}_old'),
    )
    conn.execute('UPDATE class_registries SET next_class_id = 3 WHERE project_id = %s', (project,))


def _fold_audit_item(project: uuid.UUID, item_key: int) -> None:
    """Fold ``AUDIT_ITEM`` from its detector row and the VLM's matched class, as the product gives an
    item the machine class and the detector's answer the audit draw needs (``CANDIDATES_SQL``): the
    state is the fold's, not a row written here."""
    from src.db.session import async_session_factory, project_tx
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            outcome = await apply(
                session,
                project,
                item_keys=[item_key],
                context=await fold_context(session, project),
            )
        assert outcome.state_rows_written, 'the fold left the audit item as it was'

    asyncio.run(fold())


def _item_vectors(conn: Any, project: uuid.UUID, items: dict[int, int]) -> None:
    """A stored vector for each item of ``RECORD_ITEMS`` and ``POOL_ITEMS`` in the project's primary item space, so
    the routes that read a stored vector (search by similarity) find their source and the ranking
    reads only this project's table. The vectors are distinct per item."""
    row = conn.execute(
        "SELECT vector_table FROM embedding_spaces WHERE project_id = %s AND target = 'item' "
        "AND role = 'primary'",
        (project,),
    ).fetchone()
    assert row is not None
    for n in (*RECORD_ITEMS, *POOL_ITEMS):
        vector = np.random.default_rng(n).normal(size=EMBED_DIM)
        vector /= np.linalg.norm(vector)
        conn.execute(
            f'INSERT INTO {row[0]} (subject_key, project_id, input_rev, embedding) '
            'VALUES (%s, %s, 0, %s::halfvec)',
            (items[n], project, '[' + ','.join(f'{x:.6f}' for x in vector) + ']'),
        )


def seed_record(conn: Any, slug: str, project: uuid.UUID, root: Path) -> dict[int, int]:
    """Two photos (the first with a position and the items), the items ``RECORD_ITEMS`` on it with
    the box ``b1`` on item 4, and the counts and summaries the lists, the map and the totals read.
    Returns the photo keys by image number."""
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) '
        "VALUES ('detector', 'primary', '1', %s) ON CONFLICT DO NOTHING",
        ('c' * 64,),
    )
    row = conn.execute(
        "SELECT analyser_id FROM analysers WHERE kind = 'detector' AND name = 'primary' "
        "AND version = '1' AND config_sha256 = %s",
        ('c' * 64,),
    ).fetchone()
    assert row is not None
    analyser = row[0]
    photos = {n: _photo(conn, project, slug, n, root) for n in IMAGE_FILES}
    items = {n: _item(conn, project, slug, photos[1], n) for n in RECORD_ITEMS}
    items.update({n: _item(conn, project, slug, photos[2], n) for n in (*WRITE_ITEMS, *POOL_ITEMS)})
    _item_vectors(conn, project, items)
    # The box is the region stage's machine box, so a write that folds the photo again keeps it.
    conn.execute(
        'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
        "VALUES (%s, %s, %s, 'detected')",
        (items[4], project, analyser),
    )
    box = conn.execute(
        'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, '
        "state) VALUES (%s, %s, 'b1', %s, 1, %s::real[], 'proposed') RETURNING box_key",
        (project, items[4], analyser, BOX),
    ).fetchone()
    assert box is not None
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, box_key, bbox, state, ordinal) '
        "VALUES (%s, %s, 'b1', %s, %s::real[], 'proposed', 0)",
        (project, items[4], box[0], BOX),
    )
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, '
        "has_location, lat, lon) VALUES (%s, %s, %s, 'ok', true, %s, %s)",
        (photos[1], project, analyser, *LOCATION),
    )
    conn.execute(
        'INSERT INTO photo_colours (project_id, photo_key, colour, strength) VALUES (%s, %s, 2, 0.5)',
        (project, photos[1]),
    )
    _registry_rows(conn, project, slug)
    _machine_rows(conn, project, slug, analyser, items)
    _fold_audit_item(project, items[AUDIT_ITEM])
    conn.execute(
        'INSERT INTO photo_counts (photo_key, project_id, items, labeled, validated, unlabeled, '
        'in_holdout) SELECT p.photo_key, p.project_id, count(s.item_key), count(s.class_id), '
        'count(*) FILTER (WHERE s.class_validated), '
        'count(s.item_key) FILTER (WHERE s.class_id IS NULL), 0 '
        'FROM photos p LEFT JOIN item_state s ON s.photo_key = p.photo_key '
        'WHERE p.project_id = %s GROUP BY p.photo_key, p.project_id',
        (project,),
    )
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) '
        'SELECT p.project_id, p.source, c.lat IS NOT NULL, count(*) FROM photos p '
        'LEFT JOIN photo_capture c ON c.photo_key = p.photo_key WHERE p.project_id = %s '
        'GROUP BY p.project_id, p.source, c.lat IS NOT NULL',
        (project,),
    )
    fill_item_summary(conn, project)
    return photos
