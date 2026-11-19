"""The record rows (photos, items, item state, boxes, capture, counts) each project owns, so the
routes that read the record are reached with real rows and a foreign id names a row that exists.

Rows are written as the superuser past row-level security, in the shapes ``tests/db`` seeds.
Every wire id embeds the project slug through ``uuid5``, so it differs per project and is
greppable. The same items also exist as search documents (``_seeded_files._docs``) for the routes
that still read the search index.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING, Any

from db._item_read_support import fill_item_summary

from curation.cross_project_leak._constants import RECORD_ITEMS, crop_wire_id, image_id


if TYPE_CHECKING:
    from pathlib import Path

BOX = '{0.1,0.1,0.5,0.5}'
#: Item number to (class id, class source, label source, validated); item 2 has no class.
ITEM_STATES: dict[int, tuple[int | None, str | None, str | None, bool]] = {
    1: (1, 'human', 'human', True),
    2: (None, None, None, False),
    3: (1, 'human', 'human', True),
    4: (1, 'vlm', 'vlm', False),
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


def seed_record(conn: Any, slug: str, project: uuid.UUID, root: Path) -> None:
    """Two photos (the first with a position and the items), the items ``RECORD_ITEMS`` on it with
    the box ``b1`` on item 4, and the counts and summaries the lists, the map and the totals read."""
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
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
        "VALUES (%s, %s, 'b1', %s::real[], 'proposed', 0)",
        (project, items[4], BOX),
    )
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, '
        "has_location, lat, lon) VALUES (%s, %s, %s, 'ok', true, %s, %s)",
        (photos[1], project, analyser, *LOCATION),
    )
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
