"""A served item-cluster partition for each project, so the cluster screens are read from the record.

Written as the superuser past row-level security, for the tests that read the cluster screens only
(the sweep's own world holds no activation). Cluster ``cluster_uid(slug)`` holds the record's items
1, 3 and 4 (class 1, items 1 and 3 validated); item 2 is in no cluster. The cards are filled and
compacted the way the partition fill does (``sum_compact``), and the partition is the one served.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
from db._research_seed import add_cluster, make_partition, primary_field

from curation.cross_project_leak._constants import SLUGS, cluster_uid, crop_wire_id


if TYPE_CHECKING:
    from collections.abc import Mapping

CLUSTERED_ITEMS = (1, 3, 4)
UNCLUSTERED_ITEM = 2


def _seed(conn: Any, slug: str, project: uuid.UUID) -> uuid.UUID:
    keys = {
        n: conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s AND crop_id = %s',
            (project, uuid.UUID(hex=crop_wire_id(slug, n))),
        ).fetchone()[0]
        for n in (*CLUSTERED_ITEMS, UNCLUSTERED_ITEM)
    }
    uid = uuid.UUID(cluster_uid(slug))
    conn.execute(
        'INSERT INTO cluster_identities (project_id, target, level, cluster_uid) '
        "VALUES (%s, 'item', 'class', %s)",
        (project, uid),
    )
    part = make_partition(conn, project)
    add_cluster(conn, part, uid, 1)
    for n, key in keys.items():
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            'state, score) VALUES (%s, %s, %s, %s, %s, %s)',
            (
                part,
                project,
                key,
                uid if n in CLUSTERED_ITEMS else None,
                'assigned' if n in CLUSTERED_ITEMS else 'unassigned',
                0.9 if n in CLUSTERED_ITEMS else None,
            ),
        )
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s", (part,)
    )
    return part


async def _fill(projects: Mapping[uuid.UUID, uuid.UUID]) -> None:
    from src.db.repos import sum_compact
    from src.db.session import async_session_factory

    for project, part in projects.items():
        await sum_compact.fill_partition(async_session_factory(), project, part)
        await sum_compact.compact_all(async_session_factory(), project)


def serve_clusters(conninfo: str, records: Mapping[str, Any]) -> None:
    """Seed, fill and serve one item-cluster partition for each project of ``records``."""
    parts: dict[uuid.UUID, uuid.UUID] = {}
    with psycopg.connect(conninfo, autocommit=True) as conn:
        for slug in SLUGS:
            project = records[slug].id
            parts[project] = _seed(conn, slug, project)
    asyncio.run(_fill(parts))
    with psycopg.connect(conninfo, autocommit=True) as conn:
        for project, part in parts.items():
            conn.execute(
                'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
                "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
                (project, primary_field(conn, project), part),
            )
