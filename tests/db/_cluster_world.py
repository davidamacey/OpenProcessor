"""A project with six items, two clusters and a ready partition named pending (lane S6a)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import _storage_seed as seed
from _research_seed import add_cluster, make_identity, make_partition, primary_field


ITEM_STATE_COLUMNS = (
    'item_key, project_id, photo_key, crop_id, bbox, area, rank, geometry_source, geometry_revision, '
    'region_revision, created_at, updated_at'
)
# (cluster index or None, class_id, class_validated, excluded, holdout, detector class, confidence)
ITEMS: tuple[tuple[int | None, int | None, bool, bool, bool, str, float | None], ...] = (
    (0, 1, True, False, False, 'car', 0.9),
    (0, None, False, False, False, 'car', 0.7),
    (0, 1, False, True, False, 'truck', 0.5),
    (1, 2, True, False, True, 'truck', 0.6),
    (1, 2, False, False, False, 'truck', None),
    (None, None, False, False, False, '', None),
)


@dataclass(frozen=True)
class ClusterWorld:
    project: uuid.UUID
    items: list[int]
    clusters: list[uuid.UUID]
    serving: uuid.UUID
    pending: uuid.UUID


def _membership_rows(world_items: list[int], clusters: list[uuid.UUID]) -> list[tuple[Any, ...]]:
    return [
        (
            key,
            None if spec[0] is None else clusters[spec[0]],
            'unassigned' if spec[0] is None else 'assigned',
            0.9,
        )
        for key, spec in zip(world_items, ITEMS, strict=True)
    ]


def seed_cluster_world(conn: Any, project: uuid.UUID) -> ClusterWorld:
    """Items with their state rows; an old serving partition (one cluster of everything assigned)
    and a ready partition ``pending`` with the two clusters of :data:`ITEMS`."""
    detector = seed.analyser(conn)
    photos = [seed.photo(conn, project, f'cw-p{n}') for n in range(3)]
    items = [seed.item(conn, project, photos[n % 3], f'cw-i{n}') for n in range(len(ITEMS))]
    for n, (key, spec) in enumerate(zip(items, ITEMS, strict=True)):
        _, class_id, validated, excluded, holdout, det_class, confidence = spec
        seed.detection(conn, project, photos[n % 3], key, detector)
        conn.execute(
            f'INSERT INTO item_state ({ITEM_STATE_COLUMNS}, class_id, class_validated, excluded, holdout, '
            'detector_class_name, detector_confidence) '
            "VALUES (%s, %s, %s, %s, '{0.1,0.1,0.5,0.5}', 0.16, 1, 'detector', 0, 0, now(), now(), "
            '%s, %s, %s, %s, %s, %s)',
            (key, project, photos[n % 3], seed.wire(project, f'cw-i{n}'), class_id, validated, excluded,
             holdout, det_class or None, confidence),
        )  # fmt: skip
    clusters = [make_identity(conn, project), make_identity(conn, project)]
    old_cluster = make_identity(conn, project)
    serving = make_partition(conn, project)
    add_cluster(conn, serving, old_cluster, 1)
    pending = make_partition(conn, project)
    for number, uid in enumerate(clusters, start=1):
        add_cluster(conn, pending, uid, number)
    conn.cursor().executemany(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, score) '
        'VALUES (%s, %s, %s, %s, %s, %s)',
        [(pending, project, *row) for row in _membership_rows(items, clusters)],
    )
    conn.cursor().executemany(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, score) '
        "VALUES (%s, %s, %s, %s, 'assigned', 0.9)",
        [(serving, project, key, old_cluster) for key in items],
    )
    # A ready partition only changes its status (trigger), so the run's counts go in with the flip.
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
        (serving,),
    )
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready', finished_at = now(), n_items = 6, "
        'n_clusters = 2, n_review = 3, n_unassigned = 1 WHERE id = %s',
        (pending,),
    )
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        'serving_partition_id, pending_partition_id, updated_by) '
        "VALUES (%s, 'item', 'class', %s, %s, %s, 'test')",
        (project, primary_field(conn, project), serving, pending),
    )
    return ClusterWorld(project, items, clusters, serving, pending)


def expected_cluster(index: int) -> dict[str, Any]:
    """What the roll-up of cluster ``index`` is, counted by hand from :data:`ITEMS`."""
    members = [s for s in ITEMS if s[0] == index]
    live = [s for s in members if not s[3] and not s[4]]
    return {
        'n_all': len(members),
        'n_live': len(live),
        'labelled_live': sum(1 for s in live if s[1] is not None),
        'validated_live': sum(1 for s in live if s[2]),
        'conf_n_live': sum(1 for s in live if s[6] is not None),
        'conf_sum_live': sum(s[6] for s in live if s[6] is not None),
    }
