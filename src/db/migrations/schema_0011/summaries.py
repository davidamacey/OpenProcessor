"""The summary tables, the delta log and the ``_now`` views of revision 0011 (15b section 6.1).

Base rows are written only by the compactor (``src/db/repos/sum_compact.py``); every writer
inserts signed rows into ``sum_deltas``, so no two writers wait on one counter. Base key columns
are ``NOT NULL`` with a sentinel for "none" (``class_id`` -1, text ''), so ``ON CONFLICT`` always
finds its arbiter. The cluster family (``sum_cluster*``) is revision 0016's.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, pk


# 15a section 2.6: a counter update changes no indexed column, so at 50 % it stays HOT; a
# percentage of a tiny table never triggers vacuum, so it runs by count.
BASE_STORAGE = (
    'WITH (fillfactor = 50, autovacuum_vacuum_scale_factor = 0, autovacuum_vacuum_threshold = 2000)'
)
# insert then delete queue: vacuum when one compactor batch (15b section 6.5, M3) has gone
DELTAS_STORAGE = 'WITH (fillfactor = 100, autovacuum_vacuum_scale_factor = 0, autovacuum_vacuum_threshold = 10000)'
PHOTO_COUNTS_STORAGE = 'WITH (fillfactor = 90)'

SUM_ITEMS = Table(
    'sum_items',
    (
        PROJECT,
        'source text NOT NULL',
        'class_id integer NOT NULL',
        'class_source text NOT NULL',
        'label_source text NOT NULL',
        'class_validated boolean NOT NULL',
        'excluded boolean NOT NULL',
        'holdout boolean NOT NULL',
        'n bigint NOT NULL',
    ),
    (
        pk('project_id', 'source', 'class_id', 'class_source', 'label_source',
           'class_validated', 'excluded', 'holdout'),
    ),
)  # fmt: skip

SUM_REVIEW = Table(
    'sum_review',
    (
        PROJECT,
        'tab text NOT NULL',
        'class_id integer NOT NULL',
        'holdout boolean NOT NULL',
        'n bigint NOT NULL',
    ),
    (pk('project_id', 'tab', 'class_id', 'holdout'),),
)

SUM_REGION = Table(
    'sum_region',
    (
        PROJECT,
        'class_id integer NOT NULL',
        'region_status text NOT NULL',
        'region_validated boolean NOT NULL',
        'region_verifier text NOT NULL',
        'n bigint NOT NULL',
    ),
    (pk('project_id', 'class_id', 'region_status', 'region_validated', 'region_verifier'),),
)

SUM_BOX = Table(
    'sum_box',
    (PROJECT, 'detector text NOT NULL', 'state text NOT NULL', 'n bigint NOT NULL'),
    (pk('project_id', 'detector', 'state'),),
)

SUM_PHOTOS = Table(
    'sum_photos',
    (PROJECT, 'source text NOT NULL', 'located boolean NOT NULL', 'n bigint NOT NULL'),
    (pk('project_id', 'source', 'located'),),
)

PHOTO_COUNTS = Table(
    'photo_counts',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        PROJECT,
        'items integer NOT NULL',
        'labeled integer NOT NULL',
        'validated integer NOT NULL',
        'unlabeled integer NOT NULL',
        'in_holdout integer NOT NULL',
    ),
    (pk('photo_key'),),
)

SUM_DELTAS = Table(
    'sum_deltas',
    (
        PROJECT,
        'kind smallint NOT NULL',
        f'delta_id bigint {IDENTITY}',
        'source text NULL',
        'class_id integer NULL',
        'class_source text NULL',
        'label_source text NULL',
        'class_validated boolean NULL',
        'excluded boolean NULL',
        'holdout boolean NULL',
        'tab text NULL',
        'region_status text NULL',
        'region_validated boolean NULL',
        'region_verifier text NULL',
        'detector text NULL',
        'state text NULL',
        'located boolean NULL',
        'photo_key bigint NULL',
        'partition_id uuid NULL',
        'run_id uuid NULL',
        'cluster_uid uuid NULL',
        'detector_class_name text NULL',
        'group_id uuid NULL',
        'n bigint NOT NULL',
        'm integer[] NULL',
        'conf_sum double precision NULL',
        'max_updated timestamptz NULL',
    ),
    (pk('project_id', 'kind', 'delta_id'),),
)

# (table, storage clause), in creation order
TABLES: tuple[tuple[Table, str], ...] = (
    (SUM_ITEMS, BASE_STORAGE),
    (SUM_REVIEW, BASE_STORAGE),
    (SUM_REGION, BASE_STORAGE),
    (SUM_BOX, BASE_STORAGE),
    (SUM_PHOTOS, BASE_STORAGE),
    (PHOTO_COUNTS, PHOTO_COUNTS_STORAGE),
    (SUM_DELTAS, DELTAS_STORAGE),
)

# the delta kinds (15b section 6.1); 7 to 10 are the cluster family of 0016
KIND_ITEMS, KIND_REVIEW, KIND_REGION, KIND_BOX, KIND_PHOTOS, KIND_PHOTO_COUNTS = 1, 2, 3, 4, 5, 6

# view -> (base table, delta kind, its columns); photo_counts_now spells the measures out of m[]
_VIEWS: tuple[tuple[str, str, int, tuple[str, ...]], ...] = (
    ('sum_items_now', 'sum_items', KIND_ITEMS, (
        'project_id', 'source', 'class_id', 'class_source', 'label_source', 'class_validated',
        'excluded', 'holdout')),
    ('sum_review_now', 'sum_review', KIND_REVIEW, ('project_id', 'tab', 'class_id', 'holdout')),
    ('sum_region_now', 'sum_region', KIND_REGION, (
        'project_id', 'class_id', 'region_status', 'region_validated', 'region_verifier')),
    ('sum_box_now', 'sum_box', KIND_BOX, ('project_id', 'detector', 'state')),
    ('sum_photos_now', 'sum_photos', KIND_PHOTOS, ('project_id', 'source', 'located')),
)  # fmt: skip

VIEW_NAMES = (*(v[0] for v in _VIEWS), 'photo_counts_now')


def view_statements() -> tuple[str, ...]:
    """``CREATE VIEW`` of each ``_now`` view: base rows and pending deltas, summed by the reader.
    ``security_invoker`` makes the view apply the caller's row security (CREATE VIEW page)."""
    out = []
    for view, table, kind, keys in _VIEWS:
        cols = ', '.join(keys)
        out.append(
            f'CREATE VIEW {view} WITH (security_invoker = true) AS\n'  # nosec B608  constants, not input
            f'  SELECT {cols}, n FROM {table}\n'
            f'  UNION ALL\n'
            f'  SELECT {cols}, n FROM sum_deltas WHERE kind = {kind}'
        )
    out.append(
        'CREATE VIEW photo_counts_now WITH (security_invoker = true) AS\n'  # nosec B608  constants
        '  SELECT project_id, photo_key, items AS n, labeled, validated, unlabeled, in_holdout\n'
        '  FROM photo_counts\n'
        '  UNION ALL\n'
        '  SELECT project_id, photo_key, n, m[1], m[2], m[3], m[4]\n'
        f'  FROM sum_deltas WHERE kind = {KIND_PHOTO_COUNTS}'
    )
    return tuple(out)
