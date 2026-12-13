"""The SQL of the cluster summaries: delta kinds 7 to 10, the cards and the partition fill (15b 6.5 to 6.7).

A builder module for :mod:`src.db.repos.sum_compact`, which runs every statement. Kind 7 is
``sum_cluster`` (``n`` = ``n_live``, ``m`` = ``[n_all, labelled_live, validated_live, conf_n_live]``,
``conf_sum``, ``max_updated``), kind 8 ``sum_cluster_class``, kind 9 ``sum_cluster_review``, kind 10
``sum_cluster_dup``; each carries ``partition_id``, ``cluster_uid`` and ``detector_class_name``.
"Live" is not excluded and not holdout. The review tabs counted per cluster are the tabs whose
columns are item columns or the membership score (:func:`review_tabs.counted`). Every statement is
built from constants, never from input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.domain import review_tabs, tallies


PARTITION_COLUMNS: Final = ('partition_id', 'project_id', 'cluster_uid', 'detector_class_name')
"""The columns every cluster summary carries before its own keys."""
CARD_TABLE: Final = 'sum_cluster_card'


@dataclass(frozen=True)
class ClusterSummary:
    """One cluster summary: its delta kind, base table, ``_now`` view, own key columns and summed measures."""

    kind: int
    table: str
    view: str
    keys: tuple[str, ...]
    """The key columns after :data:`PARTITION_COLUMNS`."""
    measures: tuple[str, ...]
    """The columns the compactor adds up, so a reader sums them over the base row and the pending deltas."""
    unfolded: tuple[str, ...] = ()
    """The other columns: a ``max`` and a float sum, which do not fold by integer addition."""


CLUSTER_SUMMARIES: Final = (
    ClusterSummary(
        tallies.KIND_CLUSTER, 'sum_cluster', 'sum_cluster_now', (),
        ('n_all', 'n_live', 'labelled_live', 'validated_live', 'conf_n_live'),
        ('max_updated_live', 'conf_sum_live'),
    ),
    ClusterSummary(
        tallies.KIND_CLUSTER_CLASS, 'sum_cluster_class', 'sum_cluster_class_now', ('class_id',), ('n',)
    ),
    ClusterSummary(
        tallies.KIND_CLUSTER_REVIEW, 'sum_cluster_review', 'sum_cluster_review_now', ('tab',), ('n',)
    ),
    ClusterSummary(
        tallies.KIND_CLUSTER_DUP, 'sum_cluster_dup', 'sum_cluster_dup_now', ('run_id', 'group_id'), ('n',)
    ),
)  # fmt: skip
CLUSTER_KINDS: Final = tuple(summary.kind for summary in CLUSTER_SUMMARIES)
CLUSTER_TABS: Final[tuple[str, ...]] = review_tabs.COUNTED_TABS
"""The tabs ``sum_cluster_review`` counts; ``sum_cluster_card.review_n`` follows this order."""

_PART_GROUP = 'm.partition_id, m.project_id, m.cluster_uid, m.detector_class_name'
_PART_ORDER = 'm.partition_id, m.cluster_uid, m.detector_class_name'

# base-table upserts of the compactor, one per kind; the conflict target is each table's primary key
UPSERTS: Final[tuple[str, ...]] = (
    f"""k7 AS (
  INSERT INTO sum_cluster AS s (partition_id, project_id, cluster_uid, detector_class_name, n_all, n_live,
    labelled_live, validated_live, max_updated_live, conf_sum_live, conf_n_live)
  SELECT {_PART_GROUP}, sum(m.m[1])::integer, sum(m.n)::integer, sum(m.m[2])::integer,
    sum(m.m[3])::integer, max(m.max_updated), coalesce(sum(m.conf_sum), 0), sum(m.m[4])::integer
  FROM moved m WHERE m.kind = 7 GROUP BY {_PART_GROUP} ORDER BY {_PART_ORDER}
  ON CONFLICT (partition_id, cluster_uid, detector_class_name) DO UPDATE SET
    n_all = s.n_all + EXCLUDED.n_all, n_live = s.n_live + EXCLUDED.n_live,
    labelled_live = s.labelled_live + EXCLUDED.labelled_live,
    validated_live = s.validated_live + EXCLUDED.validated_live,
    max_updated_live = greatest(s.max_updated_live, EXCLUDED.max_updated_live),
    conf_sum_live = s.conf_sum_live + EXCLUDED.conf_sum_live,
    conf_n_live = s.conf_n_live + EXCLUDED.conf_n_live)""",  # nosec B608  constants, no input
    f"""k8 AS (
  INSERT INTO sum_cluster_class AS s (partition_id, project_id, cluster_uid, detector_class_name, class_id, n)
  SELECT {_PART_GROUP}, m.class_id, sum(m.n)::integer
  FROM moved m WHERE m.kind = 8 GROUP BY {_PART_GROUP}, m.class_id ORDER BY {_PART_ORDER}, m.class_id
  ON CONFLICT (partition_id, cluster_uid, detector_class_name, class_id)
  DO UPDATE SET n = s.n + EXCLUDED.n)""",  # nosec B608  constants, no input
    f"""k9 AS (
  INSERT INTO sum_cluster_review AS s (partition_id, project_id, cluster_uid, detector_class_name, tab, n)
  SELECT {_PART_GROUP}, m.tab, sum(m.n)::integer
  FROM moved m WHERE m.kind = 9 GROUP BY {_PART_GROUP}, m.tab ORDER BY {_PART_ORDER}, m.tab
  ON CONFLICT (partition_id, cluster_uid, detector_class_name, tab)
  DO UPDATE SET n = s.n + EXCLUDED.n)""",  # nosec B608  constants, no input
    f"""k10 AS (
  INSERT INTO sum_cluster_dup AS s (partition_id, project_id, cluster_uid, detector_class_name, run_id,
    group_id, n)
  SELECT {_PART_GROUP}, m.run_id, m.group_id, sum(m.n)::integer
  FROM moved m WHERE m.kind = 10 GROUP BY {_PART_GROUP}, m.run_id, m.group_id
  ORDER BY {_PART_ORDER}, m.run_id, m.group_id
  ON CONFLICT (partition_id, run_id, cluster_uid, detector_class_name, group_id)
  DO UPDATE SET n = s.n + EXCLUDED.n)""",  # nosec B608  constants, no input
)  # fmt: skip

TOUCHED: Final = """touched AS (
  SELECT DISTINCT partition_id, cluster_uid FROM moved WHERE kind BETWEEN 7 AND 10)"""
"""The clusters whose cards the batch's second statement rolls up (15b 6.5, revision 3)."""

TOUCHED_RESULT: Final = """,
  (SELECT array_agg(partition_id ORDER BY partition_id, cluster_uid) FROM touched) AS touched_partitions,
  (SELECT array_agg(cluster_uid ORDER BY partition_id, cluster_uid) FROM touched) AS touched_clusters"""

LOCK_CARDS: Final = """SELECT 1 FROM sum_cluster_card c
WHERE (c.partition_id, c.cluster_uid) IN
  (SELECT * FROM unnest(CAST(:parts AS uuid[]), CAST(:clusters AS uuid[])))
ORDER BY c.partition_id, c.cluster_uid FOR UPDATE"""
"""Statement 2a: lock the batch's existing cards in key order, before 2b takes its snapshot."""

_REVIEW_N = ', '.join(
    f"coalesce(sum(r.n) FILTER (WHERE r.tab = '{tab}'), 0)::integer" for tab in CLUSTER_TABS
)
_CARD_COLUMNS = (
    'n_all', 'n_live', 'labelled_live', 'validated_live', 'max_updated_live', 'conf_sum_live',
    'conf_n_live', 'needs_review', 'review_n', 'top_class_ids', 'top_class_n', 'top_det',
    'dup_groups',
)  # fmt: skip


def card_rollup(touched: str) -> str:
    """Statement 2b: write the card of every ``(partition_id, cluster_uid)`` row ``touched`` selects
    as the roll-up of the base rows. ``needs_review`` is the live members no person has validated."""
    sets = ', '.join(f'{c} = EXCLUDED.{c}' for c in _CARD_COLUMNS)
    # upsert kept as written: a roll-up whose SET list is built per column by the compactor
    return f"""INSERT INTO sum_cluster_card AS c (partition_id, project_id, cluster_uid, {', '.join(_CARD_COLUMNS)})
SELECT t.partition_id, p.project_id, t.cluster_uid, b.n_all, b.n_live, b.labelled_live, b.validated_live,
  b.max_updated, b.conf_sum, b.conf_n, greatest(b.n_live - b.validated_live, 0),
  ARRAY[{_REVIEW_N}]::integer[], k.ids, k.ns,
  coalesce((SELECT d.detector_class_name FROM sum_cluster d
    WHERE d.partition_id = t.partition_id AND d.cluster_uid = t.cluster_uid
      AND d.detector_class_name <> '' AND d.n_live > 0
    ORDER BY d.n_live DESC, d.detector_class_name LIMIT 1), ''),
  (SELECT count(*) FROM (SELECT g.group_id FROM sum_cluster_dup g
      JOIN near_dup_runs nr ON nr.id = g.run_id AND nr.status = 'current' AND nr.level = 'item'
    WHERE g.partition_id = t.partition_id AND g.cluster_uid = t.cluster_uid
    GROUP BY g.group_id HAVING sum(g.n) > 0) q)::integer
FROM ({touched}) t
JOIN cluster_partitions p ON p.id = t.partition_id
CROSS JOIN LATERAL (SELECT coalesce(sum(s.n_all), 0)::integer AS n_all, coalesce(sum(s.n_live), 0)::integer AS n_live,
    coalesce(sum(s.labelled_live), 0)::integer AS labelled_live,
    coalesce(sum(s.validated_live), 0)::integer AS validated_live, max(s.max_updated_live) AS max_updated,
    coalesce(sum(s.conf_sum_live), 0) AS conf_sum, coalesce(sum(s.conf_n_live), 0)::integer AS conf_n
  FROM sum_cluster s WHERE s.partition_id = t.partition_id AND s.cluster_uid = t.cluster_uid) b
CROSS JOIN LATERAL (SELECT coalesce(array_agg(x.class_id ORDER BY x.n DESC, x.class_id), '{{}}'::integer[]) AS ids,
    coalesce(array_agg(x.n ORDER BY x.n DESC, x.class_id), '{{}}'::integer[]) AS ns
  FROM (SELECT s.class_id, sum(s.n)::integer AS n FROM sum_cluster_class s
    WHERE s.partition_id = t.partition_id AND s.cluster_uid = t.cluster_uid AND s.class_id <> -1
    GROUP BY s.class_id HAVING sum(s.n) > 0 ORDER BY sum(s.n) DESC, s.class_id LIMIT 3) x) k
LEFT JOIN sum_cluster_review r ON r.partition_id = t.partition_id AND r.cluster_uid = t.cluster_uid
GROUP BY t.partition_id, p.project_id, t.cluster_uid, b.n_all, b.n_live, b.labelled_live, b.validated_live,
  b.max_updated, b.conf_sum, b.conf_n, k.ids, k.ns
ORDER BY t.partition_id, t.cluster_uid
ON CONFLICT (partition_id, cluster_uid) DO UPDATE SET {sets}"""  # nosec B608  constants, no input


def batch_cards() -> str:
    """The card roll-up of the clusters a compactor batch touched (``:parts`` and ``:clusters``)."""
    return card_rollup(
        'SELECT DISTINCT partition_id, cluster_uid FROM '
        'unnest(CAST(:parts AS uuid[]), CAST(:clusters AS uuid[])) AS u(partition_id, cluster_uid)'
    )


def partition_cards() -> str:
    """The card roll-up of every cluster of partition ``:part`` (the fill, 15b 6.7 statement 3)."""
    return card_rollup(
        'SELECT partition_id, cluster_uid FROM partition_clusters WHERE partition_id = :part'
    )


_LIVE = 'NOT s.excluded AND NOT s.holdout'
_FROM = 'FROM cluster_memberships m JOIN item_state s ON s.item_key = m.subject_key AND s.project_id = :p'
_WHERE = 'WHERE m.partition_id = :part AND m.cluster_uid IS NOT NULL'
_MEMBERS = f'{_FROM} {_WHERE}'
_DET = "coalesce(s.detector_class_name, '')"


def fill_statements() -> tuple[str, ...]:
    """The correcting deltas of one partition for kinds 7 to 10, run in one ``REPEATABLE READ``
    transaction (15b 6.7 step 3): the true count of every key minus what the ``_now`` view records.
    Parameters: ``:p`` project, ``:part`` partition, ``:run`` the current item near-duplicate run
    (``NULL`` when there is none)."""
    live_count = f'count(*) FILTER (WHERE {_LIVE})'
    kind7 = f"""INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name, n, m,
  conf_sum, max_updated)
SELECT :p, 7, k.partition_id, k.cluster_uid, k.detector_class_name, k.d_live,
  ARRAY[k.d_all, k.d_lab, k.d_val, k.d_cn]::integer[], k.d_cs, k.mx
FROM (SELECT partition_id, cluster_uid, detector_class_name, sum(t_live) - sum(r_live) AS d_live,
    sum(t_all) - sum(r_all) AS d_all, sum(t_lab) - sum(r_lab) AS d_lab, sum(t_val) - sum(r_val) AS d_val,
    sum(t_cn) - sum(r_cn) AS d_cn, sum(t_cs) - sum(r_cs) AS d_cs, max(mx) AS mx
  FROM (
    SELECT m.partition_id, m.cluster_uid, {_DET} AS detector_class_name, {live_count} AS t_live,
      count(*) AS t_all, count(*) FILTER (WHERE {_LIVE} AND s.class_id IS NOT NULL) AS t_lab,
      count(*) FILTER (WHERE {_LIVE} AND s.class_validated) AS t_val,
      count(*) FILTER (WHERE {_LIVE} AND s.detector_confidence IS NOT NULL) AS t_cn,
      coalesce(sum(s.detector_confidence::float8) FILTER (WHERE {_LIVE}), 0) AS t_cs,
      max(s.updated_at) FILTER (WHERE {_LIVE}) AS mx,
      0 AS r_live, 0 AS r_all, 0 AS r_lab, 0 AS r_val, 0 AS r_cn, 0::float8 AS r_cs
    {_MEMBERS} GROUP BY m.partition_id, m.cluster_uid, {_DET}
    UNION ALL
    SELECT partition_id, cluster_uid, detector_class_name, 0, 0, 0, 0, 0, 0::float8,
      NULL::timestamptz, n_live, n_all, labelled_live, validated_live, conf_n_live, conf_sum_live
    FROM sum_cluster_now WHERE partition_id = :part) x
  GROUP BY partition_id, cluster_uid, detector_class_name) k
WHERE k.d_live <> 0 OR k.d_all <> 0 OR k.d_lab <> 0 OR k.d_val <> 0 OR k.d_cn <> 0 OR abs(k.d_cs) > 1e-6"""  # nosec B608  constants, no input
    kind8 = f"""INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name, class_id, n)
SELECT :p, 8, k.partition_id, k.cluster_uid, k.detector_class_name, k.class_id, k.d
FROM (SELECT partition_id, cluster_uid, detector_class_name, class_id, sum(t) - sum(r) AS d FROM (
    SELECT m.partition_id, m.cluster_uid, {_DET} AS detector_class_name, coalesce(s.class_id, -1) AS class_id,
      count(*) AS t, 0 AS r {_MEMBERS} AND {_LIVE} GROUP BY m.partition_id, m.cluster_uid, {_DET}, 4
    UNION ALL
    SELECT partition_id, cluster_uid, detector_class_name, class_id, 0, n FROM sum_cluster_class_now
    WHERE partition_id = :part) x GROUP BY partition_id, cluster_uid, detector_class_name, class_id) k
WHERE k.d <> 0"""  # nosec B608  constants, no input
    tab_branches = '\nUNION ALL\n'.join(
        f"SELECT m.partition_id, m.cluster_uid, {_DET} AS detector_class_name, '{tab}' AS tab, "
        f'count(*) AS t, 0 AS r {_MEMBERS} AND {_LIVE} AND {review_tabs.sql_predicate(tab, "s", member="m")} '
        f'GROUP BY m.partition_id, m.cluster_uid, {_DET}'
        for tab in CLUSTER_TABS
    )
    kind9 = f"""INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name, tab, n)
SELECT :p, 9, k.partition_id, k.cluster_uid, k.detector_class_name, k.tab, k.d
FROM (SELECT partition_id, cluster_uid, detector_class_name, tab, sum(t) - sum(r) AS d FROM (
    {tab_branches}
    UNION ALL
    SELECT partition_id, cluster_uid, detector_class_name, tab, 0, n FROM sum_cluster_review_now
    WHERE partition_id = :part) x GROUP BY partition_id, cluster_uid, detector_class_name, tab) k
WHERE k.d <> 0"""  # nosec B608  constants, no input
    kind10 = f"""INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name, run_id,
  group_id, n)
SELECT :p, 10, k.partition_id, k.cluster_uid, k.detector_class_name, k.run_id, k.group_id, k.d
FROM (SELECT partition_id, cluster_uid, detector_class_name, run_id, group_id, sum(t) - sum(r) AS d FROM (
    SELECT m.partition_id, m.cluster_uid, {_DET} AS detector_class_name, nm.run_id, nm.group_id,
      count(*) AS t, 0 AS r {_FROM}
      JOIN near_dup_members nm ON nm.run_id = :run AND nm.purpose = 'dedup' AND nm.member_id = m.subject_key
    {_WHERE} AND {_LIVE}
    GROUP BY 1, 2, 3, 4, 5
    UNION ALL
    SELECT partition_id, cluster_uid, detector_class_name, run_id, group_id, 0, n FROM sum_cluster_dup_now
    WHERE partition_id = :part AND run_id = :run) x GROUP BY 1, 2, 3, 4, 5) k
WHERE k.d <> 0"""  # nosec B608  constants, no input
    return (kind7, kind8, kind9, kind10)
