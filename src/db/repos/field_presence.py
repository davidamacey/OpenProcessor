"""Whether any item of a project carries a field a sort or a strategy orders by (lane S9e-i).

``GET /methods`` and the review queues ask this before they offer a sort or fall back to another:
an answer of ``False`` means the field orders nothing, so the sort is hidden or skipped. Each probe reads
one row of an index, in the index's own order (one row is enough), so the cost does not grow with the
library. A field with no
probe answers ``None`` ("not counted"): no index serves "has a value" for it, and the frontend offers a
sort whose coverage is not a confirmed zero.

The probes of ``item_state``, the serving partition's scores, the item scores, the probe results, the item
projection and the primary vector table are one statement. ``review_counts.has_probe_predictions`` asks
the same of the probe results but as a plain ``EXISTS``, whose plan may scan the table until a row of
the project turns up, so the probe here reads the entropy index in order instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

DETECTOR_CONFIDENCE = 'detector_confidence'
CONFIDENCE = 'confidence'
CLUSTER_SCORE = 'cluster_score'
PROBE_ENTROPY = 'probe_pred_entropy'
PROJECTION = 'viz_x'
SCORE_KINDS = {'mistakenness_score': 'mistakenness', 'uniqueness_score': 'uniqueness'}
"""Sort field to the ``item_scores`` kind that backs it (the kinds of ``item_reads._JOINED_SORTS``)."""


def _first_row(source: str, where: str, order: str) -> str:
    """A probe: whether the first row of ``source`` in the index's own ``order`` exists. The ordered
    ``LIMIT 1`` is what keeps the read to one index entry: inside ``EXISTS`` the planner drops the order
    and may scan the table until a row matches, which reads every other project's rows first."""
    return f'(SELECT true FROM {source} WHERE {where} ORDER BY {order} LIMIT 1) IS NOT NULL'  # nosec B608  constant fragments and a checked table name


_STATE_PROBES = {
    # ix_item_state_detector_confidence (project_id, detector_confidence DESC, item_key)
    DETECTOR_CONFIDENCE: _first_row(
        'item_state s',
        's.project_id = :project AND s.detector_confidence IS NOT NULL',
        's.detector_confidence DESC',
    ),
    # ix_item_state_review_confidence (project_id, class_confidence, crop_id) over the items a review
    # queue shows (not validated, not set aside, not dismissed), because the sort only orders those
    CONFIDENCE: _first_row(
        'item_state s',
        's.project_id = :project AND s.class_confidence IS NOT NULL AND NOT s.class_validated '
        'AND NOT s.excluded AND s.review_dismissed_at IS NULL',
        's.class_confidence',
    ),
}
# ix_probe_predictions_entropy (project_id, entropy, item_key): a row with an entropy to order by
_PROBE_RESULTS_PROBE = _first_row(
    'probe_predictions pp',
    'pp.project_id = :project AND pp.entropy IS NOT NULL',
    'pp.entropy',
)
# ix_item_scores_score (project_id, kind, score DESC, item_key DESC); the kind is a bound value
_SCORE_PROBE = _first_row(
    'item_scores sc', 'sc.project_id = :project AND sc.kind = :{kind_name}', 'sc.score DESC'
)
# read through ix_item_projections_project_id
_PROJECTION_PROBE = 'EXISTS (SELECT 1 FROM item_projections p WHERE p.project_id = :project)'
# the serving partition's scored members, read in the order of ix_cluster_memberships_score
_CLUSTER_SCORE_PROBE = _first_row(
    'cluster_memberships m', 'm.partition_id = :partition AND m.score IS NOT NULL', 'm.score'
)


def _vector_probe(vector_table: str) -> str:
    """The table is the project's own (row security keeps it to the bound project), so its first row by
    primary key answers."""
    return _first_row(f'{checked_table(vector_table)} v', 'true', 'v.subject_key')


def _kind_name(field: str) -> str:
    return f'kind_{SCORE_KINDS[field]}'


def _statement_probes(
    fields: Iterable[str],
    *,
    partition_id: uuid.UUID | None,
    vector_field: str | None,
    vector_table: str | None,
) -> dict[str, str]:
    """``{field: boolean expression}`` of the fields the one statement answers (a field it does not
    answer is left out)."""
    probes: dict[str, str] = {}
    for field in fields:
        if field in _STATE_PROBES:
            probes[field] = _STATE_PROBES[field]
        elif field == CLUSTER_SCORE and partition_id is not None:
            probes[field] = _CLUSTER_SCORE_PROBE
        elif field == PROBE_ENTROPY:
            probes[field] = _PROBE_RESULTS_PROBE
        elif field in SCORE_KINDS:
            probes[field] = _SCORE_PROBE.format(kind_name=_kind_name(field))
        elif field == PROJECTION:
            probes[field] = _PROJECTION_PROBE
        elif field == vector_field and vector_table is not None:
            probes[field] = _vector_probe(vector_table)
    return probes


async def fields_present(
    session: AsyncSession,
    project_id: uuid.UUID,
    fields: Iterable[str],
    *,
    partition_id: uuid.UUID | None,
    vector_field: str | None,
    vector_table: str | None,
) -> dict[str, bool | None]:
    """``{field: whether an item of the project carries it}`` for each asked field, in the asked set.

    ``True`` or ``False`` for a field with a probe; ``None`` for one without. ``partition_id`` is the
    serving item partition (``None``: no partition serves, so no item has a ``cluster_score``);
    ``vector_field`` is the primary item space's vector field and ``vector_table`` its table (``None``
    table: the project has no primary item space, so the field is absent). Run inside the project's
    transaction.
    """
    asked = sorted(set(fields))
    found: dict[str, bool | None] = dict.fromkeys(asked)
    probes = _statement_probes(
        asked, partition_id=partition_id, vector_field=vector_field, vector_table=vector_table
    )
    if probes:
        names = list(probes)
        columns = ', '.join(f'{probes[f]} AS p{i}' for i, f in enumerate(names))
        row = (
            await session.execute(
                text(f'SELECT {columns}'),
                {
                    'project': project_id,
                    **({'partition': partition_id} if CLUSTER_SCORE in probes else {}),
                    **{_kind_name(f): SCORE_KINDS[f] for f in probes if f in SCORE_KINDS},
                },
            )
        ).one()
        found.update({f: bool(v) for f, v in zip(names, row, strict=True)})
    for field in asked:
        if (field == CLUSTER_SCORE and partition_id is None) or (
            field == vector_field and vector_table is None
        ):
            found[field] = False
    return found
