"""What the item wire says of where an item's answers came from, read for a page by set.

A record (:class:`~src.db.repos.item_records.ItemRecord`) holds analyser ids, claim ids and the
folded state; this module reads the rest the wire names: the analysers of the page (name, version,
the configuration a result was made with), the class claim that decided a class, the newest note of
a new-class flag and the newest audit draw of an item, the item's place in the serving cluster
partition, when its imports ran, whether an import drew it with no parent, and its embedding state
in each item space (:mod:`src.db.repos.item_vector_states`). Each is one statement for the whole
page, keyed by an array (``= ANY``), never one per row; a statement with nothing to ask is not sent.

The session is already inside ``project_tx`` (row-level security adds the project). Nothing is
written.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Uuid, bindparam, exists, select, text
from sqlalchemy.orm import aliased

from src.db.models.analysis import Analyser
from src.db.models.claims import Claim
from src.db.models.datasets import DatasetImport
from src.db.queries.item_filter.cluster import SERVING_PARTITION
from src.db.repos.item_vector_states import read_embedding_states
from src.db.repos.upserts import any_of
from src.domain.claim_kinds import ActorKind, ClaimKind


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import ItemRecord

DRAW_KINDS = (ClaimKind.NEEDS_NEW_CLASS.value, ClaimKind.AUDIT_SAMPLED.value)


@dataclass(frozen=True)
class AnalyserRecord:
    """What computed a result: its kind, name, version and the configuration it ran with
    (``config_ref``: the prompt pack and endpoint of a VLM answer, empty for most kinds)."""

    kind: str
    name: str
    version: str
    config_ref: dict[str, Any]


@dataclass(frozen=True)
class ClassClaimRecord:
    """The provenance a ``class_set`` claim carries: who labelled and with which detector profile."""

    labeler: str | None
    detector: str | None
    detector_version: str | None


@dataclass(frozen=True)
class AuditDrawRecord:
    """The newest ``audit_sampled`` claim of an item: the machine label it had when drawn."""

    batch_id: str | None
    sampled_at: dt.datetime
    label_name: str | None
    label_source: str | None


@dataclass(frozen=True)
class ClusterPlacement:
    """An item's place in the serving item partition: its membership row, or the cluster a person
    moved it into while that partition serves (``moved``; the membership then says nothing)."""

    partition_id: uuid.UUID
    cluster_uid: uuid.UUID | None
    state: str
    score: float | None
    margin: float | None
    display_no: int | None
    moved: bool


@dataclass(frozen=True)
class ItemProvenance:
    """The provenance rows of one item; every part is empty when the item has none."""

    analysers: dict[int, AnalyserRecord] = field(default_factory=dict)
    class_claim: ClassClaimRecord | None = None
    new_class_note: str | None = None
    audit_draw: AuditDrawRecord | None = None
    cluster: ClusterPlacement | None = None
    embedding_states: dict[str, str] = field(default_factory=dict)
    imported_at: dt.datetime | None = None
    standalone_region: bool = False


def analyser_ids(record: ItemRecord) -> set[int]:
    """The analysers the wire names for a record: those of its detections, opinions, probe, scores
    assist answer and region result."""
    ids = {d.analyser_id for d in record.detections}
    ids |= {o.analyser_id for o in record.opinions}
    ids |= {s.analyser_id for s in record.scores}
    for single in (record.probe, record.assist, record.region_result):
        if single is not None:
            ids.add(single.analyser_id)
    return ids


async def read_analysers(session: AsyncSession, ids: Iterable[int]) -> dict[int, AnalyserRecord]:
    """The analysers of ``ids``, one statement (``pk_analysers``)."""
    wanted = sorted(set(ids))
    if not wanted:
        return {}
    rows = await session.execute(
        select(
            Analyser.analyser_id,
            Analyser.kind,
            Analyser.name,
            Analyser.version,
            Analyser.config_ref,
        ).where(any_of(Analyser.analyser_id, wanted))
    )
    return {
        r.analyser_id: AnalyserRecord(r.kind, r.name, r.version, dict(r.config_ref or {}))
        for r in rows
    }


async def read_class_claims(
    session: AsyncSession, claim_ids: Iterable[int]
) -> dict[int, ClassClaimRecord]:
    """The provenance of the ``class_set`` claims that decided items' classes, one statement
    (``claims_pkey``)."""
    wanted = sorted(set(claim_ids))
    if not wanted:
        return {}
    rows = await session.execute(
        select(Claim.claim_id, Claim.payload).where(any_of(Claim.claim_id, wanted))
    )
    out: dict[int, ClassClaimRecord] = {}
    for row in rows:
        payload = row.payload or {}
        profile = payload.get('profile') or {}
        out[row.claim_id] = ClassClaimRecord(
            payload.get('labeler'), profile.get('detector'), profile.get('detector_version')
        )
    return out


async def read_newest_draws(
    session: AsyncSession, photo_keys: Sequence[int], crop_ids: Sequence[uuid.UUID]
) -> dict[tuple[uuid.UUID, str], tuple[dt.datetime, dict[str, Any]]]:
    """The newest live ``needs_new_class`` and ``audit_sampled`` claim of each item: ``{(crop id,
    kind): (at, payload)}``. By the photos' keys (``ix_claims_photo``) and the claim's own kind, so a
    photo's other claims are not read; a claim a withdraw names (``uq_claims_withdraws``) is not
    live."""
    if not crop_ids:
        return {}
    withdraw = aliased(Claim)
    rows = await session.execute(
        select(Claim.subject_crop_id, Claim.kind, Claim.at, Claim.payload)
        .where(
            any_of(Claim.photo_key, sorted(set(photo_keys))),
            any_of(Claim.subject_crop_id, sorted(set(crop_ids))),
            Claim.kind.in_(DRAW_KINDS),
            ~exists().where(withdraw.withdraws_claim_id == Claim.claim_id),
        )
        .order_by(Claim.claim_id)
    )
    # oldest first: the last row of a key is its newest
    return {(r.subject_crop_id, r.kind): (r.at, dict(r.payload or {})) for r in rows}


async def read_import_times(
    session: AsyncSession, import_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, dt.datetime]:
    """When each import was made, one statement (``pk_dataset_imports``)."""
    wanted = sorted(set(import_ids))
    if not wanted:
        return {}
    rows = await session.execute(
        select(DatasetImport.id, DatasetImport.created_at).where(any_of(DatasetImport.id, wanted))
    )
    return {r.id: r.created_at for r in rows}


async def read_standalone_items(
    session: AsyncSession, photo_keys: Sequence[int], crop_ids: Sequence[uuid.UUID]
) -> set[uuid.UUID]:
    """The items an import drew with no parent item (an ``item_drawn`` claim of an import marked
    ``standalone_region``): by the photos' keys (``ix_claims_photo``); a claim a withdraw names
    (``uq_claims_withdraws``) is not live."""
    if not crop_ids:
        return set()
    withdraw = aliased(Claim)
    rows = await session.execute(
        select(Claim.subject_crop_id)
        .where(
            any_of(Claim.photo_key, sorted(set(photo_keys))),
            any_of(Claim.subject_crop_id, sorted(set(crop_ids))),
            Claim.kind == ClaimKind.ITEM_DRAWN.value,
            Claim.actor_kind == ActorKind.IMPORT.value,
            Claim.payload['standalone_region'].as_boolean().is_(True),
            ~exists().where(withdraw.withdraws_claim_id == Claim.claim_id),
        )
        .distinct()
    )
    return {r.subject_crop_id for r in rows}


# The serving partition is read once, in this statement, by the filter's own expression; an item's
# moved cluster counts only while that partition serves (``fold.moved_placement``, M21). The cluster's
# row is read by two joins of plain column equalities (the moved cluster, the member's cluster) and the
# CASE picks one: under row-level security a join qual of ``cluster_uid = coalesce(...)`` is not
# leakproof, cannot be an index condition below the policy, and was a sequential scan of
# ``partition_clusters`` (https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
_PLACEMENTS = text(
    f"""
    WITH serving AS MATERIALIZED (SELECT {SERVING_PARTITION} AS id)
    SELECT i.item_key, s.id AS partition_id,
           CASE WHEN i.moved_partition = s.id THEN i.moved_uid END AS moved_uid,
           m.cluster_uid, m.state, m.score, m.margin,
           CASE WHEN i.moved_partition = s.id AND i.moved_uid IS NOT NULL THEN moved.display_no
                ELSE pc.display_no END AS display_no
    FROM serving s
    CROSS JOIN unnest(CAST(:keys AS bigint[]), CAST(:moved_partitions AS uuid[]),
                      CAST(:moved_uids AS uuid[])) AS i(item_key, moved_partition, moved_uid)
    LEFT JOIN cluster_memberships m ON m.partition_id = s.id AND m.subject_key = i.item_key
    LEFT JOIN partition_clusters moved ON i.moved_partition = s.id
        AND moved.partition_id = s.id AND moved.cluster_uid = i.moved_uid
    LEFT JOIN partition_clusters pc ON pc.partition_id = s.id AND pc.cluster_uid = m.cluster_uid
    WHERE s.id IS NOT NULL
    """  # nosec B608  the serving expression is a constant; every value is a bound parameter
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger)),
    bindparam('moved_partitions', type_=ARRAY(Uuid)),
    bindparam('moved_uids', type_=ARRAY(Uuid)),
)


async def read_placements(
    session: AsyncSession, project: uuid.UUID, records: Sequence[ItemRecord]
) -> dict[int, ClusterPlacement]:
    """The serving item partition's placement of each record, one statement for the page. An item
    the partition does not hold and no person moved into it is absent; no serving partition, none
    present."""
    if not records:
        return {}
    rows = await session.execute(
        _PLACEMENTS,
        {
            'flt_project': project,
            'keys': [r.item_key for r in records],
            'moved_partitions': [r.state.moved_partition_id for r in records],
            'moved_uids': [r.state.moved_cluster_uid for r in records],
        },
    )
    out: dict[int, ClusterPlacement] = {}
    for row in rows:
        if row.moved_uid is not None:
            out[row.item_key] = ClusterPlacement(
                row.partition_id, row.moved_uid, 'assigned', None, None, row.display_no, True
            )
        elif row.state is not None:
            out[row.item_key] = ClusterPlacement(
                row.partition_id,
                row.cluster_uid,
                row.state,
                row.score,
                row.margin,
                row.display_no,
                False,
            )
    return out


async def read_provenance(
    session: AsyncSession, project: uuid.UUID, records: Sequence[ItemRecord]
) -> dict[int, ItemProvenance]:
    """The provenance of each record of a page: at most eight statements for the whole page (the
    analysers, the class claims, the draws and the placements; the import times and the drawn
    claims of the imported items; the item spaces and their vector states)."""
    analysers = await read_analysers(session, [i for r in records for i in analyser_ids(r)])
    class_claims = await read_class_claims(
        session, [c for r in records if (c := r.state.class_claim_id) is not None]
    )
    asking = [r for r in records if r.state.needs_new_class or r.state.audit_sample]
    draws = await read_newest_draws(
        session, [r.photo_key for r in asking], [r.crop_id for r in asking]
    )
    placements = await read_placements(session, project, records)
    imported = [r for r in records if r.state.import_ids]
    import_times = await read_import_times(
        session, [i for r in imported for i in r.state.import_ids or ()]
    )
    standalone = await read_standalone_items(
        session, [r.photo_key for r in imported], [r.crop_id for r in imported]
    )
    vector_states = await read_embedding_states(session, project, [r.item_key for r in records])
    out: dict[int, ItemProvenance] = {}
    for r in records:
        note = draws.get((r.crop_id, ClaimKind.NEEDS_NEW_CLASS.value))
        audit = draws.get((r.crop_id, ClaimKind.AUDIT_SAMPLED.value))
        out[r.item_key] = ItemProvenance(
            analysers={i: analysers[i] for i in analyser_ids(r) if i in analysers},
            class_claim=class_claims.get(r.state.class_claim_id)
            if r.state.class_claim_id is not None
            else None,
            new_class_note=note[1].get('note') if note and r.state.needs_new_class else None,
            audit_draw=None
            if audit is None or not r.state.audit_sample
            else AuditDrawRecord(
                audit[1].get('batch_id'),
                audit[0],
                audit[1].get('label_name'),
                audit[1].get('label_source'),
            ),
            cluster=placements.get(r.item_key),
            embedding_states=vector_states.get(r.item_key, {}),
            imported_at=min(
                (import_times[i] for i in r.state.import_ids or () if i in import_times),
                default=None,
            ),
            standalone_region=r.crop_id in standalone,
        )
    return out
