"""Write a passed node's class onto its other eligible members.

The members written are the node's snapshot-eligible members minus every member the node
has an answer for (an agreeing one already carries the VLM's class, a dissenting one keeps
its own answer), minus the members that left the root since the snapshot (*drifted*). If
more than ``1 - SAME_SCOPE_JACCARD`` of the node's eligible members drifted, the cluster
moved under the loop and the node is ``stale``: nothing is written. Otherwise the write is
one ``assist_propagated`` class opinion per member, carrying the operation's id (15a section 3.5),
so an item locked, validated, put in the holdout or excluded is skipped and counted, and a label a
person makes afterwards outranks the opinion in the fold. An item whose class the opinion would not
decide (its own VLM answer, an import suggestion or an open-vocabulary target ranks above it, 15a
section 4.2, or a class claim decides) is skipped and counted as *outranked*: the record counts only
the items the label shows on, and no row is left that a rollback would count as restored.

On a resume (``resuming``) the members that already carry this loop's write are counted as
written and not written again (a class write leaves the item in its cluster of the pinned
partition, so they are not drift either).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.fold_load import load_registry
from src.db.repos.records import crop_ids_propagated_by
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain.fold_class import opinion_decides
from src.domain.ingest_class_sources import PROPAGATED_CLASS_SOURCE
from src.domain.results import ClassOpinion
from src.services.curation.assist.apply import SAME_SCOPE_JACCARD
from src.services.curation.label_ops.record import write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.record.context import fold_context
from src.services.record.human import Act


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.fold_state import FoldSettings
    from src.domain.results import RegistrySnapshot
    from src.services.curation.assist.proposal import ClassAnswer
    from src.services.curation.assist_loop.partition import RootReader
    from src.services.curation.class_label import ItemLabel
    from src.services.record.human import Builder, Seen

PROPAGATE_ANALYSER = 'assist_propagate'
"""The analyser of the opinion rows: a classifier, so the detector lists never name it."""
SKIP_REASONS = ('dissent', 'drifted', 'locked', 'outranked')
"""Why a member of a passed node was not written."""
STALE_DRIFT = 1 - SAME_SCOPE_JACCARD
"""Share of a node's eligible members that may have left its root before it is stale."""


@dataclass
class PropagateResult:
    stale: bool
    drift: float
    written_ids: list[str] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    """``dissent``, ``drifted``, ``locked``, ``outranked``."""
    label_op_id: str | None = None
    """The label operation the write was recorded as; ``None`` when nothing was written."""


@dataclass
class Refused:
    """Members the write left alone, by reason."""

    locked: set[str] = field(default_factory=set)
    outranked: set[str] = field(default_factory=set)


@dataclass
class _Written:
    updated_ids: list[str]
    refused: Refused
    op_id: str | None


def _propagation_builder(
    label: ItemLabel,
    op_id: str,
    analyser_id: int,
    refused: Refused,
    *,
    registry: RegistrySnapshot,
    settings: FoldSettings,
) -> Builder:
    """The opinion each member is given: ``assist_propagated``, carrying the operation's id.

    A member a person owns, an import validated, or that sits in the holdout or the exclusions is
    left alone and counted in ``locked``. A member whose class the opinion would not decide in the
    fold (``opinion_decides``) is left alone and counted in ``outranked``. A claim a person makes
    later outranks the opinion in the fold, so no write-time guard is needed beyond that."""
    opinion = ClassOpinion(
        source='assist_propagated',
        analyser_name=PROPAGATE_ANALYSER,
        outcome='matched',
        created_at=datetime.now(UTC),
        class_name=label.class_name,
        class_id_hint=label.class_id,
        op_id=op_id,
        analyser_id=analyser_id,
    )

    def build(seen: Seen) -> Act:
        state = seen.state
        if (
            state.class_validated
            or state.holdout
            or state.excluded
            or (state.class_source or '').startswith('human')
        ):
            refused.locked.add(seen.view.crop_id)
            return Act()
        if not opinion_decides(seen.inputs, opinion, registry, settings):
            refused.outranked.add(seen.view.crop_id)
            return Act()
        row = {
            'item_key': seen.key,
            'source': 'assist_propagated',
            'analyser_id': analyser_id,
            'class_name': label.class_name,
            'class_id_hint': label.class_id,
            'outcome': 'matched',
            'op_id': uuid.UUID(op_id),
        }
        return Act(
            results=[ResultWrite('class_opinions', [row])],
            classified={
                'class_id': label.class_id,
                'class_name': label.class_name,
                'class_source': PROPAGATED_CLASS_SOURCE,
            },
        )

    return build


async def _write_recorded(ids: list[str], label: ItemLabel, job_id: uuid.UUID) -> _Written:
    """The class written onto ``ids`` as one recorded label operation of opinion rows."""
    if not ids:
        return _Written([], Refused(), None)
    refused = Refused()

    async def build_for(session: AsyncSession, op_id: str) -> Builder:
        analyser_id = await get_or_create_analyser(
            session, kind='classifier', name=PROPAGATE_ANALYSER, version='1', params={}
        )
        project = current_project_id()
        context = await fold_context(session, project)
        return _propagation_builder(
            label,
            op_id,
            analyser_id,
            refused,
            registry=await load_registry(session, project),
            settings=context.settings,
        )

    op = NewLabelOp(
        kind='assist_loop_propagate',
        writer=label.writer,
        class_name=label.class_name,
        class_id=label.class_id,
        target='crop_ids',
        selected=len(ids),
    )
    out = await write_recorded(ids, op=op, build_for=build_for, job_id=job_id)
    # A refused member's act is empty, so ``write_page`` never lists it as written.
    return _Written(list(out['updated_ids']), refused, out['op_id'])


async def _written_by(ids: Sequence[str], writer: str) -> set[str]:
    """The members that already carry an opinion of this loop's operations."""
    if not ids:
        return set()
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await crop_ids_propagated_by(session, project, ids, writer)


async def propagate_node(
    reader: RootReader,
    *,
    root_key: str,
    eligible: Sequence[str],
    answers: Mapping[str, ClassAnswer],
    label: ItemLabel,
    job_id: uuid.UUID,
    resuming: bool = False,
) -> PropagateResult:
    """Propagate ``label`` over the node whose snapshot-eligible members are ``eligible``."""
    dissent = sum(1 for a in answers.values() if a.class_name != label.class_name)
    candidates = [i for i in eligible if i not in answers]
    already = await _written_by(candidates, label.writer) if resuming else set()
    rest = [i for i in candidates if i not in already]
    where = await reader.root_of(rest) if rest else {}
    drifted = [i for i in rest if where.get(i) != root_key]
    drift = len(drifted) / len(eligible) if eligible else 0.0
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    skipped.update(dissent=dissent, drifted=len(drifted))
    if drift > STALE_DRIFT:
        return PropagateResult(stale=True, drift=round(drift, 4), skipped=skipped)
    ids = [i for i in rest if where.get(i) == root_key]
    written = await _write_recorded(ids, label, job_id)
    skipped['locked'] = len(written.refused.locked)
    skipped['outranked'] = len(written.refused.outranked)
    landed = set(written.updated_ids) | already
    return PropagateResult(
        stale=False,
        drift=round(drift, 4),
        written_ids=[i for i in eligible if i in landed],
        skipped=skipped,
        label_op_id=written.op_id,
    )


__all__ = ['SKIP_REASONS', 'STALE_DRIFT', 'PropagateResult', 'propagate_node']
