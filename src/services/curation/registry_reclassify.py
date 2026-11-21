"""Registry-growth reclassification of unmatched VLM answers, on the record.

An answer the registry could not resolve is a ``class_opinions`` row of source ``vlm`` with outcome
``unmatched`` and the answer text in ``raw_label`` (``GET /curation/review/unmatched_terms`` counts
them). Once an operator grows the registry, or the active prompt pack gains synonyms, this pass
resolves each distinct unresolved text again with the resolver the live labeler uses
(:func:`~src.services.labeling.vlm_class_names.resolve_class_name`) and rewrites the opinion of the
items that carry a text that now resolves as outcome ``reclassified`` with the class name. It is a
machine opinion: the fold ranks it, it never sets ``class_validated``, and an item a person decided,
a validated import's item and a holdout item are left out by the lock predicate
(:data:`~src.db.queries.rerun_locks.CLASS_LOCKED`), read again under the item locks.

Idempotent: a rewritten opinion is no longer ``unmatched``, so a second run finds nothing. Resumable
for the same reason. A chunk is one transaction (the items locked, the opinions upserted, the items
folded), so an interruption loses at most the chunk in flight.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config import CurationConfig, get_curation_config
from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos.items import lock_items
from src.db.repos.reclassify_reads import UnmatchedLabel, unmatched_chunk, unmatched_labels
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.services.curation.vlm_rows import opinion_row
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.clients.curation_opensearch import ClassRegistryFile
    from src.services.labeling.vlm_prompts import PromptPack

logger = get_logger(__name__)

CHUNK = 1000
"""Items rewritten per transaction."""
_CONFIDENCE_LEVELS = frozenset({'high', 'medium', 'low'})


@dataclass
class ReclassifyResult:
    dry_run: bool
    labels: int = 0
    matched_labels: int = 0
    scanned: int = 0
    matched: int = 0
    converted: int = 0
    by_class: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            'dry_run': self.dry_run,
            'labels': self.labels,
            'matched_labels': self.matched_labels,
            'scanned': self.scanned,
            'matched': self.matched,
            'converted': self.converted,
            'by_class': dict(self.by_class.most_common()),
        }


def active_name_to_id(registry: ClassRegistryFile) -> dict[str, int]:
    """``{class_name: class_id}`` for non-deprecated registry classes only: a deprecated id must
    never be assigned."""
    return {c.class_name: c.class_id for c in registry.classes if not c.deprecated}


def _resolver(
    name_to_id: dict[str, int], pack: PromptPack
) -> Callable[[UnmatchedLabel], str | None]:
    from src.services.labeling.vlm_class_names import resolve_class_name

    def resolve(label: UnmatchedLabel) -> str | None:
        raw = label.raw_label.strip()
        if not raw:
            return None
        conf = label.confidence if label.confidence in _CONFIDENCE_LEVELS else None
        return resolve_class_name(raw, name_to_id, confidence=conf, pack=pack)  # type: ignore[arg-type]

    return resolve


async def _rewrite_chunk(
    label: UnmatchedLabel, class_name: str, class_id: int, skip: set[int]
) -> tuple[int, int]:
    """Rewrite one chunk of the items that carry ``label``; returns ``(offered, rewritten)``. An item
    the locked read no longer offers (a person decided it meanwhile) is added to ``skip``."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        first = await unmatched_chunk(session, project, label, skip=sorted(skip), limit=CHUNK)
        if not first:
            return 0, 0
        held = await lock_items(session, [o.item_key for o in first])
        now = await unmatched_chunk(
            session, project, label, skip=sorted(skip), only=held, limit=len(held)
        )
        skip.update({o.item_key for o in first} - {o.item_key for o in now})
        if not now:
            return len(first), 0
        rows = [
            {
                'item_key': o.item_key,
                'analyser_id': o.analyser_id,
                **opinion_row(
                    outcome='reclassified',
                    class_name=class_name,
                    class_id_hint=class_id,
                    confidence_cat=label.confidence,
                    raw_label=label.raw_label,
                ),
            }
            for o in now
        ]
        await apply(
            session,
            project,
            results=[ResultWrite('class_opinions', rows)],
            item_keys=[o.item_key for o in now],
            context=await fold_context(session, project),
        )
        return len(first), len(now)


async def reclassify_unmatched(
    *,
    registry: ClassRegistryFile,
    pack: PromptPack | None = None,
    config: CurationConfig | None = None,
    dry_run: bool = True,
) -> ReclassifyResult:
    """Promote the unmatched VLM answers whose text now resolves to an active class.

    Args:
        registry: Class registry (only non-deprecated classes are targets).
        pack: Prompt pack supplying synonyms; defaults to the active pack.
        config: Supplies the prompt pack path.
        dry_run: Count the items that would change without writing.

    Returns:
        A :class:`ReclassifyResult` summary.
    """
    from src.services.labeling.vlm_prompts import active_prompt_pack

    # The docstring promises the active pack: the config-store-aware resolution, which falls back to
    # the env/file default itself when nothing is activated.
    active_pack = pack or active_prompt_pack(config or get_curation_config())
    name_to_id = active_name_to_id(registry)
    result = ReclassifyResult(dry_run=dry_run)
    if not name_to_id:
        logger.warning('registry_reclassify_no_active_classes')
        return result
    resolve = _resolver(name_to_id, active_pack)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        labels = await unmatched_labels(session, project)
    result.labels = len(labels)
    for label in labels:
        result.scanned += label.items
        class_name = resolve(label)
        if class_name is None:
            continue
        result.matched_labels += 1
        result.matched += label.items
        result.by_class[class_name] += label.items
        if dry_run:
            continue
        skip: set[int] = set()
        while True:
            offered, done = await _rewrite_chunk(label, class_name, name_to_id[class_name], skip)
            result.converted += done
            if not offered:
                break
        logger.info(
            'registry_reclassify_label',
            label=label.raw_label,
            class_name=class_name,
            converted=result.converted,
        )
    return result


__all__ = ['ReclassifyResult', 'active_name_to_id', 'reclassify_unmatched']
