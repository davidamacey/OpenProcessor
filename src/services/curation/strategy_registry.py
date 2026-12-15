"""Single source of truth for ``GET /curation/methods``.

Clustering is not an axis here: ``POST /curation/projects/{project}/clusters/runs`` takes its
method in the request. Phase 1 adds placeholder entries for the new ``crop_scores/`` scorers
(``uniqueness`` / ``mistakenness`` / ``near_dup``). Their ``status`` tracks
the ``OP_SCORES_ENABLED`` feature flag: ``'disabled'`` until an operator
opts in, ``'shadow'`` (computed + logged, not selectable — ``OP_SCORES_SHADOW``)
once enabled-but-shadow, ``'experimental'`` once out of shadow. The frontend
renders only ``stable``/``experimental`` entries ("capability-
discovery linchpin"); ``shadow``/``disabled`` entries are never offered as a
``?sort=`` value.

A validation pass (2026-09-10) ran every method's
go/no-go validation protocol against the real ~350k-crop pool.
``VALIDATED_SCORERS`` below promotes the scorers whose *complete* gate
passed (no human-in-the-loop or GPU-training step left unexecuted) one
notch above the flag-driven status computed for the rest — i.e. from
``shadow`` to ``experimental`` while ``OP_SCORES_SHADOW`` is still set.
``mistakenness`` and ``uniqueness`` qualify today. ``mistakenness``'s full
gate (synthetic 5% label-flip AUROC >= 0.80 *and* precision@100 >= 0.50)
is a pure synthetic check with no human/GPU step, and both bars passed.
``uniqueness`` passed its cheap pre-screen on real data (Spearman
rho=0.38 vs >=0.25) and, as of the 2026-09-25 F8 acceptance pass, its
scores are computed and populated in production — promoted the same
notch as ``mistakenness`` (see :data:`VALIDATED_SCORERS`). ``near_dup``
passed its own pre-screen (100% class-coverage retention across a
0.95-0.99 threshold sweep) but its full gate still requires a step this
validation pass could not execute (50 manually-judged pairs per
threshold) — it stays at whatever the flag-driven status says
(``shadow``/``disabled``) until that step runs. This never overrides
``OP_SCORES_ENABLED=false`` (disabled stays disabled regardless of
validation history — the flag is a master kill switch, not a per-method
opt-in).

``GET /curation/methods`` reflects config, the flags and the static review-sort and scorer
registries, plus the record's field coverage (:mod:`src.services.curation.field_coverage`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from src.config.database import DatabaseConfigError
from src.core.logging import get_logger
from src.services.curation.axis_copy import axis_copy, detection_profile_strategies
from src.services.curation.field_coverage import coverage_total, field_coverage
from src.services.curation.strategy_builders import (
    _export_strategies,
    _overlay_strategies,
    _prompt_pack_strategies,
    _score_strategies,
    _sort_strategies,
)
from src.services.curation.strategy_defaults import SETTABLE_DEFAULT_AXES, resolve_effective_default
from src.services.curation.strategy_flags import (
    _scores_enabled,
    _scores_shadow,
    _select_diverse_enabled,
    _semantic_search_enabled,
    _viz_projection_enabled,
)
from src.services.curation.vlm_strategies import vlm_strategies
from src.services.embedding_spaces.readers import item_vector_field


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)


async def _settings_doc_or_none() -> dict[str, Any] | None:
    """The bound project's settings envelope; ``None`` when the database cannot be read, which makes every
    axis answer its built-in default (``resolve_effective_default``)."""
    from src.services.curation.settings_store import get_curation_settings

    try:
        return await get_curation_settings()
    except (SQLAlchemyError, DatabaseConfigError) as exc:
        logger.warning('curation_methods_settings_lookup_failed', error=str(exc))
        return None


async def get_registry(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """Full ``/curation/methods`` payload: every strategy across every axis.

    Each entry that declares a ``requires_field`` gets a ``field_coverage`` (``0`` when the record
    shows no item of the project carrying the field, else ``None``) and a ``field_coverage_total``
    (the project's item total), so the frontend can tell "coverage unknown" from "coverage zero".
    Entries with no ``requires_field`` (the ``'default'``/``'recent'`` sorts) always carry
    ``field_coverage: None``: coverage doesn't apply to a field every crop always has.
    """
    # Fetched once per request so every axis's 'default' flag below reflects a single consistent
    # settings-doc snapshot, and this endpoint issues one settings lookup total rather than one per axis.
    settings_doc = await _settings_doc_or_none()

    sort_default = await resolve_effective_default('sort', settings_doc=settings_doc)
    detection_profile_default = await resolve_effective_default(
        'detection_profile', settings_doc=settings_doc
    )
    prompt_pack_default = await resolve_effective_default('prompt_pack', settings_doc=settings_doc)

    strategies = [
        *_sort_strategies(sort_default),
        *_score_strategies(),
        *_overlay_strategies(await item_vector_field()),
        *_export_strategies(),
        *detection_profile_strategies(detection_profile_default),
        *_prompt_pack_strategies(prompt_pack_default),
        *await vlm_strategies(),
    ]

    fields = frozenset(e['requires_field'] for e in strategies if e.get('requires_field'))

    coverage = await field_coverage(session, project_id, fields)
    total = await coverage_total(session, project_id) if fields else None
    for entry in strategies:
        # Whether PUT /settings (and any per-run override) can select this
        # axis; read-only axes (e.g. detection_profile) only report state.
        entry['settable'] = entry['axis'] in SETTABLE_DEFAULT_AXES
        field = entry.get('requires_field')
        if field:
            entry['field_coverage'] = coverage.get(field)
            entry['field_coverage_total'] = total
        else:
            entry['field_coverage'] = None
            entry['field_coverage_total'] = None

    return {
        'strategies': strategies,
        'flags': {
            'scores_enabled': _scores_enabled(),
            'scores_shadow': _scores_shadow(),
            'select_diverse_enabled': _select_diverse_enabled(),
            'viz_projection_enabled': _viz_projection_enabled(),
            'semantic_search_enabled': _semantic_search_enabled(),
        },
        'axes': axis_copy(),
    }
