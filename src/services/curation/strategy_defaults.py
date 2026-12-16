"""Shared-settings default resolution for the curation-strategy axes.

Split out of :mod:`src.services.curation.strategy_registry` (which grew
past the pre-commit 700-LOC ratchet once this landed) rather than
grandfathered onto that file — this is a genuinely separate concern:
:mod:`strategy_registry` builds the full ``GET /methods`` payload (every
axis's entries, status, field coverage); this module answers one narrow
question, "what id should axis X resolve to right now," backed by the
single shared curation-settings document
(``src.services.curation.settings_store.get_curation_settings``).

:func:`resolve_effective_default` is re-exported from
``strategy_registry`` (and imported directly from here by
``review_sorts.py`` / the clustering orchestrator / the settings router)
so it remains the ONE function both ``GET /methods``'s per-axis
``default`` flag and every real endpoint's omitted-param resolution call
— see docs/design/curation_api_contract.md's settings section for the
full list of call sites.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from src.config.database import DatabaseConfigError
from src.core.logging import get_logger


if TYPE_CHECKING:
    from src.schemas.curation.project_features import ProjectFeatures

logger = get_logger(__name__)


def _hardcoded_default_for_axis(axis: str) -> str | None:
    """The pre-settings-feature hardcoded default id for ``axis`` --
    :func:`resolve_effective_default`'s fallback when no shared-settings
    override applies. Only the axes the shared-defaults feature
    covers have an entry; every other
    axis (``score``/``overlay``/``export``) has no single-id "default"
    concept and returns ``None`` here, same as before this feature
    existed.

    ``'sort'`` deliberately returns ``None`` -- there has never been one
    hardcoded default sort id for the whole axis, only a per-tab mapping
    (``_TAB_DEFAULTS`` in :mod:`src.services.curation.review_sorts`).
    The per-tab defaults are untouched; a shared-settings override for
    ``'sort'`` is an *additional*, opt-in global choice layered on top
    (see :mod:`src.services.curation.review_sorts`'s ``build_sort``),
    not a replacement for them.
    """
    if axis == 'detection_profile':
        from src.services.detection.profile_registry import get_active_region_profile

        active = get_active_region_profile()
        return active.name if active is not None else None
    if axis == 'prompt_pack':
        from src.services.labeling.vlm_prompts import active_prompt_pack

        return active_prompt_pack().name
    if axis == 'vlm':
        from src.services.curation.vlm_strategies import active_default_id

        return active_default_id()
    return None


async def _advertised_ids_for_axis(
    axis: str, features: ProjectFeatures | None = None
) -> frozenset[str]:
    """Every id currently selectable for ``axis`` -- what a shared-settings
    override must belong to for :func:`resolve_effective_default` to honor
    it rather than falling back. For ``'sort'`` this deliberately excludes
    the ``'shadow'``/``'disabled'`` entries (and the ``'default'``
    sentinel) -- an override that names a not-yet-selectable sort would
    otherwise silently break every tab's queue instead of falling back."""
    if axis == 'sort':
        from src.services.curation import project_features
        from src.services.curation.review_sorts import get_review_sorts

        chosen = await project_features.current() if features is None else features
        return frozenset(
            sort_id
            for sort_id, rs in get_review_sorts(chosen).items()
            if sort_id != 'default' and rs.status in ('stable', 'experimental')
        )
    if axis == 'detection_profile':
        from src.services.detection.profile_registry import get_profiles

        return frozenset(get_profiles())
    if axis == 'prompt_pack':
        from src.services.labeling.vlm_prompts import available_prompt_packs

        return frozenset(available_prompt_packs())
    if axis == 'vlm':
        from src.services.curation.vlm_strategies import advertised_ids

        return advertised_ids()
    return frozenset()


# Axes a shared-settings override can actually change. Deliberately a subset of every axis
# GET /methods advertises: 'score'/'overlay'/'export' have no
# single-selectable-id "default" concept a shared override could apply to
# today (score/overlay are additive, not mutually-exclusive choices; export
# has exactly one kind), so PUT /curation/settings rejects them rather than
# silently accepting a value nothing will ever honor.
#
# 'detection_profile' is in this set because the detection worker hot-reloads its active
# profile via the config store's quiesce-and-swap instead of only reading
# OP_REGION_PROFILE at startup, so a PUT here actually changes what runs.
# 'vlm' is the third config-store axis: an endpoint activation per
# project (``src.services.config_store.vlm_activation``).
# 'prompt_pack', 'detection_profile' and 'vlm' are special-cased in
# ``src.routers.curation.settings`` -- their PUT delegates to the config
# store's activation (§3.6/§3.7) rather than writing into this module's
# settings-doc ``defaults`` map. The activation record is the only source of
# truth for them (:data:`CONFIG_STORE_AXES`): a settings-doc key of the same
# name is never read, so it cannot override the active pack for a run that
# omitted ``prompt_pack``.
CONFIG_STORE_AXES: frozenset[str] = frozenset({'prompt_pack', 'detection_profile', 'vlm'})

SETTABLE_DEFAULT_AXES: frozenset[str] = frozenset(
    {'sort', 'prompt_pack', 'detection_profile', 'vlm'}
)


async def resolve_effective_default(
    axis: str,
    *,
    settings_doc: dict[str, Any] | None = None,
    features: ProjectFeatures | None = None,
) -> str | None:
    """The effective default strategy id for ``axis`` right now.

    Looks up the shared curation-settings document's ``defaults.get(axis)``
    (see ``src.routers.curation.settings`` / ``GET,PUT /curation/settings``);
    if that override is present AND still a currently-advertised id for
    this axis, returns it. Otherwise falls back to ``axis``'s hardcoded
    default constant (:func:`_hardcoded_default_for_axis`) -- the same
    fallback this axis used before the shared-settings feature existed, so
    an operator who never touches ``PUT /curation/settings``, or whose
    stored override has since become invalid (the axis id it names is no
    longer advertised), sees byte-identical behavior to before this
    function existed.

    ``settings_doc``, if given, is used instead of fetching -- lets a
    caller resolving several axes in one request (``get_registry``) read
    the settings document exactly once and reuse it, rather than issuing
    one lookup per axis for what is, by construction, always
    the same document.

    This is the ONE place both ``GET /methods``'s per-axis ``default``
    flag and every real endpoint that applies an omitted axis param must
    call -- see docs/design/curation_api_contract.md's settings section
    for the exact call sites.
    """
    hardcoded = _hardcoded_default_for_axis(axis)
    if axis not in SETTABLE_DEFAULT_AXES or axis in CONFIG_STORE_AXES:
        # Read-only axis, or one the config store owns: a stored override
        # (e.g. from before the axis moved) must not change what is active.
        return hardcoded
    if settings_doc is None:
        try:
            from src.services.curation.settings_store import get_curation_settings

            settings_doc = await get_curation_settings()
        except (SQLAlchemyError, DatabaseConfigError) as exc:
            # The settings read is the database's: its outage degrades the advertised default to the built-in one.
            logger.warning('curation_settings_resolve_default_failed', axis=axis, error=str(exc))
            return hardcoded

    override = (settings_doc.get('defaults') or {}).get(axis)
    if not override:
        return hardcoded
    if override in await _advertised_ids_for_axis(axis, features):
        typed: str | None = override
        return typed
    return hardcoded


class UnknownStrategyError(ValueError):
    """A per-call strategy override named an id this axis doesn't advertise."""

    def __init__(self, axis: str, requested: str, valid: frozenset[str]) -> None:
        self.axis = axis
        self.requested = requested
        self.valid = sorted(valid)
        super().__init__(f'unknown {axis} {requested!r}; valid ids: {self.valid}')


async def resolve_strategy_selection(axis: str, requested: str | None) -> str | None:
    """Per-call selection for ``axis``: an explicit ``requested`` id wins
    for this call only (never written to the settings doc) but must be a
    currently-advertised id -- otherwise :class:`UnknownStrategyError`,
    never a silent fallback. ``None`` resolves exactly like an omitted
    param always has: :func:`resolve_effective_default`."""
    if requested is None:
        return await resolve_effective_default(axis)
    valid = await _advertised_ids_for_axis(axis)
    if requested not in valid:
        raise UnknownStrategyError(axis, requested, valid)
    return requested


__all__ = [
    'CONFIG_STORE_AXES',
    'SETTABLE_DEFAULT_AXES',
    'UnknownStrategyError',
    'resolve_effective_default',
    'resolve_strategy_selection',
]
