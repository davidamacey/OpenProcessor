"""Prompt-pack *resolution*: default/active pack selection and the config-store
integration (activation pinning, §3.6/§3.7). The packs are the built-in ones and the
stored documents; no pack is read from a file.

Split out of ``vlm_prompts.py`` (which stays domain-shape-only: the
``PromptPack`` dataclass and the built-in example packs) to stay under the
repo's 700-LOC pre-commit ratchet. ``vlm_prompts.py`` re-exports every name
here so every existing ``from src.services.labeling.vlm_prompts import
...`` call site keeps working unchanged.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from src.core.logging import get_logger


# a module-level `from
# src.services.labeling.vlm_prompts import PromptPack, ...` here is a
# circular import in a cold interpreter -- `vlm_prompts.py` imports this
# module back (for its re-export block) AFTER defining `PromptPack`/
# `BUILT_IN_PACKS`, so whichever module is imported
# FIRST works, but importing this module before `vlm_prompts` raises
# ImportError on the half-initialized `vlm_prompts` module (nothing
# imports this module first today, so this was latent, not yet
# triggered). `from __future__ import annotations` already makes every
# annotation below a deferred string, so `TYPE_CHECKING` is enough for
# static analysis; every runtime use imports lazily inside the function
# that needs it instead.
if TYPE_CHECKING:
    from src.services.labeling.vlm_prompts import PromptPack


logger = get_logger(__name__)


def resolve_prompt_pack() -> PromptPack:
    """The *default* :class:`PromptPack`: the built-in generic pack, which every project uses
    until it activates a stored pack (a deployment's own pack is a stored document; the upgrade
    imports the file packs a 0.7.0 install named in the environment)."""
    from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK

    return GENERIC_ITEM_PACK


def registered_prompt_packs() -> dict[str, PromptPack]:
    """The built-in packs, keyed by ``name`` (no stored packs)."""
    from src.services.labeling.vlm_prompts import BUILT_IN_PACKS

    return {p.name: p for p in BUILT_IN_PACKS}


def available_prompt_packs() -> dict[str, PromptPack]:
    """Every selectable pack, keyed by ``name``.

    Always includes the built-in packs (:data:`GENERIC_ITEM_PACK`, and the
    text-free :data:`GENERIC_REGION_PACK`) and every stored pack in the bound
    project's config-store snapshot (empty until a pack is stored, or
    on any process whose snapshot hasn't refreshed yet -- callers that
    need the latest cross-process state should
    ``await store.ensure_fresh(...)`` first). Stored packs cannot collide
    with each other by construction (name uniqueness is enforced at save-time).
    """
    packs = registered_prompt_packs()
    packs.update(_stored_packs())
    return packs


def _stored_packs() -> dict[str, PromptPack]:
    """The bound project's stored packs from the process-local config-store
    snapshot (no I/O -- this reads whatever the last ``refresh``/
    ``ensure_fresh`` cached). Malformed stored bodies are skipped with a
    logged warning rather than raised, the degrade-not-crash contract."""
    from src.services.config_store import get_config_store
    from src.services.labeling.vlm_prompts import PromptPack

    snapshot = get_config_store().current
    packs: dict[str, PromptPack] = {}
    for name, stored in snapshot.packs.items():
        try:
            packs[name] = PromptPack.from_dict({**stored.body, 'name': name})
        except (TypeError, ValueError) as exc:
            logger.warning('stored_prompt_pack_invalid', name=name, error=str(exc))
    return packs


def active_prompt_pack() -> PromptPack:
    """The config-store's *active* pack (§3.6) if one is activated and
    still present, else the built-in default (:func:`resolve_prompt_pack`).
    """
    from src.services.config_store import get_config_store

    snapshot = get_config_store().current
    ref = snapshot.active_pack
    # 'off' has no meaning for a required axis (the VLM always needs some
    # pack) -- treat it the same as "never activated": fall back to the
    # built-in default, same as clearing a legacy settings override did.
    if ref is None or ref == 'off':
        return resolve_prompt_pack()
    name, revision = ref
    # B1 fix: serve the pinned-at-activation revision, not `<name>`'s
    # current doc -- a PUT must not go live until a re-activate.
    pinned = snapshot.active_pack_body
    if pinned is not None and pinned.name == name:
        from src.services.labeling.vlm_prompts import PromptPack

        try:
            return PromptPack.from_dict({**pinned.body, 'name': name})
        except (TypeError, ValueError) as exc:
            logger.warning('active_prompt_pack_pinned_body_invalid', name=name, error=str(exc))
            # a decode failure on the
            # pinned body must not fail open to the unvalidated current
            # doc below either -- same reasoning as the missing-copy
            # case right after this block.
            return resolve_prompt_pack()
    if revision is not None:
        # N5 fix: the ref names a specific activated revision, but there
        # is no pinned copy for it (`_resolve_active_body` hit a genuine
        # 404 -- distinct from "no revision to pin", which never reaches
        # here since `revision` would be `None`). Falling back to
        # `available_prompt_packs().get(name)` would silently serve
        # `name`'s CURRENT, unvalidated doc under the active name --
        # exactly the B1 failure class this store exists to prevent.
        # Only reuse the current doc when it genuinely IS that same
        # revision (nothing lost); otherwise fail closed to the built-in
        # default and log loudly, since this should not happen in
        # steady state.
        stored_current = snapshot.packs.get(name)
        if stored_current is not None and stored_current.revision == revision:
            pack = available_prompt_packs().get(name)
            if pack is not None:
                return pack
        logger.error('active_prompt_pack_pinned_body_missing', name=name, revision=revision)
        return resolve_prompt_pack()
    pack = available_prompt_packs().get(name)
    return pack if pack is not None else resolve_prompt_pack()


def get_prompt_pack(name: str, *, revision: int | None = None) -> PromptPack | None:
    """The selectable pack called ``name``, or ``None`` if not configured.

    ``revision=<N>``: the *current* stored revision if it matches, else
    the pinned *activated* revision's copy (a per-run ``name@rev`` pinning
    the still-active-but-superseded revision, §3.7) -- ``None`` (honest)
    for any other revision this process hasn't cached. ``revision=None``:
    the *pinned* body when ``name`` is the store's active pack (B1
    -- every "active pack by name" caller must see
    :func:`active_prompt_pack`'s body, never an un-activated current
    doc); any other name resolves to its current doc, unchanged.
    """
    if revision is not None:
        from src.services.config_store import get_config_store

        snapshot = get_config_store().current
        stored = snapshot.packs.get(name)
        if stored is None or stored.revision != revision:
            pinned = snapshot.active_pack_body
            matches = pinned is not None and pinned.name == name and pinned.revision == revision
            stored = pinned if matches else None
        if stored is None:
            return None
        from src.services.labeling.vlm_prompts import PromptPack

        try:
            pack = PromptPack.from_dict({**stored.body, 'name': name})
        except (TypeError, ValueError) as exc:
            logger.warning('get_prompt_pack_stored_body_invalid', name=name, error=str(exc))
            return None
        # tag the EXACT revision this call
        # resolved -- explicitly pinned per-run (`name@rev`), which can
        # be a still-active-but-superseded revision or, per N7, the
        # current/latest one -- onto the returned instance so
        # `prompt_pack_stamp` can stamp the body that actually produced
        # the write, not whichever revision happens to be *activated* at
        # write time. `PromptPack` is a frozen dataclass with no such
        # field; `object.__setattr__` bypasses the frozen check for this
        # untracked, non-dataclass attribute (ignored by `__eq__`/
        # `__repr__`, so `inst._pack != pack` cache comparisons in
        # `get_vlm_labeler` are unaffected).
        object.__setattr__(pack, '_resolved_revision', stored.revision)
        return pack
    from src.services.config_store import get_config_store

    ref = get_config_store().current.active_pack
    if isinstance(ref, tuple) and ref[0] == name:
        return active_prompt_pack()
    return available_prompt_packs().get(name)


def prompt_pack_stamp(pack: PromptPack, *, revision: int | None = None) -> str:
    """``"<name>@<revision|sha12>"`` provenance stamp for ``vlm_prompt_pack``
    -- every VLM write site stamps this
       onto the item it wrote so a later audit can tell which pack produced
       the write.

       ``revision``, when given, is the revision that was ACTUALLY resolved
       and served for this call: a caller
       that pinned a per-run ``name@<revision>`` (including a draft revision
       that was never activated -- exactly §3.7's motivating per-run-pin
       workflow) must pass that resolved revision through here, or every
       write it produces gets mis-stamped with whatever the *active*
       revision happens to be, not the body that actually produced the
       write. When ``revision`` is omitted (the "default/active pack" call
       sites, which never resolve a revision independently of the store's
       own active ref), the stamp falls back to matching ``pack`` against
       the store's currently *activated* pack, unchanged from before this
       fix. Otherwise (a built-in pack, or a name the store has no
       revision for) a content hash distinguishes two edits of the same
       name.
    """
    if revision is None:
        # `get_prompt_pack(name, revision=N)` tags the pack it resolved
        # with the exact revision it served (N2 fix) -- prefer that over
        # re-deriving from the store's active ref, so a caller that
        # already resolved the pack (and cannot re-thread the revision
        # through several layers) still stamps correctly.
        revision = getattr(pack, '_resolved_revision', None)
    if revision is not None:
        return f'{pack.name}@{revision}'
    from src.services.config_store import get_config_store

    ref = get_config_store().current.active_pack
    if isinstance(ref, tuple):
        name, active_revision = ref
        if name == pack.name and active_revision is not None:
            return f'{pack.name}@{active_revision}'
    digest = hashlib.sha256(json.dumps(pack.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
    return f'{pack.name}@{digest}'


__all__ = [
    'active_prompt_pack',
    'available_prompt_packs',
    'get_prompt_pack',
    'prompt_pack_stamp',
    'resolve_prompt_pack',
]
