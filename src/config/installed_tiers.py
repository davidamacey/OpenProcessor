"""The tiers the installer set up (``OP_TIERS``, written to ``.env`` by ``setup-openprocessor.sh``).

Unset or blank means a deployment the installer did not manage (a checkout, a test harness): every
tier counts as installed and nothing is refused.
"""

from __future__ import annotations

from src.config.env import env_optional_str


PROJECT_TIERS = ('curation', 'vlm', 'trainer')
# The installer's TIER_LIST order (setup-openprocessor.sh): the command it is told reads the same.
TIER_ORDER = ('core', 'curation', 'segmenter', 'vlm', 'trainer', 'cropwright', 'render')


def installed_tiers() -> tuple[str, ...] | None:
    """The installed tiers in installer order, or ``None`` when the install is not managed."""
    raw = env_optional_str('OP_TIERS')
    if raw is None:
        return None
    return tuple(t for t in (part.strip() for part in raw.split(',')) if t)


def workspace_tiers_missing() -> tuple[str, ...]:
    """The project tiers a workspace needs that the install lacks (empty when none is missing)."""
    installed = installed_tiers()
    if installed is None:
        return ()
    return tuple(t for t in PROJECT_TIERS if t not in installed)


def tiers_command_list() -> str:
    """The ``--tiers`` value that adds the missing project tiers to the installed ones."""
    wanted = {*(installed_tiers() or ()), *workspace_tiers_missing()}
    return ','.join(sorted(wanted, key=lambda t: TIER_ORDER.index(t) if t in TIER_ORDER else 99))
