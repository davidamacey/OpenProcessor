"""The deployment ceiling of text on an object (``OP_IDENTITY_TEXT_MAX_MODE``).

A project asks for a mode through its policy row; the mode it gets is the lower of that and this
ceiling. ``off`` reads, stores, shows, searches and exports no text on an object; ``raw`` stores the
reading as text. Read live on every call, like ``OP_FACES_ENABLED``: a malformed value raises
``EnvError`` rather than guessing a privacy setting, and startup refuses it.
"""

from __future__ import annotations

from typing import Literal

from src.config.env import env_choice


IdentityTextMode = Literal['off', 'raw']

#: Weakest first: the index of a mode is its rank.
MODES: tuple[IdentityTextMode, ...] = ('off', 'raw')
CEILING_ENV = 'OP_IDENTITY_TEXT_MAX_MODE'
DEFAULT_CEILING: IdentityTextMode = 'raw'


def identity_text_ceiling() -> IdentityTextMode:
    """The deployment ceiling; ``EnvError`` naming the variable when it is set to something else."""
    return env_choice(CEILING_ENV, MODES, DEFAULT_CEILING)


def lower_mode(a: IdentityTextMode, b: IdentityTextMode) -> IdentityTextMode:
    return min(a, b, key=MODES.index)


def effective_mode(project_mode: str | None) -> IdentityTextMode:
    """The mode a project gets: the lower of its policy row and the ceiling. ``None`` is a project
    with no policy row, which reads as ``off``."""
    row: IdentityTextMode = 'off' if project_mode is None else _known(project_mode)
    return lower_mode(row, identity_text_ceiling())


def _known(mode: str) -> IdentityTextMode:
    for known in MODES:
        if mode == known:
            return known
    raise ValueError(f'unknown identity text mode {mode!r}')
