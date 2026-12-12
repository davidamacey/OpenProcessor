"""The deployment ceiling of plate text (``OP_IDENTITY_TEXT_MAX_MODE``).

A project asks for a mode through its policy row; the mode it gets is the lower of that and this
ceiling. ``off`` reads, stores, shows, searches and exports no plate text; ``raw`` stores the
reading as text. A project with no policy row asks for ``raw``: plate text is ordinary photo
data and is read by default (owner decision, 6 December 2026). The ceiling ``off`` forces ``off``
everywhere. Read live on every call, like ``OP_FACES_ENABLED``: a malformed value raises
``EnvError`` rather than guessing a privacy setting, and startup refuses it.
"""

from __future__ import annotations

from typing import Literal

from src.config.env import env_choice


PlateTextMode = Literal['off', 'raw']

#: Weakest first: the index of a mode is its rank.
MODES: tuple[PlateTextMode, ...] = ('off', 'raw')
CEILING_ENV = 'OP_IDENTITY_TEXT_MAX_MODE'
DEFAULT_CEILING: PlateTextMode = 'raw'

PLATE_DETECTOR_MODEL = 'plate_detector'
"""The Triton model that finds the plates; plate reading is unavailable without it."""
PLATE_READER_MODEL = 'plate_reader'
"""The line reader the pair reads beside PP-OCR; without it PP-OCR reads alone (``ocr_only``)."""


def plate_text_ceiling() -> PlateTextMode:
    """The deployment ceiling; ``EnvError`` naming the variable when it is set to something else."""
    return env_choice(CEILING_ENV, MODES, DEFAULT_CEILING)


def lower_mode(a: PlateTextMode, b: PlateTextMode) -> PlateTextMode:
    return min(a, b, key=MODES.index)


def effective_mode(row_mode: str | None) -> PlateTextMode:
    """The mode a project gets: the lower of its policy row and the ceiling. ``None`` is a project
    with no policy row, which reads as ``raw`` (plate text is read by default; the ceiling
    ``off`` or a row ``off`` turns it off). The one rule every reader of the mode goes through."""
    row: PlateTextMode = 'raw' if row_mode is None else _known(row_mode)
    return lower_mode(row, plate_text_ceiling())


def _known(mode: str) -> PlateTextMode:
    for known in MODES:
        if mode == known:
            return known
    raise ValueError(f'unknown plate text mode {mode!r}')
