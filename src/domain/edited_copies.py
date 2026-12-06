"""The edited-copy rule: an edit made in another app stacked with its unedited original.

A photo is the edit of another when the two were taken within :data:`WINDOW_SECONDS` seconds with the
same camera, the edit carries the tag of an editing program (``photo_capture.software``, the EXIF
``Software`` tag or XMP ``CreatorTool``), the other carries none or the camera's own, and the two
image vectors have a cosine at or above the cut of the library's encoder. A burst (same time, same camera,
same software) is never a pair: only the edit looks for an original, and it joins one candidate: the one
taken closest to its own capture time, then the one it matches best. An editing program keeps the capture
time to the subsecond (EXIF ``SubSecTimeOriginal``) while burst frames differ in it, and the whole-frame
cosine alone prefers a neighbour frame for 11 of the kit's 30 burst edits, so time decides first and the
edit of burst frame k never stacks with frame k + 1.

The cut is measured per encoder on the kit's ``edited`` set (``scripts/bench/_eval_sets_edited.py``): the
measurement, its method and its curve against distinct public photos are ``docs/benchmarks/edited_copy_cut.json``,
and ``tests/domain/test_edited_copy_rule.py`` keeps this table equal to it. A library whose encoder has no entry
in :data:`EDITED_COPY_CUT_BY_ENCODER` (a new encoder, before it is measured) is not scanned: the pass refuses
instead of guessing a cut.
Nothing here reads the database.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

NEAR_COPY: Final = 'near_copy'
EDITED_COPY: Final = 'edited_copy'
WINDOW_SECONDS: Final = 2

EDITED_COPY_CUT_BY_ENCODER: Final[Mapping[str, float]] = MappingProxyType(
    {'pe': 0.85, 'mobileclip': 0.93}
)
"""The image-vector cosine at or above which an edit and its original are one stack, per encoder name
(``pe``, ``mobileclip``; ``src/services/core_encoder.py``), from ``docs/benchmarks/edited_copy_cut.json``.
MobileCLIP's 0.93 is the small-scale measurement of ``artifacts_local/reports/ch9/mc_edited_copies_cut.md``
(150 edited copies and 48 burst-frame edits all at or above it, no distinct public photo pair at or above
it). Every encoder ``core_encoder.CoreKey`` names has an entry, which ``tests/domain/test_edited_copy_rule.py``
keeps true."""

_VERSION_ONLY: Final = re.compile(r'^\d+(\.\d+)*$')
_VERSION_WORD: Final = re.compile(r'^(ver(sion)?\.?\s*|v)\s*\d', re.IGNORECASE)
_FIRMWARE_CODE: Final = re.compile(r'^(?=[A-Z0-9]*\d)[A-Z0-9]{5,}$')


class EditedCopyCutMissingError(LookupError):
    """The encoder has no measured edited-copy cut, so the pass does not run."""


def edited_copy_cut(encoder: str, table: Mapping[str, float] | None = None) -> float:
    """The cut of ``encoder``.

    Raises:
        EditedCopyCutMissingError: ``encoder`` has no entry (fail closed).
    """
    cuts = EDITED_COPY_CUT_BY_ENCODER if table is None else table
    try:
        return cuts[encoder]
    except KeyError:
        msg = f'no edited-copy cut is measured for the encoder {encoder!r}'
        raise EditedCopyCutMissingError(msg) from None


def is_unedited(software: str | None, model: str | None) -> bool:
    """``True`` when ``software`` is no tag or the camera's own: an OS version (``17.1.2``), a firmware
    version (``Ver.1.10``, ``v1.0.3``), a firmware code (``G991BXXU5CVL1``) or a text holding the camera
    model or the word firmware. Any other text is the name of a program that edited the file."""
    text = (software or '').strip()
    if not text:
        return True
    if _VERSION_ONLY.match(text) or _VERSION_WORD.match(text) or _FIRMWARE_CODE.match(text):
        return True
    lowered = text.lower()
    own = (model or '').strip().lower()
    return 'firmware' in lowered or (len(own) >= 3 and own in lowered)


def is_edit_of(edit_software: str | None, original_software: str | None, model: str | None) -> bool:
    """``True`` when the first tag is an editing program's and the second is no tag or the camera's own.
    Two edited tags, two unedited ones or equal tags are not a pair: neither side is then the original."""
    if edit_software == original_software:
        return False
    return not is_unedited(edit_software, model) and is_unedited(original_software, model)


def best_original(
    candidates: Iterable[tuple[int, float, float]], cut: float
) -> tuple[int, float] | None:
    """Of the candidates ``(photo_key, cosine, seconds between the capture times)`` at or above ``cut``,
    ``(photo_key, cosine)`` of the one taken closest in time, then the highest cosine, then the lowest
    key; ``None`` when none reaches the cut."""
    reaching = [c for c in candidates if c[1] >= cut]
    if not reaching:
        return None
    key, cosine, _gap = min(reaching, key=lambda c: (c[2], -c[1], c[0]))
    return key, cosine
