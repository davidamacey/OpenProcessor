"""The claims that hold a reading of text on an object, and how the purge empties them.

Two kinds carry a reading in their payload: ``box_text_set`` (a person typed the text of a box) and
``box_created`` (a person drew a box with its text). A purge removes the reading and keeps the claim:
its id is its rank in every fold layer, in the pin of the item's box, in the order of undo and in the
revision counters, so a claim with no text stays exactly where it was and only the text columns of the
fold change. An emptied claim has ``text`` set to ``None``; the fold ignores it as a reading
(:mod:`src.domain.fold_boxes`), and an empty string stays a typed "no text".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain.claim_kinds import ClaimKind


if TYPE_CHECKING:
    from collections.abc import Mapping

TEXT_KINDS: Final = (ClaimKind.BOX_TEXT_SET, ClaimKind.BOX_CREATED)
"""The claim kinds whose payload has a ``text`` field."""


def holds_reading(kind: ClaimKind, payload: Mapping[str, Any]) -> bool:
    """Whether a claim of ``kind`` with this stored payload holds a reading: a non-empty text."""
    return kind in TEXT_KINDS and bool(payload.get('text'))


def without_reading(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The payload with its text removed (``None``); every other field as it was."""
    return {**payload, 'text': None}
