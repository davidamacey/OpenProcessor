"""The words a stack is served with: one label per reason a stack exists (the frontend holds none)."""

from __future__ import annotations

from typing import Final


REASON_LABELS: Final[dict[str, str]] = {
    'near_copy': 'Near copies',
    'edited_copy': 'Edited copy',
    'raw_pair': 'RAW and JPEG',
}
ORIGINAL_LABEL: Final = 'The unedited original'
"""Served with the member that stands for an edited-copy stack: it has no editing program's tag."""


def reason_label(reason: str) -> str:
    """The served label of a stack reason.

    Raises:
        KeyError: ``reason`` is not one a stack can have.
    """
    return REASON_LABELS[reason]
