"""Which kinds of phone hint a library may keep, serve and must purge, by its privacy switches.

A phone's hint is a second opinion read on the device, so it carries what the server's own readers would
carry: a ``quality`` hint is the capture quality of the faces in the photo (``faceCaptureQuality``), so it
follows the library's face switch; a ``text`` hint is lines of text with boxes and may hold a plate, which a
phone cannot tell apart from other text, so it follows the library's plate-text mode (kept while it is not
``off``). ``labels`` and ``aesthetics`` describe the picture as a whole and follow no switch. The store, the
photo's detail and the purges all read this one map.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.domain.phone_words import HintKind


FACE_KINDS: Final[frozenset[HintKind]] = frozenset({'quality'})
TEXT_KINDS: Final[frozenset[HintKind]] = frozenset({'text'})
ALL_KINDS: Final[frozenset[HintKind]] = frozenset({'text', 'labels', 'quality', 'aesthetics'})


def kept_kinds(*, faces_on: bool, text_on: bool) -> frozenset[HintKind]:
    """The kinds a library keeps and serves while its face switch and its plate-text mode are as given."""
    return (
        ALL_KINDS
        - (frozenset() if faces_on else FACE_KINDS)
        - (frozenset() if text_on else TEXT_KINDS)
    )
