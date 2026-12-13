"""Which kinds of phone hint a library may keep and serve, by its face switch.

A phone's hint is a second opinion read on the device, so it carries what the server's own readers would
carry: a ``quality`` hint is the capture quality of the faces in the photo (``faceCaptureQuality``), so it
follows the library's face switch (the face model is off for the library). ``text``, ``labels`` and
``aesthetics`` follow no switch: recognised text is ordinary text, stored and served whether or not it lies on a
plate (what plates do with it is the plate features' business). The store, the photo's detail and the faces
purge read this one map; the text purge names ``TEXT_KINDS``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.domain.phone_words import HintKind


FACE_KINDS: Final[frozenset[HintKind]] = frozenset({'quality'})
TEXT_KINDS: Final[frozenset[HintKind]] = frozenset({'text'})
ALL_KINDS: Final[frozenset[HintKind]] = frozenset({'text', 'labels', 'quality', 'aesthetics'})


def kept_kinds(*, faces_on: bool) -> frozenset[HintKind]:
    """The kinds a library keeps and serves while its face switch is as given."""
    return ALL_KINDS if faces_on else ALL_KINDS - FACE_KINDS
