"""What a burned copy of a picture holds, and the key that says when it is out of date (plan 15 section 4.10).

A picture that leaves the account (a share's, a share download, a library zip, a print export) is a server-made copy
with the blur or the cover in its pixels. This module is the pure part: :func:`styles` gives one action per subject
for what is being sent (the stricter rule for a file that leaves through a share), :func:`box_digest` is the box
revision of a copy's key, and :func:`pixel_rects` turns the normalized boxes into the pixel rectangles the renderer
draws. The pixels themselves are drawn in :mod:`src.services.privacy.redaction_render`.

The digest holds the content of the picture, the styles, the recipe and the boxes the styles cover, and nothing
else: a change of the retention days, of a plate text mode or of any other setting leaves it where it was, while a
moved box, a changed action, an edited file or a new recipe makes a new key.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, get_args

from src.domain.privacy_display import (
    Action,
    PrivacyRowError,
    PrivacyValues,
    Subject,
    effective_action,
    share_file_action,
)
from src.domain.redaction_track import STYLE_OF_ACTION, Box, Kind, Style


if TYPE_CHECKING:
    from collections.abc import Iterable

Send = Literal['share', 'share_file', 'export']
"""What is being sent: a share's picture (its ``shares`` action), a file that leaves through a share (the stricter
of ``shares`` and ``exports``), or a file of the library's own export (its ``exports`` action)."""

OUTBOUND_COVERS_ENABLED: Final = False
"""Whether anything that leaves the account (a share's pictures and video, a share or library zip, a print export)
is made with the blur or cover burned in. Owner decision 13 Dec 2026: off for 0.8.0, parked until the share-privacy
design is revisited. While it is off :func:`styles` answers ``show`` for every send, so no copy is asked for, made or
served and a send is the plain picture (the share's own location and metadata rules still apply); the burn pipeline
(the ``privacy_redact`` and ``privacy_video_burn`` jobs, the copy ledger, the renderers) stays in the tree and is
tested with the switch turned on. What the owner sees in the app is not affected: it is drawn at display time."""
REDACTION_VERSION: Final = 1
"""The recipe of a picture copy: raised with any change of what a copy holds (the blur, the fill, the sizes)."""
OUTBOUND_KEEP_UNUSED_DAYS: Final = 30
"""A copy nobody has been served for this long is removed by the sweep."""
FAILED_KEEP_DAYS: Final = 1
"""A failed copy is removed by the sweep after this long."""
RETRY_AFTER_S: Final = 3600
"""A failed or never-finished copy is made again when it is asked for after this long."""
BOX_DECIMALS: Final = 4
"""Boxes enter the digest rounded to this many decimals, so a float written twice is one key."""
BLUR_MIN_RADIUS: Final = 8.0
BLUR_RADIUS_SHARE: Final = 0.15
"""The blur's radius (the Gaussian's standard deviation) is this share of the box's shorter side, at least
:data:`BLUR_MIN_RADIUS` pixels."""

FAILURE_SOURCE_MISSING: Final = 'source_missing'
FAILURE_SOURCE_CHANGED: Final = 'source_changed'
FAILURE_RENDER: Final = 'render_failed'
FAILURES: Final = (FAILURE_SOURCE_MISSING, FAILURE_SOURCE_CHANGED, FAILURE_RENDER)
"""The closed reasons a picture copy ends ``failed``."""

PENDING_ANALYSIS: Final = 'waiting_for_analysis'
PENDING_RENDER: Final = 'rendering'
"""Why a copy is pending: the analysis that finds the boxes has not settled, or the copy is being made."""

PENDING_WORDS: Final = {
    PENDING_ANALYSIS: 'This picture is still being checked for faces and plates. Try again in a moment.',
    PENDING_RENDER: 'This picture is being prepared with faces and plates covered. Try again in a moment.',
}
FAILED_WORDS: Final = {
    FAILURE_SOURCE_MISSING: 'This picture could not be prepared because its file is gone.',
    FAILURE_SOURCE_CHANGED: 'This picture could not be prepared because its file changed. Scan the library again.',
    FAILURE_RENDER: 'This picture could not be prepared with faces and plates covered. It will be tried again later.',
}
"""The sentences a share answers with while a copy is pending or after it failed, by reason (US English)."""


@dataclass(frozen=True)
class Styles:
    """One action per subject for one send; ``show`` leaves the subject alone."""

    face: Action = 'show'
    plate: Action = 'show'

    @property
    def text(self) -> str:
        """The canonical text a copy's key holds: ``face=<action>;plate=<action>``."""
        return f'face={self.face};plate={self.plate}'

    @property
    def is_show(self) -> bool:
        return self.face == 'show' and self.plate == 'show'

    def by_kind(self) -> dict[Kind, Style]:
        """The subjects that are drawn over, with their style (``hide`` is the style ``cover``)."""
        out: dict[Kind, Style] = {}
        subjects: tuple[tuple[Kind, Action], ...] = (('face', self.face), ('plate', self.plate))
        for kind, action in subjects:
            style = STYLE_OF_ACTION[action]
            if style is not None:
                out[kind] = style
        return out

    def only(self, *, faces_on: bool, plates_on: bool) -> Styles:
        """The styles with the subject of a switched-off feature set back to ``show``: nothing is found or shown
        for it (plan 15 section 4.2)."""
        return Styles(self.face if faces_on else 'show', self.plate if plates_on else 'show')


def outbound_action(
    values: PrivacyValues, subject: Subject, surface: Literal['shares', 'exports']
) -> Action:
    """The action that governs what leaves the account on ``surface``: the stored one, or ``show`` while
    :data:`OUTBOUND_COVERS_ENABLED` is off. Every reader of a stored ``shares`` or ``exports`` action (the text a share
    serves, the names an export writes) calls this, so a column the app does not show cannot change what is served."""
    if not OUTBOUND_COVERS_ENABLED:
        return 'show'
    return effective_action(values, subject, surface)


def styles(values: PrivacyValues, sends: Send) -> Styles:
    """The action of each subject for ``sends``.

    Raises:
        PrivacyRowError: ``sends`` is not one of :data:`SENDS`, or an action is not one of the three.
    """
    if not OUTBOUND_COVERS_ENABLED:
        return Styles()
    if sends == 'share':
        return Styles(
            effective_action(values, 'face', 'shares'), effective_action(values, 'plate', 'shares')
        )
    if sends == 'share_file':
        return Styles(share_file_action(values, 'face'), share_file_action(values, 'plate'))
    if sends == 'export':
        return Styles(
            effective_action(values, 'face', 'exports'),
            effective_action(values, 'plate', 'exports'),
        )
    raise PrivacyRowError(f'no styles for a send of {sends!r}')


def parse_styles(text: str) -> Styles:
    """The :class:`Styles` of a stored canonical text.

    Raises:
        PrivacyRowError: ``text`` is not ``face=<action>;plate=<action>`` with the actions of the list.
    """
    parts = dict(p.split('=', 1) for p in text.split(';') if '=' in p)
    if set(parts) != {'face', 'plate'} or text != f'face={parts["face"]};plate={parts["plate"]}':
        raise PrivacyRowError(f'not a canonical styles text: {text!r}')
    actions = get_args(Action)
    if parts['face'] not in actions or parts['plate'] not in actions:
        raise PrivacyRowError(f'not a canonical styles text: {text!r}')
    return Styles(parts['face'], parts['plate'])  # type: ignore[arg-type]


@dataclass(frozen=True)
class Covered:
    """One box to blur or cover, normalized and already grown."""

    kind: Kind
    style: Style
    box: Box


def box_digest(content: str, text: str, recipe: int, boxes: Iterable[Covered]) -> str:
    """The box revision of a copy's key: SHA-256 (lower-case hex) of the canonical JSON of the picture's content
    identity, the styles' canonical text, the recipe and the boxes the styles cover, sorted."""
    covered = sorted((c.kind, c.style, *(round(v, BOX_DECIMALS) for v in c.box)) for c in boxes)
    canonical = json.dumps(
        {'content': content, 'styles': text, 'recipe': recipe, 'boxes': covered},
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class PixelRect:
    """A rectangle of the picture to draw over: ``[x1, x2) x [y1, y2)`` in pixels, inside the frame."""

    style: Style
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def blur_radius(self) -> float:
        """The Gaussian's standard deviation for this rectangle."""
        return max(BLUR_MIN_RADIUS, BLUR_RADIUS_SHARE * min(self.x2 - self.x1, self.y2 - self.y1))


def in_crop(boxes: Iterable[Covered], crop: Box) -> list[Covered]:
    """The boxes in the coordinates of a crop of the picture (``crop`` is the normalized rectangle the crop shows): each
    box clipped to it and written as a share of the crop's own width and height; a box wholly outside it is left out."""
    cx1, cy1, cx2, cy2 = crop
    width, height = cx2 - cx1, cy2 - cy1
    if width <= 0 or height <= 0:
        return []
    out: list[Covered] = []
    for covered in boxes:
        x1, y1, x2, y2 = covered.box
        left, top, right, bottom = max(x1, cx1), max(y1, cy1), min(x2, cx2), min(y2, cy2)
        if right > left and bottom > top:
            out.append(
                Covered(
                    covered.kind,
                    covered.style,
                    (
                        (left - cx1) / width,
                        (top - cy1) / height,
                        (right - cx1) / width,
                        (bottom - cy1) / height,
                    ),
                )
            )
    return out


def pixel_rects(boxes: Iterable[Covered], width: int, height: int) -> list[PixelRect]:
    """The pixel rectangle of each box on a ``width`` x ``height`` picture: rounded outward to whole pixels (a box
    never covers less than it names) and clipped to the frame; a box that holds no pixel is left out."""
    rects: list[PixelRect] = []
    for covered in boxes:
        x1, y1, x2, y2 = covered.box
        left, top = max(0, math.floor(x1 * width)), max(0, math.floor(y1 * height))
        right, bottom = min(width, math.ceil(x2 * width)), min(height, math.ceil(y2 * height))
        if right > left and bottom > top:
            rects.append(PixelRect(covered.style, left, top, right, bottom))
    return rects
