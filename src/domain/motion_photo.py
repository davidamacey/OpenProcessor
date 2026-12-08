"""The video inside a motion photo: what the job asks the front for and the words it gets back.

The range rules themselves (the video ends the file, the image ends before it, the clip begins an
``ftyp`` box) are written once, in ``engine/crates/op_media/src/motion_photo.rs``, which is the one place the
bytes are read; the Android Motion Photo format 1.0
(https://developer.android.com/media/platform/motion-photo-format) is its source. This module holds the
cap the job passes and the closed set of codes the front answers with.
"""

from __future__ import annotations

from typing import Final, Literal, get_args


MOTION_CLIP_MAX_BYTES: Final = 64 * 1024 * 1024
"""The most bytes of a clip taken from one photo; the front refuses a longer one (``too_large``)."""

LEDGER_KIND: Final = 'motion_photo'
"""The ``analysis_ledger`` kind of the check: ``done`` once the front answered (a clip kept, no motion
photo, or a refusal whose code is the reason), ``failed`` for a file it could not read."""

NOT_MOTION: Final = 'not_motion'
"""The code of a file that says nothing about a video: no finding."""

MotionRefusalCode = Literal[
    'format_not_supported',
    'bad_directory',
    'outside_file',
    'empty',
    'too_large',
    'no_ftyp',
    'image_end',
    'location_remains',
]
"""Every code the front answers with when no clip is taken (the one list: the wire's ``Literal`` and the set)."""

REFUSAL_CODES: Final = frozenset(get_args(MotionRefusalCode))

REFUSAL_NOTES: Final[dict[str, str]] = {
    'format_not_supported': 'This photo carries a motion clip in a form that is not supported yet, so it is shown as a still.',
    'bad_directory': 'The motion clip is listed in a way that cannot be read, so it is shown as a still.',
    'outside_file': 'The motion clip is listed outside the file, so it was not taken out.',
    'empty': 'The motion clip is listed with no length, so there is nothing to play.',
    'too_large': 'The motion clip is larger than the size the library takes, so it was not taken out.',
    'no_ftyp': 'The bytes listed as the motion clip are not a video, so they were not taken out.',
    'image_end': 'The motion clip is listed inside the picture itself, so it was not taken out.',
    'location_remains': 'The motion clip carries the place where it was recorded and that place could not be removed, so the clip was not kept.',
}
"""The sentence the photo detail serves (``PhotoDetail.motion``) for each refusal code of the front."""


def motion_note(reason: str | None) -> str | None:
    """The sentence for a refused motion photo; ``None`` for no reason, for a photo with no video and
    for a code this build does not know."""
    return None if reason is None else REFUSAL_NOTES.get(reason)
