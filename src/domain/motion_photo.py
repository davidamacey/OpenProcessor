"""The video inside a motion photo: what the job asks the front for and the words it gets back.

The range rules themselves (the video ends the file, the image ends before it, the clip begins an
``ftyp`` box) are written once, in ``native/op_media/src/motion_photo.rs``, which is the one place the
bytes are read; the Android Motion Photo format 1.0
(https://developer.android.com/media/platform/motion-photo-format) is its source. This module holds the
cap the job passes and the closed set of codes the front answers with.
"""

from __future__ import annotations

from typing import Final


MOTION_CLIP_MAX_BYTES: Final = 64 * 1024 * 1024
"""The most bytes of a clip taken from one photo; the front refuses a longer one (``too_large``)."""

LEDGER_KIND: Final = 'motion_photo'
"""The ``analysis_ledger`` kind of the check: ``done`` once the front answered (a clip kept, no motion
photo, or a refusal whose code is the reason), ``failed`` for a file it could not read."""

NOT_MOTION: Final = 'not_motion'
"""The code of a file that says nothing about a video: no finding."""

REFUSAL_CODES: Final = frozenset(
    {
        'format_not_supported',
        'bad_directory',
        'outside_file',
        'empty',
        'too_large',
        'no_ftyp',
        'image_end',
    }
)
"""Every other code the front answers with when no clip is taken."""
