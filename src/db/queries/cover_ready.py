"""The test of a photo a cover may be: one that has a picture to show.

A video's thumbnail is cut from its poster, and the video analysis writes the poster; a video that is
queued, running or refused has none, so ``GET .../images/{id}/thumbnail`` of it is the typed
``source_missing`` 404. Every statement that picks a cover (a place, an event, a memory, an album, a thing)
keeps this test in its choice, so a card never points at a picture that cannot load.
"""

from __future__ import annotations

from typing import Final


COVER_READY: Final = (
    "(s.media_kind <> 'video' OR EXISTS (SELECT 1 FROM library_videos lv "
    'WHERE lv.photo_key = s.photo_key AND lv.analysed_at IS NOT NULL))'
)
"""Over ``photo_state s``: a still, or a video the analysis has made a poster for (``uq_library_videos_photo``)."""
