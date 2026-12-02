"""A video in the locked folder is never served by a video route (chapters 13 and 14 joined).

Chapter 14's INTERFACE (L-VI1a change note, "Locked folders (ch13 join)"): the lock clause goes in the one resolver
of the video routes, ``_LIVE`` (``src/db/repos/library_video_reads.py``), and in the play routes' statement
``_VIEW_BY_VIDEO`` (``src/db/repos/video_playables.py``). A locked photo is hidden too (chapter 13, D13); the
statements read the photo's ``photo_state`` row as ``s``. The database half (a locked video answers 404) is the
wave's ``-m db`` run.
"""

from __future__ import annotations

from src.db.repos import library_video_reads, video_playables


def test_the_video_resolver_leaves_a_locked_video_out() -> None:
    assert 'NOT s.locked' in library_video_reads._LIVE


def test_the_play_statement_leaves_a_locked_video_out() -> None:
    assert 'NOT s.locked' in video_playables._VIEW_BY_VIDEO.text
