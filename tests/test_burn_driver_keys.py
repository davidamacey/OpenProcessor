"""The live burn driver keys its copy's files under a real project key (a positive ``projects.lock_key``)."""

from __future__ import annotations

from pathlib import Path

from src.domain.video_codec import VideoFacts
from src.services.privacy import outbound
from tests.live import _burn_driver


def test_the_driver_copy_names_a_final_file_and_a_part() -> None:
    key = outbound.VideoKey('0' * 64, '0' * 64, (), 0.5)
    facts = VideoFacts('mp4', None, None, None, 8, 'sdr', None, None, 0, None, 1, None)
    copy = _burn_driver._copy(Path('clip.mp4'), facts, key, 'face=blur;plate=show')
    assert copy.final.startswith('store/projects/')
    assert copy.part('0-1.mp4').startswith(copy.final.rsplit('/', 1)[0])
