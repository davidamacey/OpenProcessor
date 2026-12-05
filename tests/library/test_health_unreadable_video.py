"""A video the library could not take in is listed in the health report with its plain reason (w26 gate: a
file with no moov, a plain text file named .mp4 and a truncated one were "not registered" with nothing said)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.domain import health_words
from src.domain.video_words import REFUSAL_WORDS
from src.services.library import health_report as hr


def _read(width: int | None, height: int | None) -> Any:
    streams = SimpleNamespace(
        container='mp4', video=None, audio=None, width=width, height=height,
        duration_s=None, frame_rate=None, rotation_deg=None,
    )  # fmt: skip
    return SimpleNamespace(tracks=SimpleNamespace(streams=streams))


@pytest.mark.asyncio
async def test_a_video_with_no_picture_size_is_refused_unreadable_and_a_readable_one_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [_read(None, None), _read(1920, 1080), PhotoPathError('c', 'failed', 'outage')]

    async def read_videos(_client: Any, items: Any) -> list[Any]:
        assert [i[0] for i in items] == ['a', 'b', 'c']
        return answers

    monkeypatch.setattr(hr, 'read_videos', read_videos)
    found = await hr.video_refusals(object(), [('a', 10), ('b', 20), ('c', 30)])  # type: ignore[arg-type]
    assert found == {'a': 'video_unreadable'}


def test_the_sentence_of_a_refused_video_names_the_file_and_the_reason() -> None:
    sentence = health_words.sentence_of(
        'unknown_file', 'source/p/no_moov.mp4', {health_words.DETAIL_REFUSED: 'video_unreadable'}
    )
    assert sentence.startswith('no_moov.mp4 was not imported')
    assert REFUSAL_WORDS['video_unreadable'] in sentence


def test_an_unknown_finding_of_a_refused_video_carries_its_reason() -> None:
    finding = hr._unknown_finding(hr.UnknownFile('source/p/x.mp4', False, 'video_unreadable'))
    assert finding.detail[health_words.DETAIL_REFUSED] == 'video_unreadable'
    plain = hr._unknown_finding(hr.UnknownFile('source/p/x.jpg', False))
    assert health_words.DETAIL_REFUSED not in plain.detail
