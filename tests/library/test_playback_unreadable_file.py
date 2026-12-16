"""A file the scan read no container from (a playlist saved as ``x.mp4``) gets one answer.

The POST that asks for a mode and the GET that lists what a browser can play both go through
``playback._decision``. The server never offers a conversion of such a file, so the probe keys it
serves leave out ``remux`` (and ``transcode`` with the encoder off); a request for one was dropped as
"a key the server never served" and answered with the browser's inability, while the GET (which
kept ``transcode``) said the file could not be read. The unreadable file is the reason, in both.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from src.domain.video_codec import VideoFacts
from src.domain.video_playback import Decision, Workers
from src.services.library.video import lifecycle, playback


UNREAD = VideoFacts(None, None, None, None, None, None, None, None, None, None, 1_200, None)
NONE_YET = MappingProxyType({m: lifecycle.PlayableView('none') for m in ('remux', 'transcode')})
REFUSED = Decision('none', reason='unsupported_input')


def _world(facts: VideoFacts = UNREAD) -> playback._World:
    return playback._World(
        video={'source_state': 'present', 'video_key': 1, 'path': '/x.mp4'},
        facts=facts,
        views=NONE_YET,
        workers=Workers(remux=True, nvenc=True),
    )


@pytest.fixture(params=['nvenc', 'off'])
def encoder(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.mark.parametrize(
    'supported', [['remux'], ['transcode'], ['remux', 'transcode'], ['original', 'remux']]
)
def test_the_post_and_the_get_refuse_an_unreadable_file_for_the_same_reason(
    encoder: str, supported: list[str]
) -> None:
    asked_for_mode = playback._decision(
        _world(), [supported[-1]], [], transcode_on=encoder == 'nvenc'
    )
    asked_for_list = playback._decision(
        _world(), supported, ['original'], transcode_on=encoder == 'nvenc'
    )
    assert asked_for_mode == REFUSED
    assert asked_for_list == REFUSED


def test_the_note_is_the_unreadable_one_never_the_browsers(encoder: str) -> None:
    from src.domain.video_playback import unavailable_note

    decision = playback._decision(_world(), ['remux'], [], transcode_on=encoder == 'nvenc')
    assert decision.reason is not None
    assert unavailable_note(decision.reason, UNREAD) == (
        'This video file could not be read for conversion.'
    )


def test_a_browser_that_plays_the_original_still_plays_an_unreadable_file(encoder: str) -> None:
    assert playback._decision(
        _world(), ['original', 'remux'], [], transcode_on=encoder == 'nvenc'
    ) == Decision('direct', 'video')


def test_a_readable_file_the_server_never_offered_a_mode_for_stays_the_browsers_inability() -> None:
    """The filter by what the server serves is unchanged for a file that was read."""
    plain = VideoFacts(
        'mp4', 'avc1', 'avc1.640028', 'aac', 8, None, 1920, 1080, 0, 30.0, 1_200, 5.0
    )
    assert playback._decision(_world(plain), ['transcode'], [], transcode_on=False) == Decision(
        'none', reason='browser_cannot_play'
    )
