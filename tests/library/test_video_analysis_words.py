"""The words and the state of a video's analysis: the sentences the detail, the tile and the jobs page serve."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, cast, get_args

import pytest

from src.db.repos.library_tiles import TILES_SQL
from src.db.repos.video_dispatch_reads import AnalysisRow
from src.domain import video_words
from src.domain.video_analysis import analysis_state, windows_of
from src.schemas.curation.library_organise import sample
from src.schemas.curation.library_running import VideoBacklog
from src.schemas.curation.library_video_analysis import VideoAnalysisState
from src.services.library.tiles import _analysis_words
from src.services.library.video.detail import build_analysis


if TYPE_CHECKING:
    from sqlalchemy.engine import RowMapping


def row(**kw: object) -> AnalysisRow:
    base: dict[str, Any] = {
        'analysed_at': None, 'analysed_to_s': None, 'duration_s': 600.0, 'state': 'pending', 'reason': None,
        'poster_t_s': None,
    }  # fmt: skip
    return AnalysisRow(**{**base, **kw})


@pytest.mark.parametrize(
    ('seconds', 'words'),
    [
        (10, 'less than a minute'),
        (60, '1 minute'),
        (61, '2 minutes'),
        (3599, '60 minutes'),
        (3600, '1 hour'),
        (21600, '6 hours'),
    ],
)
def test_a_time_left_is_said_in_whole_units(seconds: float, words: str) -> None:
    assert video_words.time_left_words(seconds) == words


def test_the_backlog_line_is_the_one_the_wire_example_shows() -> None:
    assert video_words.backlog_words(1240, 9800, 21600) == sample(VideoBacklog)['words']
    assert video_words.backlog_words(1, 1, None) == '1 of 1 video'


@pytest.mark.parametrize(
    ('kw', 'state'),
    [
        ({'analysed': True, 'started': True, 'ledger_state': 'done', 'on': True}, 'done'),
        ({'analysed': False, 'started': False, 'ledger_state': 'failed', 'on': True}, 'refused'),
        ({'analysed': False, 'started': False, 'ledger_state': 'pending', 'on': False}, 'off'),
        ({'analysed': False, 'started': True, 'ledger_state': 'pending', 'on': True}, 'analysing'),
        ({'analysed': False, 'started': False, 'ledger_state': 'pending', 'on': True}, 'waiting'),
    ],
)
def test_the_state_of_an_analysis(kw: dict[str, Any], state: str) -> None:
    assert analysis_state(**kw) == state


def test_a_video_is_covered_by_whole_windows_of_a_minute() -> None:
    assert (windows_of(None), windows_of(0), windows_of(59), windows_of(60), windows_of(61)) == (
        0,
        0,
        1,
        1,
        2,
    )


def test_every_state_but_done_has_a_tile_line() -> None:
    assert set(video_words.ANALYSIS_TILE_WORDS) == set(get_args(VideoAnalysisState)) - {'done'}


def test_a_waiting_video_says_so_and_a_video_midway_says_how_far() -> None:
    waiting = build_analysis(row(), on=True)
    assert (waiting.state, waiting.words, waiting.windows_done, waiting.windows_total) == (
        'waiting',
        video_words.ANALYSIS_STATE_WORDS['waiting'],
        0,
        10,
    )
    midway = build_analysis(row(analysed_to_s=300.0), on=True)
    assert (midway.state, midway.progress, midway.windows_done) == ('analysing', 0.5, 5)


def test_a_refused_video_serves_the_words_of_its_refusal() -> None:
    refused = build_analysis(row(state='failed', reason='video_corrupt'), on=True)
    assert (refused.state, refused.refusal) == ('refused', 'video_corrupt')
    assert refused.words == video_words.REFUSAL_WORDS['video_corrupt']


def test_an_analysed_video_is_done_whole() -> None:
    moment = dt.datetime(2026, 12, 2, 8, 0, tzinfo=dt.UTC)
    done = build_analysis(row(analysed_at=moment, analysed_to_s=600.0, state='done'), on=True)
    assert (done.state, done.progress, done.windows_done, done.windows_total) == (
        'done',
        1.0,
        10,
        10,
    )
    assert done.analysed_at == moment.isoformat()


def test_with_analysis_off_a_video_says_it_is_not_searched() -> None:
    off = build_analysis(row(), on=False)
    assert off.state == 'off'
    assert off.words == video_words.ANALYSIS_STATE_WORDS['off']


def test_an_unknown_length_gives_no_total() -> None:
    unknown = build_analysis(row(duration_s=None), on=True)
    assert (unknown.windows_total, unknown.progress) == (None, None)


def test_a_video_tile_says_why_it_has_no_poster_and_a_photo_or_an_analysed_video_says_nothing() -> (
    None
):
    def tile(**kw: object) -> RowMapping:
        base = {
            'media_kind': 'video',
            'has_poster': False,
            'analysed': False,
            'analysis_started': False,
            'analysis_state': 'pending',
        }
        return cast('RowMapping', {**base, **kw})

    assert _analysis_words(tile(), analysing_on=True) == 'Waiting to be analyzed'
    assert _analysis_words(tile(analysis_started=True), analysing_on=True) == 'Analyzing'
    assert (
        _analysis_words(tile(analysis_state='failed'), analysing_on=True) == 'Could not be analyzed'
    )
    assert _analysis_words(tile(), analysing_on=False) == 'No preview: videos are not analyzed'
    analysed = {'analysed': True, 'analysis_state': 'done'}
    assert _analysis_words(tile(**analysed, has_poster=True), analysing_on=True) is None
    assert _analysis_words(tile(media_kind='photo'), analysing_on=True) is None


def test_an_analysed_video_whose_poster_was_not_made_says_no_preview() -> None:
    """``finish_video`` marks the video analysed with ``poster_t_s`` null when the engine refused the poster."""
    row_of = cast(
        'RowMapping',
        {
            'media_kind': 'video',
            'analysed': True,
            'analysis_started': True,
            'analysis_state': 'done',
            'has_poster': False,
        },
    )
    assert _analysis_words(row_of, analysing_on=True) == 'No preview'
    assert 'lv.poster_t_s IS NOT NULL AS has_poster' in TILES_SQL


def test_the_stored_poster_time_is_served_and_null_before_the_analysis_ran() -> None:
    assert build_analysis(row(), on=True).poster_t_s is None
    done = build_analysis(
        row(analysed_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC), state='done', poster_t_s=12.5),
        on=True,
    )
    assert done.poster_t_s == 12.5


@pytest.mark.parametrize(
    ('state', 'expected'),
    [
        ('waiting', video_words.PEOPLE_WAIT_WORDS),
        ('analysing', video_words.PEOPLE_WAIT_WORDS),
        ('done', video_words.PEOPLE_NONE_WORDS),
        ('off', video_words.ANALYSIS_STATE_WORDS['off']),
        ('refused', video_words.ANALYSIS_STATE_WORDS['refused']),
    ],
)
def test_the_people_note_says_nobody_only_once_the_analysis_ended(
    state: str, expected: str
) -> None:
    assert video_words.people_note(state, video_words.ANALYSIS_STATE_WORDS[state]) == expected
