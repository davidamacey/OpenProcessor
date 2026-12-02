"""Wire fields the video re-scope adds: objects, transcript, backlog, media kinds.

Every field is defaulted, so a body or a stored value written before the field loads unchanged.
"""

from __future__ import annotations

from typing import Any, get_args

import pytest
from pydantic import ValidationError

from src.db.queries.item_filter.registry import FilterNotMovedError
from src.db.queries.library_filter import refuse_pending
from src.domain import video_words
from src.domain.library_filter import FILTER_FIELDS, set_fields
from src.schemas.curation import library_video_analysis as analysis
from src.schemas.curation.library_create import LibrarySettings, LibrarySettingsPatch
from src.schemas.curation.library_organise import (
    LibraryFilter,
    PhotoDetail,
    PhotoNeighbours,
    PhotoTile,
    sample,
)
from src.schemas.curation.library_running import Queues, VideoBacklog
from src.schemas.curation.library_video import VideoDetail
from src.services.library import query, settings


def _without(body: dict[str, Any], *names: str) -> dict[str, Any]:
    return {k: v for k, v in body.items() if k not in names}


# --- the viewer and the lists walk photos and videos --------------------------------------


def test_a_photo_detail_written_before_video_is_a_photo() -> None:
    old = _without(sample(PhotoDetail), 'media_kind')
    assert PhotoDetail.model_validate(old).media_kind == 'photo'
    assert PhotoDetail.model_validate({**old, 'media_kind': 'video'}).media_kind == 'video'


def test_a_neighbour_answer_written_before_video_names_no_kinds() -> None:
    old = _without(sample(PhotoNeighbours), 'before_kinds', 'after_kinds')
    answer = PhotoNeighbours.model_validate(old)
    assert answer.before_kinds == []
    assert answer.after_kinds == []


def test_the_kinds_of_the_neighbours_are_the_two_media_kinds() -> None:
    body = {**sample(PhotoNeighbours), 'after': ['a'], 'after_kinds': ['video']}
    assert PhotoNeighbours.model_validate(body).after_kinds == ['video']
    with pytest.raises(ValidationError):
        PhotoNeighbours.model_validate({**body, 'after_kinds': ['audio']})


def test_a_tile_says_why_a_video_has_no_poster_or_says_nothing() -> None:
    old = _without(sample(PhotoTile), 'analysis_words')
    assert PhotoTile.model_validate(old).analysis_words is None
    assert PhotoTile.model_validate({**old, 'analysis_words': 'Analysing'}).analysis_words


def test_the_filter_can_ask_for_videos_and_a_list_refuses_until_the_query_serves_it() -> None:
    blank = LibraryFilter()
    assert blank.media_kind is None
    f = LibraryFilter(media_kind='video')
    spec = query.spec_of(f)
    assert 'media_kind' in FILTER_FIELDS
    assert spec.media_kind == 'video'
    with pytest.raises(FilterNotMovedError):
        refuse_pending(set_fields(spec))
    with pytest.raises(ValidationError):
        LibraryFilter(media_kind='audio')


# --- objects, moments, captions, analysis -------------------------------------------------


def test_a_video_detail_written_before_objects_has_none() -> None:
    old = _without(sample(VideoDetail), 'objects', 'transcript')
    detail = VideoDetail.model_validate(old)
    assert detail.objects == []
    assert detail.transcript.state == 'off'
    assert detail.transcript.words == video_words.TRANSCRIPT_STATE_WORDS['off']


def test_a_video_detail_holds_at_most_50_objects() -> None:
    body = sample(VideoDetail)
    one = sample(analysis.VideoObject)
    VideoDetail.model_validate({**body, 'objects': [one] * analysis.MAX_OBJECTS_PER_VIDEO})
    assert analysis.MAX_OBJECTS_PER_VIDEO == 50
    with pytest.raises(ValidationError):
        VideoDetail.model_validate({**body, 'objects': [one] * 51})


def test_an_object_names_its_class_and_holds_at_most_200_spans() -> None:
    one = sample(analysis.VideoObject)
    assert one['class_name']
    span = sample(analysis.VideoObjectSpan)
    analysis.VideoObject.model_validate({**one, 'spans': [span] * 200})
    with pytest.raises(ValidationError):
        analysis.VideoObject.model_validate({**one, 'spans': [span] * 201})
    with pytest.raises(ValidationError):
        analysis.VideoObjectSpan.model_validate({**span, 'start_s': 9.0, 'end_s': 3.0})


def test_an_object_is_a_reason_a_moment_matched() -> None:
    assert 'object' in get_args(analysis.MomentWhy)
    assert set(video_words.MOMENT_WHY_WORDS) == set(get_args(analysis.MomentWhy))
    body = {**sample(analysis.VideoMoment), 'why': 'object'}
    assert analysis.VideoMoment.model_validate(body).why == 'object'


def test_the_transcript_states_are_the_six_the_plan_names() -> None:
    states = ('off', 'not_connected', 'waiting', 'transcribing', 'done', 'failed')
    assert get_args(analysis.TranscriptState) == states
    assert tuple(video_words.TRANSCRIPT_STATE_WORDS) == states


def test_a_speech_caption_track_names_its_speakers_and_an_old_one_has_none() -> None:
    track = {**_without(sample(analysis.CaptionTrack), 'speakers'), 'source': 'speech'}
    parsed = analysis.CaptionTrack.model_validate(track)
    assert parsed.speakers == []
    named = analysis.CaptionTrack.model_validate({**track, 'speakers': ['Ana', 'Rui']})
    assert named.speakers == ['Ana', 'Rui']


def test_the_analysis_may_say_how_long_is_left() -> None:
    old = _without(sample(analysis.VideoAnalysis), 'eta_words')
    assert analysis.VideoAnalysis.model_validate(old).eta_words is None
    body = {**old, 'eta_words': 'About 2 minutes left.'}
    assert analysis.VideoAnalysis.model_validate(body).eta_words == 'About 2 minutes left.'


# --- the jobs page and the settings -------------------------------------------------------


def test_the_queues_answer_may_carry_the_video_backlog() -> None:
    old = _without(sample(Queues), 'video_backlog')
    assert Queues.model_validate(old).video_backlog is None
    backlog = sample(VideoBacklog)
    assert set(backlog) >= {'videos_done', 'videos_total', 'eta_s', 'words'}
    assert Queues.model_validate({**old, 'video_backlog': backlog}).video_backlog is not None


def test_the_backlog_counts_cannot_be_negative_and_done_cannot_pass_total() -> None:
    body = sample(VideoBacklog)
    with pytest.raises(ValidationError):
        VideoBacklog.model_validate({**body, 'videos_done': -1})
    with pytest.raises(ValidationError):
        VideoBacklog.model_validate({**body, 'videos_done': 11, 'videos_total': 10})
    assert VideoBacklog.model_validate({**body, 'eta_s': None}).eta_s is None


def test_the_transcript_switch_is_off_by_default_on_the_wire_and_in_storage() -> None:
    assert LibrarySettings.model_fields['video_transcript'].default is False
    assert settings.values_of({}).video_transcript is False
    assert settings.values_of({'video_transcript': True}).video_transcript is True
    patch = LibrarySettingsPatch(video_transcript=True, expected_revision=1)
    assert settings.patched({}, patch) == {'video_transcript': True}
    assert LibrarySettingsPatch(language='en', expected_revision=1).video_transcript is None
