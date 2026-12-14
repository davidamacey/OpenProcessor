"""Wire models of video analysis and storage (chapter 14, ``INTERFACE.md`` sections 10 and 12):
examples, refusals, bounds, served words and the export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.domain import video_words
from src.schemas.curation import (
    library_moment as moment_wire,
    library_storage as storage_wire,
    library_video_analysis as wire,
)
from src.schemas.curation.library_organise import LibraryResponse, MediaKind, PhotoTile, sample
from src.schemas.curation.library_search import SearchTile
from src.schemas.curation.library_timeline import TimelineClip, TimelineShot
from src.schemas.curation.library_video import MotionPlayback, PlaybackPlan, VideoDetail


MODULES = (moment_wire, wire, storage_wire)
ALL_MODELS = [m for module in MODULES for m in module.WIRE_MODELS]
MODELS = pytest.mark.parametrize('model', ALL_MODELS, ids=lambda m: m.__name__)
EXPECTED_ANALYSIS = {
    'VideoAnalysis',
    'VideoMoments',
    'VideoPersonSpan',
    'VideoPerson',
    'VideoPeople',
    'VideoFaceTrack',
    'VideoFaceTracks',
    'VideoObjectSpan',
    'VideoObject',
    'VideoTranscript',
    'CaptionTrack',
    'VideoTrim',
    'VideoTrimEdit',
    'VideoHighlight',
    'VideoClipRequest',
    'VideoClipState',
}
EXPECTED_MOMENT = {'FrameTile', 'VideoMoment', 'MomentTile', 'MomentPhotos'}
EXPECTED_STORAGE = {'StorageBar', 'StorageRoot', 'StorageUse'}
REQUESTS = {'VideoTrimEdit', 'VideoClipRequest'}

# Every Literal of the two modules and the served sentences of each of its values.
WORDS = {
    'VideoAnalysisState': video_words.ANALYSIS_STATE_WORDS,
    'VideoRefusal': video_words.REFUSAL_WORDS,
    'MomentWhy': video_words.MOMENT_WHY_WORDS,
    'CaptionSource': video_words.CAPTION_SOURCE_WORDS,
    'TranscriptState': video_words.TRANSCRIPT_STATE_WORDS,
    'ClipSource': video_words.CLIP_SOURCE_WORDS,
    'ClipState': video_words.CLIP_STATE_WORDS,
    'StorageKind': video_words.STORAGE_KIND_WORDS,
    'StorageRootKind': video_words.STORAGE_ROOT_WORDS,
}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


def _literals(module: Any) -> dict[str, Any]:
    return {n: v for n, v in vars(module).items() if get_origin(v) is Literal}


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(_example(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in ALL_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(_example(model)) == set(model.model_fields)


def test_the_models_are_exactly_the_interface_set() -> None:
    assert {m.__name__ for m in wire.WIRE_MODELS} == EXPECTED_ANALYSIS
    assert {m.__name__ for m in moment_wire.WIRE_MODELS} == EXPECTED_MOMENT
    assert {m.__name__ for m in storage_wire.WIRE_MODELS} == EXPECTED_STORAGE
    for module in MODULES:
        assert all(m.__module__ == module.__name__ for m in module.WIRE_MODELS)


def test_the_requests_are_the_two_bodies() -> None:
    assert {m.__name__ for m in ALL_MODELS if not issubclass(m, LibraryResponse)} == REQUESTS


def test_no_field_holds_an_integer_key() -> None:
    for model in ALL_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


# --- served words: every state word of a Literal has its sentence -------------------


def test_every_literal_is_listed_with_its_words() -> None:
    found = {n for module in MODULES for n in _literals(module)}
    assert found - {'FaceState'} == set(WORDS)  # FaceState is the people's own vocabulary, reused


@pytest.mark.parametrize('name', sorted(WORDS))
def test_every_value_of_a_literal_has_a_served_sentence(name: str) -> None:
    alias = next(v for module in MODULES for n, v in _literals(module).items() if n == name)
    values = set(get_args(alias))
    assert set(WORDS[name]) == values
    assert all(isinstance(s, str) and s.strip() for s in WORDS[name].values())


@pytest.mark.parametrize(
    ('seconds', 'words'),
    [(0, '0:00'), (42, '0:42'), (59.6, '1:00'), (62, '1:02'), (3725, '1:02:05'), (-3, '0:00')],
)
def test_a_duration_is_served_as_clock_words(seconds: float, words: str) -> None:
    assert video_words.format_duration(seconds) == words


# --- the requests ---------------------------------------------------------------------


def test_a_trim_edit_names_the_revision_it_edits_against() -> None:
    body = wire.VideoTrimEdit.model_validate({'start_s': 2.0, 'end_s': 9.5, 'expected_revision': 3})
    assert body.expected_revision == 3
    with pytest.raises(ValidationError):
        wire.VideoTrimEdit.model_validate({'start_s': 2.0, 'end_s': 9.5})


@pytest.mark.parametrize(
    'body',
    [
        {'start_s': -1.0, 'end_s': 9.5, 'expected_revision': 0},
        {'start_s': 9.5, 'end_s': 9.5, 'expected_revision': 0},
        {'start_s': 9.5, 'end_s': 2.0, 'expected_revision': 0},
        {'start_s': 1.0, 'end_s': 2.0, 'expected_revision': -1},
    ],
)
def test_a_trim_edit_refuses_an_empty_or_backwards_span(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        wire.VideoTrimEdit.model_validate(body)


def test_a_clip_request_names_trim_or_highlight() -> None:
    assert wire.VideoClipRequest.model_validate({'source': 'highlight'}).source == 'highlight'
    with pytest.raises(ValidationError):
        wire.VideoClipRequest.model_validate({'source': 'original'})


# --- the bounds ------------------------------------------------------------------------


def test_a_video_has_at_most_200_spans_and_a_person_list_is_one_page() -> None:
    person = _example(wire.VideoPerson)
    span = _example(wire.VideoPersonSpan)
    wire.VideoPerson.model_validate({**person, 'spans': [span] * 200})
    with pytest.raises(ValidationError):
        wire.VideoPerson.model_validate({**person, 'spans': [span] * 201})
    people = _example(wire.VideoPeople)
    wire.VideoPeople.model_validate({**people, 'people': [person] * 50})
    with pytest.raises(ValidationError):
        wire.VideoPeople.model_validate({**people, 'people': [person] * 51})


def test_a_face_track_page_is_bounded_and_a_track_never_ends_before_it_starts() -> None:
    page = _example(wire.VideoFaceTracks)
    track = _example(wire.VideoFaceTrack)
    wire.VideoFaceTracks.model_validate({**page, 'tracks': [track] * 200})
    with pytest.raises(ValidationError):
        wire.VideoFaceTracks.model_validate({**page, 'tracks': [track] * 201})
    wire.VideoFaceTrack.model_validate({**track, 'end_s': track['start_s']})
    with pytest.raises(ValidationError):
        wire.VideoFaceTrack.model_validate({**track, 'end_s': track['start_s'] - 1})
    with pytest.raises(ValidationError):
        wire.VideoFaceTrack.model_validate({**track, 'state': 'rejected'})


def test_moments_are_at_most_200_per_video() -> None:
    moments = _example(wire.VideoMoments)
    moment = _example(moment_wire.VideoMoment)
    wire.VideoMoments.model_validate({**moments, 'moments': [moment] * 200})
    with pytest.raises(ValidationError):
        wire.VideoMoments.model_validate({**moments, 'moments': [moment] * 201})


def test_a_span_ends_after_it_starts() -> None:
    for model in (
        wire.VideoPersonSpan,
        moment_wire.VideoMoment,
        wire.VideoHighlight,
        wire.VideoTrim,
    ):
        body = _example(model)
        with pytest.raises(ValidationError):
            model.model_validate({**body, 'end_s': body['start_s']})


def test_the_storage_bars_of_a_root_are_bounded() -> None:
    root = _example(storage_wire.StorageRoot)
    bar = _example(storage_wire.StorageBar)
    storage_wire.StorageRoot.model_validate({**root, 'bars': [bar] * 16})
    with pytest.raises(ValidationError):
        storage_wire.StorageRoot.model_validate({**root, 'bars': [bar] * 17})


# --- the export ------------------------------------------------------------------------


def test_the_library_document_holds_every_model() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert set(schemas) >= EXPECTED_ANALYSIS | EXPECTED_MOMENT | EXPECTED_STORAGE


def test_the_export_lists_both_modules() -> None:
    for module in MODULES:
        assert module.__name__ in export.LIBRARY_MODEL_MODULES


# --- the defaulted additions to the models that exist --------------------------------------


def _without(body: dict[str, Any], *names: str) -> dict[str, Any]:
    return {k: v for k, v in body.items() if k not in names}


def test_every_media_kind_has_a_served_sentence() -> None:
    assert set(video_words.MEDIA_KIND_WORDS) == set(get_args(MediaKind))


def test_a_tile_written_before_video_is_a_photo_with_no_length() -> None:
    old = _without(_example(PhotoTile), 'media_kind', 'duration_s', 'duration_words', 'preview_url')
    tile = PhotoTile.model_validate(old)
    assert (tile.media_kind, tile.duration_s, tile.duration_words, tile.preview_url) == (
        'photo',
        None,
        None,
        None,
    )


def test_a_video_tile_carries_its_length_as_seconds_and_as_words() -> None:
    tile = PhotoTile.model_validate(
        {
            **_example(PhotoTile),
            'media_kind': 'video',
            'duration_s': 62.0,
            'duration_words': video_words.format_duration(62.0),
            'preview_url': '/curation/projects/holiday/library/photos/x/preview',
        }
    )
    assert tile.media_kind == 'video'
    assert tile.duration_words == '1:02'
    with pytest.raises(ValidationError):
        PhotoTile.model_validate({**_example(PhotoTile), 'media_kind': 'audio'})


def test_a_search_tile_has_no_moment_unless_it_is_a_video_hit() -> None:
    assert SearchTile.model_validate(_without(_example(SearchTile), 'moment')).moment is None
    hit = SearchTile.model_validate(
        {**_example(SearchTile), 'moment': _example(moment_wire.VideoMoment)}
    )
    assert hit.moment is not None
    assert hit.moment.why == 'picture'


def test_a_video_detail_written_before_analysis_loads() -> None:
    old = _without(
        _example(VideoDetail),
        'analysis',
        'poster_url',
        'storyboard_url',
        'captions',
        'trim',
        'highlight',
    )
    detail = VideoDetail.model_validate(old)
    assert detail.analysis is None
    assert detail.captions == []
    assert detail.trim is None
    assert detail.highlight is None


def test_a_video_detail_holds_at_most_20_caption_tracks() -> None:
    body = _example(VideoDetail)
    track = _example(wire.CaptionTrack)
    VideoDetail.model_validate({**body, 'captions': [track] * 20})
    with pytest.raises(ValidationError):
        VideoDetail.model_validate({**body, 'captions': [track] * 21})


def test_a_timeline_shot_written_before_clips_is_a_still_shot() -> None:
    shot = TimelineShot.model_validate(_without(_example(TimelineShot), 'clip'))
    assert shot.clip is None


def test_a_clip_shot_names_the_video_span_and_whether_its_sound_plays() -> None:
    clip = _example(TimelineClip)
    assert set(clip) == {'image_id', 'start_s', 'end_s', 'with_sound'}
    shot = TimelineShot.model_validate({**_example(TimelineShot), 'clip': clip})
    assert shot.clip is not None
    assert shot.clip.with_sound is True
    with pytest.raises(ValidationError):
        TimelineClip.model_validate({**clip, 'end_s': clip['start_s']})
    with pytest.raises(ValidationError, match='extra_forbidden'):
        TimelineClip.model_validate({**clip, 'volume': 1})


def test_a_motion_playback_is_the_playback_plan_of_a_clip_with_the_still_it_belongs_to() -> None:
    assert issubclass(MotionPlayback, PlaybackPlan)
    assert set(MotionPlayback.model_fields) == set(PlaybackPlan.model_fields) | {
        'image_id',
        'probe_types',  # 8dd2c5cc6: the clip's probe types, as a video serves them
    }
    MotionPlayback.model_validate(_example(MotionPlayback))


# --- the numbers and the router skeleton --------------------------------------------------


def test_the_analysis_numbers_are_the_interface_defaults() -> None:
    from src.domain import video_analysis as n

    assert (n.SAMPLE_EVERY_S, n.MAX_FRAMES_PER_VIDEO) == (2.0, 900)  # RV2, option B
    assert (n.STORYBOARD_EVERY_S, n.STORYBOARD_MAX_TILES, n.STORYBOARD_TILE_WIDTH_PX) == (
        2.0,
        200,
        160,
    )
    assert n.STORYBOARD_SHEET_TILES == 100
    assert (n.WINDOW_MAX_S, n.WINDOW_MAX_FRAMES) == (60.0, 64)
    assert (n.MAX_DURATION_S, n.MAX_FRAME_SIDE_PX, n.CORRUPT_WINDOW_SHARE) == (21_600, 8192, 0.01)
    assert (n.FACE_CROPS_PER_FRAME, n.FACE_CROP_WIDTH_PX) == (8, 160)


def test_a_window_holds_at_most_the_sampled_frames_of_its_media_time() -> None:
    from src.domain import video_analysis as n

    assert n.WINDOW_MAX_S / n.SAMPLE_EVERY_S <= n.WINDOW_MAX_FRAMES


def test_the_video_analysis_router_module_is_mounted_and_holds_the_routes_of_the_lanes_that_landed() -> (
    None
):
    probe = (
        'import sys, src.routers.curation as p; '
        'from src.routers.curation._common import router; '
        'print("src.routers.curation.library_video_analysis" in sys.modules); '
        'print([r.path for r in router.routes if "Library video analysis" in (r.tags or [])])'
    )
    done = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert done.stdout.split('\n')[:2] == [
        'True',
        (
            "['/library/videos/analyse', '/library/videos/analyse/preview', "
            "'/library/videos/{image_id}/captions/{caption_id}.vtt', "
            "'/library/videos/{image_id}/moments', '/library/photos/{image_id}/motion/playback', "
            "'/library/photos/{image_id}/motion/playback', "
            "'/library/videos/{image_id}/people', '/library/videos/{image_id}/face_tracks', "
            "'/library/videos/{image_id}/plates', '/library/videos/{image_id}/still', "
            "'/library/videos/{image_id}/transcript/refresh', "
            "'/library/videos/{image_id}/trim', '/library/videos/{image_id}/trim', "
            "'/library/videos/{image_id}/clip', '/library/videos/{image_id}/clip', "
            "'/library/videos/{image_id}/clip/file']"
        ),
    ]


def test_a_video_the_engine_failed_three_times_is_a_refusal_with_its_own_words() -> None:
    assert 'video_engine_failed' in get_args(wire.VideoRefusal)
    assert video_words.REFUSAL_WORDS['video_engine_failed']
    assert set(get_args(wire.VideoRefusal)) == set(video_words.REFUSAL_WORDS)
