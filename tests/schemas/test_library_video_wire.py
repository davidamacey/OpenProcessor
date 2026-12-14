"""Video-on-the-map wire models: examples, refusals, the interface rules (INTERFACE 15.2), the export."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_video as wire
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample
from src.schemas.curation.library_video import (
    WIRE_MODELS,
    PlaybackQuery,
    PlaybackRequest,
    ProbeVideo,
    VideoTrack,
    VideoTrackPoint,
)


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'ProbeVideo',
    'ProbeAudio',
    'ProbeType',
    'VideoDetail',
    'VideoTrackPoint',
    'VideoTrackSegment',
    'VideoTrack',
    'VideoAlong',
    'TrackVideosQuery',
    'TrackVideos',
    'PlaybackQuery',
    'PlaybackRequest',
    'PlaybackPlan',
    'MotionPlayback',
    'AnalysedWith',
    'LibraryDefault',
    'VideoAnalyseRequest',
    'VideoReanalysisLoss',
    'VideoAnalyseStarted',
    'VideoAnalyseSkipped',
    'VideoAnalysePreview',
}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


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
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(_example(model)) == set(model.model_fields)


def test_the_models_are_exactly_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert all(m.__module__ == wire.__name__ for m in WIRE_MODELS)


def test_the_video_page_is_a_counted_page() -> None:
    assert issubclass(wire.TrackVideos, CountedPage)
    assert 'videos' in wire.TrackVideos.model_fields


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


# --- the probe ----------------------------------------------------------------


def test_the_probe_video_example_holds_exactly_one_codec() -> None:
    content_type = _example(ProbeVideo)['content_type']
    codecs = re.search(r'codecs="([^"]*)"', content_type)
    assert codecs is not None
    assert ',' not in codecs.group(1)


def test_the_probe_names_the_media_capabilities_members() -> None:
    assert {'content_type', 'width', 'height', 'bitrate', 'framerate', 'transfer_function'} == set(
        ProbeVideo.model_fields
    )


# --- the playback query and request --------------------------------------------


def test_a_playback_query_takes_up_to_three_unique_known_keys() -> None:
    q = PlaybackQuery.model_validate({'supported': ['original', 'remux', 'transcode']})
    assert q.failed == []


@pytest.mark.parametrize(
    'body',
    [
        {'supported': ['original', 'bogus']},
        {'supported': ['original', 'original']},
        {'supported': ['original', 'remux', 'transcode', 'original']},
        {'supported': ['original'], 'failed': ['remux', 'remux']},
        {'supported': ['original'], 'failed': ['original', 'remux', 'transcode', 'remux']},
        {'supported': ['original'], 'extra': 1},
    ],
)
def test_a_playback_query_refuses(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PlaybackQuery.model_validate(body)


def test_a_playback_request_names_a_prepared_mode_never_direct() -> None:
    assert PlaybackRequest.model_validate({'mode': 'remux'}).mode == 'remux'
    with pytest.raises(ValidationError):
        PlaybackRequest.model_validate({'mode': 'direct'})


# --- the track -------------------------------------------------------------------


def test_the_track_point_time_is_seconds_as_a_float() -> None:
    assert VideoTrackPoint.model_fields['t_s'].annotation is float


def test_the_track_serves_segments_not_a_flat_point_list() -> None:
    assert 'points' not in VideoTrack.model_fields
    assert VideoTrack.model_validate(_example(VideoTrack)).segments[0].points


# --- the export ------------------------------------------------------------------


def test_the_library_document_holds_every_video_model() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert set(schemas) >= EXPECTED


def test_the_export_lists_the_video_module() -> None:
    assert 'src.schemas.curation.library_video' in export.LIBRARY_MODEL_MODULES
