"""``GET {L}/videos/{image_id}``: the facts the player needs: display size, rotation, bitrate, codec words,
the types it tests (the codec rules of ``video_codec`` mapped to the wire) and the track the map uses."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _video_fakes import IMAGE_ID, World, install, track_row, video_row

from src.domain.video_codec import facts_of_row, probe_specs
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video import VideoDetail
from src.services.library.video.detail import probe_type, read_video_detail
from src.services.privacy import redact_boxes
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
pytestmark = pytest.mark.asyncio


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, bound_library: Any) -> World:
    return install(monkeypatch, World())


async def _detail(*, transcode_on: bool = True) -> VideoDetail:
    found = await read_video_detail(fake_session(), PROJECT, IMAGE_ID, transcode_on=transcode_on)
    assert found is not None
    VideoDetail.model_validate(found.model_dump())
    return found


async def test_the_start_offset_is_served_as_stored(world: World) -> None:
    world.video = video_row(start_offset_s=0.5)
    assert (await _detail()).start_offset_s == 0.5
    world.video = video_row(start_offset_s=None)
    assert (await _detail()).start_offset_s is None


async def test_the_plain_facts(world: World) -> None:
    got = await _detail()
    assert got.image_id == to_wire(IMAGE_ID)
    assert got.file_name == 'IMG_0001.MOV'
    assert got.folder == 'Phone/2023'
    assert (got.width, got.height, got.rotation_deg) == (3840, 2160, 0)
    assert got.frame_rate == 29.97
    assert got.bitrate_bps == 36_000_000
    assert got.start_utc == '2023-10-10T12:00:00Z'
    assert got.taken_local == '2023-10-10T14:00:00'
    assert got.codec_label == 'HEVC (H.265)'
    assert got.file_path.endswith(f'/library/videos/{to_wire(IMAGE_ID)}/file')
    assert got.file_path.startswith('/curation/projects/')


async def test_an_uploaded_video_keeps_the_name_its_owner_gave_it(world: World) -> None:
    """The store key of an upload is its content hash; the name shown is the one the person uploaded,
    as for a photo."""
    world.video = video_row(
        source_identifier='Holiday\\clip 3.mov', path='kept/ab/cd/ab12cd34ef56.mov'
    )
    got = await _detail()
    assert got.file_name == 'clip 3.mov'
    assert got.folder == 'Holiday'


async def test_a_video_with_no_source_name_shows_the_last_part_of_its_store_key(
    world: World,
) -> None:
    world.video = video_row(source_identifier=None, path='kept/ab/cd/ab12cd34ef56.mov')
    assert (await _detail()).file_name == 'ab12cd34ef56.mov'


async def test_a_video_with_a_poster_serves_it_as_its_thumbnail_with_the_content_key(
    world: World,
) -> None:
    world.poster_t_s = 2.0
    got = await _detail()
    assert got.poster_url is not None
    assert got.poster_url.startswith('/curation/projects/')
    assert got.poster_url.endswith(f'/images/{IMAGE_ID.hex}/thumbnail?c=ab12ab12ab12')


async def test_a_video_the_analysis_has_made_no_poster_for_serves_none(world: World) -> None:
    world.poster_t_s = None
    assert (await _detail()).poster_url is None


async def test_a_file_with_no_source_name_has_the_folder_of_its_stored_path(world: World) -> None:
    world.video = video_row(source_identifier=None)
    assert (await _detail()).folder == 'source/phone'
    world.video = video_row(source_identifier='IMG_0001.MOV')
    assert (await _detail()).folder == ''


async def test_the_analysis_of_a_video_waiting_for_the_engine_is_served_in_words(
    world: World,
) -> None:
    got = await _detail()
    assert got.analysis is not None
    assert (got.analysis.state, got.analysis.windows_total) == ('waiting', 10)
    assert got.analysis.words == 'Waiting to be analyzed.'


async def test_with_no_video_engine_ready_the_detail_says_analysis_is_not_running_and_what_to_do(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fixtures.fake_valkey import FakeValkey

    from src.services import resource_links
    from src.services.library.video import engine_state

    down = FakeValkey({engine_state.ENGINES_READY_KEY: ('0', 180)})
    monkeypatch.setattr(resource_links, 'valkey_client', lambda: FakeValkey(down.data))
    got = await _detail()
    assert got.analysis is not None
    assert got.analysis.state == 'off'
    assert 'not running on this server' in got.analysis.words
    assert 'start the video engine' in got.analysis.words


async def test_the_storyboard_is_linked_only_once_a_whole_one_is_recorded(world: World) -> None:
    assert (await _detail()).storyboard_url is None
    world.video = video_row(
        storyboard={'interval_s': 2.0, 'tile_w': 160, 'tile_h': 90, 'tiles': 50}
    )
    assert (await _detail()).storyboard_url is None  # half-written: no sheet keys
    world.video = video_row(
        storyboard={'interval_s': 2.0, 'tile_w': 160, 'tile_h': 90, 'tiles': 50, 'sheets': ['k']}
    )
    url = (await _detail()).storyboard_url
    assert url is not None
    assert url.endswith(f'/library/videos/{to_wire(IMAGE_ID)}/storyboard.vtt')


async def test_the_storyboard_is_not_linked_while_faces_or_plates_are_covered(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scrubbing sheets are pictures with no box of their own, so a covered subject withholds them."""
    world.video = video_row(
        storyboard={'interval_s': 2.0, 'tile_w': 160, 'tile_h': 90, 'tiles': 50, 'sheets': ['k']}
    )

    async def covered(*_a: Any) -> dict[str, str]:
        return {'face': 'blur'}

    monkeypatch.setattr(redact_boxes, 'surface_styles', covered)
    assert (await _detail()).storyboard_url is None


async def test_a_ninety_degree_clip_is_taller_than_wide_and_says_so(world: World) -> None:
    world.video = video_row(rotation_deg=90)
    got = await _detail()
    assert (got.width, got.height, got.rotation_deg) == (2160, 3840, 90)


async def test_unknown_facts_are_null_and_rotation_is_zero(world: World) -> None:
    world.video = video_row(
        rotation_deg=None,
        width=None,
        height=None,
        duration_s=None,
        frame_rate=None,
        codec=None,
        start_utc=None,
        end_utc=None,
        taken_local=None,
    )
    got = await _detail()
    assert (got.width, got.height, got.rotation_deg) == (None, None, 0)
    assert (got.bitrate_bps, got.codec_label, got.start_utc, got.taken_local) == (
        None,
        None,
        None,
        None,
    )


async def test_probe_types_are_the_codec_rules_mapped(world: World) -> None:
    got = await _detail()
    expected = [probe_type(s) for s in probe_specs(facts_of_row(world.video or {}), True)]
    assert got.probe_types == expected
    assert [p.key for p in got.probe_types] == ['original', 'remux', 'transcode']
    remux = got.probe_types[1]
    assert remux.mime == 'video/mp4; codecs="hvc1.2.4.L153.B0, mp4a.40.2"'
    assert remux.video is not None
    assert remux.video.content_type == 'video/mp4; codecs="hvc1.2.4.L153.B0"'


async def test_a_transcode_is_offered_only_when_the_server_does(world: World) -> None:
    assert [p.key for p in (await _detail(transcode_on=False)).probe_types] == ['original', 'remux']


async def test_a_file_with_no_codec_string_is_probed_by_container_alone(world: World) -> None:
    world.video = video_row(codec_string=None)
    got = await _detail(transcode_on=False)
    assert [p.key for p in got.probe_types] == ['original']
    original = got.probe_types[0]
    assert original.mime == 'video/mp4'
    assert original.video is None


async def test_the_track_id_is_the_track_routes_choice_and_the_covering_read_is_skipped(
    world: World,
) -> None:
    world.embedded = [track_row(10)]
    got = await _detail()
    assert (got.has_track, got.track_id) == (True, str(uuid.UUID(int=10)))
    assert 'covering' not in world.calls
    world.calls.clear()
    world.embedded = []
    world.covering = [track_row(20, kind='gpx_file')]
    got = await _detail()
    assert (got.has_track, got.track_id) == (True, str(uuid.UUID(int=20)))
    assert world.calls.count('embedded') == 1


async def test_no_track_and_a_drop_policy_have_no_track_id(world: World) -> None:
    assert (await _detail()).has_track is False
    world.policy = 'drop'
    world.embedded = [track_row(10)]
    got = await _detail()
    assert (got.has_track, got.track_id) == (False, None)


async def test_a_video_this_library_does_not_hold_is_none(world: World) -> None:
    world.video = None
    assert await read_video_detail(fake_session(), PROJECT, IMAGE_ID, transcode_on=True) is None


async def test_the_route_is_404_for_a_missing_video_and_a_bad_id(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    from fastapi import HTTPException

    from src.routers.curation import library_videos
    from src.schemas.curation.admin_settings import VideoSettings
    from src.services.server_settings.model import ServerSettings

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    monkeypatch.setattr(library_videos, 'project_tx', tx)
    monkeypatch.setattr(library_videos, 'current_project_id', lambda: PROJECT)
    off = ServerSettings(videos=VideoSettings(transcode='off'))
    world.video = None
    for wanted in (to_wire(IMAGE_ID), 'nope'):
        with pytest.raises(HTTPException) as caught:
            await library_videos.get_video_route(wanted, fake_session(), off)
        assert caught.value.status_code == 404
    world.video = video_row()
    got = await library_videos.get_video_route(to_wire(IMAGE_ID), fake_session(), off)
    assert [p.key for p in got.probe_types] == ['original', 'remux']
