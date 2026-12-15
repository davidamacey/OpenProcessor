"""The store keys of a prepared video version: one folder per (video, mode, attempt)."""

from __future__ import annotations

import uuid
from typing import get_args

import pytest

from src.db.models.library import PLAYABLE_MODES
from src.domain import video_keys
from src.domain.storage_keys import is_store_writable, parse_key
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video import PreparedMode
from tests._fake_args import fake_as


VIDEO = uuid.UUID(hex='0123456789abcdef0123456789abcdef')


def test_the_modes_are_the_stored_and_the_wire_ones() -> None:
    # the playback decision knows the two modes of today; ``preview``, ``clip`` and ``analysis`` are stored modes the
    # video lanes of chapter 14 (L-TP, L-VTR) teach it
    assert (*video_keys.PREPARED_MODES, 'preview', 'clip', 'analysis') == PLAYABLE_MODES
    assert get_args(PreparedMode) == video_keys.PREPARED_MODES


@pytest.mark.parametrize('mode', ['remux', 'transcode'])
def test_the_folder_of_each_mode_is_under_the_store_root(mode: str) -> None:
    folder = video_keys.playable_folder(12, VIDEO, mode, 7)
    assert folder == f'store/projects/12/derived/video/{to_wire(VIDEO)}/{mode}-7'


def test_a_folder_key_round_trips_and_is_writable() -> None:
    folder = video_keys.playable_folder(12, VIDEO, 'remux', 7)
    parsed = parse_key(video_keys.remux_file(folder))
    assert parsed.root == 'store'
    assert parsed.parts[-1] == 'remux.mp4'
    assert is_store_writable(parsed.parts)
    assert is_store_writable(parse_key(folder).parts)


@pytest.mark.parametrize('mode', ['', 'direct', 'Remux', 'remux/../x', 'none'])
def test_a_bad_mode_is_refused(mode: str) -> None:
    with pytest.raises(ValueError, match='mode'):
        video_keys.playable_folder(12, VIDEO, mode, 1)


def test_a_video_id_that_is_not_a_uuid_is_refused() -> None:
    with pytest.raises(TypeError):
        video_keys.playable_folder(12, fake_as(uuid.UUID, '../../x'), 'remux', 1)


@pytest.mark.parametrize('playable_key', [0, -3])
def test_a_playable_key_below_one_is_refused(playable_key: int) -> None:
    with pytest.raises(ValueError, match='playable key'):
        video_keys.playable_folder(12, VIDEO, 'remux', playable_key)


@pytest.mark.parametrize('name', ['init.mp4', 'seg_00000.m4s', 'seg_12345.m4s', 'index.m3u8'])
def test_an_hls_name_is_built_in_the_folder(name: str) -> None:
    folder = video_keys.playable_folder(12, VIDEO, 'transcode', 3)
    assert video_keys.hls_file(folder, name) == f'{folder}/{name}'


def test_the_internal_ffmpeg_playlist_is_built_but_not_servable() -> None:
    folder = video_keys.playable_folder(12, VIDEO, 'transcode', 3)
    assert video_keys.hls_file(folder, video_keys.FFMPEG_PLAYLIST) == f'{folder}/ffmpeg.m3u8'
    assert not video_keys.HLS_NAME.fullmatch(video_keys.FFMPEG_PLAYLIST)


@pytest.mark.parametrize(
    'name',
    [
        '',
        '../index.m3u8',
        'seg_1.m4s',
        'seg_000000.m4s',
        'seg_0000a.m4s',
        'init.mp4/x',
        'a.mp4',
        'index.m3u8\n',
        'ffmpeg.m3u8.tmp',
    ],
)
def test_a_name_outside_the_hls_set_is_refused(name: str) -> None:
    folder = video_keys.playable_folder(12, VIDEO, 'transcode', 3)
    with pytest.raises(ValueError, match='HLS'):
        video_keys.hls_file(folder, name)


def test_the_video_folder_holds_every_mode_and_names_its_video_back() -> None:
    folder = video_keys.video_folder(12, VIDEO)
    assert folder == f'store/projects/12/derived/video/{to_wire(VIDEO)}'
    assert folder.startswith(video_keys.videos_root(12) + '/')
    assert video_keys.playable_folder(12, VIDEO, 'remux', 7).startswith(folder + '/')
    assert video_keys.image_id_of(f'{folder}/remux-7/remux.mp4') == VIDEO


@pytest.mark.parametrize(
    'key',
    [
        'store/projects/12/derived/video',
        'store/projects/12/derived/video/not-a-video/remux-1/remux.mp4',
        'store/projects/12/derived/crops/0123456789abcdef0123456789abcdef/x.jpg',
    ],
)
def test_a_key_that_names_no_video_has_no_video_id(key: str) -> None:
    assert video_keys.image_id_of(key) is None


def test_the_analysis_copy_is_a_stored_mode_never_a_served_one() -> None:
    assert (*video_keys.PREPARED_MODES, 'analysis', 'preview') == video_keys.STORED_MODES
    assert not {'analysis', 'preview'} & set(video_keys.PREPARED_MODES)
    folder = video_keys.playable_folder(7, uuid.UUID(int=1), 'analysis', 3)
    assert folder.endswith('/analysis-3')
    assert (
        video_keys.analysis_file(folder) == f'{folder}/analysis-r{video_keys.ANALYSIS_RECIPE}.mp4'
    )
    with pytest.raises(ValueError, match='not a stored video mode'):
        video_keys.playable_folder(7, uuid.UUID(int=1), 'clip', 3)


def test_the_preview_is_one_mp4_in_its_own_folder() -> None:
    folder = video_keys.playable_folder(7, uuid.UUID(int=1), 'preview', 4)
    assert folder.endswith('/preview-4')
    assert video_keys.preview_file(folder) == f'{folder}/preview.mp4'


def test_a_kept_still_is_a_file_under_the_videos_own_folder() -> None:
    image = uuid.UUID(int=1)
    key = video_keys.still_file(7, image, 12.3456)
    assert key.startswith(video_keys.video_folder(7, image) + '/stills/')
    assert key.endswith('/000012346.jpg')
    assert video_keys.image_id_of(key) == image


def test_a_storyboard_sheet_is_a_numbered_jpeg_in_the_storyboard_folder_of_its_video() -> None:
    image = uuid.UUID(int=1)
    folder = video_keys.storyboard_folder(7, image)
    assert folder.startswith(video_keys.video_folder(7, image) + '/')
    assert video_keys.storyboard_file(7, image, 12) == f'{folder}/12.jpg'
    with pytest.raises(ValueError, match='sheet number'):
        video_keys.storyboard_file(7, image, -1)
