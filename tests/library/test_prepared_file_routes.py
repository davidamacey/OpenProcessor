"""``GET {L}/videos/{image_id}/remux`` and ``.../hls/...``: ranges, headers, the 404 before a key is built, and the
503 a player retries while the job is alive (RFC 8216 playlists; hls.js retries a 5xx, not a 4xx).

The routes run on a bare app over a real database and a temporary store (``_playback_app``).
"""

from __future__ import annotations

import uuid

import pytest
from _playables import seed_playable
from _playback_app import World, build
from fixtures.job_rows import sql

from src.domain import video_keys
from src.domain.wire_ids import to_wire
from src.services.library.video import transcode


pytestmark = pytest.mark.db

DATA = bytes(i % 251 for i in range(4_000))
PLAYLIST = transcode.vod_playlist(18.0)


@pytest.fixture
def world(pg_env, monkeypatch, tmp_path, library_record) -> World:
    return build(
        pg_env,
        monkeypatch,
        tmp_path,
        library_record,
        codec='hev1',
        codec_string='hev1.1.6.L93.B0',
    )


def remux_ready(world: World) -> int:
    key = seed_playable(world.pg, world.project, world.photo_key, state='ready')
    folder = world.folder('remux', key)
    folder.mkdir(parents=True)
    (folder / 'remux.mp4').write_bytes(DATA)
    return key


def hls(world: World, state: str = 'preparing', *, segments: int = 1) -> int:
    key = seed_playable(world.pg, world.project, world.photo_key, mode='transcode', state=state)
    folder = world.folder('transcode', key)
    folder.mkdir(parents=True)
    (folder / 'index.m3u8').write_text(PLAYLIST)
    (folder / 'init.mp4').write_bytes(b'init')
    (folder / 'ffmpeg.m3u8').write_text('internal')
    for number in range(segments):
        (folder / f'seg_{number:05d}.m4s').write_bytes(DATA)
    return key


def _still(world: World, *, clip: bool) -> tuple[int, str]:
    """A photo of kind ``photo`` in the world's project; with ``clip`` it is a Live still with a stored clip."""
    [(photo, image)] = sql(
        world.pg,
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        "decode_route, source) VALUES (%s, gen_random_uuid(), decode(md5(random()::text), 'hex'), "
        "'source/live/IMG_1.HEIC', 10, 4, 3, 1, 'gpu', 'test') RETURNING photo_key, image_id",
        world.project,
    )
    sql(
        world.pg,
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) VALUES (%s, %s, 1, now())',
        photo,
        world.project,
    )
    if clip:
        sql(
            world.pg,
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
            "VALUES (%s, %s, 'motion', 'source/live/IMG_1.MOV', 900)",
            photo,
            world.project,
        )
        sql(
            world.pg,
            'INSERT INTO motion_clips (project_id, photo_key, storage_key, tracks_reader, size_bytes) '
            "VALUES (%s, %s, 'source/live/IMG_1.MOV', '3', 900)",
            world.project,
            photo,
        )
    return photo, to_wire(image)


def test_a_plain_photo_has_no_prepared_copy_and_answers_the_sentence_of_an_unknown_video(
    world: World,
) -> None:
    _photo, image = _still(world, clip=False)
    for tail in ('remux', 'preview', 'hls/index.m3u8'):
        got = world.client.get(f'/videos/{image}/{tail}')
        assert got.status_code == 404, tail
        unknown = world.client.get(f'/videos/{to_wire(uuid.uuid4())}/{tail}')
        assert got.json()['detail']['error'] == unknown.json()['detail']['error'] == 'not_found'


def test_a_live_stills_ready_copy_is_served_by_the_same_route_as_a_videos(world: World) -> None:
    photo, image = _still(world, clip=True)
    assert world.client.get(f'/videos/{image}/remux').status_code == 404  # no copy yet
    key = seed_playable(world.pg, world.project, photo, state='ready')
    folder = world.store.local_path_for(
        video_keys.playable_folder(7, uuid.UUID(image), 'remux', key), write=True
    )
    folder.mkdir(parents=True)
    (folder / 'remux.mp4').write_bytes(DATA)
    got = world.client.get(f'/videos/{image}/remux')
    assert (got.status_code, got.content) == (200, DATA)


def test_a_remux_that_is_not_ready_is_404_playable_not_ready(world: World) -> None:
    assert world.client.get(world.url('remux')).status_code == 404  # no row
    seed_playable(world.pg, world.project, world.photo_key)  # preparing
    got = world.client.get(world.url('remux'))
    assert got.status_code == 404
    assert got.json()['detail']['error'] == 'playable_not_ready'


def test_a_ready_remux_answers_ranges_with_the_private_cache_header(world: World) -> None:
    remux_ready(world)
    whole = world.client.get(world.url('remux'))
    assert (whole.status_code, whole.content) == (200, DATA)
    assert whole.headers['content-type'] == 'video/mp4'
    assert whole.headers['cache-control'] == 'private, max-age=3600'
    part = world.client.get(world.url('remux'), headers={'Range': 'bytes=0-99'})
    assert (part.status_code, part.headers['content-range']) == (206, 'bytes 0-99/4000')
    assert part.content == DATA[:100]


def test_two_ranges_are_answered_for_the_first_only(world: World) -> None:
    remux_ready(world)
    got = world.client.get(world.url('remux'), headers={'Range': 'bytes=0-9,20-29'})
    assert (got.status_code, got.headers['content-range'], got.content) == (
        206, 'bytes 0-9/4000', DATA[:10],
    )  # fmt: skip


def test_a_preview_is_served_only_once_its_row_is_ready(world: World) -> None:
    assert world.client.get(world.url('preview')).status_code == 404  # no row
    key = seed_playable(world.pg, world.project, world.photo_key, mode='preview')  # preparing
    folder = world.folder('preview', key)
    folder.mkdir(parents=True)
    (folder / 'preview.mp4').write_bytes(DATA)
    assert world.client.get(world.url('preview')).status_code == 404
    sql(world.pg, "UPDATE video_playables SET state = 'ready' WHERE playable_key = %s", key)
    got = world.client.get(world.url('preview'))
    assert (got.status_code, got.content) == (200, DATA)
    assert got.headers['content-type'] == 'video/mp4'


def test_the_playlist_is_served_whole_and_never_cached(world: World) -> None:
    hls(world)
    got = world.client.get(world.url('hls/index.m3u8'))
    assert got.status_code == 200
    assert got.text == PLAYLIST
    assert got.headers['content-type'].startswith('application/vnd.apple.mpegurl')
    assert got.headers['cache-control'] == 'no-cache'


def test_a_segment_and_the_init_file_are_cached_privately_for_an_hour(world: World) -> None:
    hls(world)
    segment = world.client.get(world.url('hls/seg_00000.m4s'))
    assert (segment.status_code, segment.content) == (200, DATA)
    assert segment.headers['cache-control'] == 'private, max-age=3600'
    assert segment.headers['content-type'] == 'video/mp4'
    assert world.client.get(world.url('hls/init.mp4')).content == b'init'


@pytest.mark.parametrize(
    'name',
    [
        '..',
        'ffmpeg.m3u8',
        'seg_1.m4s',
        'seg_00000.ts',
        'seg_00000.m4s.tmp',
        'init.mp4x',
        '%2e%2e',
        'a%2Fb',
    ],
)
def test_a_name_that_is_not_a_servable_file_is_404_before_any_key_is_built(
    world: World, name: str
) -> None:
    hls(world)
    world.statements.clear()
    got = world.client.get(world.url(f'hls/{name}'))
    assert got.status_code == 404
    assert world.statements == []


def test_a_listed_segment_not_written_yet_is_503_with_retry_after_while_the_job_is_alive(
    world: World,
) -> None:
    hls(world, segments=1)
    got = world.client.get(world.url('hls/seg_00001.m4s'))
    assert (got.status_code, got.headers['retry-after']) == (503, '2')
    assert got.json()['detail']['error'] == 'playable_not_ready'


def test_the_same_segment_is_404_once_the_row_failed_or_is_gone(world: World) -> None:
    key = hls(world, segments=1)
    sql(
        world.pg,
        "UPDATE video_playables SET state = 'failed', failure = 'timeout' WHERE playable_key = %s",
        key,
    )
    assert world.client.get(world.url('hls/seg_00001.m4s')).status_code == 404
    sql(world.pg, 'DELETE FROM video_playables WHERE playable_key = %s', key)
    assert world.client.get(world.url('hls/seg_00001.m4s')).status_code == 404


def test_a_segment_past_the_end_of_a_ready_version_is_404_not_503(world: World) -> None:
    hls(world, 'ready', segments=1)
    assert world.client.get(world.url('hls/seg_00005.m4s')).status_code == 404


def test_a_missing_playlist_is_404_even_while_the_job_is_alive(world: World) -> None:
    key = seed_playable(world.pg, world.project, world.photo_key, mode='transcode')
    world.folder('transcode', key).mkdir(parents=True)
    assert world.client.get(world.url('hls/index.m3u8')).status_code == 404


def test_another_projects_video_and_a_workspace_project(world: World) -> None:
    other = '00000000-0000-4000-8000-000000000001'
    for tail in ('remux', 'hls/index.m3u8', 'hls/init.mp4'):
        assert world.client.get(f'/videos/{other}/{tail}').status_code == 404
