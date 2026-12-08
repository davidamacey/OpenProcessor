"""``GET`` and ``POST {L}/videos/{image_id}/playback``: the plan, its writes (none for the GET), the start of a
preparation and the answers for what is refused.

The routes run on a bare app over a real database; only the broker is replaced (``_playback_app``).
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import Any

import pytest
from _playables import playable_row, seed_playable
from _playback_app import World, build
from fixtures.job_rows import sql

from src.domain.wire_ids import to_wire


pytestmark = pytest.mark.db

HEVC = {'codec': 'hev1', 'codec_string': 'hev1.1.6.L93.B0', 'audio_codec': 'lpcm'}


@pytest.fixture
def world(pg_env, monkeypatch, tmp_path, library_record) -> World:
    return build(pg_env, monkeypatch, tmp_path, library_record, **HEVC)


def get(world: World, *supported: str, failed: tuple[str, ...] = ()) -> Any:
    params = [('supported', s) for s in supported] + [('failed', f) for f in failed]
    return world.client.get(world.url('playback'), params=params)


def post(world: World, mode: str) -> Any:
    return world.client.post(world.url('playback'), json={'mode': mode})


def jobs(world: World) -> list[Any]:
    return sql(world.pg, 'SELECT kind, status FROM jobs WHERE project_id = %s', world.project)


def test_a_get_issues_no_write_statement_for_any_state(world: World) -> None:
    world.workers('media_remux', 'media_transcode', capabilities='{"nvenc": true}')
    seed_playable(world.pg, world.project, world.photo_key, mode='transcode')
    for supported in (('original',), ('remux',), ('transcode',)):
        assert get(world, *supported).status_code == 200
    assert world.writes() == []
    assert jobs(world) == []


def test_a_supported_original_is_played_directly(world: World) -> None:
    got = get(world, 'original', 'remux').json()
    assert (got['mode'], got['state'], got['media']) == ('direct', 'ready', 'video')
    assert got['url'].endswith(f'/library/videos/{to_wire(world.image_id)}/file')
    assert got['note'] == 'Playing the original file.'


def test_a_remux_that_was_never_started_says_not_started(world: World) -> None:
    world.workers('media_remux')
    got = get(world, 'remux').json()
    assert (got['mode'], got['state'], got['url'], got['can_retry']) == (
        'remux', 'not_started', None, False,
    )  # fmt: skip


def test_a_preparing_remux_says_so_and_asks_to_be_polled(world: World) -> None:
    world.workers('media_remux')
    seed_playable(world.pg, world.project, world.photo_key)
    got = get(world, 'remux').json()
    assert (got['state'], got['retry_after_s'], got['url']) == ('preparing', 2, None)
    assert got['note'] == 'Preparing this video for your browser'


def test_a_ready_remux_serves_its_url(world: World) -> None:
    world.workers('media_remux')
    seed_playable(world.pg, world.project, world.photo_key, state='ready')
    got = get(world, 'remux').json()
    assert (got['state'], got['retry_after_s']) == ('ready', None)
    assert got['url'].endswith(f'/videos/{to_wire(world.image_id)}/remux')
    assert got['mime'] == 'video/mp4'


def test_a_transcode_is_playable_while_preparing_once_a_segment_is_ready(world: World) -> None:
    world.workers('media_transcode', capabilities='{"nvenc": true}')
    key = seed_playable(world.pg, world.project, world.photo_key, mode='transcode')
    queued = get(world, 'transcode').json()
    assert (queued['state'], queued['url']) == ('preparing', None)
    assert queued['note'] == 'Waiting for another video to finish preparing'
    sql(world.pg, 'UPDATE video_playables SET ready_s = 80 WHERE playable_key = %s', key)
    running = get(world, 'transcode').json()
    assert (running['media'], running['ready_s']) == ('hls', 80.0)
    assert running['url'].endswith(f'/videos/{to_wire(world.image_id)}/hls/index.m3u8')
    assert running['mime'] == 'application/vnd.apple.mpegurl'
    assert running['note'] == 'Preparing this video for your browser: 1:20 of 1:00 ready'


def test_a_failed_version_serves_its_sentence_and_whether_to_retry(world: World) -> None:
    world.workers('media_remux')
    seed_playable(world.pg, world.project, world.photo_key, state='failed', failure='timeout')
    got = get(world, 'remux').json()
    assert (got['state'], got['can_retry']) == ('failed', True)
    assert got['note'] == 'Preparing this video took too long. Try again.'


def test_no_encoder_and_no_remux_worker_are_served_reasons(world: World) -> None:
    got = get(world, 'transcode').json()
    assert (got['mode'], got['state'], got['url']) == ('none', 'unavailable', None)
    assert got['note'].endswith('this server has no working video encoder to convert it.')
    assert get(world, 'remux').json()['note'] == (
        'The service that prepares videos for browsers is not running.'
    )


def test_a_missing_original_is_a_served_reason(world: World) -> None:
    sql(
        world.pg,
        "UPDATE library_videos SET source_state = 'missing' WHERE photo_key = %s",
        world.photo_key,
    )
    got = get(world, 'original').json()
    assert (got['mode'], got['note']) == (
        'none',
        'The original video file is missing from its folder.',
    )


@pytest.mark.parametrize(
    'params',
    [
        [('supported', 'sideways')],
        [('supported', k) for k in ('original', 'remux', 'transcode', 'original')],
    ],
)
def test_an_unknown_key_or_four_keys_are_refused(
    world: World, params: list[tuple[str, str]]
) -> None:
    assert world.client.get(world.url('playback'), params=params).status_code == 422


def test_a_post_starts_one_job_a_repeat_joins_it_and_a_play_is_recorded(world: World) -> None:
    world.workers('media_remux')
    first = post(world, 'remux').json()
    assert (first['mode'], first['state']) == ('remux', 'preparing')
    again = post(world, 'remux').json()
    assert again['state'] == 'preparing'
    assert [kind for kind, _status in jobs(world)] == ['library_video_remux']
    assert len(world.dispatched) == 1
    [(key,)] = sql(
        world.pg, 'SELECT playable_key FROM video_playables WHERE project_id = %s', world.project
    )
    sql(
        world.pg,
        "UPDATE video_playables SET last_played_at = now() - interval '2 days' WHERE playable_key = %s",
        key,
    )
    post(world, 'remux')
    [(recent,)] = sql(
        world.pg,
        "SELECT last_played_at > now() - interval '1 minute' FROM video_playables WHERE playable_key = %s",
        key,
    )
    assert recent is True
    assert playable_row(world.pg, key)['state'] == 'preparing'


def test_a_post_for_a_mode_the_rules_refuse_starts_nothing(world: World) -> None:
    refused = post(world, 'transcode').json()  # no encoder worker is live
    assert (refused['mode'], refused['state']) == ('none', 'unavailable')
    assert jobs(world) == []
    assert sql(
        world.pg, 'SELECT count(*) FROM video_playables WHERE project_id = %s', world.project
    ) == [(0,)]


def test_a_post_for_a_mode_the_file_does_not_need_is_refused(
    pg_env, monkeypatch, tmp_path, library_record
) -> None:
    world = build(
        pg_env,
        monkeypatch,
        tmp_path,
        library_record,
        **{**HEVC, 'codec': 'apch', 'codec_string': 'apch'},
    )
    world.workers('media_remux')
    assert post(world, 'remux').json()['mode'] == 'none'
    assert jobs(world) == []


def test_a_workspace_project_is_409(pg_env, monkeypatch, tmp_path, workspace_record) -> None:
    world = build(pg_env, monkeypatch, tmp_path, replace(workspace_record), **HEVC)
    assert get(world, 'original').status_code == 409
    assert post(world, 'remux').status_code == 409


def test_another_projects_video_and_a_bad_id_are_404(world: World) -> None:
    other = uuid.uuid4()
    assert (
        world.client.get(
            f'/videos/{other}/playback', params=[('supported', 'original')]
        ).status_code
        == 404
    )
    assert world.client.post(f'/videos/{other}/playback', json={'mode': 'remux'}).status_code == 404
    assert (
        world.client.get(
            '/videos/not-a-uuid/playback', params=[('supported', 'original')]
        ).status_code
        == 404
    )
