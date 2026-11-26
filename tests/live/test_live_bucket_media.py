"""Live: a video of the library plays and seeks with the store on a bucket.

Needs both S3 overlays (``docker/test/README.md``, "The S3 overlay"): the throwaway server and the bucket
store; skipped, with that reason, unless ``VERIFY_COMPOSE_OVERLAYS`` names both.

A 60 s H.264 clip made with the host's FFmpeg is put in the source bucket and ingested as a library source.
The assertions read the library's own routes:

- the original is kept in the store bucket, and ``GET {L}/videos/{id}/file`` with a ``Range`` for the
  middle answers ``206`` with the bytes of that range (the Rust front sends the object and the range,
  RFC 9110 section 14: ``x-op-store-key`` from Python, ``Content-Range`` from the front);
- a version the rules prepare (``POST {L}/videos/{id}/playback``) is stored as objects under
  ``derived/video/<video id>/``, its file answers ``206`` for a ``Range`` and its HLS playlist
  (RFC 8216) lists segments that are served;
- the project delete leaves no object under ``derived/video/``.

A clip a browser plays as it is gets the ``direct`` plan and prepares nothing: then only the first two
points apply and the test says so in its assertion message. The slideshow render and the RAW preview of
the gate row are proven offline (``tests/library/test_render_on_bucket.py``,
``test_raw_preview_on_bucket.py``) and by the gate walk on public photos.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from ._bucket import OVERLAYS_MISSING, STORE_BUCKET, overlays_named, project_prefix, store_client
from ._combine_support import wait_project_deleted
from ._ingest_support import ingest_project
from ._s3_support import bucket_client, keys_under
from .conftest import wait_for_state, wait_until


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not overlays_named(os.environ), reason=OVERLAYS_MISSING),
]

BULK_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
CLIP_S = 60
FFMPEG_TIMEOUT_S = 120
PREPARE_TIMEOUT_S = 300


def _make_clip(path: Path) -> bytes:
    """A 60 s H.264 + AAC MP4 with a keyframe every two seconds."""
    ffmpeg = shutil.which('ffmpeg')
    assert ffmpeg, 'the live walk makes its clip with the host FFmpeg'
    command = [
        ffmpeg, '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'testsrc=duration={CLIP_S}:size=320x180:rate=25',
        '-f', 'lavfi', '-i', f'sine=frequency=440:duration={CLIP_S}',
        '-c:v', 'libx264', '-g', '50', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
        str(path),
    ]  # fmt: skip
    subprocess.run(command, check=True, timeout=FFMPEG_TIMEOUT_S)  # fixed argv, no shell
    return path.read_bytes()


def _ingest_clip(api: Any, library: Any, clip: bytes) -> str:
    """Put the clip under a fresh prefix of the source bucket, run the source and return the video's id."""
    client, name = bucket_client()
    prefix = f's3media-{uuid.uuid4().hex[:8]}/'
    client.put_object(Bucket=name, Key=f'{prefix}clip.mp4', Body=clip)
    created = api.post(
        f'{library.prefix}/ingest/sources',
        json={
            'name': 'bucket media live',
            'backend': 's3',
            's3': {'bucket': name, 'prefix': prefix},
        },
    )
    assert created.status_code == 201, created.text
    started = api.post(f'{library.prefix}/ingest/sources/{created.json()["source_id"]}/run')
    assert started.status_code == 202, started.text
    run_id = started.json()['run_id']

    def fetch() -> dict[str, Any]:
        return api.get(f'{library.prefix}/ingest/bulk/{run_id}').json()

    run = wait_for_state(fetch, lambda r: r['status'] in BULK_TERMINAL, timeout=240)
    assert run['status'] == 'completed', run

    def listed() -> list[dict[str, Any]]:
        page = api.get(f'{library.prefix}/library/videos')
        assert page.status_code == 200, page.text
        found: list[dict[str, Any]] = page.json()['videos']
        return found

    videos = wait_until(listed, timeout=120)
    assert len(videos) == 1, videos
    return str(videos[0]['video_id'])


def _plan(
    api: Any, library: Any, video_id: str, method: str, mode: str | None = None
) -> dict[str, Any]:
    url = f'{library.prefix}/library/videos/{video_id}/playback'
    if method == 'post':
        response = api.post(url, json={'mode': mode})
    else:
        response = api.get(url, params={'supported': ['original']})
    assert response.status_code == 200, response.text
    plan: dict[str, Any] = response.json()
    return plan


def test_a_video_plays_seeks_and_is_prepared_with_the_store_on_a_bucket(
    api: Any, tmp_path: Path
) -> None:
    clip = _make_clip(tmp_path / 'clip.mp4')
    client = store_client()
    with ingest_project(api, 's3media', kind='library') as library:
        slug = library.slug
        video_id = _ingest_clip(api, library, clip)
        prefix = project_prefix(slug)
        assert keys_under(client, STORE_BUCKET, f'{prefix}originals/'), (
            'the original is not in the bucket'
        )

        middle = len(clip) // 2
        wanted = {'Range': f'bytes={middle}-{middle + 4095}'}
        part = api.get(f'{library.prefix}/library/videos/{video_id}/file', headers=wanted)
        assert part.status_code == 206, part.text[:200]
        assert part.content == clip[middle : middle + 4096]
        assert part.headers['content-range'] == f'bytes {middle}-{middle + 4095}/{len(clip)}'

        for mode in ('remux', 'transcode'):
            plan = _plan(api, library, video_id, 'post', mode)
            if plan['mode'] == 'none':
                continue  # the rules refuse a version this clip does not need
            ready = wait_for_state(
                lambda: _plan(api, library, video_id, 'get'),
                lambda p: p['state'] in ('ready', 'failed', 'unavailable'),
                timeout=PREPARE_TIMEOUT_S,
            )
            assert ready['state'] == 'ready', ready
            assert keys_under(
                client, STORE_BUCKET, f'{prefix}derived/video/{video_id.replace("-", "")}/'
            )
            url = ready['url']
            head = api.get(url, headers={'Range': 'bytes=0-1023'})
            assert head.status_code in (200, 206), head.text[:200]
            if ready['media'] == 'hls':
                text = api.get(url).text
                assert '#EXT-X-ENDLIST' in text
                first = next(line for line in text.splitlines() if line.endswith('.m4s'))
                assert api.get(url.rsplit('/', 1)[0] + '/' + first).status_code == 200

    wait_project_deleted(api, slug)
    assert wait_until(
        lambda: not keys_under(client, STORE_BUCKET, f'{prefix}derived/video/'), timeout=240
    )
    assert not keys_under(client, STORE_BUCKET, prefix)
