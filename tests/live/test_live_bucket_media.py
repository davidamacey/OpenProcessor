"""Live: a library video plays, seeks and is prepared with the store on a bucket.

Needs both S3 overlays (``docker/test/README.md``, "The S3 overlay"): the throwaway server and the bucket
store; skipped, with that reason, unless ``VERIFY_COMPOSE_OVERLAYS`` names both. The prepared version
needs FFmpeg, which the media workers have on the built images (``compose.built.yml`` runs them from the
media image).

The product makes its videos from a library's folder sources, read in place: a photo run of the source
starts the media pass (``library_metadata_scan``), which stores the video's row. With the store on a
bucket the files the product makes of a video, its prepared versions, live in the bucket (lane BK12). A
60 s H.264 + AAC clip in a MOV wrapper, which the rules remux to MP4 (``video_codec.needs_remux``), is put
with one photo in the library's folder source and the source is run. The assertions read the library's
own routes and the store:

- the original is served from its folder: ``GET {L}/videos/{id}/file`` with a ``Range`` for the middle
  answers ``206`` with the bytes of that range (RFC 9110 section 14);
- the remux the rules prepare (``POST {L}/videos/{id}/playback``) is stored as objects under
  ``derived/video/<video id>/`` of the store bucket and nothing of it in the folder store, and its file
  answers ``206`` for a ``Range`` through the front (``x-op-store-key`` from Python, the bytes and
  ``Content-Range`` from the front);
- an HLS version (RFC 8216) needs NVENC: where the rules prepare one, its playlist lists segments that
  are served; without an encoder (the harness has no GPU) they answer the ``none`` plan;
- the project delete leaves no object under ``derived/video/`` and none of the project.

The slideshow render and the RAW preview of BK12 are proven offline (``tests/library/test_render_on_bucket.py``,
``test_raw_preview_on_bucket.py``) and by the gate walk on public photos.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

import pytest

from ._bucket import OVERLAYS_MISSING, STORE_BUCKET, overlays_named, project_prefix, store_client
from ._combine_support import wait_project_deleted
from ._ingest_support import ingest_project, picture
from ._s3_support import keys_under
from .conftest import VERIFY_DATA_DIR, wait_for_state, wait_until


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
SETTLED_AGE_S = 3600


def _make_clip(path: Path) -> bytes:
    """A 60 s H.264 + AAC clip in a MOV wrapper with a keyframe every two seconds."""
    ffmpeg = shutil.which('ffmpeg')
    assert ffmpeg, 'the live walk makes its clip with the host FFmpeg'
    command = [
        ffmpeg, '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'testsrc=duration={CLIP_S}:size=320x180:rate=25',
        '-f', 'lavfi', '-i', f'sine=frequency=440:duration={CLIP_S}',
        '-c:v', 'libx264', '-g', '50', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
        '-f', 'mov', str(path),
    ]  # fmt: skip
    subprocess.run(command, check=True, timeout=FFMPEG_TIMEOUT_S)  # fixed argv, no shell
    return path.read_bytes()


def _ingest_clip(api: Any, library: Any, clip: bytes) -> str:
    """Put the clip and one photo in the library's folder source, run the source and return the
    video's id once the media pass stored it."""
    settled = time.time() - SETTLED_AGE_S
    for name, data in (('clip.mov', clip), ('still.jpg', picture((90, 120, 150)))):
        path = library.host_dir / name
        path.write_bytes(data)
        # a camera import keeps the files' old times; a file younger than the settle delay is left
        # for the next pass (folder_scan.SETTLE_S)
        os.utime(path, (settled, settled))
    created = api.post(
        f'{library.prefix}/ingest/sources',
        json={'name': 'bucket media live', 'backend': 'folder', 'folder': library.container_dir},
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

    videos = wait_until(listed, timeout=180)
    assert len(videos) == 1, videos
    return str(videos[0]['image_id'])


def _plan(api: Any, library: Any, image_id: str, mode: str, *, start: bool) -> dict[str, Any]:
    url = f'{library.prefix}/library/videos/{image_id}/playback'
    if start:
        response = api.post(url, json={'mode': mode})
    else:
        response = api.get(url, params={'supported': [mode]})
    assert response.status_code == 200, response.text
    plan: dict[str, Any] = response.json()
    return plan


def test_a_video_plays_seeks_and_is_prepared_with_the_store_on_a_bucket(
    api: Any, tmp_path: Path
) -> None:
    clip = _make_clip(tmp_path / 'clip.mov')
    client = store_client()
    with ingest_project(api, 's3media', kind='library') as library:
        slug = library.slug
        image_id = _ingest_clip(api, library, clip)
        prefix = project_prefix(slug)
        prepared_prefix = f'{prefix}derived/video/{image_id.replace("-", "")}/'

        middle = len(clip) // 2
        wanted = {'Range': f'bytes={middle}-{middle + 4095}'}
        part = api.get(f'{library.prefix}/library/videos/{image_id}/file', headers=wanted)
        assert part.status_code == 206, part.text[:200]
        assert part.content == clip[middle : middle + 4096]
        assert part.headers['content-range'] == f'bytes {middle}-{middle + 4095}/{len(clip)}'

        made = []
        for mode in ('remux', 'transcode'):
            plan = _plan(api, library, image_id, mode, start=True)
            if plan['mode'] == 'none':
                continue  # the rules refuse this version here (transcode: no NVENC)
            ready = wait_for_state(
                lambda m=mode: _plan(api, library, image_id, m, start=False),
                lambda p: p['state'] in ('ready', 'failed', 'unavailable'),
                timeout=PREPARE_TIMEOUT_S,
            )
            assert ready['state'] == 'ready', ready
            made.append(mode)
            assert keys_under(client, STORE_BUCKET, prepared_prefix), (
                f'the {mode} version is not in the bucket'
            )
            url = ready['url']
            head = api.get(url, headers={'Range': 'bytes=0-1023'})
            assert head.status_code == 206, head.text[:200]
            assert len(head.content) == 1024
            if ready['media'] == 'hls':
                text = api.get(url).text
                assert '#EXT-X-ENDLIST' in text
                first = next(line for line in text.splitlines() if line.endswith('.m4s'))
                assert api.get(url.rsplit('/', 1)[0] + '/' + first).status_code == 200
        assert 'remux' in made, 'the rules prepared no remux of a MOV clip'
        folder_store = VERIFY_DATA_DIR / 'store' / prefix / 'derived' / 'video'
        assert not folder_store.exists(), 'a prepared version was written to the folder store'

    wait_project_deleted(api, slug)
    assert wait_until(
        lambda: not keys_under(client, STORE_BUCKET, f'{prefix}derived/video/'), timeout=240
    )
    assert not keys_under(client, STORE_BUCKET, prefix)
