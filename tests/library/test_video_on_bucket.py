"""The remux and HLS jobs with the store on a bucket (a fake ffmpeg, an in-memory bucket, no database).

The original is fetched into a scratch folder the job removes; the remux MP4 is written in the scratch
root and uploaded whole; HLS files are uploaded when ffmpeg has finished them (its progress playlist
lists them), and the VOD playlist goes up only with the first segment (RFC 8216).
"""

from __future__ import annotations

import asyncio
import errno
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError
from fixtures.fake_bucket import FakeBucketClient, files_under, rooted_bucket_store

from src.db.repos import video_playables as repo
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import VideoFacts
from src.services.library import job_scratch
from src.services.library.video import ffmpeg, job_common, remux, transcode
from src.services.library.video.hls_publish import HlsPublisher
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from src.clients.storage.roots import RootedStore

PROJECT_KEY = 7
IMAGE_ID = uuid.UUID(int=0x5EED)
PLAYABLE_KEY = 3
ORIGINAL_KEY = 'store/projects/7/originals/ab/abcdef0123'
ORIGINAL = b'the kept original, as stored'
MP4 = b'a remuxed mp4'
OK = ffmpeg.RunResult(0, '', False, False)
HEADER = '#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:6\n#EXT-X-MAP:URI="init.mp4"\n'


class Ctx:
    """The parts of ``JobContext`` the two jobs use outside the database."""

    job_id = uuid.UUID(int=1)
    project_id = uuid.UUID(int=2)
    params: ClassVar[dict[str, str]] = {'image_id': str(IMAGE_ID)}

    def cancelled(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> AsyncIterator[None]:
        yield None


@pytest.fixture(autouse=True)
def _rows_are_not_written(monkeypatch: pytest.MonkeyPatch) -> None:
    async def set_progress(*_a: Any) -> bool:
        return True

    monkeypatch.setattr(job_common.repo, 'set_progress', set_progress)


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path / 'scratch'


@pytest.fixture
def bucket(
    monkeypatch: pytest.MonkeyPatch, scratch: Path, tmp_path: Path
) -> tuple[RootedStore, FakeBucketClient]:
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source' / 'clip.mov').write_bytes(b'read in place')
    store, client = rooted_bucket_store(monkeypatch, scratch, {'photos': tmp_path / 'source'})
    client.put('projects/7/originals/ab/abcdef0123', ORIGINAL)
    return store, client


def playable(path: str = ORIGINAL_KEY, *, duration: float | None = 18.0) -> repo.JobPlayable:
    facts = VideoFacts(
        container='mov',
        codec='avc1',
        codec_string='avc1.640028',
        audio_codec='mp4a.40.2',
        bit_depth=8,
        transfer=None,
        width=1920,
        height=1080,
        rotation_deg=0,
        frame_rate=30.0,
        size_bytes=len(ORIGINAL),
        duration_s=duration,
    )
    return repo.JobPlayable(PLAYABLE_KEY, 1, IMAGE_ID, path, 'present', facts)


def folder_of(mode: str) -> str:
    return video_keys.playable_folder(PROJECT_KEY, IMAGE_ID, mode, PLAYABLE_KEY)


def s3_key(key: str) -> str:
    return key.removeprefix('store/')


def remux_once(
    store: RootedStore, run: Callable[..., ffmpeg.RunResult], **kw: Any
) -> dict[str, Any]:
    return asyncio.run(
        remux._convert(
            fake_job_context(Ctx()),
            kw.get('playable') or playable(),
            folder_of('remux'),
            store,
            run,
        )
    )


def input_of(argv: list[str]) -> Path:
    return Path(argv[argv.index('-i') + 1])


# --- remux ------------------------------------------------------------------------------------


def test_a_remux_reads_a_scratch_copy_uploads_the_mp4_whole_and_leaves_no_file(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path
) -> None:
    store, client = bucket
    seen: dict[str, Any] = {}

    def run(argv: list[str], **_: Any) -> ffmpeg.RunResult:
        src = input_of(argv)
        seen['original'] = src.read_bytes()
        seen['inside'] = src.is_relative_to(scratch)
        Path(argv[-1]).write_bytes(MP4)
        return OK

    outcome = remux_once(store, run)
    assert seen == {'original': ORIGINAL, 'inside': True}
    final = s3_key(video_keys.remux_file(folder_of('remux')))
    assert client.objects[final] == MP4
    assert client.log == [final]  # the part file is never an object
    assert outcome == {'bytes': len(MP4), 'ready_s': 18.0}
    assert files_under(scratch) == []


@pytest.mark.parametrize(
    'result',
    [
        ffmpeg.RunResult(1, 'Invalid data found', False, False),
        ffmpeg.RunResult(-15, '', False, True),
    ],
    ids=['failed', 'cancelled'],
)
def test_a_remux_that_does_not_finish_uploads_nothing_and_leaves_no_file(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path, result: ffmpeg.RunResult
) -> None:
    store, client = bucket

    def run(argv: list[str], **_: Any) -> ffmpeg.RunResult:
        Path(argv[-1]).write_bytes(b'half')
        return result

    with pytest.raises(JobFailedError):
        remux_once(store, run)
    assert client.log == []
    assert files_under(scratch) == []


def test_a_remux_without_room_for_the_copy_fails_as_out_of_space_before_the_fetch(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, client = bucket
    free = int(len(ORIGINAL) * 1.2) - 1
    monkeypatch.setattr(job_scratch.shutil, 'disk_usage', lambda _p: SimpleNamespace(free=free))
    with pytest.raises(OSError, match='scratch') as caught:
        remux_once(store, lambda *_a, **_k: pytest.fail('ffmpeg must not run'))
    assert caught.value.errno == errno.ENOSPC
    assert client.downloads == []
    assert files_under(scratch) == []


def test_a_volume_with_room_for_the_copy_and_its_margin_is_enough(
    bucket: tuple[RootedStore, FakeBucketClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = bucket
    free = int(len(ORIGINAL) * 1.2) + 1
    monkeypatch.setattr(job_scratch.shutil, 'disk_usage', lambda _p: SimpleNamespace(free=free))

    def run(argv: list[str], **_: Any) -> ffmpeg.RunResult:
        Path(argv[-1]).write_bytes(MP4)
        return OK

    assert remux_once(store, run)['bytes'] == len(MP4)


def test_an_original_the_bucket_no_longer_holds_is_source_unreadable(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path
) -> None:
    store, client = bucket
    client.objects.clear()
    with pytest.raises(JobFailedError) as caught:
        remux_once(store, lambda *_a, **_k: pytest.fail('ffmpeg must not run'))
    assert caught.value.code == 'source_unreadable'
    assert files_under(scratch) == []


def test_a_source_folder_original_is_read_in_place_beside_a_bucket(
    bucket: tuple[RootedStore, FakeBucketClient], tmp_path: Path
) -> None:
    store, client = bucket
    seen: list[Path] = []

    def run(argv: list[str], **_: Any) -> ffmpeg.RunResult:
        seen.append(input_of(argv))
        Path(argv[-1]).write_bytes(MP4)
        return OK

    remux_once(store, run, playable=playable('source/photos/clip.mov'))
    assert seen == [tmp_path / 'source' / 'clip.mov']
    assert client.downloads == []


# --- HLS --------------------------------------------------------------------------------------


class Hls:
    """A fake ffmpeg that writes three segments the way the muxer does: a segment file is whole before
    the progress playlist lists it, and the playlist is rewritten after it."""

    def __init__(self, client: FakeBucketClient, *, fail_after: int | None = None) -> None:
        self.client = client
        self.fail_after = fail_after
        self.seen: list[tuple[str, list[str]]] = []

    def _note(self, step: str) -> None:
        self.seen.append((step, [k.rsplit('/', 1)[-1] for k in self.client.log]))

    def __call__(self, argv: list[str], **kw: Any) -> ffmpeg.RunResult:
        playlist = Path(argv[-1])
        out = playlist.parent
        on_progress = kw['on_progress']
        (out / 'init.mp4').write_bytes(b'init')
        text = HEADER
        playlist.write_text(text)
        on_progress(0.0)
        self._note('start')
        for number in range(3):
            name = f'seg_{number:05d}.m4s'
            (out / name).write_bytes(b'0123456789')
            on_progress(float(number * 6))
            self._note(f'written {name}')
            text += f'#EXTINF:6.000000,\n{name}\n'
            playlist.write_text(text)
            on_progress(float(number * 6 + 1))
            self._note(f'listed {name}')
            if self.fail_after == number + 1:
                return ffmpeg.RunResult(1, 'Conversion failed', False, False)
        playlist.write_text(text + '#EXT-X-ENDLIST\n')
        return OK


def transcode_once(store: RootedStore, run: Hls) -> dict[str, Any]:
    return asyncio.run(
        transcode._convert(
            fake_job_context(Ctx()), playable(), folder_of('transcode'), store, run, False
        )
    )


def test_an_hls_file_is_uploaded_only_after_ffmpeg_lists_it_and_the_playlist_after_the_first_segment(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path
) -> None:
    store, client = bucket
    run = Hls(client)
    outcome = transcode_once(store, run)
    assert run.seen == [
        ('start', []),
        ('written seg_00000.m4s', []),  # whole on disk, not listed: not uploaded
        ('listed seg_00000.m4s', ['init.mp4', 'seg_00000.m4s', 'index.m3u8']),
        ('written seg_00001.m4s', ['init.mp4', 'seg_00000.m4s', 'index.m3u8']),
        ('listed seg_00001.m4s', ['init.mp4', 'seg_00000.m4s', 'index.m3u8', 'seg_00001.m4s']),
        ('written seg_00002.m4s', ['init.mp4', 'seg_00000.m4s', 'index.m3u8', 'seg_00001.m4s']),
        (
            'listed seg_00002.m4s',
            ['init.mp4', 'seg_00000.m4s', 'index.m3u8', 'seg_00001.m4s', 'seg_00002.m4s'],
        ),
    ]
    folder = s3_key(folder_of('transcode'))
    final = client.objects[f'{folder}/index.m3u8'].decode()
    assert final.endswith('#EXT-X-ENDLIST\n')
    assert final.count('#EXTINF') == 3
    assert not any(k.endswith(('ffmpeg.m3u8', '.tmp')) for k in client.objects)
    # the worker proved no NVDEC (the last argument of the call): decoded on the CPU, the fallback recorded
    assert outcome == {
        'bytes': 4 + 3 * 10 + len(final),
        'ready_s': pytest.approx(18.0),
        'encoder': 'hardware',
        'decoder': 'cpu',
        'encoder_fallback': None,
        'decoder_fallback': 'no_nvdec',
    }
    assert files_under(scratch) == []


def test_the_hls_scratch_folder_and_the_fetched_original_are_gone_after_a_failure(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path
) -> None:
    store, client = bucket
    run = Hls(client, fail_after=1)
    with pytest.raises(JobFailedError):
        transcode_once(store, run)
    assert client.log[:3] == [
        f'{s3_key(folder_of("transcode"))}/{name}'
        for name in ('init.mp4', 'seg_00000.m4s', 'index.m3u8')
    ]
    assert files_under(scratch) == []


def test_the_progress_rows_count_only_what_a_player_can_get(
    bucket: tuple[RootedStore, FakeBucketClient],
) -> None:
    store, client = bucket
    out = store.reserve_path(
        video_keys.hls_file(folder_of('transcode'), video_keys.FFMPEG_PLAYLIST)
    ).parent
    publisher = HlsPublisher(store, folder_of('transcode'), out, b'#EXTM3U\n')
    (out / 'init.mp4').write_bytes(b'init')
    (out / 'seg_00000.m4s').write_bytes(b'0123456789')
    (out / video_keys.FFMPEG_PLAYLIST).write_text(
        HEADER + '#EXTINF:6.000000,\nseg_00000.m4s\n#EXTINF:6.000000,\nseg_00001.m4s\n'
    )
    publisher(0.0)  # seg_00001 is listed but not on disk: it waits
    assert publisher.measure(0.0) == (6.0, 14)
    with pytest.raises(FileNotFoundError, match='seg_00001'):
        publisher.publish(final=True)
    assert len(client.log) == 3


# --- a store outage ---------------------------------------------------------------------------


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The row the job prepares; ``failed`` records the reason ``set_failed`` stores."""
    state: dict[str, Any] = {'failed': [], 'ready': []}

    async def get_for_job(*_a: Any) -> repo.JobPlayable:
        return playable()

    async def set_failed(_session: Any, _key: int, reason: str) -> None:
        state['failed'].append(reason)

    async def set_ready(_session: Any, _key: int, ready_s: float, size: int) -> bool:
        state['ready'].append((ready_s, size))
        return True

    monkeypatch.setattr(job_common.repo, 'get_for_job', get_for_job)
    monkeypatch.setattr(job_common.repo, 'set_failed', set_failed)
    monkeypatch.setattr(job_common.repo, 'set_ready', set_ready)
    return state


def job_ctx() -> Any:
    """The job context the shell reads: ``Ctx`` is the part of ``JobContext`` it uses."""
    return Ctx()


def wrote_mp4(argv: list[str], **_: Any) -> ffmpeg.RunResult:
    Path(argv[-1]).write_bytes(MP4)
    return OK


UPLOAD_FAILS = S3UploadFailedError('Failed to upload: connection reset')
DOWNLOAD_FAILS = ClientError(
    {'Error': {'Code': '503'}, 'ResponseMetadata': {'HTTPStatusCode': 503}}, 'GetObject'
)


@pytest.mark.parametrize('failing', ['upload', 'download'])
def test_a_remux_the_bucket_cannot_take_or_give_ends_as_store_unavailable_and_leaves_no_file(
    bucket: tuple[RootedStore, FakeBucketClient],
    scratch: Path,
    row: dict[str, Any],
    failing: str,
) -> None:
    store, client = bucket
    if failing == 'upload':
        client.fail_upload = UPLOAD_FAILS
    else:
        client.fail_download = DOWNLOAD_FAILS
    with pytest.raises(JobFailedError) as caught:
        asyncio.run(
            remux.execute(job_ctx(), project_key=PROJECT_KEY, store=store, run_ffmpeg=wrote_mp4)
        )
    assert caught.value.code == 'store_unavailable'
    assert row['failed'] == ['store_unavailable']
    assert row['ready'] == []
    assert files_under(scratch) == []


def test_an_hls_upload_that_fails_ends_as_store_unavailable_and_leaves_no_file(
    bucket: tuple[RootedStore, FakeBucketClient], scratch: Path, row: dict[str, Any]
) -> None:
    store, client = bucket
    client.fail_upload = UPLOAD_FAILS
    with pytest.raises(JobFailedError) as caught:
        asyncio.run(
            transcode.execute(
                job_ctx(),
                project_key=PROJECT_KEY,
                store=store,
                run_ffmpeg=Hls(client),
                nvdec=False,
            )
        )
    assert caught.value.code == 'store_unavailable'
    assert row['failed'] == ['store_unavailable']
    assert files_under(scratch) == []


def test_a_store_that_is_down_does_not_keep_the_row_from_failing(
    bucket: tuple[RootedStore, FakeBucketClient],
    row: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, client = bucket
    client.fail_upload = UPLOAD_FAILS

    def delete_prefix(_prefix: str) -> int:
        raise DOWNLOAD_FAILS

    monkeypatch.setattr(store, 'delete_prefix', delete_prefix)
    with pytest.raises(JobFailedError):
        asyncio.run(
            remux.execute(job_ctx(), project_key=PROJECT_KEY, store=store, run_ffmpeg=wrote_mp4)
        )
    assert row['failed'] == ['store_unavailable']
