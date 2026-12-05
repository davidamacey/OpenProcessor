"""The analysis copy (``services/library/video/analysis_copy.py``): the ffmpeg arguments of the progressive
H.264 file the video engine reads when NVDEC cannot decode the original, and what the job does after it."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.video_codec import VideoFacts
from src.services.library.video import analysis_copy, ffmpeg


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def facts(**kw: object) -> VideoFacts:
    base: dict[str, object] = {
        'container': 'mov', 'codec': 'apch', 'codec_string': 'apch', 'audio_codec': 'aac',
        'bit_depth': 10, 'transfer': None, 'width': 3840, 'height': 2160, 'rotation_deg': 0,
        'frame_rate': 30.0, 'size_bytes': 10**9, 'duration_s': 60.0,
    }  # fmt: skip
    return VideoFacts(**{**base, **kw})  # type: ignore[arg-type]


def argv(f: VideoFacts, *, nvdec: bool = True) -> list[str]:
    return analysis_copy.analysis_argv(
        f, Path('/data/source/a.mov'), Path('/data/store/a.part'), nvdec=nvdec
    )


def test_the_copy_is_one_progressive_h264_file_with_no_sound_and_the_index_in_front() -> None:
    args = argv(facts())
    assert args[args.index('-c:v') + 1] == 'h264_nvenc'
    assert '-an' in args
    assert args[args.index('-movflags') + 1] == '+faststart'
    assert args[-3:] == ['-f', 'mp4', '/data/store/a.part']
    assert args[args.index('-g') + 1] == analysis_copy.GOP


def test_prores_is_decoded_on_the_host_and_uploaded_never_on_nvdec() -> None:
    assert '-hwaccel' not in argv(facts())
    h264 = facts(codec='avc1', codec_string='avc1.640028', bit_depth=8)
    assert '-hwaccel' in argv(h264)
    assert '-hwaccel' not in argv(h264, nvdec=False)


def test_a_quarter_turn_is_applied_to_the_pixels_and_the_display_matrix_neutralised() -> None:
    args = argv(facts(rotation_deg=90))
    assert '-display_rotation' in args
    assert 'transpose_cuda=dir=clock' in args[args.index('-vf') + 1]


def test_a_file_the_scan_did_not_name_a_container_for_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        argv(facts(container=None))


def test_the_source_films_chapters_are_not_copied_into_the_file_the_engine_reads() -> None:
    """ffmpeg's mp4 muxer turns the input's chapters into a text track as long as the film; GStreamer's qtdemux
    then drops the short video track as a "preview" and the engine refuses the copy ("no playable streams"). ffmpeg
    docs, ``-map_chapters``: a negative input index disables chapter copying."""
    args = argv(facts())
    assert args[args.index('-map_chapters') + 1] == '-1'


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_made_refuses_the_video_by_its_wire_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job's ``image_id`` parameter is a dashed UUID; the photo lookup takes wire ids (32 hex digits). A
    refusal that passed the dashed text raised and left the ledger row ``pending`` for good."""
    image = uuid.UUID('a0089191-8a29-caad-3338-d8dde51b2549')
    asked: list[list[str]] = []
    written: list[Any] = []

    async def photo_keys(_session: object, _project: object, ids: list[str]) -> dict[str, int]:
        asked.append(list(ids))
        return {ids[0]: 7}

    async def analyser(_session: object) -> int:
        return 3

    async def record(_session: object, _project: object, entries: list[Any]) -> None:
        written.extend(entries)

    @asynccontextmanager
    async def session() -> AsyncIterator[object]:
        yield object()

    @asynccontextmanager
    async def bound(_ctx: object) -> AsyncIterator[uuid.UUID]:
        yield uuid.UUID(int=1)

    monkeypatch.setattr(analysis_copy, 'photo_keys_by_image_id', photo_keys)
    monkeypatch.setattr(analysis_copy, 'video_analyser', analyser)
    monkeypatch.setattr(analysis_copy, 'record_ledger', record)
    monkeypatch.setattr(analysis_copy, 'bound_job_project', bound)
    ctx = SimpleNamespace(params={'image_id': str(image)}, session=session)

    await analysis_copy._refuse(ctx)  # type: ignore[arg-type]

    assert asked == [['a00891918a29caad3338d8dde51b2549']]
    assert [(e.photo_key, e.state, e.reason) for e in written] == [(7, 'failed', 'video_codec')]
