"""Every writer of a ``motion`` member leaves the clip's stream facts (``motion_clips``), through one function.

Four paths make a member: the source scan (a clip found beside a still), the adoption of a clip registered before
its still, the Android motion-photo job and the phone upload. They all end in
``bundles.record_motion_members``; the guard below fails when a fifth caller of the member writers appears, and
the per-path tests (here, ``test_live_pairing.py``, ``test_motion_photos.py`` and the phone upload tests) prove
that each leaves a ``motion_clips`` row.
"""

from __future__ import annotations

import ast
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _scan import parsed, spelling
from _video_fakes import MOTION_FACTS

from src.domain.capture_metadata import CaptureMetadata
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    StreamFacts,
    VideoStreamFacts,
)
from src.services.library.metadata import scan
from src.services.library.metadata.bundles import Linked, MemberFile
from src.services.library.metadata.scan import MediaEntry, ScanCounts, VideoRead
from tests._fake_args import fake_job_context, fake_photo_path_client


ROOT = Path(__file__).resolve().parents[2]

#: The only modules that call the writers of a photo's member files (``library_files`` defines them), and why.
MEMBER_WRITERS = {
    'src/services/library/metadata/bundles.py',  # the one writer of members, motion members included
    'src/services/phone/upload_process.py',  # the phone upload job: an edit or a recipe (a clip goes by bundles)
}
#: Who calls the motion member writer: the scan and the adoption (inside ``bundles``), the Android job, the upload.
MOTION_WRITERS = {
    'src/services/library/metadata/bundles.py',
    'src/services/library/metadata/motion_photos.py',
    'src/services/phone/upload_process.py',
}
CALLS = ('NewPhotoFile', 'upsert_photo_files', 'record_photo_files')


def _named(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _callers(names: tuple[str, ...]) -> set[str]:
    found: set[str] = set()
    for path in sorted(
        {p for name in names for p in spelling(name, ROOT / 'src')}
    ):  # a call spells its name
        tree = parsed(path)
        if any(
            isinstance(node, ast.Call) and _named(node.func) in names for node in ast.walk(tree)
        ):
            found.add(path.relative_to(ROOT).as_posix())
    return found


def test_only_the_member_writers_call_the_member_row_functions() -> None:
    assert _callers(CALLS) == MEMBER_WRITERS
    assert _callers(('record_motion_members',)) == MOTION_WRITERS


def test_only_the_motion_member_writer_writes_a_clips_facts() -> None:
    assert _callers(('upsert_motion_clips',)) == {
        'src/services/library/metadata/bundles.py',
    }


def test_no_other_module_names_the_motion_clips_statement() -> None:
    named = {
        path.relative_to(ROOT).as_posix()
        for path in spelling('INSERT INTO motion_clips', ROOT / 'src')
    }
    assert named == set()


def _streams() -> StreamFacts:
    return StreamFacts(
        duration_s=2.5,
        width=1440,
        height=1080,
        frame_rate=30.0,
        rotation_deg=0,
        container='mov',
        start_offset_s=None,
        video=VideoStreamFacts('hvc1', 'hvc1.2.4.L120.B0', 8, 'sdr'),
        audio=AudioStreamFacts('mp4a', 'mp4a.40.2'),
    )


@pytest.mark.asyncio
async def test_the_scan_hands_a_found_clip_to_the_member_writer_with_its_facts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key = 'source/trip/IMG_1.MOV'
    capture = CaptureMetadata(
        exif_status='ok',
        taken_local='2023-10-10T14:00:01',
        offset_source='none',
        time_source='container',
    )
    read = VideoRead(capture, FileTracks(False, None, None, _streams(), ()))
    seen: list[MemberFile] = []

    async def known(*_a: Any) -> dict[str, Any]:
        return {}

    async def erased(*_a: Any) -> set[str]:
        return set()

    async def read_videos(_client: Any, items: Any) -> list[Any]:
        return [read for _ in items]

    async def link(_s: Any, _p: Any, _k: int, members: list[MemberFile]) -> Linked:
        seen.extend(members)
        return Linked(linked={m.storage_key: 7 for m in members})

    @asynccontextmanager
    async def session() -> Any:
        yield object()

    monkeypatch.setattr(scan, 'known_videos', known)
    monkeypatch.setattr(scan, 'erased_new_files', erased)
    monkeypatch.setattr(scan, 'read_videos', read_videos)

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(scan, 'link_members', link)
    monkeypatch.setattr(scan.settings_repo, 'location_policy_for_write', policy)
    file = tmp_path / 'IMG_1.MOV'
    file.write_bytes(b'x' * 900)
    entry = MediaEntry(file, 900, file.stat().st_mtime_ns)
    ctx = SimpleNamespace(session=session)
    await scan._scan_videos(
        fake_job_context(ctx),
        fake_photo_path_client(object()),
        uuid.uuid4(),
        1,
        'media_scan',
        {entry: key},
        ScanCounts(),
    )

    (clip,) = seen
    assert (clip.role, clip.storage_key, clip.tracks_reader) == (
        'motion',
        key,
        TRACKS_READER_VERSION,
    )
    assert clip.facts is not None
    assert (clip.facts.codec, clip.facts.size_bytes, clip.facts.duration_s) == ('hvc1', 900, 2.5)
    assert clip.facts.codec_string == MOTION_FACTS.codec_string
