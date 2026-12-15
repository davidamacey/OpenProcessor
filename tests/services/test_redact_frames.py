"""``redact_for_frames``: the boxes over the kept still of one frame of a video (the picture a plate was read on), and
when the frame is pending. Offline; the statements are proved by ``tests/db/test_redact_box_plans.py``."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos.redact_box_reads import TrackRow, VideoRow
from src.domain.redaction_track import BestStill
from src.services.privacy import redact_boxes as service
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
VIDEO_DONE = {'face_detector': 'done', 'video_object_reads': 'done'}
STYLES = {'face': 'blur', 'plate': 'cover'}
FLAT = (0.0, 0.2, 0.2, 0.6, 0.6, 2.0, 0.4, 0.2, 0.8, 0.6)


class Reads:
    """Stands in for the repository: the answers per frame and a record of what was asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.videos: dict[int, VideoRow] = {}
        self.states: dict[int, dict[str, str]] = {}
        self.faces: dict[tuple[int, float], list[Any]] = {}
        self.tracks: dict[tuple[int, float], list[TrackRow]] = {}
        self.stills: dict[int, BestStill] = {}
        self.asked: list[tuple[str, Any]] = []
        monkeypatch.setattr(service.reads, 'video_rows', self._video_rows)
        monkeypatch.setattr(service.reads, 'ledger_states', self._ledger_states)
        monkeypatch.setattr(service.reads, 'frame_faces_at', self._faces)
        monkeypatch.setattr(service.reads, 'frame_tracks_at', self._tracks)
        monkeypatch.setattr(service.reads, 'best_stills', self._stills)

    async def _video_rows(self, _s: Any, _p: Any, keys: Any) -> dict[int, VideoRow]:
        self.asked.append(('video_rows', list(keys)))
        return {k: v for k, v in self.videos.items() if k in keys}

    async def _ledger_states(self, _s: Any, _p: Any, keys: Any, kinds: Any) -> Any:
        self.asked.append(('ledger_states', list(kinds)))
        return {k: v for k, v in self.states.items() if k in keys}

    async def _faces(self, _s: Any, _p: Any, frames: Any) -> Any:
        self.asked.append(('frame_faces_at', list(frames)))
        return {f: self.faces[f] for f in frames if f in self.faces}

    async def _tracks(self, _s: Any, _p: Any, frames: Any, _classes: Any) -> Any:
        self.asked.append(('frame_tracks_at', list(frames)))
        return {f: self.tracks[f] for f in frames if f in self.tracks}

    async def _stills(self, _s: Any, _p: Any, keys: Any) -> dict[int, BestStill]:
        self.asked.append(('best_stills', sorted(keys)))
        return self.stills


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Reads:
    return Reads(monkeypatch)


def _video(reads: Reads, key: int = 7) -> None:
    reads.videos[key] = VideoRow(2.0, 2.0, (1920, 1080))
    reads.states[key] = dict(VIDEO_DONE)


@pytest.mark.asyncio
async def test_show_serves_no_box_and_reads_nothing(reads: Reads) -> None:
    got = await service.redact_for_frames(fake_session(), PROJECT, [(7, 2.0)], {})
    assert got == {(7, 2.0): service.PhotoRedaction()}
    assert reads.asked == []


@pytest.mark.asyncio
async def test_a_frame_carries_the_faces_on_it_and_the_plates_place_at_its_time(
    reads: Reads,
) -> None:
    _video(reads)
    reads.faces = {(7, 2.0): [(0.4, 0.4, 0.6, 0.6)]}
    reads.tracks = {(7, 2.0): [TrackRow(7, 3, FLAT, 55)]}
    reads.stills = {55: BestStill((0.2, 0.2, 0.6, 0.6), ((0.3, 0.5, 0.4, 0.55),))}
    got = (await service.redact_for_frames(None, PROJECT, [(7, 2.0)], STYLES))[(7, 2.0)]  # type: ignore[arg-type]
    assert not got.pending
    face, plate = got.boxes
    assert (face.kind, face.style) == ('face', 'blur')
    assert face.box == pytest.approx([0.38, 0.38, 0.62, 0.62])
    assert (plate.kind, plate.style) == ('plate', 'cover')
    assert plate.box[0] < 0.5
    assert plate.box[2] > 0.6


@pytest.mark.asyncio
async def test_a_page_of_frames_is_one_read_of_each_kind_whatever_the_number_of_frames(
    reads: Reads,
) -> None:
    for key in (7, 8):
        _video(reads, key)
    frames = [(7, 2.0), (7, 4.0), (8, 2.0), (7, 2.0)]
    await service.redact_for_frames(None, PROJECT, frames, STYLES)  # type: ignore[arg-type]
    names = [n for n, _ in reads.asked]
    assert names.count('video_rows') == names.count('ledger_states') == 1
    assert names.count('frame_faces_at') == names.count('frame_tracks_at') == 1
    assert dict(reads.asked)['frame_faces_at'] == [(7, 2.0), (7, 4.0), (8, 2.0)]


@pytest.mark.asyncio
async def test_a_frame_of_a_video_the_library_does_not_hold_is_pending(reads: Reads) -> None:
    got = await service.redact_for_frames(None, PROJECT, [(9, 2.0)], STYLES)  # type: ignore[arg-type]
    assert got[(9, 2.0)].pending
    assert not [n for n, _ in reads.asked if n.startswith('frame_')]


@pytest.mark.asyncio
async def test_a_frame_is_pending_until_the_analyses_are_done(reads: Reads) -> None:
    _video(reads)
    reads.states[7] = {'face_detector': 'done'}
    got = await service.redact_for_frames(None, PROJECT, [(7, 2.0)], STYLES)  # type: ignore[arg-type]
    assert got[(7, 2.0)].pending


@pytest.mark.asyncio
async def test_a_frame_whose_tracks_lack_their_sample_boxes_is_pending(reads: Reads) -> None:
    _video(reads)
    reads.tracks = {(7, 2.0): [TrackRow(7, 1, None, None)]}
    got = await service.redact_for_frames(fake_session(), PROJECT, [(7, 2.0)], {'plate': 'blur'})
    assert got[(7, 2.0)].pending


@pytest.mark.asyncio
async def test_only_the_asked_subjects_are_read(reads: Reads) -> None:
    _video(reads)
    reads.states[7] = {'face_detector': 'done'}
    reads.faces = {(7, 2.0): [(0.4, 0.4, 0.6, 0.6)]}
    got = (await service.redact_for_frames(fake_session(), PROJECT, [(7, 2.0)], {'face': 'blur'}))[
        (7, 2.0)
    ]
    assert [b.kind for b in got.boxes] == ['face']
    assert not got.pending
    assert 'frame_tracks_at' not in [n for n, _ in reads.asked]
