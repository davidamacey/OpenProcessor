"""``redact_for_photos``: which boxes a page of photos carries for a surface's styles, and when it is pending."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import privacy_policies
from src.db.repos.redact_box_reads import TrackRow, VideoRow
from src.domain.privacy_display import Action, PrivacyValues
from src.domain.redaction_track import BestStill
from src.services.privacy import redact_boxes as service


PROJECT = uuid.uuid4()
DONE = {'face_detector': 'done', 'plate_boxes': 'done', 'plate_read': 'done'}
VIDEO_DONE = {'face_detector': 'done', 'video_object_reads': 'done'}


class Reads:
    """Stands in for the repository: the answers per photo key and a record of what was asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.videos: dict[int, VideoRow] = {}
        self.states: dict[int, dict[str, str]] = {}
        self.faces: dict[int, list[Any]] = {}
        self.poster_faces: dict[int, list[Any]] = {}
        self.plates: dict[int, list[Any]] = {}
        self.tracks: list[TrackRow] = []
        self.stills: dict[int, BestStill] = {}
        self.asked: list[str] = []
        for name in (
            'video_rows',
            'ledger_states',
            'photo_faces',
            'poster_faces',
            'photo_plates',
            'poster_tracks',
            'best_stills',
        ):
            monkeypatch.setattr(service.reads, name, self._answer(name))

    def _answer(self, name: str) -> Any:
        async def answer(_session: Any, _project: Any, keys: Any, *_a: Any) -> Any:
            self.asked.append(name)
            keys = list(keys)
            if name == 'video_rows':
                return {k: v for k, v in self.videos.items() if k in keys}
            if name == 'ledger_states':
                return {k: v for k, v in self.states.items() if k in keys}
            if name == 'poster_tracks':
                return [t for t in self.tracks if t.photo_key in keys]
            if name == 'best_stills':
                return self.stills
            table = {
                'photo_faces': self.faces,
                'poster_faces': self.poster_faces,
                'photo_plates': self.plates,
            }
            return {k: v for k, v in table[name].items() if k in keys}

        return answer


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Reads:
    return Reads(monkeypatch)


STYLES = {'face': 'blur', 'plate': 'cover'}


@pytest.mark.asyncio
async def test_show_serves_no_box_and_reads_nothing(reads: Reads) -> None:
    got = await service.redact_for_photos(None, PROJECT, [1, 2], {})  # type: ignore[arg-type]
    assert got == {1: service.PhotoRedaction(), 2: service.PhotoRedaction()}
    assert reads.asked == []


@pytest.mark.asyncio
async def test_blur_and_hide_serve_boxes_grown_by_a_tenth_with_their_style(reads: Reads) -> None:
    reads.states = {1: dict(DONE)}
    reads.faces = {1: [(0.40, 0.40, 0.60, 0.60)]}
    reads.plates = {1: [(0.40, 0.70, 0.50, 0.75)]}
    got = (await service.redact_for_photos(None, PROJECT, [1], STYLES))[1]  # type: ignore[arg-type]
    assert not got.pending
    face, plate = got.boxes
    assert (face.kind, face.style) == ('face', 'blur')
    assert face.box == pytest.approx([0.38, 0.38, 0.62, 0.62])
    assert (plate.kind, plate.style) == ('plate', 'cover')
    assert plate.box == pytest.approx([0.39, 0.695, 0.51, 0.755])


@pytest.mark.asyncio
async def test_only_the_asked_subjects_are_read(reads: Reads) -> None:
    reads.states = {1: {'face_detector': 'done'}}
    reads.faces = {1: [(0.4, 0.4, 0.6, 0.6)]}
    got = (await service.redact_for_photos(None, PROJECT, [1], {'face': 'blur'}))[1]  # type: ignore[arg-type]
    assert [b.kind for b in got.boxes] == ['face']
    assert 'photo_plates' not in reads.asked


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', ['face_detector', 'plate_boxes', 'plate_read'])
async def test_a_photo_is_pending_while_a_ledger_row_is_not_done(
    reads: Reads, missing: str
) -> None:
    reads.states = {1: {**DONE, missing: 'pending'}}
    got = (await service.redact_for_photos(None, PROJECT, [1], STYLES))[1]  # type: ignore[arg-type]
    assert got.pending


@pytest.mark.asyncio
async def test_a_photo_with_no_ledger_row_at_all_is_pending_and_a_settled_empty_one_is_not(
    reads: Reads,
) -> None:
    reads.states = {2: {'face_detector': 'skipped', 'plate_boxes': 'done', 'plate_read': 'done'}}
    got = await service.redact_for_photos(None, PROJECT, [1, 2], STYLES)  # type: ignore[arg-type]
    assert got[1].pending
    assert got[2] == service.PhotoRedaction((), False)


@pytest.mark.asyncio
async def test_a_video_tile_uses_its_poster_frame_and_the_plates_place_inside_the_vehicle_sample(
    reads: Reads,
) -> None:
    reads.videos = {7: VideoRow(poster_t_s=2.0, interval_s=2.0, frame_px=(1920, 1080))}
    reads.states = {7: dict(VIDEO_DONE)}
    reads.poster_faces = {7: [(0.1, 0.1, 0.2, 0.2)]}
    flat = (0.0, 0.2, 0.2, 0.6, 0.6, 2.0, 0.4, 0.2, 0.8, 0.6)
    reads.tracks = [TrackRow(7, 3, flat, 55)]
    reads.stills = {55: BestStill((0.2, 0.2, 0.6, 0.6), ((0.3, 0.5, 0.4, 0.55),))}
    got = (await service.redact_for_photos(None, PROJECT, [7], STYLES))[7]  # type: ignore[arg-type]
    assert not got.pending
    face, plate = got.boxes
    assert face.kind == 'face'
    assert face.box == pytest.approx([0.09, 0.09, 0.21, 0.21])
    # the plate sits 0.1 to 0.2 across and 0.75 to 0.875 down the vehicle, whose box at 2 s is 0.4 to 0.8
    assert plate.kind == 'plate'
    x1, y1, x2, y2 = plate.box
    assert x1 < 0.5
    assert x2 > 0.6
    assert y1 < 0.5
    assert y2 > 0.55
    assert not any(a == 'photo_plates' for a in reads.asked)


@pytest.mark.asyncio
async def test_a_searched_vehicle_with_no_plate_is_not_covered_but_a_small_one_is(
    reads: Reads,
) -> None:
    reads.videos = {7: VideoRow(2.0, 2.0, (1920, 1080))}
    reads.states = {7: dict(VIDEO_DONE)}
    flat = (2.0, 0.1, 0.1, 0.9, 0.9)
    reads.tracks = [TrackRow(7, 1, flat, 55), TrackRow(7, 2, (2.0, 0.1, 0.1, 0.15, 0.15), 56)]
    reads.stills = {
        55: BestStill((0.1, 0.1, 0.9, 0.9), ()),
        56: BestStill((0.1, 0.1, 0.15, 0.15), ()),
    }
    got = (await service.redact_for_photos(None, PROJECT, [7], {'plate': 'blur'}))[7]  # type: ignore[arg-type]
    assert len(got.boxes) == 1
    assert got.boxes[0].box[2] < 0.2


@pytest.mark.asyncio
async def test_a_video_whose_tracks_lack_their_sample_boxes_is_pending(reads: Reads) -> None:
    reads.videos = {7: VideoRow(2.0, 2.0, (1920, 1080))}
    reads.states = {7: dict(VIDEO_DONE)}
    reads.tracks = [TrackRow(7, 1, None, None)]
    got = (await service.redact_for_photos(None, PROJECT, [7], {'plate': 'blur'}))[7]  # type: ignore[arg-type]
    assert got.pending


@pytest.mark.asyncio
async def test_a_video_is_pending_until_its_object_reads_are_done(reads: Reads) -> None:
    reads.videos = {7: VideoRow(2.0, 2.0, None)}
    reads.states = {7: {'face_detector': 'done'}}
    got = (await service.redact_for_photos(None, PROJECT, [7], STYLES))[7]  # type: ignore[arg-type]
    assert got.pending


def _row(**actions: Action) -> Any:
    return SimpleNamespace(plate_mode='raw', actions=PrivacyValues(**actions))


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'row': None, 'settings_read': 0, 'faces_on': True}

    async def read_policy(_session: Any, _project: Any) -> Any:
        return state['row']

    async def read_values(_session: Any, _project: Any) -> Any:
        state['settings_read'] += 1
        return SimpleNamespace(faces_enabled=state['faces_on'])

    monkeypatch.setattr(privacy_policies, 'read_policy', read_policy)
    monkeypatch.setattr(service.settings, 'read_values', read_values)
    monkeypatch.setattr(service, 'faces_on', lambda values: values.faces_enabled)
    return state


@pytest.mark.asyncio
async def test_a_project_with_no_row_or_all_show_draws_nothing_and_reads_no_settings(
    library: dict[str, Any],
) -> None:
    assert await service.surface_styles(None, PROJECT) == {}  # type: ignore[arg-type]
    library['row'] = _row()
    assert await service.surface_styles(None, PROJECT) == {}  # type: ignore[arg-type]
    assert library['settings_read'] == 0


@pytest.mark.asyncio
async def test_hide_is_served_as_a_cover_and_a_surface_is_its_own(library: dict[str, Any]) -> None:
    library['row'] = _row(face_in_app='hide', plate_shares='blur')
    assert await service.surface_styles(None, PROJECT) == {'face': 'cover'}  # type: ignore[arg-type]
    assert await service.surface_styles(None, PROJECT, 'shares') == {'plate': 'blur'}  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_subject_whose_feature_is_off_is_not_drawn_over(library: dict[str, Any]) -> None:
    library['row'] = _row(face_in_app='blur', plate_in_app='blur')
    library['faces_on'] = False
    assert await service.surface_styles(None, PROJECT) == {'plate': 'blur'}  # type: ignore[arg-type]
    library['row'] = SimpleNamespace(
        plate_mode='off', actions=PrivacyValues(face_in_app='blur', plate_in_app='blur')
    )
    library['faces_on'] = True
    assert await service.surface_styles(None, PROJECT) == {'face': 'blur'}  # type: ignore[arg-type]
