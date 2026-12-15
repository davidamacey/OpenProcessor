"""The box of every tracked object on every sampled still, collected per open track and written with the track when
the engine ends it (plan 15 section 4.4): ``Carry`` collects, the window turns the ended tracks into
``TrackWrite.sample_boxes``, the window store writes the column. The statements run against recorders (the real ones
in ``tests/db/test_video_places_plans.py`` and ``test_video_window_store_db.py``, pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _video_analyse_fakes import (
    FakeCtx,
    FakeDb,
    Script,
    World,
    analysis,
    end_event,
    ended,
    still_event,
    unavailable,
)

from src.db.repos import video_frames
from src.db.repos.video_frames import TrackWrite, WindowSpaces, WindowWrite, store_window
from src.domain.video_analysis import MAX_FRAMES_PER_VIDEO
from src.services.library.video import analyse_job
from src.services.library.video.analyse_window import (
    Carry,
    EndedTrack,
    EngineStill,
    TrackBox,
    assemble_window,
)
from tests._fake_args import fake_session, fake_space_row


CAR = (0.1, 0.2, 0.4, 0.6)
CAR_LATER = (0.2, 0.2, 0.5, 0.6)
PERSON = (0.5, 0.1, 0.6, 0.9)


def _still(t_s: float, *tracked: TrackBox) -> EngineStill:
    return EngineStill(t_s, b'x', [], analysis(t_s), (), tracked)


def _ended(no: int, name: str = 'car') -> EndedTrack:
    return EndedTrack(no, name, 0.0, 2.0, 1.0, [0.1, 0.2, 0.4, 0.6], 0.9, 3)


def _assemble(
    stills: list[EngineStill], tracks: list[EndedTrack], carry: Carry, base: int = 0
) -> WindowWrite:
    return assemble_window(
        stills,
        tracks,
        base=base,
        carry=carry,
        duration_s=90.0,
        end_s=2.0,
        still_key=lambda t: f'k{t}',
    ).write


def test_each_still_appends_its_box_to_its_track_and_the_ended_track_carries_them() -> None:
    carry = Carry()
    write = _assemble(
        [
            _still(0.0, TrackBox(1, CAR), TrackBox(2, PERSON)),
            _still(1.0, TrackBox(1, CAR_LATER)),
        ],
        [_ended(1)],
        carry,
    )
    (track,) = write.tracks
    assert list(track.sample_boxes or ()) == pytest.approx([0.0, *CAR, 1.0, *CAR_LATER])
    assert list(carry.track_samples) == [2], 'the track that did not end stays open in the carry'


def test_the_samples_of_an_open_track_wait_in_the_carry_for_the_window_that_ends_it() -> None:
    carry = Carry()
    first = _assemble([_still(0.0, TrackBox(1, CAR))], [], carry)
    assert first.tracks == []
    second = _assemble([_still(2.0, TrackBox(1, CAR_LATER))], [_ended(1)], carry)
    assert list(second.tracks[0].sample_boxes or ()) == pytest.approx([0.0, *CAR, 2.0, *CAR_LATER])
    assert carry.track_samples == {}


def test_track_numbers_take_the_runs_offset_like_the_tracks_themselves() -> None:
    carry = Carry()
    write = _assemble([_still(0.0, TrackBox(1, CAR))], [_ended(1)], carry, base=40)
    assert (write.tracks[0].track_no, list(write.tracks[0].sample_boxes or ())[:1]) == (41, [0.0])


def test_a_track_with_no_box_on_any_still_has_no_samples() -> None:
    write = _assemble([_still(0.0)], [_ended(1)], Carry())
    assert write.tracks[0].sample_boxes is None


def test_a_still_whose_photo_analysis_failed_still_gives_its_tracks_box() -> None:
    from src.services.library.video.analyse_stills import StillFailure

    failed = EngineStill(0.0, b'x', [], StillFailure('analysis failed'), (), (TrackBox(1, CAR),))
    write = _assemble([failed], [_ended(1)], Carry())
    assert list(write.tracks[0].sample_boxes or ()) == pytest.approx([0.0, *CAR])


def test_a_track_keeps_at_most_one_sample_per_frame_a_video_can_have() -> None:
    carry = Carry()
    stills = [_still(float(i), TrackBox(1, CAR)) for i in range(MAX_FRAMES_PER_VIDEO + 25)]
    write = _assemble(stills, [_ended(1)], carry)
    samples = write.tracks[0].sample_boxes or ()
    assert len(samples) == MAX_FRAMES_PER_VIDEO * 5
    assert samples[0] == 0.0, 'the first samples are kept, not the last'


def test_the_engines_no_track_number_is_no_sample() -> None:
    from src.services.library.video.analyse_job import _tracked_boxes

    still = still_event(0.0, objects=[(0, 'car', CAR), (3, 'car', CAR_LATER)]).still
    (only,) = _tracked_boxes(still)
    assert only.track_no == 3
    assert only.box == pytest.approx(CAR_LATER)


# --- through the job ---------------------------------------------------------------------------


def _world(*scripts: Script) -> World:
    return World(analyse_job_engine(scripts), FakeDb())


def analyse_job_engine(scripts: tuple[Script, ...]) -> Any:
    from _video_analyse_fakes import FakeEngine

    return FakeEngine(scripts, slots_free=3)


async def _run(w: World) -> object:
    return await analyse_job.analyse(FakeCtx(), w.ports(), priority='backlog', copy_failed=False)


@pytest.mark.asyncio
async def test_the_job_writes_each_ended_tracks_boxes_whatever_the_choice_keeps() -> None:
    w = _world(
        Script(
            [
                still_event(0.0, objects=[(1, 'person', PERSON)]),
                still_event(1.0, objects=[(1, 'person', CAR)]),
                end_event(1, 0.0, 2.0, tracks=[ended(1)]),
                still_event(2.0),
                end_event(2, 2.0, 90.0, done=True),
            ]
        )
    )
    assert w.run_plan().choice.keep_stills is False
    await _run(w)
    assert list(w.db.tracks[1].sample_boxes or ()) == pytest.approx([0.0, *PERSON, 1.0, *CAR])


@pytest.mark.asyncio
async def test_a_stream_that_starts_again_does_not_hand_the_old_streams_boxes_to_a_new_track() -> (
    None
):
    cut = [
        still_event(0.0, objects=[(1, 'car', CAR)]),
        end_event(1, 0.0, 2.0),
    ]
    resumed = [
        still_event(2.0, objects=[(1, 'car', CAR_LATER)]),
        end_event(2, 2.0, 90.0, done=True, tracks=[ended(1, 'car')]),
    ]
    w = _world(Script(cut, unavailable('the stream was lost')), Script(resumed))
    await _run(w)
    assert list(w.db.tracks[1].sample_boxes or ()) == pytest.approx([2.0, *CAR_LATER])


# --- the window store --------------------------------------------------------------------------


class _Rows:
    def __iter__(self) -> Any:
        return iter(())


class _Session:
    async def execute(self, *_a: Any, **_k: Any) -> Any:
        return _Rows()


def _store(tracks: list[TrackWrite], monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    async def upsert_distinct(_s: Any, model: Any, written: Any, **_kw: Any) -> int:
        if model.__tablename__ == 'video_object_tracks':
            rows.extend(dict(r) for r in written)
        return len(written)

    monkeypatch.setattr(video_frames, 'upsert_distinct', upsert_distinct)
    asyncio.run(
        store_window(
            fake_session(_Session()),
            uuid.uuid4(),
            7,
            41,
            WindowWrite([], tracks, 3.0),
            WindowSpaces(fake_space_row(), None),
            text_analyser=3,
        )
    )
    return rows


def test_the_window_store_writes_the_samples_as_the_tracks_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = [0.0, *CAR, 1.0, *CAR_LATER]
    rows = _store(
        [
            TrackWrite(5, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3, None, None, flat),
            TrackWrite(6, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3),
        ],
        monkeypatch,
    )
    assert [r['sample_boxes'] for r in rows] == [flat, None]
