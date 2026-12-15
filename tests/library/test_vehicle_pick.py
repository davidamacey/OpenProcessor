"""The best still per vehicle track (plan 15 section 4.4): while the choice runs ``plates``, the carry keeps for each open
vehicle track the sampled still where its box is tallest in native pixels (a tie: the higher score); a still a better one
replaces is deleted after the commit unless something else holds it, and its frame row stops naming the file in the
same window's transaction; when the engine ends the track its pick is final and travels with the track. No database:
the statements are tested apart (``tests/db/test_video_reads_plans.py``, pending the wave run)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from _video_analyse_fakes import analysis, still_event

from src.services.library.video import analyse_job
from src.services.library.video.analyse_window import (
    Assembled,
    Carry,
    EndedTrack,
    EngineStill,
    TrackBox,
    assemble_window,
)


if TYPE_CHECKING:
    from src.clients._video_engine_pb.video_engine_v1_pb2 import WindowEnd
    from src.db.repos.video_frames import VideoJobFacts
    from src.services.library.video.analyse_job import Ports, State, _Window


SMALL = (0.1, 0.2, 0.2, 0.4)  # 0.2 of the still's height
TALL = (0.1, 0.1, 0.4, 0.9)  # 0.8 of the still's height
HEIGHT_PX = 1000


def _car(
    track: int, box: tuple[float, float, float, float], *, score: float = 0.9, ordinal: int = 0
) -> TrackBox:
    return TrackBox(track, box, 'car', ordinal, score)


def _still(t_s: float, *tracked: TrackBox, quality: float = 1.0) -> EngineStill:
    return EngineStill(
        t_s, b'x', [], analysis(t_s, quality=quality), (), tracked, width=1600, height=HEIGHT_PX
    )


def _anchor() -> EngineStill:
    """The best still of the video, so no vehicle still is also the poster or the fallback."""
    return _still(1.0, quality=1.0)


def _plain(t_s: float, *tracked: TrackBox) -> EngineStill:
    return _still(t_s, *tracked, quality=0.5)


def _ended(no: int, name: str = 'car') -> EndedTrack:
    return EndedTrack(no, name, 0.0, 6.0, 1.0, [0.1, 0.2, 0.4, 0.6], 0.9, 3)


def _assemble(
    stills: list[EngineStill],
    tracks: list[EndedTrack],
    carry: Carry,
    *,
    pick: bool = True,
    base: int = 0,
) -> Assembled:
    return assemble_window(
        stills,
        tracks,
        base=base,
        carry=carry,
        duration_s=900.0,
        end_s=6.0,
        still_key=lambda t: f'k{t}',
        pick_vehicles=pick,
    )


def test_the_tallest_box_of_a_track_is_its_still_and_the_others_are_deleted_after_the_commit() -> (
    None
):
    carry = Carry()
    out = _assemble(
        [
            _anchor(),
            _plain(100.0, _car(1, SMALL)),
            _plain(102.0, _car(1, TALL)),
            _plain(104.0, _car(1, SMALL)),
        ],
        [],
        carry,
    )
    assert carry.vehicle_picks[1].key == 'k102.0'
    assert 'k102.0' in out.to_write
    assert {'k100.0'} <= set(out.to_delete), 'the superseded pick goes after the commit'
    assert 'k104.0' not in out.write.cleared_stills, (
        'a still that was never kept needs nothing cleared'
    )


def test_a_superseded_picks_frame_stops_naming_its_file_in_the_same_windows_write() -> None:
    carry = Carry()
    out = _assemble(
        [_anchor(), _plain(100.0, _car(1, SMALL)), _plain(102.0, _car(1, TALL))], [], carry
    )
    assert 'k100.0' in out.write.cleared_stills
    assert 'k100.0' in out.to_delete


def test_a_superseded_pick_in_an_earlier_window_is_cleared_in_the_later_one() -> None:
    carry = Carry()
    first = _assemble([_anchor(), _plain(100.0, _car(1, SMALL))], [], carry)
    assert first.write.cleared_stills == ()
    second = _assemble([_plain(102.0, _car(1, TALL))], [], carry)
    assert 'k100.0' in second.write.cleared_stills
    assert 'k100.0' in second.to_delete


def test_a_tie_in_height_goes_to_the_higher_score_and_then_to_the_earlier_still() -> None:
    carry = Carry()
    _assemble(
        [
            _still(1.0, _car(1, TALL, score=0.5)),
            _still(2.0, _car(1, TALL, score=0.8)),
            _still(3.0, _car(1, TALL, score=0.8)),
        ],
        [],
        carry,
    )
    assert carry.vehicle_picks[1].key == 'k2.0'


def test_a_superseded_poster_candidate_is_cleared_too() -> None:
    """The latent gap of the poster candidates: a superseded candidate's file was deleted while its frame row still
    named it. The window now clears every deleted still key."""
    carry = Carry()
    out = _assemble(
        [_still(1.0, quality=0.4), _still(2.0, quality=0.9), _still(3.0, quality=0.2)],
        [],
        carry,
        pick=False,
    )
    assert out.to_delete, 'a superseded candidate is deleted'
    assert set(out.to_delete) == set(out.write.cleared_stills)


def test_a_pick_another_track_or_the_poster_holds_is_never_deleted() -> None:
    carry = Carry()
    out = _assemble(
        [
            _still(100.0, _car(1, SMALL), _car(2, SMALL)),
            _still(102.0, _car(1, TALL)),
        ],
        [],
        carry,
    )
    assert carry.vehicle_picks[2].key == 'k100.0'
    assert 'k100.0' not in out.to_delete
    assert 'k100.0' not in out.write.cleared_stills


def test_a_final_pick_stays_held_so_a_later_replacement_never_deletes_its_file() -> None:
    carry = Carry()
    _assemble([_still(100.0, _car(1, SMALL), _car(2, SMALL))], [_ended(1)], carry)
    later = _assemble([_still(102.0, _car(2, TALL))], [], carry)
    assert 'k100.0' not in later.to_delete, (
        'track 1 ended on that still: its file is its best still'
    )


def test_the_ended_track_carries_its_final_pick_and_leaves_the_carry() -> None:
    carry = Carry()
    out = _assemble(
        [_still(100.0, _car(1, SMALL)), _still(102.0, _car(1, TALL, ordinal=3, score=0.7))],
        [_ended(1)],
        carry,
    )
    (track,) = out.write.tracks
    best = track.best_still
    assert best is not None
    assert (best.t_s, best.ordinal, best.score) == (102.0, 3, 0.7)
    assert best.box == pytest.approx(TALL)
    assert carry.vehicle_picks == {}


def test_a_track_ended_in_a_later_window_than_its_best_still_still_gets_it() -> None:
    carry = Carry()
    _assemble([_still(102.0, _car(1, TALL, ordinal=1))], [], carry)
    out = _assemble([_still(104.0, _car(1, SMALL))], [_ended(1)], carry)
    best = out.write.tracks[0].best_still
    assert best is not None
    assert best.t_s == 102.0


def test_the_runs_track_offset_applies_to_the_picks_like_to_the_tracks() -> None:
    carry = Carry()
    out = _assemble([_still(100.0, _car(1, TALL))], [_ended(1)], carry, base=40)
    assert out.write.tracks[0].track_no == 41
    assert out.write.tracks[0].best_still is not None


@pytest.mark.parametrize('name', ['person', 'traffic light', 'dog'])
def test_a_track_of_another_class_has_no_pick(name: str) -> None:
    carry = Carry()
    tracked = TrackBox(1, TALL, name, 0, 0.9)
    out = _assemble([_still(100.0, tracked)], [_ended(1, name)], carry)
    assert out.write.tracks[0].best_still is None


def test_vehicle_class_names_are_compared_in_lower_case() -> None:
    carry = Carry()
    _assemble([_still(100.0, TrackBox(1, TALL, 'Truck', 0, 0.9))], [], carry)
    assert 1 in carry.vehicle_picks


def test_plates_off_keeps_no_pick_and_no_extra_still() -> None:
    carry = Carry()
    out = _assemble(
        [_still(100.0, _car(1, SMALL)), _still(102.0, _car(1, TALL))],
        [_ended(1)],
        carry,
        pick=False,
    )
    assert carry.vehicle_picks == {}
    assert out.write.tracks[0].best_still is None
    assert set(out.to_write) == {'k100.0'}, (
        'only the fallback: the taller box earns no still of its own'
    )


def test_a_still_whose_analysis_failed_is_never_a_pick() -> None:
    from src.services.library.video.analyse_stills import StillFailure

    carry = Carry()
    failed = EngineStill(
        100.0,
        b'x',
        [],
        StillFailure('analysis failed'),
        (),
        (_car(1, TALL),),
        width=1600,
        height=HEIGHT_PX,
    )
    _assemble([failed], [], carry)
    assert carry.vehicle_picks == {}


def test_the_job_reads_class_ordinal_score_and_the_stills_size_from_the_engines_answer() -> None:
    event = still_event(0.0, objects=[(0, 'person', TALL), (5, 'car', SMALL)]).still
    boxes = analyse_job._tracked_boxes(event)
    assert [(b.track_no, b.class_name, b.ordinal) for b in boxes] == [(5, 'car', 1)]
    assert boxes[0].score == pytest.approx(0.9)
    assert (event.width, event.height) == (640, 360)


@pytest.mark.asyncio
@pytest.mark.parametrize('plates', [True, False])
async def test_the_window_end_asks_for_picks_only_while_the_choice_runs_plates(
    monkeypatch: pytest.MonkeyPatch, plates: bool
) -> None:
    seen: dict[str, object] = {}

    def fake_assemble(*_a: object, **kw: object) -> object:
        seen.update(kw)
        raise _StopError

    class _StopError(Exception):
        pass

    class _Choice:
        keep_stills = False

        def runs(self, stage: str) -> bool:
            return plates and stage == 'plates'

    ports = SimpleNamespace(plan=SimpleNamespace(choice=_Choice()), still_key=lambda t: f'k{t}')
    facts = SimpleNamespace(duration_s=10.0)
    window = SimpleNamespace(check=lambda: None, stills=[])
    state = SimpleNamespace(carry=Carry())
    end = SimpleNamespace(tracks=[], end_s=2.0)

    async def no_names(_ports: object, _tracks: object) -> list[object]:
        return []

    monkeypatch.setattr(analyse_job, 'assemble_window', fake_assemble)
    monkeypatch.setattr(analyse_job, '_ended', no_names)
    with pytest.raises(_StopError):
        await analyse_job._window_end(
            cast('Ports', ports),
            cast('VideoJobFacts', facts),
            cast('State', state),
            cast('_Window', window),
            cast('WindowEnd', end),
            0,
            first=False,
        )
    assert seen['pick_vehicles'] is plates


def test_a_stream_that_starts_again_drops_the_open_picks_and_samples_of_the_one_that_failed() -> (
    None
):
    """The engine numbers its tracks afresh in a new stream, so an open pick of the old one would be taken for the
    pick of a new track with the same number. The old picks' files stay kept (a frame row names each of them): at worst
    one extra still per track."""
    carry = Carry()
    _assemble([_anchor(), _plain(100.0, _car(1, TALL))], [], carry)
    assert carry.vehicle_picks
    assert carry.track_samples

    carry.start_stream()

    assert carry.vehicle_picks == {}
    assert carry.track_samples == {}
    out = _assemble([_plain(200.0, _car(1, SMALL))], [], carry)
    assert carry.vehicle_picks[1].key == 'k200.0'
    assert 'k100.0' not in out.to_delete
