"""The vote job's rules without a database: which profile asks for a vote, which box stands for an
object, how a group is cut by capture time, and the ``vote`` rows of a chain. Readings are canaries."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid

import pytest

from src.config.detection_profile import DetectionProfile
from src.db.repos.vote_results import ReadingRow
from src.services.curation import region_text_vote as vote


CAN = 'CANARYAAAA01'
CAN_B = 'CANARYAAAA07'
PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
RUN = uuid.UUID('00000000-0000-4000-8000-0000000000aa')
T0 = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)


def row(
    item: int,
    box: int,
    text: str | None,
    conf: float | None = 0.9,
    *,
    seconds: float = 0,
    reader: str | None = 'ocr',
    typed: bool = False,
    state_text: str | None = None,
    vote_id: uuid.UUID | None = None,
) -> ReadingRow:
    return ReadingRow(
        item, box, item, T0 + dt.timedelta(seconds=seconds), typed, state_text, reader, text,
        conf, conf, vote_id,
    )  # fmt: skip


def plan(method: str = 'aligned_vote', basis: str = 'capture_window') -> vote.VotePlan:
    return vote.VotePlan(method, basis, 5.0, 2, 0.0)


# ---- the profile ------------------------------------------------------------------------------------


def test_the_default_profile_asks_for_no_vote() -> None:
    assert vote.plan_of(DetectionProfile(name='p'), 'raw', marked=False) is None
    assert vote.plan_of(None, 'raw', marked=False) is None


def test_a_profile_with_a_method_asks_for_a_pass() -> None:
    profile = dataclasses.replace(DetectionProfile(name='p'), text_vote_method='best_frame')
    asked = vote.plan_of(profile, 'raw', marked=False)
    assert asked is not None
    assert (asked.method, asked.basis, asked.window_s, asked.min_frames) == (
        'best_frame',
        'capture_window',
        5.0,
        2,
    )


def test_identity_text_under_the_mode_off_writes_no_vote() -> None:
    profile = dataclasses.replace(
        DetectionProfile(name='p'), text_vote_method='aligned_vote', identity_text=True
    )
    assert vote.plan_of(profile, 'off', marked=True) is None
    assert vote.plan_of(profile, 'raw', marked=True) is not None
    plain = dataclasses.replace(profile, identity_text=False)
    assert vote.plan_of(plain, 'off', marked=False) is not None


# ---- the frames -------------------------------------------------------------------------------------


def test_a_box_with_no_text_or_no_confidence_is_no_frame() -> None:
    assert vote.frames_of([row(1, 10, None)]) == []
    assert vote.frames_of([row(1, 10, CAN, conf=None)]) == []
    assert vote.frames_of([row(1, 10, '--')]) == []


def test_the_line_reader_of_a_box_is_preferred_to_the_vlm() -> None:
    frames = vote.frames_of([row(1, 10, CAN_B, reader='ocr'), row(1, 10, CAN, 0.99, reader='vlm')])
    (frame,) = frames
    assert frame.reading is not None
    assert frame.reading.text == CAN_B


def test_the_strongest_box_stands_for_its_object() -> None:
    frames = vote.frames_of([row(1, 10, CAN, 0.6), row(1, 11, CAN_B, 0.9)])
    assert [f.box_key for f in frames] == [11]


def test_a_typed_box_stands_for_its_object_over_a_stronger_machine_box() -> None:
    frames = vote.frames_of(
        [
            row(1, 10, CAN_B, 0.99),
            row(1, 11, CAN, 0.2, typed=True, state_text=CAN, reader=None),
        ]
    )
    (frame,) = frames
    assert (frame.box_key, frame.typed, frame.own_text) == (11, True, CAN)


def test_an_earlier_vote_row_is_remembered_but_is_not_a_reading() -> None:
    old = uuid.UUID(int=7)
    frames = vote.frames_of(
        [row(1, 10, CAN, 0.8), row(1, 10, CAN_B, 0.99, reader='vote', vote_id=old)]
    )
    (frame,) = frames
    assert frame.vote_id == old
    assert frame.reading is not None
    assert frame.reading.text == CAN


# ---- the groups -------------------------------------------------------------------------------------


def test_the_capture_window_cuts_a_group_where_photos_are_far_apart() -> None:
    frames = vote.frames_of(
        [row(1, 10, CAN, seconds=0), row(2, 20, CAN, seconds=3), row(3, 30, CAN, seconds=60)]
    )
    cut = vote.chains_of(frames, plan(basis='capture_window'))
    assert [[f.item_key for f in c] for c in cut] == [[1, 2], [3]]
    whole = vote.chains_of(frames, plan(basis='near_dup'))
    assert [[f.item_key for f in c] for c in whole] == [[1, 2, 3]]


# ---- the rows ---------------------------------------------------------------------------------------


def _chain(*rows: ReadingRow) -> list[vote.Frame]:
    return vote.frames_of(list(rows))


def test_every_member_gets_one_vote_row_with_the_frames_and_the_agreement() -> None:
    chain = _chain(row(1, 10, CAN_B, 0.95), row(2, 20, CAN, 0.8), row(3, 30, CAN, 0.7))
    rows, outcome = vote.vote_rows(chain, plan(), 5, RUN, PROJECT)
    assert [r['box_key'] for r in rows] == [10, 20, 30]
    assert {r['text'] for r in rows} == {CAN}
    assert {(r['n_frames'], r['n_agree'], r['tier']) for r in rows} == {(3, 2, 'partial')}
    assert len({r['vote_id'] for r in rows}) == 1
    assert [r['text_frame'] for r in rows] == [CAN_B, CAN, CAN]
    assert outcome.voted == 1


def test_a_typed_member_decides_and_gets_no_row() -> None:
    chain = _chain(
        row(1, 10, CAN_B, 0.99),
        row(2, 20, CAN_B, 0.99),
        row(3, 30, None, typed=True, state_text=CAN, reader=None),
    )
    rows, outcome = vote.vote_rows(chain, plan(), 5, RUN, PROJECT)
    assert [r['box_key'] for r in rows] == [10, 20]
    assert {r['text'] for r in rows} == {CAN}
    assert outcome.typed_decided == 1


def test_typed_members_that_disagree_write_nothing() -> None:
    chain = _chain(
        row(1, 10, CAN_B, 0.99),
        row(2, 20, None, typed=True, state_text=CAN, reader=None),
        row(3, 30, None, typed=True, state_text=CAN_B, reader=None),
    )
    rows, outcome = vote.vote_rows(chain, plan(), 5, RUN, PROJECT)
    assert rows == []
    assert outcome.typed_conflict == 1


def test_a_single_frame_is_not_a_vote() -> None:
    rows, outcome = vote.vote_rows(_chain(row(1, 10, CAN)), plan(), 5, RUN, PROJECT)
    assert rows == []
    assert outcome.too_few == 1


def test_a_second_pass_over_the_same_frames_gives_the_same_rows_but_the_run() -> None:
    chain = _chain(row(1, 10, CAN_B, 0.95), row(2, 20, CAN, 0.8), row(3, 30, CAN, 0.7))
    first, _ = vote.vote_rows(chain, plan(), 5, RUN, PROJECT)
    later = uuid.UUID(int=99)
    second, _ = vote.vote_rows(chain, plan(), 5, later, PROJECT)

    def strip(rows: list[dict[str, object]]) -> list[dict[str, object]]:
        return [{k: v for k, v in r.items() if k != 'run_id'} for r in rows]

    assert strip(first) == strip(second)
    assert {r['run_id'] for r in second} == {later}


@pytest.mark.parametrize('method', ['best_frame', 'aligned_vote'])
def test_both_methods_write_the_same_shape_of_row(method: str) -> None:
    chain = _chain(row(1, 10, CAN, 0.9), row(2, 20, CAN, 0.8))
    rows, _ = vote.vote_rows(chain, plan(method), 5, RUN, PROJECT)
    assert {r['text'] for r in rows} == {CAN}
    assert {r['n_agree'] for r in rows} == {2}
