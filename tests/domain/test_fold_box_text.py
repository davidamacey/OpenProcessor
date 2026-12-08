"""The box fold's text columns: the winning reading's tier, reader, frames, vote and key.

The precedence is a human claim, then a ``vote`` row, then the readers (``vlm`` and ``ocr``). The
fold only carries what the reader consensus (``MachineText``) hands it; the consensus ranks the rows
(``build_text_consensus`` over ``resolve_region_text``).
"""

from __future__ import annotations

import uuid
from typing import Any

from src.config import DetectionProfile
from src.db.repos.fold_load import BoxReading
from src.domain import claim_builders_region as cbr
from src.domain.region_boxes import RegionBox
from src.domain.results import MachineText
from src.domain.text_consensus import (
    TEXT_CHOICE_VOTE,
    TEXT_SOURCE_VOTE,
    Reader,
    resolve_region_text,
)
from src.services.detection.region_text_rules import region_text_rules
from src.services.record.context import build_text_consensus
from tests.domain.fold_support import BOX, VIEW, Log, folded, inputs, machine_box


VOTE_ID = uuid.UUID('00000000-0000-0000-0000-0000000000b1')

VOTED = MachineText(
    text='AB123',
    source='vote',
    choice='vote',
    confidence=0.9,
    fold='AB123',
    tier='confident',
    reader='vote_model',
    reader_version='2',
    conf_char_min=0.7,
    frame='AB128',
    frames=5,
    frames_agree=4,
    vote_id=VOTE_ID.hex,
)


def _box_of(machine_text: MachineText | None, log: Any = ()) -> Any:
    out = folded(inputs(log, boxes=[machine_box('b1', BOX, text=machine_text)]))
    assert len(out.boxes) == 1
    return out.boxes[0]


def test_the_winning_reading_is_carried_into_the_box() -> None:
    box = _box_of(VOTED)
    assert (box.text, box.text_source, box.text_choice) == ('AB123', 'vote', 'vote')
    assert (box.text_tier, box.text_reader, box.text_reader_version) == (
        'confident',
        'vote_model',
        '2',
    )
    assert (box.text_conf_char_min, box.text_frame) == (0.7, 'AB128')
    assert (box.text_frames, box.text_frames_agree, box.text_vote_id) == (5, 4, VOTE_ID.hex)


def test_a_reading_with_no_vote_leaves_the_vote_columns_empty() -> None:
    box = _box_of(MachineText(text='AB1', source='ocr', choice='ocr_only', fold='AB1'))
    assert (box.text_frames, box.text_frames_agree, box.text_vote_id, box.text_tier) == (
        None,
        None,
        None,
        None,
    )


def test_a_typed_reading_beats_the_vote_and_has_no_tier() -> None:
    log = Log()
    shown = [RegionBox(box_id='b1', bbox_norm=BOX, state='proposed', text='AB123')]
    write = cbr.patch_box(VIEW, shown, 'b1', text='ZZ9', box_seq=0, region_seq=0, op_id='o1')
    log.add(write.drafts)
    box = _box_of(VOTED, log.claims)
    assert (box.text, box.text_source, box.text_choice) == ('ZZ9', 'human', 'human')
    assert box.text_tier is None
    assert box.text_reader is None
    assert box.text_frames is None
    assert box.text_vote_id is None
    assert box.text_frame is None


def _profile(mode: str = 'both') -> DetectionProfile:
    return DetectionProfile(
        name='t',
        text_reader=mode,
        text_uppercase=True,
        text_charset='[A-Z0-9]',
        text_len_min=3,
        text_confusables={'O': '0'},
    )


def _row(reader: str, text: str | None, **extra: Any) -> BoxReading:
    name, version = {'ocr': ('rec_model', '7'), 'vlm': ('vlm_model', '3')}.get(
        reader, ('vote_model', '2')
    )
    return BoxReading(reader, name, version, text, text, text, None, 0.8, 0.6, None, None, **extra)


def _consensus(mode: str, rows: list[BoxReading]) -> MachineText | None:
    profile = _profile(mode)
    return build_text_consensus(profile, region_text_rules(profile))(rows)


VOTE_ROW = {'tier': 'confident', 'vote_id': VOTE_ID, 'n_frames': 5, 'n_agree': 4}


def test_a_vote_row_ranks_above_both_readers() -> None:
    got = _consensus(
        'both', [_row('ocr', 'AB1'), _row('vlm', 'AB2'), _row('vote', 'AB3', **VOTE_ROW)]
    )
    assert got is not None
    assert (got.text, got.source, got.choice) == ('AB3', TEXT_SOURCE_VOTE, TEXT_CHOICE_VOTE)
    assert (got.tier, got.reader, got.reader_version) == ('confident', 'vote_model', '2')
    assert (got.frames, got.frames_agree, got.vote_id) == (5, 4, VOTE_ID.hex)
    assert got.conf_char_min == 0.6


def test_the_vote_ranks_above_a_reader_even_in_ocr_mode() -> None:
    got = _consensus('ocr', [_row('ocr', 'AB1'), _row('vote', 'AB3', **VOTE_ROW)])
    assert got is not None
    assert got.source == 'vote'


def test_a_vote_with_no_valid_text_falls_back_to_the_readers() -> None:
    for vote_text in (None, '??'):
        got = _consensus('both', [_row('ocr', 'AB1'), _row('vote', vote_text, **VOTE_ROW)])
        assert got is not None
        assert (got.text, got.source) == ('AB1', 'ocr')
        assert (got.tier, got.frames, got.vote_id) == (None, None, None)


def test_a_reader_carries_its_own_analyser_and_tier() -> None:
    got = _consensus('both', [_row('ocr', 'AB1', tier='partial')])
    assert got is not None
    assert (got.reader, got.reader_version, got.tier) == ('rec_model', '7', 'partial')
    assert got.frame == 'AB1'


def test_a_text_free_profile_ignores_the_vote() -> None:
    assert _consensus('none', [_row('vote', 'AB3', **VOTE_ROW)]) is None


def test_the_worker_call_without_a_vote_is_unchanged() -> None:
    out = resolve_region_text(
        'both',
        vlm_text='AB1',
        vlm_confidence='high',
        vlm_engine='e',
        ocr=None,
        ocr_reader=Reader('', ''),
        normalizer=region_text_rules(_profile()).normalizer,
        confusables={},
    )
    assert out['text_source'] == 'vlm'
    assert out['text_choice'] == 'vlm_only'
