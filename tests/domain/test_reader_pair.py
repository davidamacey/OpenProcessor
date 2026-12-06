"""Two readers on one cut: the pair rule of ``resolve_reader_pair`` (plate reading plan, section 2.3)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.domain import text_consensus as tc


@dataclass(frozen=True)
class _Read:
    text: str | None
    raw: str = ''
    confidence: float | None = 0.9
    char_min: float | None = 0.8


class _Rules:
    """Rejects readings that contain a question mark."""

    def invalid_reason(self, text: str | None) -> str | None:
        return 'placeholder' if text and '?' in text else None


LINE = tc.Reader('identity_text_reader', '1')
OCR = tc.Reader('paddleocr_rec_trt_uint8', '1')
NORMALIZER = tc.TextNormalizer(uppercase=True, charset='[A-Z0-9]')


def _pair(
    line: _Read | None,
    ocr: _Read | None,
    *,
    vote: _Read | None = None,
    vote_reader: tc.Reader | None = None,
) -> dict:
    return tc.resolve_reader_pair(
        line=line,
        line_reader=LINE,
        ocr=ocr,
        ocr_reader=OCR,
        normalizer=NORMALIZER,
        confusables={'O': '0'},
        rules=_Rules(),
        vote=vote,
        vote_reader=vote_reader,
    )


@pytest.mark.parametrize(
    ('line', 'ocr'),
    [
        ('ABC123', 'ABC123'),
        ('ABC123', 'abc 123'),  # the normaliser: case and the characters the set drops
        ('7XYZ904', '7XYZ-904'),
    ],
)
def test_two_readers_that_agree_make_a_confident_reading(line: str, ocr: str) -> None:
    out = _pair(_Read(line), _Read(ocr))

    assert out['text'] == line
    assert out['text_tier'] == 'confident'
    assert out['text_choice'] == tc.TEXT_CHOICE_AGREE
    assert out['text_agreement'] == tc.AGREEMENT_AGREE
    assert out['text_disagreement'] is False
    assert out['text_source'] == tc.TEXT_SOURCE_LINE_READER
    assert (out['text_reader'], out['text_reader_version']) == (LINE.name, LINE.version)


@pytest.mark.parametrize(('line', 'ocr'), [('ABC123', 'ABC128'), ('7XYZ904', 'XYZ904')])
def test_two_readers_that_differ_keep_the_line_readers_text_and_flag_it(
    line: str, ocr: str
) -> None:
    out = _pair(_Read(line), _Read(ocr))

    assert out['text'] == line
    assert out['text_ocr'] == ocr
    assert out['text_tier'] == 'partial'
    assert out['text_choice'] == tc.TEXT_CHOICE_READERS_DISAGREE
    assert out['text_agreement'] == tc.AGREEMENT_DISAGREE
    assert out['text_disagreement'] is True
    assert out['text_source'] == tc.TEXT_SOURCE_LINE_READER


def test_the_general_reader_alone_is_a_partial_single_reading() -> None:
    out = _pair(None, _Read('ABC123'))

    assert out['text'] == 'ABC123'
    assert out['text_tier'] == 'partial'
    assert out['text_choice'] == tc.TEXT_CHOICE_OCR_ONLY
    assert out['text_agreement'] == tc.AGREEMENT_SINGLE
    assert out['text_source'] == tc.TEXT_SOURCE_OCR
    assert out['text_reader'] == OCR.name
    assert 'text_disagreement' not in out


def test_a_line_reading_the_rules_reject_leaves_the_other_alone() -> None:
    out = _pair(_Read('AB?123'), _Read('ABC123'))

    assert out['text'] == 'ABC123'
    assert out['text_agreement'] == tc.AGREEMENT_SINGLE
    assert out['text_choice'] == tc.TEXT_CHOICE_OCR_ONLY
    assert 'text_disagreement' not in out


def test_the_line_reader_alone_is_a_partial_single_reading_of_its_own() -> None:
    out = _pair(_Read('ABC123'), _Read(None, raw='~~'))

    assert out['text'] == 'ABC123'
    assert out['text_tier'] == 'partial'
    assert out['text_choice'] == tc.TEXT_CHOICE_LINE_READER_ONLY
    assert out['text_agreement'] == tc.AGREEMENT_SINGLE_LINE_READER
    assert out['text_source'] == tc.TEXT_SOURCE_LINE_READER


def test_neither_reader_reading_stores_no_text() -> None:
    assert _pair(None, None) == {}
    nothing = _pair(_Read(None), _Read('AB?'))
    assert 'text' not in nothing
    assert nothing['text_choice'] == tc.TEXT_CHOICE_NONE
    assert 'text_tier' not in nothing


def test_a_text_the_normaliser_empties_is_no_reading_for_the_agreement() -> None:
    out = _pair(_Read('ABC123'), _Read('---'))

    assert out['text_agreement'] == tc.AGREEMENT_SINGLE_LINE_READER
    assert 'text_disagreement' not in out


def test_a_vote_ranks_above_the_pair_and_the_agreement_is_still_reported() -> None:
    out = _pair(
        _Read('ABC123'),
        _Read('ABC123'),
        vote=_Read('ABC124'),
        vote_reader=tc.Reader('vote', '1'),
    )

    assert out['text'] == 'ABC124'
    assert out['text_source'] == tc.TEXT_SOURCE_VOTE
    assert out['text_choice'] == tc.TEXT_CHOICE_VOTE
    assert out['text_agreement'] == tc.AGREEMENT_AGREE
