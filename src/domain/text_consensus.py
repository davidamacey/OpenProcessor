"""The reader consensus of a region's text: which of the VLM's and the OCR reader's readings wins.

Pure rules with no frame engine and no database. The region-text worker calls
:func:`resolve_region_text` while it writes a box; the fold calls it again, through the closure
``src.services.record.context`` builds, over the readings stored in ``box_texts`` (15a Q12). A
reading's validity rules are an input: anything with an ``invalid_reason`` method (the
``RegionTextRules`` of ``src/services/detection/region_text_rules.py``) and the OCR reader's
verdict is anything with the four attributes of :class:`OcrReading` (the ``DominantTextReading``
of ``src/services/detection/region_text.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.domain.region_text import TIER_CONFIDENT, TIER_PARTIAL, match_fields


if TYPE_CHECKING:
    from collections.abc import Mapping


class TextRules(Protocol):
    """Validity rules for a reading: why it is not text, or ``None`` when it is."""

    def invalid_reason(self, text: str | None) -> str | None: ...


class OcrReading(Protocol):
    """What the chooser needs of the OCR reader's verdict for one box."""

    @property
    def text(self) -> str | None: ...

    @property
    def raw(self) -> str: ...

    @property
    def confidence(self) -> float | None: ...

    @property
    def char_min(self) -> float | None: ...


# Where a region's stored text came from (the box's ``text_source``).
TEXT_SOURCE_OCR = 'ocr'
TEXT_SOURCE_VLM = 'vlm'
TEXT_SOURCE_VOTE = 'vote'
# The dedicated line reader of a two-reader profile (``text_recognizer = pair``), beside PP-OCR.
TEXT_SOURCE_LINE_READER = 'line_reader'

TEXT_READER_VLM = 'vlm'
TEXT_READER_OCR = 'ocr'
TEXT_READER_VLM_THEN_OCR = 'vlm_then_ocr'
TEXT_READER_BOTH = 'both'
# The region carries no text: no reader runs and no region text is stored.
TEXT_READER_NONE = 'none'
TEXT_READER_MODES = frozenset(
    {
        TEXT_READER_VLM,
        TEXT_READER_OCR,
        TEXT_READER_VLM_THEN_OCR,
        TEXT_READER_BOTH,
        TEXT_READER_NONE,
    }
)

# Why the chosen reading won (the box's ``text_choice``).
TEXT_CHOICE_AGREE = 'readers_agree'
TEXT_CHOICE_VLM_PREFERRED = 'vlm_preferred'
TEXT_CHOICE_VLM_ONLY = 'vlm_only'
TEXT_CHOICE_OCR_ONLY = 'ocr_only'
TEXT_CHOICE_OCR_MODE = 'ocr_mode'
TEXT_CHOICE_VLM_INVALID = 'vlm_invalid'
TEXT_CHOICE_NONE = 'no_valid_reading'
TEXT_CHOICE_HUMAN = 'human'
TEXT_CHOICE_VOTE = 'vote'
TEXT_CHOICE_READERS_DISAGREE = 'readers_disagree'
TEXT_CHOICE_LINE_READER_ONLY = 'line_reader_only'
TEXT_CHOICES: tuple[str, ...] = (
    TEXT_CHOICE_AGREE,
    TEXT_CHOICE_VLM_PREFERRED,
    TEXT_CHOICE_VLM_ONLY,
    TEXT_CHOICE_OCR_ONLY,
    TEXT_CHOICE_OCR_MODE,
    TEXT_CHOICE_VLM_INVALID,
    TEXT_CHOICE_NONE,
    TEXT_CHOICE_HUMAN,
    TEXT_CHOICE_VOTE,
    TEXT_CHOICE_READERS_DISAGREE,
    TEXT_CHOICE_LINE_READER_ONLY,
)

# How the two readers of a ``pair`` profile stand on one cut (``text_agreement``).
AGREEMENT_AGREE = 'agree'
AGREEMENT_DISAGREE = 'disagree'
AGREEMENT_SINGLE = 'single'  # PP-OCR read alone
AGREEMENT_SINGLE_LINE_READER = 'single_line_reader'  # the line reader read alone

_AGREEMENT_OF_CHOICE = {
    TEXT_CHOICE_AGREE: AGREEMENT_AGREE,
    TEXT_CHOICE_READERS_DISAGREE: AGREEMENT_DISAGREE,
    TEXT_CHOICE_OCR_ONLY: AGREEMENT_SINGLE,
    TEXT_CHOICE_LINE_READER_ONLY: AGREEMENT_SINGLE_LINE_READER,
}


def agreement_of_choice(choice: str | None) -> str | None:
    """How the two readers stood on a stored box, from its ``text_choice`` (the agreement itself is
    not stored): the inverse of :func:`_pair_verdict`. ``None`` for a choice that is no verdict of
    two readers (a typed or voted text, no text)."""
    return _AGREEMENT_OF_CHOICE.get(choice) if choice else None


# The reader name stored for a VLM reading (an OCR reading stores its served model name).
VLM_READER = 'vlm'
VOTE_READER = 'vote'


@dataclass(frozen=True)
class Reader:
    """Which model read a box's text: a served model name (or ``vlm``) and its version."""

    name: str
    version: str


def reading_fields(
    text: str, reader: Reader, confusables: Mapping[str, str], char_min: float | None = None
) -> dict[str, Any]:
    """The attributes every stored reading carries beside its ``text``: the frame's own
    reading, the storage-only match keys, the reader and the per-character minimum."""
    out: dict[str, Any] = {
        'text_frame': text,
        **match_fields(text, confusables),
        'text_reader': reader.name,
        'text_reader_version': reader.version,
    }
    if char_min is not None:
        out['text_conf_char_min'] = char_min
    return out


# VLM text confidence arrives as a category; stored as a number so both
# readers share one float field.
VLM_TEXT_CONFIDENCE = {'high': 0.92, 'medium': 0.70, 'low': 0.40}


def validate_text_reader(mode: str) -> str:
    """Return ``mode`` if it is a known text-reader mode, else raise."""
    if mode not in TEXT_READER_MODES:
        msg = f'unknown text_reader {mode!r}; choose from {sorted(TEXT_READER_MODES)}'
        raise ValueError(msg)
    return mode


def reads_text(mode: str) -> bool:
    """Whether a profile with this ``text_reader`` stores region text at all."""
    return mode != TEXT_READER_NONE


@dataclass(frozen=True)
class TextNormalizer:
    """Uppercase (optional) and keep only characters matching ``charset``.

    ``charset`` is a regex matching ONE allowed character (e.g.
    ``[A-Z0-9]``); empty keeps every non-whitespace character. Applied
    after uppercasing, so an uppercase-only class still admits lowercase
    OCR output when ``uppercase`` is on.
    """

    uppercase: bool = False
    charset: str = ''

    def normalize(self, text: str) -> str:
        s = text.upper() if self.uppercase else text
        if not self.charset:
            return ''.join(s.split())
        allowed = re.compile(self.charset)
        return ''.join(ch for ch in s if allowed.fullmatch(ch))


def texts_disagree(a: str | None, b: str | None, normalizer: TextNormalizer) -> bool | None:
    """Compare two readings after normalization; ``None`` if either is missing."""
    if not a or not b:
        return None
    na, nb = normalizer.normalize(a), normalizer.normalize(b)
    if not na or not nb:
        return None
    return na != nb


def resolve_region_text(
    mode: str,
    *,
    vlm_text: str | None,
    vlm_confidence: str | None,
    vlm_engine: str,
    ocr: OcrReading | None,
    ocr_reader: Reader,
    normalizer: TextNormalizer,
    confusables: Mapping[str, str],
    rules: TextRules | None = None,
    vote: OcrReading | None = None,
    vote_reader: Reader | None = None,
) -> dict[str, Any]:
    """Region text fields for one detected region, keyed by the box
    attribute name (``text``, ``text_raw``, ``text_source``, …).

    Each reading is first checked against ``rules`` (placeholder, "no
    reading" word, stock run, charset / length / format; see
    :mod:`src.services.detection.region_text_rules`): a reading failing
    them is no reading. Of the valid readings the chosen one is the VLM's
    in every mode but ``ocr``, else the OCR reader's -- so a VLM
    placeholder falls back to a valid OCR reading. ``text_choice`` records
    why the chosen reading won (``TEXT_CHOICES``); ``text_vlm_invalid``
    why the VLM's reading was rejected. ``text_vlm`` / ``text_ocr`` record
    each reader's own reading whenever it produced one (the VLM's even
    when rejected, for audit), and ``text_disagreement`` compares the two
    valid readings (normalized). ``text_raw`` is the full unfiltered OCR
    reading whenever OCR ran and found text, else the VLM's verbatim
    reading. Keys with no value are omitted so a write never clears a
    field it has nothing to say about. ``none`` (a text-free profile)
    resolves to ``{}`` whatever the readers said.

    A ``vote`` (the stored ``vote`` row of a box, read through ``vote_reader``) that passes the
    rules ranks above both readers in every mode: its text is the box's text, ``text_source``
    is ``vote`` and ``text_choice`` is ``vote``. A vote with no valid text is no vote. The
    readers' own agreement (``text_disagreement``, ``text_vlm``, ``text_ocr``) is still reported.
    """
    validate_text_reader(mode)
    if not reads_text(mode):
        return {}
    vlm_text = (vlm_text or '').strip() or None
    ocr_text = ocr.text if ocr is not None else None
    vlm_invalid = rules.invalid_reason(vlm_text) if rules is not None and vlm_text else None
    ocr_rejected = bool(
        rules is not None and ocr_text and rules.invalid_reason(ocr_text) is not None
    )
    if ocr_rejected:
        ocr_text = None
    vlm_valid = None if vlm_invalid else vlm_text
    out: dict[str, Any] = {}
    if vlm_text:
        out['text_vlm'] = vlm_text
    if vlm_invalid:
        out['text_vlm_invalid'] = vlm_invalid
    if ocr_text:
        out['text_ocr'] = ocr_text
    disagree = texts_disagree(vlm_valid, ocr_text, normalizer)
    if disagree is not None:
        out['text_disagreement'] = disagree

    vote_text = _valid_vote_text(vote, rules)
    use_ocr = bool(ocr_text) and (mode == TEXT_READER_OCR or not vlm_valid)
    if vote is not None and vote_reader is not None and vote_text:
        out['text'] = vote_text
        out['text_source'] = TEXT_SOURCE_VOTE
        out.update(reading_fields(vote_text, vote_reader, confusables, vote.char_min))
        out['text_confidence'] = vote.confidence
    elif use_ocr and ocr is not None and ocr_text:
        out['text'] = ocr_text
        out['text_source'] = TEXT_SOURCE_OCR
        out.update(reading_fields(ocr_text, ocr_reader, confusables, ocr.char_min))
        out['text_confidence'] = ocr.confidence
    elif vlm_valid:
        out['text'] = vlm_valid
        out['text_source'] = TEXT_SOURCE_VLM
        out.update(reading_fields(vlm_valid, Reader(VLM_READER, vlm_engine), confusables))
        if vlm_confidence:
            out['text_confidence'] = VLM_TEXT_CONFIDENCE.get(vlm_confidence, 0.70)
    choice = _text_choice(
        mode,
        use_ocr=use_ocr,
        vlm_valid=vlm_valid,
        vlm_invalid=vlm_invalid,
        rejected=bool(vlm_invalid) or ocr_rejected,
        disagree=disagree,
        voted=bool(vote_text and vote_reader is not None),
    )
    if choice is not None:
        out['text_choice'] = choice
    if ocr is not None and ocr.raw:
        out['text_raw'] = ocr.raw
    elif vlm_text:
        out['text_raw'] = vlm_text
    return out


def _valid_vote_text(vote: OcrReading | None, rules: TextRules | None) -> str | None:
    """The vote's text when it is text under ``rules``, else ``None`` (no vote)."""
    text = vote.text if vote is not None else None
    if text and rules is not None and rules.invalid_reason(text) is not None:
        return None
    return text or None


def _text_choice(
    mode: str,
    *,
    use_ocr: bool,
    vlm_valid: str | None,
    vlm_invalid: str | None,
    rejected: bool,
    disagree: bool | None,
    voted: bool,
) -> str | None:
    """Why the chosen reading won; ``None`` when no reader said anything."""
    if voted:
        return TEXT_CHOICE_VOTE
    if use_ocr:
        if mode == TEXT_READER_OCR and vlm_valid:
            return TEXT_CHOICE_OCR_MODE
        return TEXT_CHOICE_VLM_INVALID if vlm_invalid else TEXT_CHOICE_OCR_ONLY
    if vlm_valid:
        if disagree is None:
            return TEXT_CHOICE_VLM_ONLY
        return TEXT_CHOICE_VLM_PREFERRED if disagree else TEXT_CHOICE_AGREE
    # No valid reading: say so only when a reader did answer (and every
    # answer was rejected).
    return TEXT_CHOICE_NONE if rejected else None


def resolve_reader_pair(
    *,
    line: OcrReading | None,
    line_reader: Reader,
    ocr: OcrReading | None,
    ocr_reader: Reader,
    normalizer: TextNormalizer,
    confusables: Mapping[str, str],
    rules: TextRules | None = None,
    vote: OcrReading | None = None,
    vote_reader: Reader | None = None,
) -> dict[str, Any]:
    """Region text fields for a cut read by two readers, the dedicated line reader and PP-OCR
    (``text_recognizer = pair``); the keys are those of :func:`resolve_region_text` plus
    ``text_agreement`` and ``text_tier``.

    A reading failing ``rules``, or empty once ``normalizer`` has run, is no reading. Both read and
    the normalised texts equal: that text, tier ``confident``, choice ``readers_agree``. Both read
    and they differ: the line reader's text, tier ``partial``, ``text_disagreement`` true and choice
    ``readers_disagree`` (PP-OCR's own text is ``text_ocr``). One reader only: its text, tier
    ``partial``. Neither: no text. The tier comes from the agreement and never from a character
    probability: the two readers see the same pixels, so their agreement is measured as a tier,
    not assumed to be independent. A valid ``vote`` ranks above both, as in
    :func:`resolve_region_text`, and the agreement is still reported.
    """
    line_text = _pair_text(line, rules, normalizer)
    ocr_text = _pair_text(ocr, rules, normalizer)
    out: dict[str, Any] = {}
    if ocr_text:
        out['text_ocr'] = ocr_text
    disagree = texts_disagree(line_text, ocr_text, normalizer)
    if disagree is not None:
        out['text_disagreement'] = disagree
    agreement, choice = _pair_verdict(line_text, ocr_text, disagree)
    vote_text = _valid_vote_text(vote, rules)
    if vote is not None and vote_reader is not None and vote_text:
        out |= _pair_choice(vote_text, TEXT_SOURCE_VOTE, vote_reader, vote, confusables)
        choice = TEXT_CHOICE_VOTE
    elif line is not None and line_text:
        out |= _pair_choice(line_text, TEXT_SOURCE_LINE_READER, line_reader, line, confusables)
    elif ocr is not None and ocr_text:
        out |= _pair_choice(ocr_text, TEXT_SOURCE_OCR, ocr_reader, ocr, confusables)
    if 'text' in out:
        out['text_tier'] = TIER_CONFIDENT if agreement == AGREEMENT_AGREE else TIER_PARTIAL
        out['text_agreement'] = agreement
        out['text_choice'] = choice
    elif _pair_rejected(line, rules) or _pair_rejected(ocr, rules):
        out['text_choice'] = TEXT_CHOICE_NONE
    raw = next((r.raw for r in (line, ocr) if r is not None and r.raw), None)
    if raw:
        out['text_raw'] = raw
    return out


def _pair_text(
    reading: OcrReading | None, rules: TextRules | None, normalizer: TextNormalizer
) -> str | None:
    """The reading's text when it is text under ``rules`` and survives the normaliser."""
    text = reading.text if reading is not None else None
    if not text or _pair_rejected(reading, rules) or not normalizer.normalize(text):
        return None
    return text


def _pair_rejected(reading: OcrReading | None, rules: TextRules | None) -> bool:
    text = reading.text if reading is not None else None
    return bool(rules is not None and text and rules.invalid_reason(text) is not None)


def _pair_verdict(
    line_text: str | None, ocr_text: str | None, disagree: bool | None
) -> tuple[str | None, str | None]:
    """``(agreement, choice)`` of the two readers' valid texts."""
    if line_text and ocr_text:
        if disagree:
            return AGREEMENT_DISAGREE, TEXT_CHOICE_READERS_DISAGREE
        return AGREEMENT_AGREE, TEXT_CHOICE_AGREE
    if line_text:
        return AGREEMENT_SINGLE_LINE_READER, TEXT_CHOICE_LINE_READER_ONLY
    if ocr_text:
        return AGREEMENT_SINGLE, TEXT_CHOICE_OCR_ONLY
    return None, None


def _pair_choice(
    text: str, source: str, reader: Reader, reading: OcrReading, confusables: Mapping[str, str]
) -> dict[str, Any]:
    """The chosen reading's own fields."""
    return {
        'text': text,
        'text_source': source,
        **reading_fields(text, reader, confusables, reading.char_min),
        'text_confidence': reading.confidence,
    }
