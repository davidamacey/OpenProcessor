"""Read the dominant text of a region crop from per-line OCR output.

A region crop (the region box cut from the item crop with a small
margin) usually carries more text than the one reading an operator
wants: a small header line above the main text, a small slogan below
it, and text on whatever frames the region, near the crop border. The
main text is the *tallest* text on the region, so the reader keeps
lines that are nearly as tall as the tallest one and drops lines whose
center sits in an outer border band of the crop. This is the
height-filter approach commonly used to post-process PaddleOCR output
on cropped regions (keep the tallest line plus any line within a ratio
of its height, order left-to-right, then constrain the character set);
PaddleOCR itself does no such selection -- its pipeline returns every
detected line with a recognition score.

Everything here is pure (no Triton, no database) so the selection
rules are unit-testable against synthetic OCR lines. Every threshold
comes from :class:`~src.config.DetectionProfile` (``text_*`` fields,
env ``OP_REGION_DETECTION_TEXT_*``); :meth:`DominantTextConfig.from_profile`
is the only place that reads them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.domain.text_consensus import (
    TEXT_READER_BOTH,
    TEXT_READER_OCR,
    TEXT_READER_VLM_THEN_OCR,
    Reader,
    TextNormalizer,
    reads_text,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from src.config import DetectionProfile


# Every per-box text attribute a reading sets (``RegionBox`` field names); a new reading
# replaces all of them, so none of a previous reading's survives.
TEXT_BOX_ATTRS: tuple[str, ...] = (
    'text',
    'text_raw',
    'text_source',
    'text_frame',
    'text_norm',
    'text_fold',
    'text_confidence',
    'text_conf_char_min',
    'text_reader',
    'text_reader_version',
    'text_tier',
    'text_frames',
    'text_frames_agree',
    'text_vote_id',
    'text_vlm',
    'text_ocr',
    'text_choice',
    'text_vlm_invalid',
    'text_disagreement',
)


def active_confusables() -> Mapping[str, str]:
    """The active region profile's confusable map; empty with no active profile."""
    from src.services.detection.profile_registry import get_active_region_profile

    profile = get_active_region_profile()
    return profile.text_confusables if profile is not None else {}


def ocr_needed(mode: str, *, vlm_text: str | None, vlm_available: bool) -> bool:
    """Whether the region-text OCR reader must run for this region.

    With no VLM configured every text-reading mode falls back to OCR --
    otherwise a deployment without an image LLM would never store region
    text. ``none`` never reads.
    """
    if not reads_text(mode):
        return False
    if not vlm_available:
        return True
    if mode in (TEXT_READER_OCR, TEXT_READER_BOTH):
        return True
    if mode == TEXT_READER_VLM_THEN_OCR:
        return not vlm_text
    return False


@dataclass(frozen=True)
class OcrLine:
    """One recognized text line, box normalized to the crop it was read from."""

    text: str
    box: tuple[float, float, float, float]
    score: float
    det_score: float = 1.0
    # Lowest single-character probability of the line; None when the pipeline did not report it.
    char_min: float | None = None

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) * 0.5, (self.box[1] + self.box[3]) * 0.5)


@dataclass(frozen=True)
class DominantTextConfig:
    """Selection + normalization rules for one region type."""

    min_height_ratio: float = 0.6
    border_margin: float = 0.08
    normalizer: TextNormalizer = field(default_factory=TextNormalizer)
    join: str = ' '
    len_min: int = 1
    len_max: int = 0  # 0 = unbounded
    stopwords: frozenset[str] = frozenset()
    min_confidence: float = 0.0

    @classmethod
    def from_profile(cls, profile: DetectionProfile) -> DominantTextConfig:
        normalizer = TextNormalizer(uppercase=profile.text_uppercase, charset=profile.text_charset)
        return cls(
            min_height_ratio=profile.text_min_height_ratio,
            border_margin=profile.text_border_margin,
            normalizer=normalizer,
            join=profile.text_join,
            len_min=profile.text_len_min,
            len_max=profile.text_len_max,
            # Compared after normalization, so a profile can list them in
            # any case / punctuation.
            stopwords=frozenset(
                n for n in (normalizer.normalize(w) for w in profile.text_stopwords) if n
            ),
            min_confidence=profile.text_min_confidence,
        )


@dataclass(frozen=True)
class DominantTextReading:
    """The reader's verdict for one region crop.

    ``text`` is the filtered, normalized reading (``None`` when nothing
    survived the rules -- ``reason`` says why); ``raw`` is every line the
    OCR produced, in reading order, joined by a space (``''`` when the
    OCR found nothing). ``confidence`` is the minimum recognition score of
    the kept lines (the weakest piece bounds the whole reading),
    ``confidence_mean`` their mean.
    """

    text: str | None
    raw: str
    confidence: float | None
    confidence_mean: float | None
    kept: tuple[OcrLine, ...]
    reason: str

    @property
    def char_min(self) -> float | None:
        """The lowest single-character probability over the kept lines; ``None`` when no line
        is kept or any kept line has none (a missing value is never read as confident)."""
        values = [ln.char_min for ln in self.kept]
        if not values or any(v is None for v in values):
            return None
        return min(v for v in values if v is not None)


def _valid(lines: Iterable[OcrLine]) -> list[OcrLine]:
    return [ln for ln in lines if ln.text.strip() and ln.width > 0.0 and ln.height > 0.0]


def _same_row(a: OcrLine, b: OcrLine) -> bool:
    """Lines share a row when their vertical overlap covers at least half
    the shorter line."""
    overlap = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    return overlap >= 0.5 * min(a.height, b.height)


def reading_order(lines: Sequence[OcrLine]) -> list[OcrLine]:
    """Rows top-to-bottom, lines within a row left-to-right.

    Pieces of one text row split by the detector (a gap, a logo between
    them) land in the same row and join left-to-right; genuinely stacked
    rows (two-row text) stay top-to-bottom.
    """
    rows: list[list[OcrLine]] = []
    for ln in sorted(lines, key=lambda x: x.center[1]):
        for row in rows:
            if any(_same_row(ln, other) for other in row):
                row.append(ln)
                break
        else:
            rows.append([ln])
    rows.sort(key=lambda r: sum(x.center[1] for x in r) / len(r))
    return [ln for row in rows for ln in sorted(row, key=lambda x: x.box[0])]


def _in_border(line: OcrLine, margin: float) -> bool:
    if margin <= 0.0:
        return False
    cx, cy = line.center
    return cx < margin or cx > 1.0 - margin or cy < margin or cy > 1.0 - margin


def _strip_stopwords(text: str, cfg: DominantTextConfig) -> str:
    """Normalize ``text`` minus stopwords.

    A whole line matching a stopword is dropped (this is how a multi-word
    stopword like ``NEW YORK`` matches); otherwise single words matching a
    stopword are removed from the line.
    """
    whole = cfg.normalizer.normalize(text)
    if not cfg.stopwords:
        return whole
    if whole in cfg.stopwords:
        return ''
    kept = [w for w in text.split() if cfg.normalizer.normalize(w) not in cfg.stopwords]
    return cfg.normalizer.normalize(' '.join(kept))


def read_dominant_text(lines: Iterable[OcrLine], cfg: DominantTextConfig) -> DominantTextReading:
    """Pick the dominant text from ``lines`` (see module docstring)."""
    valid = _valid(lines)
    raw = ' '.join(ln.text.strip() for ln in reading_order(valid))
    if not valid:
        return DominantTextReading(None, raw, None, None, (), 'no_lines')

    inner = [ln for ln in valid if not _in_border(ln, cfg.border_margin)]
    if not inner:
        return DominantTextReading(None, raw, None, None, (), 'all_border')

    # Normalize before measuring height so a line that is all punctuation
    # or a stopword (a header word printed as large as the main text)
    # never becomes the reference height.
    pieces = [(ln, _strip_stopwords(ln.text, cfg)) for ln in inner]
    pieces = [(ln, norm) for ln, norm in pieces if norm]
    if not pieces:
        return DominantTextReading(None, raw, None, None, (), 'no_text_after_normalize')

    tallest = max(ln.height for ln, _ in pieces)
    floor = cfg.min_height_ratio * tallest
    kept_pairs = [(ln, norm) for ln, norm in pieces if ln.height >= floor]
    ordered = reading_order([ln for ln, _ in kept_pairs])
    norm_of = {id(ln): norm for ln, norm in kept_pairs}
    text = cfg.join.join(norm_of[id(ln)] for ln in ordered)

    scores = [ln.score for ln in ordered]
    conf = min(scores)
    mean = sum(scores) / len(scores)
    kept = tuple(ordered)
    n = len(text.replace(' ', ''))
    if n < max(cfg.len_min, 1):
        return DominantTextReading(None, raw, conf, mean, kept, 'too_short')
    if cfg.len_max > 0 and n > cfg.len_max:
        return DominantTextReading(None, raw, conf, mean, kept, 'too_long')
    if conf < cfg.min_confidence:
        return DominantTextReading(None, raw, conf, mean, kept, 'low_confidence')
    return DominantTextReading(text, raw, conf, mean, kept, 'ok')


def ocr_reader(profile: DetectionProfile) -> Reader:
    """The reader of an OCR reading: the model and version that read the text, the line reader
    when the profile picks it and the recogniser the pipeline ran otherwise."""
    if profile.text_recognizer == 'line_reader':
        return Reader(profile.text_line_reader_model, profile.text_line_reader_version)
    return Reader(profile.ocr_rec_model, profile.ocr_rec_version)


def pair_readers(profile: DetectionProfile) -> tuple[Reader, Reader]:
    """The two readers of a ``pair`` profile: ``(line reader, PP-OCR recogniser)``."""
    return (
        Reader(profile.text_line_reader_model, profile.text_line_reader_version),
        Reader(profile.ocr_rec_model, profile.ocr_rec_version),
    )


__all__ = [
    'TEXT_BOX_ATTRS',
    'DominantTextConfig',
    'DominantTextReading',
    'OcrLine',
    'active_confusables',
    'ocr_needed',
    'ocr_reader',
    'pair_readers',
    'read_dominant_text',
    'reading_order',
]
