"""OCR reader: the frame engine's ``ocr`` branch over a stored picture, and text-driven regions."""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services import engine_inference
from src.services.detection.region_text import OcrLine
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from src.config import DetectionProfile
    from src.domain.frame_engine_line_reader import LineReaderSpec

logger = logging.getLogger(__name__)


# =============================================================================
# PaddleOcrTextRecognizer — text reader / text-driven detection
# =============================================================================


@dataclass
class OcrRegion:
    """One text region detected + recognized by an OCR pipeline model.

    ``profile`` carries the aspect/length/score thresholds this
    region's shape-and-text checks are evaluated against — defaults to
    Required -- no example profile is substituted silently.
    """

    bbox_norm: tuple[float, float, float, float]
    text: str  # canonicalized (uppercase, alphanumeric + space/dash)
    text_raw: str  # exact OCR string (may include unicode / punctuation)
    det_score: float
    rec_score: float
    profile: DetectionProfile

    @property
    def is_region_text_candidate(self) -> bool:
        """Stricter test for text-hint detection promotion.

        The text must sit in the profile's tighter text-hint aspect range,
        read at or above ``text_hint_rec_floor``, match ``text_pattern`` and
        have a length within ``text_hint_len_min..text_hint_len_max``.

        With ``text_hint_require_letters_and_digits`` on, it must also mix
        letters and digits -- for a region whose text always does, this
        rejects lettering-only or number-only text elsewhere on the item
        (and, as accepted false negatives, a region text that happens to be
        all letters or all digits). Off by default.
        """
        x1, y1, x2, y2 = self.bbox_norm
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if h <= 0.0 or w <= 0.0:
            return False
        ar = w / h
        p = self.profile
        if not (p.text_hint_aspect_min <= ar <= p.text_hint_aspect_max):
            return False
        if self.rec_score < p.text_hint_rec_floor:
            return False
        pattern = re.compile(p.text_pattern)
        if not pattern.fullmatch(self.text):
            return False
        compact = self.text.replace(' ', '').replace('-', '')
        if not (p.text_hint_len_min <= len(compact) <= p.text_hint_len_max):
            return False
        if not p.text_hint_require_letters_and_digits:
            return True
        has_letter = any(c.isalpha() for c in compact)
        has_digit = any(c.isdigit() for c in compact)
        return has_letter and has_digit


def _canonicalize_text(s: str) -> str:
    """Uppercase, strip non-[A-Z0-9 -], collapse runs of whitespace.

    Drops punctuation so a single canonical form can be compared across
    OCR engines, but preserves the raw string in ``OcrRegion.text_raw``
    for debugging non-ASCII text.
    """
    up = s.upper()
    kept = [c if (c.isalnum() or c in ' -') else ' ' for c in up]
    return ' '.join(''.join(kept).split())


# The detector's resize, as the engine's ``OcrSpec`` states it (``det_limit``, ``det_side``): an item
# crop's long side is capped at ``OCR_ITEM_SIDE``; a region cut is raised until its shorter side is
# the profile's ``text_crop_min_height`` (never shrunk). Both end at ``OCR_DET_MAX_SIDE`` and a
# multiple of 32. The engine's own floor for a detector side is 32.
OCR_ITEM_SIDE = 640
OCR_DET_MAX_SIDE = 960
_ENGINE_MIN_SIDE = 32


class OcrUnavailableError(Exception):
    """The engine could not give a read now (down, busy, or its text branch failed): a retry later
    can succeed. Distinct from a picture with no text, which is an empty list."""


def _plan(
    *, limit: str, side: int, recogniser: str, line_reader: LineReaderSpec | None = None
) -> wire.EnginePlan:
    spec = dataclasses.replace(
        engine_inference.ocr_spec(),
        recogniser=recogniser,
        line_reader=line_reader,
        det_limit=limit,
        det_side=max(_ENGINE_MIN_SIDE, side),
        det_max_side=OCR_DET_MAX_SIDE,
    )
    return dataclasses.replace(engine_inference.engine_plan(['ocr']), ocr=spec)


def _lines_of(eng: engine_inference.Engine) -> list[OcrLine]:
    """The engine's text lines as :class:`OcrLine` (box normalized to the picture, in ``[0, 1]``).

    Empty text, a degenerate box and a recogniser failure sentinel (a negative score) are dropped.
    """
    result = engine_inference.ocr_result(
        eng, filter_by_score=False, min_det_score=0.0, min_rec_score=0.0
    )
    char_min = np.asarray(eng.outputs[engine_out.OCR_CHAR_MIN], np.float32).reshape(-1)
    lines: list[OcrLine] = []
    degenerate = 0
    for i, text in enumerate(result['texts']):
        rec_score = float(result['rec_scores'][i])
        if not text.strip() or rec_score < 0.0:
            continue
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in result['boxes_normalized'][i])
        if x2 <= x1 or y2 <= y1:
            degenerate += 1
            continue
        lines.append(
            OcrLine(
                text=text,
                box=(x1, y1, x2, y2),
                score=rec_score,
                det_score=float(result['det_scores'][i]),
                char_min=float(char_min[i]),
            )
        )
    if degenerate and not lines:
        logger.warning(
            'ocr: all %d lines of the engine answer have a degenerate box and were dropped',
            degenerate,
        )
    return lines


async def _read(picture: bytes, plan: wire.EnginePlan) -> list[OcrLine]:
    """The lines the engine reads in ``picture`` (its stored bytes, passed on as they are)."""
    from src.core.exceptions import EngineUnavailableError  # src.core imports this package

    try:
        eng = await engine_inference.run(picture, plan)
        return _lines_of(eng)
    except engine_inference.ImageRejectedError:
        return []
    except (EngineUnavailableError, UpstreamError) as exc:
        raise OcrUnavailableError(str(exc)) from exc


class PaddleOcrTextRecognizer:
    """OCR through the frame engine's ``ocr`` branch (the one the core ``/ocr`` route runs).

    Used for two distinct jobs:

    * **Region-text reader** (``read_region_text``): given an already-
      cropped region file, return the concatenated recognized text and
      confidence. Backstop / cross-check for the VLM's verify-and-read.
    * **Text-driven detector** (``detect_regions``): given a full item
      crop, return every text region with a plausible region-shaped
      string. Powers the text-hint path -- when the primary + secondary
      detectors all miss but the VLM said the region is visible, the
      OCR pipeline finds it by looking for text.

    Each picture is one engine call carrying the file's bytes; nothing here decodes or resizes it.
    """

    def __init__(
        self,
        profile: DetectionProfile,
        *,
        rec_score_floor: float = 0.5,
        det_score_floor: float = 0.5,
    ) -> None:
        self.profile = profile
        self.rec_score_floor = rec_score_floor
        self.det_score_floor = det_score_floor

    async def read_lines(self, crop_jpeg: bytes) -> list[OcrLine]:
        """Every line the engine detected + recognized on an item crop, unfiltered.

        Boxes are axis-aligned and normalized to the crop; ``text`` is the
        recognizer's exact string. An undecodable crop yields ``[]``; an
        engine that cannot read raises :class:`OcrUnavailableError` (callers
        decide whether a failed read is "no text" or "retry later").
        """
        plan = _plan(limit='max', side=OCR_ITEM_SIDE, recogniser=self.profile.ocr_rec_model)
        return await _read(crop_jpeg, plan)

    async def read_region_lines(self, region_jpeg: bytes, *, min_height: int) -> list[OcrLine]:
        """Like :meth:`read_lines`, for a small region cut.

        Region cuts are often a few dozen pixels tall. Stretched straight
        to a fixed detector size the text blurs past what the text
        detector finds, so the engine raises the cut's shorter side to
        ``min_height`` pixels (never shrinks it). Boxes come back normalized to the cut. A profile
        whose ``text_recognizer`` is ``line_reader`` reads the whole cut as one line with its
        ``text_line_reader_model`` instead (one box: the cut; no line when the model reads nothing).
        """
        plan = _plan(
            limit='min',
            side=min_height,
            recogniser=self.profile.ocr_rec_model,
            line_reader=self._line_reader(),
        )
        return await _read(region_jpeg, plan)

    def _line_reader(self) -> LineReaderSpec | None:
        """The line reader the profile picks for a region cut (``None``: the detector and recogniser)."""
        if self.profile.text_recognizer != 'line_reader':
            return None
        if not self.profile.text_line_reader_model:
            raise ValueError('text_recognizer is line_reader but text_line_reader_model is empty')
        return engine_inference.line_reader_spec(self.profile.text_line_reader_model)

    def regions_from_lines(self, lines: list[OcrLine]) -> list[OcrRegion]:
        """Apply this recognizer's score floors + canonicalization to raw
        lines (what :meth:`detect_regions` returns for the same crop)."""
        regions: list[OcrRegion] = []
        for ln in lines:
            canon = _canonicalize_text(ln.text)
            if not canon:
                continue
            if ln.det_score < self.det_score_floor or ln.score < self.rec_score_floor:
                continue
            regions.append(
                OcrRegion(
                    bbox_norm=ln.box,
                    text=canon,
                    text_raw=ln.text,
                    det_score=ln.det_score,
                    rec_score=ln.score,
                    profile=self.profile,
                )
            )
        return regions

    async def detect_regions(self, crop_jpeg: bytes) -> list[OcrRegion]:
        """Return every text region in the crop, region-shaped or not.

        Callers filter for region-shape and region-text regex; this
        just runs the engine and parses the response.
        """
        try:
            lines = await self.read_lines(crop_jpeg)
        except OcrUnavailableError:
            logger.exception('ocr_infer_failed')
            return []
        return self.regions_from_lines(lines)

    async def read_region_text(self, region_jpeg: bytes) -> tuple[str, float] | None:
        """Concatenate every recognized line on an already-cropped region.

        Returns ``(canonical_text, mean_rec_score)`` or ``None`` when
        the pipeline produced nothing usable. Text can span multiple
        lines (e.g. a motorcycle "MOTO" + number, an EU province +
        main); we join with a single space in reading order from the
        pipeline.
        """
        regions = await self.detect_regions(region_jpeg)
        if not regions:
            return None
        # Sort top-to-bottom, left-to-right by bbox center.
        regions.sort(key=lambda r: (r.bbox_norm[1] + r.bbox_norm[3], r.bbox_norm[0]))
        text = ' '.join(r.text for r in regions if r.text).strip()
        if not text:
            return None
        avg_rec = sum(r.rec_score for r in regions) / len(regions)
        return text, avg_rec

    def pick_best_text_region(self, regions: list[OcrRegion]) -> OcrRegion | None:
        """Pick a region good enough to promote as a text-hint candidate.

        Uses ``OcrRegion.is_region_text_candidate`` (tighter than the
        general sanity gate): tightened aspect range, length window, OCR
        confidence floor and, when the profile asks for it, a
        letters-and-digits mix. Drops unrelated text elsewhere on the item
        that would otherwise sneak through the loose region-text regex.
        The text-hint path also only fires for crops the VLM already said
        contain the region of interest, so the filter need only reject
        obvious-non-region text — borderline cases route to the VLM
        verify anyway, which is the final gate.

        Returns the largest qualifying region, with rec_score as the
        tie-break (higher-confidence read wins when two regions are
        similar in area).
        """
        region_like = [r for r in regions if r.is_region_text_candidate]
        if not region_like:
            return None

        def _key(r: OcrRegion) -> tuple[float, float]:
            x1, y1, x2, y2 = r.bbox_norm
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            return (area, r.rec_score)

        return max(region_like, key=_key)
