"""``PaddleOcrTextRecognizer``: the engine's ``ocr`` branch reader and the text-hint rules."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.domain import frame_engine_outputs as engine_out
from tests._engine_fake import HEIGHT, WIDTH, FakeEngine, install


# =============================================================================
# PaddleOcrTextRecognizer (the engine's ocr branch)
# =============================================================================


PICTURE = b'a stored region file'


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return install(monkeypatch)


def _say(
    engine: FakeEngine,
    *,
    boxes: list[list[float]],
    texts: list[str],
    det_scores: list[float],
    rec_scores: list[float],
) -> None:
    """The engine's ``ocr`` outputs for lines at ``boxes`` (normalized to the picture)."""
    quads = [
        [
            x1 * WIDTH,
            y1 * HEIGHT,
            x2 * WIDTH,
            y1 * HEIGHT,
            x2 * WIDTH,
            y2 * HEIGHT,
            x1 * WIDTH,
            y2 * HEIGHT,
        ]
        for x1, y1, x2, y2 in boxes
    ]
    engine.outputs = {
        engine_out.OCR_QUADS: np.asarray(quads, np.float32).reshape(-1, 8),
        engine_out.OCR_TEXTS: np.array([t.encode() for t in texts], dtype=object),
        engine_out.OCR_SCORES: np.asarray(rec_scores, np.float32),
        engine_out.OCR_CHAR_MIN: np.asarray(rec_scores, np.float32) - 0.1,
        engine_out.OCR_DET_SCORES: np.asarray(det_scores, np.float32),
        engine_out.OCR_OVERFLOW: np.zeros(1, np.int32),
    }


LETTERS_AND_DIGITS_PROFILE = dataclasses.replace(
    NEUTRAL_REGION_PROFILE, text_hint_require_letters_and_digits=True
)


def _text_region(text: str, profile: Any) -> Any:
    from src.services.detection.cascade_detect.ocr_recognizer import OcrRegion

    return OcrRegion(
        bbox_norm=(0.10, 0.40, 0.45, 0.50),
        text=text,
        text_raw=text,
        det_score=0.95,
        rec_score=0.95,
        profile=profile,
    )


class TestTextHintLettersAndDigitsRule:
    @pytest.mark.parametrize('text', ['1234567', 'ABCDEF', 'AB12CD'])
    def test_off_by_default(self, text: str) -> None:
        assert NEUTRAL_REGION_PROFILE.text_hint_require_letters_and_digits is False
        assert _text_region(text, NEUTRAL_REGION_PROFILE).is_region_text_candidate

    @pytest.mark.parametrize(
        ('text', 'expected'), [('1234567', False), ('ABCDEF', False), ('AB12CD', True)]
    )
    def test_applies_when_enabled(self, text: str, expected: bool) -> None:
        assert _text_region(text, LETTERS_AND_DIGITS_PROFILE).is_region_text_candidate is expected


class TestRecogniserOfTheProfile:
    @pytest.mark.asyncio
    async def test_the_engine_gets_the_recogniser_the_profile_names(
        self, engine: FakeEngine
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(engine, boxes=[], texts=[], det_scores=[], rec_scores=[])
        profile = dataclasses.replace(NEUTRAL_REGION_PROFILE, ocr_rec_model='another_recogniser')
        await PaddleOcrTextRecognizer(profile).read_lines(PICTURE)
        await PaddleOcrTextRecognizer(profile).read_region_lines(PICTURE, min_height=56)
        sent = [plan.ocr.recogniser for _, plan, _ in engine.calls if plan.ocr is not None]
        assert sent == ['another_recogniser', 'another_recogniser']

    def test_the_default_profile_names_the_engines_own_recogniser(self) -> None:
        from src.config import DetectionProfile
        from src.services import engine_inference

        (field,) = (f for f in dataclasses.fields(DetectionProfile) if f.name == 'ocr_rec_model')
        assert field.default == engine_inference.OCR_RECOGNISER


class TestPaddleOcrTextRecognizer:
    @pytest.mark.asyncio
    async def test_canonicalizes_and_filters(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[
                [0.10, 0.40, 0.50, 0.50],  # plate-shaped, plate text
                [0.05, 0.05, 0.95, 0.10],  # bumper sticker, plate-shaped, junk
                [0.20, 0.60, 0.22, 0.62],  # tiny, non-plate-shape
            ],
            texts=['Abc-1234', 'COOLBUMPER!!!', '??'],
            det_scores=[0.90, 0.85, 0.70],
            rec_scores=[0.95, 0.80, 0.60],
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        # Third entry's '??' canonicalizes to an empty string (no
        # alphanumerics survive the filter), so it's dropped — left
        # with the plate row and the bumper sticker.
        assert len(regions) == 2
        # Canonicalization: uppercased, single-spaced, kept dash.
        assert regions[0].text == 'ABC-1234'
        # text_raw preserves the exact pipeline string.
        assert regions[0].text_raw == 'Abc-1234'

    @pytest.mark.asyncio
    async def test_pick_best_plate_region(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[
                [0.10, 0.40, 0.30, 0.50],  # plate-shaped, small
                [0.10, 0.40, 0.50, 0.50],  # plate-shaped, larger
            ],
            texts=['XY-12', 'ABC-1234'],
            det_scores=[0.90, 0.90],
            rec_scores=[0.99, 0.80],
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        pick = rec.pick_best_text_region(regions)
        # Larger plate-shaped region wins despite lower rec_score.
        assert pick is not None
        assert pick.text == 'ABC-1234'

    @pytest.mark.asyncio
    async def test_rejects_letters_only_text(self, engine: FakeEngine) -> None:
        """With the letters+digits rule on, lettering-only text must not promote."""
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[
                [0.10, 0.40, 0.50, 0.50],  # plate-shaped, all-letters
                [0.10, 0.55, 0.50, 0.65],  # plate-shaped, all-letters
                [0.10, 0.70, 0.45, 0.78],  # plate-shaped, all-letters
            ],
            texts=['FORD', 'DEALER', 'TURBO'],
            det_scores=[0.95, 0.95, 0.95],
            rec_scores=[0.98, 0.95, 0.92],
        )
        rec = PaddleOcrTextRecognizer(LETTERS_AND_DIGITS_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        # Loose plate-shape filter accepts them, but the stricter
        # is_region_text_candidate rejects all three because they lack digits.
        assert all(not r.is_region_text_candidate for r in regions)
        assert rec.pick_best_text_region(regions) is None

    @pytest.mark.asyncio
    async def test_rejects_low_rec_score(self, engine: FakeEngine) -> None:
        """Even a perfect-looking plate text below the rec-score floor is rejected."""
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[[0.10, 0.40, 0.50, 0.50]],
            texts=['ABC1234'],
            det_scores=[0.95],
            rec_scores=[0.55],  # below profile.text_hint_rec_floor=0.70
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        assert len(regions) == 1
        assert not regions[0].is_region_text_candidate
        assert rec.pick_best_text_region(regions) is None

    @pytest.mark.asyncio
    async def test_accepts_vanity_plate(self, engine: FakeEngine) -> None:
        """Vanity plates with letter+digit mix promote (e.g. 'LUV2DRV')."""
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[[0.10, 0.40, 0.45, 0.50]],  # ar=3.5
            texts=['LUV2DRV'],
            det_scores=[0.92],
            rec_scores=[0.88],
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        assert regions[0].is_region_text_candidate
        assert rec.pick_best_text_region(regions) is regions[0]

    @pytest.mark.asyncio
    async def test_rejects_non_plate_shaped_region(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            # Aspect 1.0 — square, not plate-shaped.
            boxes=[[0.10, 0.40, 0.30, 0.60]],
            texts=['ABC-1234'],
            det_scores=[0.95],
            rec_scores=[0.95],
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        regions = await rec.detect_regions(PICTURE)
        assert len(regions) == 1
        assert rec.pick_best_text_region(regions) is None

    @pytest.mark.asyncio
    async def test_read_plate_region_joins_lines(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[
                [0.10, 0.40, 0.80, 0.55],  # bottom line
                [0.10, 0.10, 0.80, 0.30],  # top line
            ],
            texts=['1234', 'MOTO'],
            det_scores=[0.95, 0.95],
            rec_scores=[0.95, 0.90],
        )
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        result = await rec.read_region_text(PICTURE)
        assert result is not None
        text, conf = result
        # Top-then-bottom reading order: MOTO before 1234.
        assert text == 'MOTO 1234'
        assert conf == pytest.approx(0.925, abs=1e-3)

    @pytest.mark.asyncio
    async def test_an_engine_that_cannot_answer_is_no_regions(self, engine: FakeEngine) -> None:
        from src.clients import frame_engine
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        engine.error = frame_engine.EngineCallError('engine down', overloaded=False)
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        assert await rec.detect_regions(PICTURE) == []

    @pytest.mark.asyncio
    async def test_a_bug_in_the_read_path_is_not_an_empty_read(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        engine.error = KeyError('bug')
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        with pytest.raises(KeyError):
            await rec.detect_regions(PICTURE)

    @pytest.mark.asyncio
    async def test_a_picture_the_engine_cannot_decode_has_no_lines(
        self, engine: FakeEngine
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        engine.status = 'corrupt'
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        assert await rec.read_lines(PICTURE) == []

    @pytest.mark.asyncio
    async def test_a_failed_text_branch_raises_so_the_caller_can_retry(
        self, engine: FakeEngine
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import (
            OcrUnavailableError,
            PaddleOcrTextRecognizer,
        )

        _say(engine, boxes=[], texts=[], det_scores=[], rec_scores=[])
        engine.branch_states = {'ocr': ('error', 'recogniser')}
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        with pytest.raises(OcrUnavailableError):
            await rec.read_lines(PICTURE)

    @pytest.mark.asyncio
    async def test_lines_carry_char_min_and_drop_the_sentinel_and_empty_text(
        self, engine: FakeEngine
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[[0.1, 0.1, 0.5, 0.3], [0.1, 0.4, 0.5, 0.6], [0.1, 0.7, 0.5, 0.9]],
            texts=['good', 'oops', '  '],
            det_scores=[0.9, 0.9, 0.9],
            rec_scores=[0.8, -1.0, 0.9],
        )
        lines = await PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE).read_lines(PICTURE)
        assert [ln.text for ln in lines] == ['good']
        assert lines[0].char_min == pytest.approx(0.7)
        assert lines[0].box == pytest.approx((0.1, 0.1, 0.5, 0.3))

    @pytest.mark.asyncio
    async def test_a_stub_shaped_answer_keeps_its_lines(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[[0.1, 0.1, 0.9, 0.9]] * 2,
            texts=['STOP', 'caf\u00e9'],
            det_scores=[0.7, 0.7],
            rec_scores=[0.9, 0.9],
        )
        lines = await PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE).read_lines(PICTURE)
        assert [ln.text for ln in lines] == ['STOP', 'caf\u00e9']

    @pytest.mark.asyncio
    async def test_lines_all_dropped_as_degenerate_are_warned_about(
        self, engine: FakeEngine, caplog: pytest.LogCaptureFixture
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(
            engine,
            boxes=[[0.0, 0.0, 0.0, 0.0]] * 2,
            texts=['STOP', 'GO'],
            det_scores=[0.7, 0.7],
            rec_scores=[0.9, 0.9],
        )
        with caplog.at_level('WARNING'):
            lines = await PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE).read_lines(PICTURE)
        assert lines == []
        assert any('2' in r.getMessage() and 'degenerate' in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_the_stored_bytes_go_to_the_engine_as_they_are(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer

        _say(engine, boxes=[], texts=[], det_scores=[], rec_scores=[])
        await PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE).read_lines(PICTURE)
        [(photo, plan, boxes)] = engine.calls
        assert photo == PICTURE
        assert plan.branches == ('ocr',)
        assert boxes is None

    @pytest.mark.asyncio
    async def test_an_item_crop_is_capped_and_a_region_cut_is_raised_by_the_engine(
        self, engine: FakeEngine
    ) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import (
            OCR_DET_MAX_SIDE,
            OCR_ITEM_SIDE,
            PaddleOcrTextRecognizer,
        )

        _say(engine, boxes=[], texts=[], det_scores=[], rec_scores=[])
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        await rec.read_lines(PICTURE)
        await rec.read_region_lines(PICTURE, min_height=56)
        item, region = (c[1].ocr for c in engine.calls)
        assert item is not None
        assert region is not None
        assert (item.det_limit, item.det_side, item.det_max_side) == (
            'max',
            OCR_ITEM_SIDE,
            OCR_DET_MAX_SIDE,
        )
        assert (region.det_limit, region.det_side, region.det_max_side) == (
            'min',
            56,
            OCR_DET_MAX_SIDE,
        )
        assert region.detector == item.detector
        assert region.recogniser == item.recogniser

    @pytest.mark.asyncio
    async def test_a_busy_engine_is_a_retry_not_no_text(self, engine: FakeEngine) -> None:
        from src.services.detection.cascade_detect.ocr_recognizer import (
            OcrUnavailableError,
            PaddleOcrTextRecognizer,
        )

        engine.status = 'gpu_memory'
        rec = PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE)
        with pytest.raises(OcrUnavailableError):
            await rec.read_region_lines(PICTURE, min_height=56)
