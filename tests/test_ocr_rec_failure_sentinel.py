"""The ``ocr_pipeline`` BLS (``models/ocr_pipeline/1/model.py``) emits
``-1.0`` in its ``rec_scores`` output tensor for a text crop whose
recognition inference itself failed -- distinguishable from a real CTC
confidence, always in ``[0, 1]``. That sentinel must never leave
``triton_ocr.infer_ocr`` (or the curation cascade's independent BLS
parse in ``cascade_detect.py``): every served field gets ``null`` plus an
explicit failure reason instead.

Traced consumers (see the class-id-followups branch notes / PR description
for the full map): ``triton_ocr.infer_ocr``
-> ``/ocr/predict`` (``TextRegion.rec_score``/``rec_error``), ``/analyze``
(``OcrResult.rec_scores``/``rec_errors``), and OpenSearch's ``rec_score``
write path. The curation ``item_text_lines[].confidence`` /
``region_text_confidence`` wire fields are fed by an independent parse in
``cascade_detect.py`` that already drops a sentinel line (its text is
always ``''`` on failure) -- pinned here too as a defense-in-depth guard.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest


# =============================================================================
# 1. triton_ocr.infer_ocr -- the earliest chokepoint
# =============================================================================


class _FakeResponse:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._arrays = arrays

    def as_numpy(self, name: str) -> np.ndarray:
        return self._arrays[name]


def _fake_ocr_response(rec_scores: list[float]) -> _FakeResponse:
    n = len(rec_scores)
    return _FakeResponse(
        {
            'num_texts': np.array([n], dtype=np.int32),
            'text_boxes': np.zeros((n, 8), dtype=np.float32),
            'text_boxes_normalized': np.zeros((n, 4), dtype=np.float32),
            'texts': np.array([f't{i}'.encode() for i in range(n)], dtype=object),
            'text_scores': np.array([0.9] * n, dtype=np.float32),
            'rec_scores': np.array(rec_scores, dtype=np.float32),
            'rec_char_min': np.array(rec_scores, dtype=np.float32),
        }
    )


def _infer_ocr(image_bytes: bytes, rec_scores: list[float]) -> dict[str, Any]:
    from src.clients import triton_ocr

    response = _fake_ocr_response(rec_scores)
    return triton_ocr.infer_ocr(lambda *_a, **_k: response, image_bytes, lambda _name: 'UINT8')


def test_infer_ocr_replaces_negative_sentinel_with_none_and_reason() -> None:
    import cv2

    image_bytes = cv2.imencode('.jpg', np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()

    result = _infer_ocr(image_bytes, [0.9, -1.0, 0.5])

    assert result['rec_scores'][0] == pytest.approx(0.9, abs=1e-5)
    assert result['rec_scores'][1] is None
    assert result['rec_scores'][2] == pytest.approx(0.5, abs=1e-5)
    assert result['rec_errors'] == [None, 'recognition_failed', None]
    # The sentinel value itself must not survive anywhere in the output.
    assert -1.0 not in [s for s in result['rec_scores'] if s is not None]


def test_infer_ocr_all_success_has_no_errors() -> None:
    import cv2

    image_bytes = cv2.imencode('.jpg', np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()

    result = _infer_ocr(image_bytes, [0.9, 0.95])

    assert result['rec_scores'][0] == pytest.approx(0.9, abs=1e-5)
    assert result['rec_scores'][1] == pytest.approx(0.95, abs=1e-5)
    assert result['rec_errors'] == [None, None]


# =============================================================================
# 2. The cascade parse -- filtering never lets None through as a
#    fake low score, even under a caller-supplied negative threshold.
# =============================================================================


def test_cascade_parse_drops_sentinel_line_even_with_nonempty_text() -> None:
    """Defense in depth: a sentinel line is dropped by the empty-text check
    in practice (the BLS always pairs -1.0 with ''), but this pins the
    explicit `rec_score < 0` guard for a future BLS build that might not."""
    from src.services.detection.cascade_detect.ocr_recognizer import _parse_ocr_pipeline_result

    class _FakeResult:
        def as_numpy(self, name: str) -> np.ndarray:
            arrays = {
                'num_texts': np.array([2], dtype=np.int32),
                'text_boxes_normalized': np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.float32),
                'texts': np.array([b'good', b'oops'], dtype=object),
                'text_scores': np.array([0.9, 0.9], dtype=np.float32),
                'rec_scores': np.array([0.9, -1.0], dtype=np.float32),
                'rec_char_min': np.array([0.4, -1.0], dtype=np.float32),
            }
            return arrays[name]

    lines = _parse_ocr_pipeline_result(_FakeResult())

    assert [ln.text for ln in lines] == ['good']
    assert all(ln.score >= 0.0 for ln in lines)


def test_infer_ocr_returns_char_min_with_none_for_failed_lines() -> None:
    import cv2

    image_bytes = cv2.imencode('.jpg', np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()

    result = _infer_ocr(image_bytes, [0.9, -1.0])

    assert result['rec_char_min'] == [pytest.approx(0.9), None]
