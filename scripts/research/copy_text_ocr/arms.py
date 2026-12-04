"""The arm table (plan 5.3) as data, and the PaddleOCR pipeline built from one arm.

An arm is a base plus changes. ``A`` is today's product: PP-OCRv6 small det and rec, ``min`` 736 with a long-side
cap of 1920, thresholds 0.2 / 0.45 / 1.4, no text-line orientation, at most 128 lines per photo. ``--base`` names
the arm a derived arm is applied on (the plan's "best of A/B"). Documentation read: the PaddleOCR 3.x OCR pipeline
page (parameter names), PaddleX ``DetResizeForTest`` (``limit_type`` ``min``/``max``/``resize_long``: ``max`` only
shrinks, so "long side to N" is ``resize_long``).
"""

from __future__ import annotations

import time
from typing import Any


PRODUCT: dict[str, Any] = {
    'det': 'PP-OCRv6_small_det',
    'rec': 'PP-OCRv6_small_rec',
    'limit_type': 'min',
    'side': 736,
    'max_side': 1920,
    'thresh': 0.2,
    'box_thresh': 0.45,
    'unclip': 1.4,
    'ori': False,
    'cap': 128,
    'max_candidates': 3000,
}
MEDIUM_DET = 'PP-OCRv6_medium_det'
MEDIUM_REC = 'PP-OCRv6_medium_rec'

# changes on top of the base arm
ARMS: dict[str, dict[str, Any]] = {
    'A': {},
    'B': {'det': MEDIUM_DET, 'rec': MEDIUM_REC},
    'B-d': {'det': MEDIUM_DET},
    'B-r': {'rec': MEDIUM_REC},
    'B5': {'det': 'PP-OCRv5_server_det', 'rec': 'PP-OCRv5_server_rec'},
    'C': {'ori': True},
    'D1024': {'limit_type': 'min', 'side': 1024},
    'D1280': {'limit_type': 'min', 'side': 1280},
    'Dlong1920': {'limit_type': 'resize_long', 'side': 1920},
    'Dlong2560': {'limit_type': 'resize_long', 'side': 2560, 'max_side': 2560},
    'Dt-pipeline': {'thresh': 0.3, 'box_thresh': 0.6, 'unclip': 1.5},
    'Dt-lowbox': {'thresh': 0.2, 'box_thresh': 0.3, 'unclip': 1.4},
    'F': {'cap': 512},
    # not a plan arm: the best size and the higher cap together, to see what stacking the near-misses gives
    'Dstack': {'limit_type': 'resize_long', 'side': 1920, 'cap': 512},
}


def resolve(
    name: str, base: str | None = None, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The full parameter set of an arm: product, then the base arm's changes, then the arm's, then ``extra``."""
    params = dict(PRODUCT)
    if base:
        params.update(ARMS[base])
    params.update(ARMS[name])
    params.update(extra or {})
    return params


class Probe:
    """Wraps one model of the PaddleX pipeline: times each call and, for the detector, applies the line cap.

    The pipeline drops the detector scores and hands every box to the recogniser, while the product keeps the
    ``cap`` best boxes (``settle``) and reads only those. The wrapper does the same before the pipeline sorts
    the boxes: it keeps the highest ``dt_scores``, in the detector's order, and counts the rest as overflow.
    """

    def __init__(self, model: Any, stage: str, cap: int | None = None) -> None:
        self.model = model
        self.stage = stage
        self.cap = cap
        self.seconds = 0.0
        self.overflow = 0
        self.scores: dict[bytes, float] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> list[Any]:
        import numpy as np

        start = time.perf_counter()
        out = list(self.model(*args, **kwargs))
        if self.cap is not None:
            for item in out:
                polys, scores = list(item['dt_polys']), [float(s) for s in item['dt_scores']]
                if len(polys) > self.cap:
                    self.overflow += len(polys) - self.cap
                    keep = sorted(sorted(range(len(polys)), key=lambda i: -scores[i])[: self.cap])
                    polys, scores = [polys[i] for i in keep], [scores[i] for i in keep]
                    item['dt_polys'], item['dt_scores'] = polys, scores
                for poly, score in zip(polys, scores, strict=True):
                    self.scores[np.asarray(poly, dtype=np.int32).tobytes()] = score
        self.seconds += time.perf_counter() - start
        return out

    def reset(self) -> None:
        self.seconds = 0.0
        self.overflow = 0
        self.scores = {}


def build_pipeline(params: dict[str, Any], device: str = 'gpu:0') -> Any:
    """The official PaddleOCR pipeline for the arm, with the product's thresholds and no doc preprocessing.

    ``ocr.probes`` holds the stage wrappers (``det``, ``ori`` when used, ``rec``).
    """
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        text_detection_model_name=params['det'],
        text_recognition_model_name=params['rec'],
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=params['ori'],
        text_det_limit_side_len=params['side'],
        text_det_limit_type=params['limit_type'],
        text_det_thresh=params['thresh'],
        text_det_box_thresh=params['box_thresh'],
        text_det_unclip_ratio=params['unclip'],
        text_rec_score_thresh=0.0,
        device=device,
    )
    inner = (
        ocr.paddlex_pipeline._pipeline
    )  # the single-device pipeline behind PaddleX's parallel wrapper
    inner.text_det_max_side_limit = params['max_side']
    inner.text_det_model.post_op.max_candidates = params['max_candidates']
    probes = {
        'det': Probe(inner.text_det_model, 'det', cap=params['cap']),
        'rec': Probe(inner.text_rec_model, 'rec'),
    }
    inner.text_det_model, inner.text_rec_model = probes['det'], probes['rec']
    if params['ori']:
        probes['ori'] = Probe(inner.textline_orientation_model, 'ori')
        inner.textline_orientation_model = probes['ori']
    ocr.probes = probes
    return ocr
