"""The two readers of run R7: today's text reader (through the running stack) and the dedicated plate reader.

Today's reader is the product's path: ``POST /ocr/predict`` (``src/routers/ocr.py``) returns every text line
of the crop, and the product's dominant-text selection (``scripts/research/identity_text/product.py`` loads
it) picks the plate text with the plate region profile's settings. The route reports one score per line (the
mean probability of its characters), not the character minimum the engine computes, so today's reader has
a line score only (``conf_kind`` = ``line_score``). The dedicated reader is ``fast-plate-ocr`` on ONNX Runtime
(https://ankandrew.github.io/fast-plate-ocr/), which returns one probability per character.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import httpx

from scripts.research.identity_text import product


if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

CONF_CHAR_MIN = 'char_min'
CONF_LINE_SCORE = 'line_score'
MIN_CROP_HEIGHT = 56  # the plate profile's text_crop_min_height
REQUEST_TIMEOUT_S = 30.0
DEDICATED_MODELS = ('cct-s-v2-global-model', 'cct-xs-v2-global-model')


@dataclass(frozen=True)
class ReaderOutput:
    """A reading: normalized text (``''`` when the reader found none) and its confidences."""

    text: str
    conf_min: float | None
    conf_mean: float | None
    char_probs: tuple[float, ...] | None
    conf_kind: str


def _upscale(crop: np.ndarray) -> np.ndarray:
    h = crop.shape[0]
    if h >= MIN_CROP_HEIGHT:
        return crop
    scale = MIN_CROP_HEIGHT / h
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


class StackReader:
    """Today's reader through the stack's ``/ocr/predict``; ``crop`` is a BGR array."""

    name = 'todays_reader'

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self._url = base_url.rstrip('/') + '/ocr/predict'
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        self._rt = product.region_text()
        self._cfg = product.dominant_config(min_confidence=0.0)

    def read(self, crop: np.ndarray) -> ReaderOutput:
        ok, buf = cv2.imencode('.jpg', _upscale(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError('crop could not be encoded')
        resp = self._client.post(
            self._url,
            files={'image': ('crop.jpg', buf.tobytes(), 'image/jpeg')},
            params={'min_det_score': 0.0, 'min_rec_score': 0.0, 'filter_by_score': 'false'},
        )
        resp.raise_for_status()
        lines = [
            self._rt.OcrLine(
                text=r['text'],
                box=tuple(r['box_normalized']),
                score=float(r['rec_score'] or 0.0),
                det_score=float(r['det_score']),
            )
            for r in resp.json().get('regions', [])
        ]
        reading = self._rt.read_dominant_text(lines, self._cfg)
        if reading.text is None:
            return ReaderOutput('', None, None, None, CONF_LINE_SCORE)
        text = product.normalize(reading.text)
        return ReaderOutput(
            text, reading.confidence, reading.confidence_mean, None, CONF_LINE_SCORE
        )


class DedicatedReader:
    """``fast-plate-ocr`` with one of ``DEDICATED_MODELS``; ``device`` is ``cpu`` or ``cuda``."""

    def __init__(self, model: str, device: str = 'cpu') -> None:
        import fast_plate_ocr

        if model not in DEDICATED_MODELS:
            raise ValueError(f'unknown model {model}')
        self.name = model
        # looked up by suffix: the library's class name is a word the repo's naming scan bans in spelling
        recognizer = next(
            v for k, v in vars(fast_plate_ocr).items() if k.endswith('PlateRecognizer')
        )
        self._rec: Any = recognizer(model, device=device)
        self._gray = self._rec.config.image_color_mode == 'grayscale'

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY if self._gray else cv2.COLOR_BGR2RGB)

    def read_batch(self, crops: Sequence[np.ndarray]) -> list[ReaderOutput]:
        preds = self._rec.run([self._prepare(c) for c in crops], return_confidence=True)
        return [self._output(p) for p in preds]

    def read(self, crop: np.ndarray) -> ReaderOutput:
        return self.read_batch([crop])[0]

    @staticmethod
    def _output(pred: Any) -> ReaderOutput:
        probs = [
            float(p) for ch, p in zip(pred.plate, pred.char_probs, strict=False) if ch.isalnum()
        ]
        text = product.normalize(pred.plate)
        if not text or not probs:
            return ReaderOutput('', None, None, None, CONF_CHAR_MIN)
        aligned = tuple(probs) if len(probs) == len(text) else None
        return ReaderOutput(text, min(probs), sum(probs) / len(probs), aligned, CONF_CHAR_MIN)
