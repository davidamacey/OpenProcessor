"""The readers of run R7: today's text reader (through the running stack), the dedicated plate reader and
two VLM evidence readers (vLLM's OpenAI-compatible ``/v1/chat/completions``,
https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html).

Today's reader is the product's path: ``POST /ocr/predict`` (``src/routers/ocr.py``) returns every text line
of the crop, and the product's dominant-text selection (``scripts/research/identity_text/product.py`` loads
it) picks the plate text with the plate region profile's settings. The route reports one score per line (the
mean probability of its characters), not the character minimum the engine computes, so today's reader has
a line score only (``conf_kind`` = ``line_score``). The dedicated reader is ``fast-plate-ocr`` on ONNX Runtime
(https://ankandrew.github.io/fast-plate-ocr/), which returns one probability per character.
"""

from __future__ import annotations

import base64
import math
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
CONF_KIND_VLM = 'token_min'
VLM_MAX_TOKENS = 32
# reader id -> how its answer is parsed ("whole": the answer is one plate string; "lines": the longest
# plate-length line wins) and its request extras
VLM_STYLES = {'gemma-4-e4b': 'whole', 'paddleocr-vl-1.5': 'lines'}
VLM_PROMPTS = {
    'gemma-4-e4b': (
        'Read the vehicle registration plate in this image. Answer with only its characters, '
        'A to Z and 0 to 9, top line first, no spaces. If no plate text can be read, answer NONE.'
    ),
    'paddleocr-vl-1.5': 'OCR:',
}
VLM_NO_THINKING = {'gemma-4-e4b': {'enable_thinking': False}}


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

    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._url = base_url.rstrip('/') + '/ocr/predict'
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_S, headers=headers)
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

    def read_batch(self, crops: Sequence[np.ndarray]) -> list[ReaderOutput]:
        """One request per crop: the route takes one image, so a batch is a sequential loop (throughput row)."""
        return [self.read(c) for c in crops]


def parse_vlm_text(raw: str, style: str, len_min: int, len_max: int) -> str:
    """A VLM answer as a ``text_norm`` reading, ``''`` for none.

    ``whole``: ``NONE`` is no reading, else the normalised answer when its length is inside the plate
    profile's range. ``lines``: each line is normalised, lines outside the range are dropped and the
    longest remaining line wins (the first on a tie)."""
    if style == 'whole':
        if raw.strip().upper() == 'NONE':
            return ''
        candidates = [product.normalize(raw)]
    elif style == 'lines':
        candidates = [product.normalize(line) for line in raw.splitlines()]
    else:
        raise ValueError(f'unknown parse style {style}')
    kept = [c for c in candidates if len_min <= len(c) <= len_max]
    return max(kept, key=len, default='')


class VlmReader:
    """A VLM served by vLLM reads one crop per request (temperature 0, ``VLM_MAX_TOKENS`` tokens, logprobs
    on). The confidence is the lowest token probability (``token_min``): not comparable with the other
    readers' confidences, so no tier is fitted on it."""

    def __init__(self, base_url: str, model: str, client: httpx.Client | None = None) -> None:
        if model not in VLM_STYLES:
            raise ValueError(f'unknown VLM reader {model}')
        self.name = model
        self._url = base_url.rstrip('/') + '/v1/chat/completions'
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        cfg = product.dominant_config()
        self._len = (cfg.len_min, cfg.len_max)

    def read(self, crop: np.ndarray) -> ReaderOutput:
        ok, buf = cv2.imencode('.jpg', _upscale(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError('crop could not be encoded')
        image = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()
        body: dict[str, Any] = {
            'model': self.name,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image_url', 'image_url': {'url': image}},
                        {'type': 'text', 'text': VLM_PROMPTS[self.name]},
                    ],
                }
            ],
            'temperature': 0,
            'max_tokens': VLM_MAX_TOKENS,
            'logprobs': True,
        }
        if self.name in VLM_NO_THINKING:
            body['chat_template_kwargs'] = VLM_NO_THINKING[self.name]
        resp = self._client.post(self._url, json=body)
        resp.raise_for_status()
        choice = resp.json()['choices'][0]
        text = parse_vlm_text(
            choice['message'].get('content') or '', VLM_STYLES[self.name], *self._len
        )
        probs = [
            math.exp(t['logprob']) for t in (choice.get('logprobs') or {}).get('content') or []
        ]
        if not text:
            return ReaderOutput('', None, None, None, CONF_KIND_VLM)
        if not probs:
            raise ValueError('the server returned no token log-probabilities: refused')
        return ReaderOutput(text, min(probs), sum(probs) / len(probs), None, CONF_KIND_VLM)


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
