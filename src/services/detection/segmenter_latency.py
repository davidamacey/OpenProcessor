"""Measured latency of one full-image segmenter call, for the dry-run estimate.

One call carries every prompt of an open-vocabulary set (``POST /segment/prompts``): the segmenter
encodes the image once, then answers each prompt, so a call costs a base (decode, encode, transfer)
plus a cost per prompt. :func:`expected_seconds` is that shape with planning figures; each call the
API process makes feeds an exponential moving average of how much slower or faster the hardware
that is actually serving runs than the figures say (``scale``), so an estimate follows the
hardware and keeps the shape. Per process and in memory: a process that has made no call yet uses
the planning figures as they are.
"""

from __future__ import annotations


#: Seconds a call costs before its first prompt: JPEG decode, image encode, transfer. A planning
#: figure from sam3rs's published encode time on a high-end card (about 0.03 s) with a mid-range
#: card, the JPEG decode and the HTTP round trip on top; the Gate 2 run on the real card replaces it.
DEFAULT_BASE_SECONDS = 0.10
#: Seconds each prompt of the call adds (decoder, mask upload, polygon): sam3rs's published text
#: prompt time (about 0.007 s) with the contour work on top. Replaced by the Gate 2 measurement.
DEFAULT_SECONDS_PER_PROMPT = 0.02
#: Weight of the newest sample.
EMA_ALPHA = 0.2

_state: dict[str, float] = {}


def expected_seconds(prompts: int) -> float:
    """The planning figure for one call with ``prompts`` prompts, before any measurement."""
    return DEFAULT_BASE_SECONDS + DEFAULT_SECONDS_PER_PROMPT * max(1, prompts)


def observe(seconds: float, prompts: int) -> None:
    """Record one finished call that carried ``prompts`` prompts."""
    ratio = seconds / expected_seconds(prompts)
    prior = _state.get('scale')
    _state['scale'] = ratio if prior is None else EMA_ALPHA * ratio + (1 - EMA_ALPHA) * prior


def seconds_per_call(prompts: int = 1) -> float:
    """What one call with ``prompts`` prompts is expected to take on this hardware."""
    return _state.get('scale', 1.0) * expected_seconds(prompts)


def reset() -> None:
    """Forget every sample (tests)."""
    _state.clear()


__all__ = [
    'DEFAULT_BASE_SECONDS',
    'DEFAULT_SECONDS_PER_PROMPT',
    'EMA_ALPHA',
    'expected_seconds',
    'observe',
    'reset',
    'seconds_per_call',
]
