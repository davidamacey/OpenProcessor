"""Segmenter health probe and roster entry for `GET /curation/models/status`.

Shared by the models roster, the profile routes and the activation gate.
The segmenter (``DetectionProfile.segmenter_name``, e.g.
``sam3``) is its own HTTP service at ``OP_SEGMENTER_URL`` — never a
served model. It has its own ``GET /health`` (``{"status": "healthy",
"model": "sam3", "loaded": true, "instances": 2}``), so it must be
probed like the VLM entry (``kind: 'external'``), not run through
the frame engine's ``/v2/repository/index`` the way every other roster entry is —
that always reported ``not_ready`` for a healthy segmenter, since the frame engine
never lists it at all.
"""

from __future__ import annotations

from typing import Any

import httpx

from src.config.env import env_str
from src.services.detection.segmenter_state import SEGMENTER_WAITING, health_status, takes_work


_SEGMENTER_HEALTH_TIMEOUT_S = 3.0


async def _segmenter_health(url: str) -> tuple[str, str | None]:
    """Probe the segmenter's own ``GET /health``.

    Returns ``(status, last_error)``. ``status`` is ``'ready'`` when the
    service answers 200 with a loaded model or one that loads when a call
    needs it, ``'busy'`` while that model waits for card memory, otherwise
    ``'unavailable'``; ``last_error`` says why it is not ready. A short,
    dedicated timeout keeps a dead/hung segmenter from blocking the
    whole ``/models/status`` response.
    """
    try:
        async with httpx.AsyncClient(timeout=_SEGMENTER_HEALTH_TIMEOUT_S) as client:
            r = await client.get(f'{url}/health')
        if r.status_code != 200:
            return 'unavailable', f'segmenter /health returned HTTP {r.status_code}'
        body = r.json()
        status = health_status(body)
        if status == 'busy':
            return status, SEGMENTER_WAITING
        if status == 'unavailable':
            reason = body.get('reason')
            if reason:  # the segmenter says why it will not load (a refused Hugging Face token)
                return 'unavailable', f'segmenter not ready: {reason}'
            return (
                'unavailable',
                f'segmenter reachable but not loaded (status={body.get("status")!r})',
            )
        return 'ready', None
    except (httpx.HTTPError, ValueError) as exc:
        return 'unavailable', str(exc)


async def configured_segmenter_health() -> tuple[str, str | None]:
    """:func:`_segmenter_health` of the first configured segmenter, or
    ``('unavailable', reason)`` when ``OP_SEGMENTER_URL`` is unset. The one
    probe the profile and config-test routes validate against."""
    from src.services.detection.segmenter_http import first_segmenter_url

    url = first_segmenter_url()
    if url is None:
        return 'unavailable', 'No segmenter is set up for this installation.'
    return await _segmenter_health(url)


SEGMENTER_NOT_SET_UP = (
    'Ask whoever installed this to set up a segmenter. Open-vocabulary sets and text finding '
    'need one.'
)
SEGMENTER_DOWN = 'Check that the segmenter service is running, then refresh this page.'


def segmenter_words(
    *, configured: bool, reachable: bool, waiting: bool = False
) -> tuple[str, str | None]:
    """``(what is the case, what to do next)`` for the segmenter: the next step is ``None`` when it
    is ready."""
    if not configured:
        return 'No segmenter is set up for this installation.', SEGMENTER_NOT_SET_UP
    if not reachable:
        return 'The segmenter is set up but does not answer.', SEGMENTER_DOWN
    if waiting:
        return SEGMENTER_WAITING, None
    return 'The segmenter is ready.', None


async def segmenter_availability() -> tuple[bool, bool, bool]:
    """``(configured, reachable, waiting for memory)``: the one fact the models roster and the
    open-vocabulary page both read. ``reachable`` implies ``configured``, and ``waiting``
    implies ``reachable``."""
    from src.services.detection.segmenter_http import first_segmenter_url

    if first_segmenter_url() is None:
        return False, False, False
    status, _error = await configured_segmenter_health()
    return True, takes_work(status), status == 'busy'


async def build_standalone_segmenter_entry() -> dict[str, Any]:
    """The roster row for a project whose region profile names no segmenter
    (open-vocabulary sets use the segmenter all the same)."""
    from src.services.curation.open_vocab_run import OPEN_VOCAB_DETECTOR

    return await build_segmenter_entry(
        OPEN_VOCAB_DETECTOR,
        'Segmenter',
        'Runs prompted full-image detection for open-vocabulary sets.',
        'Promptable segmentation',
    )


async def build_segmenter_entry(
    name: str,
    friendly: str,
    role: str,
    mtype: str,
) -> dict[str, Any]:
    """Segmenter roster entry — an external HTTP service, never a served model.

    Mirrors the VLM entry's shape (``kind: 'external'``, ``unloadable:
    False``) rather than ``_build_served_entry``'s.
    """
    url = env_str('OP_SEGMENTER_URL')
    if not url:
        return {
            'name': name,
            'friendly_name': friendly,
            'role': role,
            'kind': 'external',
            'model_type': mtype,
            'status': 'not_configured',
            'version': None,
            'inference_count': None,
            'exec_count': None,
            'inference_failed': None,
            'avg_latency_ms': None,
            'last_error': 'No segmenter is set up for this installation.',
            'endpoint': '',
            'unloadable': False,
            'optional': False,
        }
    # OP_SEGMENTER_URLS may load-balance across several hosts; the status
    # probe only needs one to characterize reachability, so use the first.
    first_url = url.split(',')[0].strip().rstrip('/')
    status, last_error = await _segmenter_health(first_url)
    return {
        'name': name,
        'friendly_name': friendly,
        'role': role,
        'kind': 'external',
        'model_type': mtype,
        'status': status,
        'version': None,
        'inference_count': None,
        'exec_count': None,
        'inference_failed': None,
        'avg_latency_ms': None,
        'last_error': last_error,
        'endpoint': first_url,
        'unloadable': False,
        'optional': False,
    }
