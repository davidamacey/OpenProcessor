"""The words ``GET /models/status`` serves for each card: what its status says, and the next step.

A status id (``not_configured``, ``unprobed``) is for code; a card shows ``status_label``, and
``kind_label`` names its ``kind`` (``frame_engine``) in words. A card that is not working also says what
to do about it (``next_step``) and, when the step is a page of this app, which one
(``next_step_path``, a project path such as ``/settings/models``).
"""

from __future__ import annotations

from typing import Any

from src.services.detection.segmenter_health import SEGMENTER_DOWN, SEGMENTER_NOT_SET_UP
from src.services.detection.segmenter_state import takes_work
from src.services.labeling.vlm_endpoints import STATUS_LABELS as VLM_STATUS_LABELS


SERVICE_STATUS_LABELS: dict[str, str] = {
    'ready': 'Ready',
    'busy': 'Waiting for memory',
    'not_ready': 'Not ready',
    'unavailable': 'Not reachable',
    'not_configured': 'Not set up',
    'not_installed': 'Not installed',
}

#: What a card's ``kind`` says to a person.
KIND_LABELS: dict[str, str] = {
    'frame_engine': 'Model server',
    'vlm': 'Vision-language model',
    'external': 'Separate service',
}

#: A VLM card's own statuses (`_models_vlm`), which are not the registry's endpoint statuses.
_VLM_CARD_LABELS: dict[str, str] = {
    'unknown': VLM_STATUS_LABELS['unprobed'],
    'unavailable': SERVICE_STATUS_LABELS['unavailable'],
}

VLM_DOWN = 'Test the endpoint on Models and VLM, or switch to another one.'
MODEL_LOADING = (
    'The model server is still loading it, or it failed to load. Check the model server log.'
)
SETTINGS_MODELS_PATH = '/settings/models'


def _label(entry: dict[str, Any]) -> str:
    status = str(entry['status'])
    if entry.get('kind') == 'vlm' and status in _VLM_CARD_LABELS | VLM_STATUS_LABELS:
        return (_VLM_CARD_LABELS | VLM_STATUS_LABELS)[status]
    if status == 'not_installed' and entry.get('optional'):
        return 'Optional, not installed'
    return SERVICE_STATUS_LABELS.get(status, status.replace('_', ' ').capitalize())


def _next_step(entry: dict[str, Any]) -> tuple[str | None, str | None]:
    status, kind = str(entry['status']), entry.get('kind')
    if kind == 'external':
        if status == 'not_configured':
            return SEGMENTER_NOT_SET_UP, None
        if not takes_work(status):
            return SEGMENTER_DOWN, None
    if kind == 'vlm' and status in {'unreachable', 'probe_failed', 'unavailable'}:
        return VLM_DOWN, SETTINGS_MODELS_PATH
    if kind == 'frame_engine' and status == 'not_ready':
        return MODEL_LOADING, None
    return None, None


def attach_status_words(models: list[dict[str, Any]]) -> None:
    """Add ``status_label``, ``kind_label``, ``next_step`` and ``next_step_path`` to every card."""
    for entry in models:
        step, path = _next_step(entry)
        entry['status_label'] = _label(entry)
        entry['kind_label'] = KIND_LABELS.get(str(entry['kind']), str(entry['kind']))
        entry['next_step'] = step
        entry['next_step_path'] = path


__all__ = ['attach_status_words']
