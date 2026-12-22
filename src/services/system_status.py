"""The rows of the System status page, made from the readiness payload of ``GET /ready``.

The probes are the readiness probes (:func:`src.routers.health.readiness_payload`): this module only
turns their payload into one row per service with the words to show, so the page lists what
readiness judged and no client re-derives it.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from src.schemas.curation.system_status import SystemServiceRow, SystemStatus


# (payload key, row key, label), in the order the page lists them
_PROBED = (
    ('database', 'database', 'Database'),
    ('queue', 'queue', 'Task queue'),
    ('frame_engine', 'inference', 'Inference server'),
    ('core_library', 'library', 'Library store'),
    ('models', 'models', 'Models'),
)


# disk status (src.core.disk_space levels) -> (row level, word shown)
_DISK_LEVELS: dict[str, tuple[Literal['ok', 'warning', 'error'], str]] = {
    'ok': ('ok', 'OK'),
    'low': ('warning', 'Low'),
    'critical': ('error', 'Critical'),
}


# what a healthy probe says, per row: the probes answer in short codes ("ok", "is_server_live OK")
_HEALTHY_SENTENCE = {
    'database': 'The database answers.',
    'queue': 'The task queue answers.',
    'inference': 'The model server answers.',
    'library': 'The photo library store is set up.',
}
_REQUIRED_READY = re.compile(r'^(\d+) required models READY$')


def _probe_detail(row_key: str, entry: dict[str, Any]) -> str:
    detail = str(entry['detail'])
    if entry['ok'] and row_key in _HEALTHY_SENTENCE:
        return _HEALTHY_SENTENCE[row_key]
    ready = _REQUIRED_READY.match(detail)
    if entry['ok'] and ready:
        return f'All {ready.group(1)} required models are ready.'
    return detail.replace('not READY', 'not ready')


def _disk_detail(entry: dict[str, Any]) -> str:
    volumes = entry.get('volumes', {})
    parts = [
        f'{v["free_ratio"] * 100:.1f}% of the {name} volume is free' for name, v in volumes.items()
    ]
    return ', '.join(parts) if parts else str(entry['status'])


def _faces_detail(entry: dict[str, Any]) -> str:
    if entry.get('enabled'):
        return 'Face recognition is on.'
    return str(entry.get('detail', 'Face recognition is off.'))


_VLM_OFF_DETAIL = 'Needed only for labeling in projects; turn on the vlm tier to use it.'


def _api_row(version: str) -> SystemServiceRow:
    return SystemServiceRow(
        key='api',
        label='API',
        ok=True,
        level='ok',
        level_label='OK',
        detail=f'Version {version}',
    )


def _vlm_row(vlm: dict[str, Any]) -> SystemServiceRow:
    """The labelling model's row from ``vlm_status``: a deployment with none set up is off by
    design, not a fault; "Not reachable" is for a configured endpoint that does not answer."""
    label = 'Labeling model (VLM)'
    if vlm.get('configured') is False:
        return SystemServiceRow(
            key='vlm',
            label=label,
            ok=True,
            level='off',
            level_label='Not set up',
            detail=_VLM_OFF_DETAIL,
        )
    reachable = bool(vlm.get('reachable'))
    said = ': '.join(
        str(part) for part in (vlm.get('model'), vlm.get('last_error') or vlm.get('detail')) if part
    )
    return SystemServiceRow(
        key='vlm',
        label=label,
        ok=reachable,
        level='ok' if reachable else 'error',
        level_label='OK' if reachable else 'Not reachable',
        detail=said or ('The labeling model answers.' if reachable else 'It does not answer.'),
    )


def system_status(payload: dict[str, Any], vlm: dict[str, Any]) -> SystemStatus:
    """The page's rows for a readiness ``payload`` and the deployment's ``vlm`` status: the API
    first (the answer itself proves it is up), the probed services, then the labelling model. A
    service the payload lacks has no row: the library store and the models are only judged once
    the database and the inference server answer. Faces only inform, so their row is never down."""
    services = payload['services']
    version = str(payload['version'])
    rows = [_api_row(version)]
    rows += [
        SystemServiceRow(
            key=key,
            label=label,
            ok=bool(services[name]['ok']),
            level='ok' if services[name]['ok'] else 'error',
            level_label='OK' if services[name]['ok'] else 'Problem',
            detail=_probe_detail(key, services[name]),
        )
        for name, key, label in _PROBED
        if name in services
    ]
    rows.append(
        SystemServiceRow(
            key='faces',
            label='Faces',
            ok=True,
            level='ok',
            level_label='OK',
            detail=_faces_detail(services['faces']),
        )
    )
    disk = services['disk']
    level, level_label = _DISK_LEVELS[disk['status']]
    rows.append(
        SystemServiceRow(
            key='disk',
            label='Disk space',
            ok=bool(disk['ok']),
            level=level,
            level_label=level_label,
            detail=_disk_detail(disk),
        )
    )
    rows.append(_vlm_row(vlm))
    return SystemStatus(status=payload['status'], version=version, services=rows)
