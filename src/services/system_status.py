"""The rows of the System status page, made from the readiness payload of ``GET /ready``.

The probes are the readiness probes (:func:`src.routers.health.readiness_payload`): this module only
turns their payload into one row per service with the words to show, so the page lists what
readiness judged and no client re-derives it.
"""

from __future__ import annotations

from typing import Any, Literal

from src.schemas.curation.system_status import SystemServiceRow, SystemStatus


# (payload key, row key, label), in the order the page lists them
_PROBED = (
    ('database', 'database', 'Database'),
    ('queue', 'queue', 'Task queue'),
    ('triton', 'inference', 'Inference server'),
    ('core_library', 'library', 'Library store'),
    ('models', 'models', 'Models'),
)


# disk status (src.core.disk_space levels) -> (row level, word shown)
_DISK_LEVELS: dict[str, tuple[Literal['ok', 'warning', 'error'], str]] = {
    'ok': ('ok', 'OK'),
    'low': ('warning', 'Low'),
    'critical': ('error', 'Critical'),
}


def _disk_detail(entry: dict[str, Any]) -> str:
    volumes = entry.get('volumes', {})
    parts = [f'{name} volume {v["free_ratio"] * 100:.1f}% free' for name, v in volumes.items()]
    return f'{entry["status"]}: {", ".join(parts)}' if parts else str(entry['status'])


def _faces_detail(entry: dict[str, Any]) -> str:
    if entry.get('enabled'):
        return 'Face recognition is on.'
    return str(entry.get('detail', 'Face recognition is off.'))


def system_status(payload: dict[str, Any]) -> SystemStatus:
    """The page's rows for a readiness ``payload``. A service the payload lacks has no row: the
    library store and the models are only judged once the database and the inference server answer.
    Faces only inform, so their row is never down."""
    services = payload['services']
    rows = [
        SystemServiceRow(
            key=key,
            label=label,
            ok=bool(services[name]['ok']),
            level='ok' if services[name]['ok'] else 'error',
            level_label='OK' if services[name]['ok'] else 'Problem',
            detail=str(services[name]['detail']),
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
    return SystemStatus(status=payload['status'], version=str(payload['version']), services=rows)
