"""``--check-routes``: every route and field the kit uses against the served contract (lane EK15).

The route names are INTERFACE section 11's, the field names are the sharing wire models'; neither is trusted. A name that
differs is one loud precondition (exit 8, naming what differs) and never a silent wrong verdict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from scripts.bench import _share_wire as w


CONTRACT: Final = Path(__file__).resolve().parents[2] / 'contracts'


def _shape(path: str) -> str:
    return w.route_shape('GET', path)[1]


def schema_fields(spec: dict[str, Any], name: str) -> set[str]:
    schema = spec.get('components', {}).get('schemas', {}).get(name)
    return set(schema.get('properties', {})) if schema else set()


def check(contract_dir: Path = CONTRACT) -> list[str]:
    """What the contract lacks: routes, front routes, models and fields of the kit's own tables."""
    spec = json.loads((contract_dir / 'openapi' / 'curation.json').read_text())
    served = {(m.upper(), _shape(p)) for p, ops in spec['paths'].items() for m in ops}
    front = json.loads((contract_dir / 'json' / 'front_routes.json').read_text())
    served_front = {(r['method'].upper(), _shape(r['path'])) for r in front['routes']}
    bad = [f'route {r.key}' for r in w.ROUTES if (r.method, _shape(r.path)) not in served]
    bad += [
        f'front route {r.key}'
        for r in w.FRONT_ROUTES
        if (r.method, _shape(r.path)) not in served_front
    ]
    for tables in (w.REQUEST_FIELDS, w.RESPONSE_FIELDS):
        for model, fields in tables.items():
            have = schema_fields(spec, model)
            bad += (
                [f'{model} is not in the contract']
                if not have
                else [f'{model}.{f}' for f in fields if f not in have]
            )
    return bad
