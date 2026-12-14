#!/usr/bin/env python3
"""Codegen: export the curation API's wire contracts for frontend consumers.

Writes, under ``contracts/`` (or ``--out-dir``):

* ``json/item_wire.json`` — the item wire key set (the shared
  ``ItemDoc`` fields, which ``serialize_record`` fills, typed by the ``ItemDoc`` JSON schema), the
  ``region_*`` subset, and the per-endpoint extra keys.
* ``ts/itemWire.ts`` — the same as a TypeScript ``ItemWire`` interface
  plus ``ITEM_WIRE_KEYS`` / ``REGION_WIRE_KEYS`` const arrays.
* ``ts/classSources.ts`` — the ``class_source`` role vocabulary.
* ``ts/classNames.ts`` — the one class-name equality rule (``normalize_class_name``).
* ``openapi/curation.json`` — ``app.openapi()`` filtered to paths under
  ``CurationConfig.api_prefix`` plus only the components they reference.
* ``openapi/core.json`` — the other operations of ``app.openapi()`` (every path
  outside that prefix, ``/v1`` twins included) plus only the components they
  reference; the baseline the native core routes are held to.
* ``json/frame_engine_v1.json``, ``json/frame_engine_plan_cases.json`` and
  ``json/frame_engine_source_cases.json`` — the frame engine's
  protocol version 1 and every plan text with the answer of ``parse_plan``
  (``frame_engine_contract.py``); the native engine is held to both.
* ``openapi/library_models.json`` — the gallery's wire models (``src/schemas/curation/library_*.py``)
  as an OpenAPI document with no paths.
* ``ts/libraryWire.ts`` — the same models as TypeScript interfaces (``ts_interfaces``).
* ``ts/curationWire.ts`` — TypeScript interfaces for the near-duplicate and ingest schemas of the curation
  API, with ``Literal`` fields as unions (``render_curation_wire_ts``).
* ``json/job_kinds.json`` — the job kind table, the job state machine and the lease timing the
  Rust job runner reads (``job_kinds_contract.py``).
* ``json/phone_lines.json`` — the phone feed's line union (``SyncLine``, tagged on ``type``), which no
  route's response schema records; the phone core's contract test reads it.

These need the app import, so the script re-runs itself under the
project interpreter with a whitelisted environment (see
``_contract_runtime.py``); ``OP_*`` overrides in the caller's shell never
leak into the output. ``--check`` exits 1 if any committed file is stale
or missing (wired as a pre-commit hook).

Usage:

    python3 scripts/codegen/export_api_contracts.py            # regenerate
    python3 scripts/codegen/export_api_contracts.py --check    # drift check
    python3 scripts/codegen/export_api_contracts.py --only openapi --check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _contract_runtime
import frame_engine_contract
import job_kinds_contract


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel


REPO_ROOT = _contract_runtime.REPO_ROOT
DEFAULT_OUT_DIR = REPO_ROOT / 'contracts'
SCRIPT_REL = 'scripts/codegen/export_api_contracts.py'

ITEM_WIRE_JSON = Path('json/item_wire.json')
ITEM_WIRE_TS = Path('ts/itemWire.ts')
CLASS_SOURCES_TS = Path('ts/classSources.ts')
CLASS_NAMES_TS = Path('ts/classNames.ts')
OPENAPI_JSON = Path('openapi/curation.json')
LIBRARY_MODELS_JSON = Path('openapi/library_models.json')
LIBRARY_WIRE_TS = Path('ts/libraryWire.ts')
CURATION_WIRE_TS = Path('ts/curationWire.ts')
# The curation routes whose answers and bodies the frontend types come from, by schema-name prefix.
CURATION_WIRE_PREFIXES = (
    'NearDup',
    'IngestImage',
    'IngestBatch',
    'IngestConfig',
    'IngestStatus',
    'IngestRegionDrain',
    'IngestDetector',
    'IngestPolicy',
    'IngestObjects',
    'IngestUpload',
    'BatchIngest',
    'CurationBatchIngest',
    'DirectUpload',
    'Processing',
    'VideoChoice',
    'DetectorOption',
)
# One module per gallery phase; each lists its models in ``WIRE_MODELS``.
LIBRARY_MODEL_MODULES = (
    'src.schemas.curation.library_organise',
    'src.schemas.curation.library_compare',
    'src.schemas.curation.library_photo_detail',
    'src.schemas.curation.library_focus',
    'src.schemas.curation.library_browse',
    'src.schemas.curation.library_trash',
    'src.schemas.curation.library_search',
    'src.schemas.curation.library_rules',
    'src.schemas.curation.library_metadata',
    'src.schemas.curation.library_people',
    'src.schemas.curation.library_video',
    'src.schemas.curation.library_moment',
    'src.schemas.curation.library_video_analysis',
    'src.schemas.curation.library_storage',
    'src.schemas.curation.library_create',
    'src.schemas.curation.library_timeline',
    'src.schemas.curation.library_calendar',
    'src.schemas.curation.library_plate_text',
    'src.schemas.curation.privacy',
    'src.schemas.curation.library_photo_plate_text',
    'src.schemas.curation.library_vehicles',
    'src.schemas.curation.library_video_plates',
    'src.schemas.curation.library_curate',
    'src.schemas.curation.library_cameras',
    'src.schemas.curation.library_encoder',
    'src.schemas.curation.library_today',
    'src.schemas.curation.library_tidy',
    'src.schemas.curation.library_running',
    'src.schemas.curation.library_points',
    'src.schemas.curation.library_understand',
    'src.schemas.curation.about',
    'src.schemas.curation.system_capabilities',
    'src.schemas.curation.accounts',
    'src.schemas.curation.admin_accounts',
    'src.schemas.curation.library_locked',
    'src.schemas.curation.backup',
    'src.schemas.curation.library_prints',
    'src.schemas.curation.sharing',
    'src.schemas.curation.sharing_account',
    'src.schemas.curation.sharing_reads',
    'src.schemas.curation.shared_video',
    'src.schemas.curation.phone',
    'src.schemas.curation.phone_backup',
    'src.schemas.curation.phone_covers',
    'src.schemas.curation.phone_titles',
    'src.schemas.curation.phone_shared',
    'src.schemas.curation.privacy_display',
)
CORE_OPENAPI_JSON = Path('openapi/core.json')
KEYMAP_ACTIONS_JSON = Path('json/keymap_actions.json')
FRAME_ENGINE_JSON = Path('json/frame_engine_v1.json')
FRAME_ENGINE_CASES_JSON = Path('json/frame_engine_plan_cases.json')
FRAME_ENGINE_SOURCE_CASES_JSON = Path('json/frame_engine_source_cases.json')
JOB_KINDS_JSON = Path('json/job_kinds.json')
PHONE_LINES_JSON = Path('json/phone_lines.json')


def _ts_header(source: str) -> str:
    return (
        f'// AUTO-GENERATED by {SCRIPT_REL}\n'
        f'// Source: {source}\n'
        '// DO NOT EDIT BY HAND: edit the Python source and re-run\n'
        '// `python3 scripts/codegen/generate_contracts.py`.\n'
    )


def _dump_json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


# --- item wire -------------------------------------------------------------


def _item_doc_model() -> type[BaseModel]:
    from src.routers.curation._item_models import ItemDoc

    return ItemDoc


def _item_wire_facts() -> dict[str, Any]:
    from src.services.curation import wire

    model = _item_doc_model()
    keys = list(model.model_fields)
    return {
        'item_keys': keys,
        'region_keys': list(wire.REGION_WIRE_KEYS),
        'extra_keys': {
            'review': sorted(wire.REVIEW_EXTRA_KEYS),
            'search': sorted(wire.SEARCH_EXTRA_KEYS),
            'training_candidate': sorted(wire.TRAINING_CANDIDATE_EXTRA_KEYS),
        },
        'json_schema': model.model_json_schema(mode='serialization'),
    }


def render_item_wire_json(facts: dict[str, Any]) -> str:
    return _dump_json(
        {
            'generated_by': SCRIPT_REL,
            'source': {
                'model': 'src/routers/curation/_item_models.py:ItemDoc',
                'serializer': 'src/services/curation/wire_record.py:serialize_record',
            },
            'notes': (
                'Every item-returning endpoint emits exactly item_keys (all always '
                "present; nullable per json_schema), plus that endpoint's extra_keys. "
                "region_keys is the item-level region subset; a box's own data "
                '(geometry, score, detector, text, cluster, thumbnail_url) is an element '
                'of region_boxes.'
            ),
            **facts,
        }
    )


_DEF_REF_PREFIX = '#/$defs/'
_TS_IDENT = re.compile(r'^[A-Za-z_$][A-Za-z0-9_$]*$')


def _ts_map(schema: dict[str, Any], refs: set[str] | None, literals: bool = False) -> str:
    """An ``object`` node: a map typed by its ``additionalProperties`` schema (``Partial`` over the
    key enum when ``propertyNames`` closes the keys), else ``Record<string, unknown>``."""
    values = schema.get('additionalProperties')
    if not isinstance(values, dict) or not values:
        return 'Record<string, unknown>'
    value = ts_type(values, refs, literals)
    keys = schema.get('propertyNames', {}).get('enum')
    if keys:
        return f'Partial<Record<{" | ".join(json.dumps(k) for k in keys)}, {value}>>'
    return f'Record<string, {value}>'


def ts_type(schema: dict[str, Any], refs: set[str] | None = None, literals: bool = False) -> str:
    """TypeScript type for one JSON-schema node (the subset pydantic emits
    for ``ItemDoc``). Unknown shapes raise rather than guess.

    A ``#/$defs/<Name>`` reference renders as ``Name`` and, when ``refs``
    is given, records ``Name`` so the caller emits its interface.

    With ``literals`` a ``Literal`` field (``enum`` / ``const``) is its union of literal values; without,
    it is the plain type, as the committed item and library files have always had it.
    """
    if literals and ('enum' in schema or 'const' in schema):
        values = schema['enum'] if 'enum' in schema else [schema['const']]
        return ' | '.join(json.dumps(v).replace('"', "'") for v in values)
    if '$ref' in schema:
        ref = schema['$ref']
        name = ref[len(_DEF_REF_PREFIX) :] if ref.startswith(_DEF_REF_PREFIX) else ''
        if refs is None or not _TS_IDENT.match(name):
            raise ValueError(f'unsupported schema node for TS export: {schema}')
        refs.add(name)
        return name
    if 'allOf' in schema and len(schema['allOf']) == 1:
        return ts_type(schema['allOf'][0], refs, literals)
    if 'anyOf' in schema or 'oneOf' in schema:
        parts: list[str] = []
        for sub in schema.get('anyOf') or schema['oneOf']:
            t = ts_type(sub, refs, literals)
            if t not in parts:
                parts.append(t)
        return ' | '.join(parts)
    if 'prefixItems' in schema:
        return '[' + ', '.join(ts_type(s, refs, literals) for s in schema['prefixItems']) + ']'
    kind = schema.get('type')
    if kind is None and 'allOf' in schema:
        raise ValueError(f'unsupported schema node for TS export: {schema}')
    simple = {'string': 'string', 'integer': 'number', 'number': 'number', None: 'unknown'}
    simple.update({'boolean': 'boolean', 'null': 'null'})
    if kind in simple:
        return simple[kind]
    if kind == 'array':
        inner = ts_type(schema.get('items', {}), refs, literals)
        return f'({inner})[]' if ' | ' in inner else f'{inner}[]'
    if kind == 'object':
        return _ts_map(schema, refs, literals)
    raise ValueError(f'unsupported JSON schema type for TS export: {kind!r}')


def ts_interfaces(schema: dict[str, Any], roots: set[str], literals: bool = False) -> list[str]:
    """``export interface`` blocks for every ``$defs`` entry reachable from
    ``roots`` (transitively), sorted by name. Keys follow the model's field
    order and are always present, matching what the serializers emit."""
    defs = schema.get('$defs', {})
    pending = set(roots)
    rendered: dict[str, list[str]] = {}
    while pending:
        name = pending.pop()
        if name in rendered:
            continue
        if name not in defs:
            raise ValueError(f'$ref to undefined $defs entry: {name}')
        found: set[str] = set()
        body = [f'export interface {name} {{']
        for key, prop in defs[name].get('properties', {}).items():
            body.append(f'  {key}: {ts_type(prop, found, literals)};')
        body.append('}')
        rendered[name] = body
        pending |= found - set(rendered)
    lines: list[str] = []
    for name in sorted(rendered):
        lines.extend([*rendered[name], ''])
    return lines


def _ts_string_array(name: str, values: list[str], type_name: str | None = None) -> list[str]:
    suffix = f' satisfies readonly {type_name}[]' if type_name else ''
    lines = [f'export const {name} = [']
    lines.extend(f"  '{v}'," for v in values)
    lines.append(f'] as const{suffix};')
    return lines


def render_item_wire_ts(facts: dict[str, Any]) -> str:
    schema = facts['json_schema']
    props = schema['properties']
    refs: set[str] = set()
    fields = [f'  {key}: {ts_type(props[key], refs)};' for key in facts['item_keys']]
    lines = [
        _ts_header('src/routers/curation/_item_models.py (ItemDoc), src/services/curation/wire.py'),
        *ts_interfaces(schema, refs),
        '/**',
        ' * The wire item every item-returning curation endpoint emits. Every key is',
        ' * always present; a missing stored value is sent as null or the default.',
        ' */',
        'export interface ItemWire {',
    ]
    lines.extend(fields)
    lines.append('}')
    lines.append('')
    lines.append('export type ItemWireKey = keyof ItemWire;')
    lines.append('')
    lines.extend(_ts_string_array('ITEM_WIRE_KEYS', facts['item_keys'], 'ItemWireKey'))
    lines.append('')
    lines.append(
        '/** Region-of-interest attributes (fixed wire names, whatever the storage names). */'
    )
    lines.extend(_ts_string_array('REGION_WIRE_KEYS', facts['region_keys'], 'ItemWireKey'))
    lines.append('')
    lines.append('export type RegionWireKey = (typeof REGION_WIRE_KEYS)[number];')
    lines.append('')
    lines.append('/** Keys a specific endpoint adds on top of ItemWire. */')
    for endpoint, keys in facts['extra_keys'].items():
        lines.extend(_ts_string_array(f'{endpoint.upper()}_EXTRA_KEYS', keys))
    lines.append('')
    return '\n'.join(lines)


# --- class sources ---------------------------------------------------------


def render_class_sources_ts() -> str:
    from src.services.curation.class_sources import CLASS_SOURCE_ROLES

    lines = [
        _ts_header('src/services/curation/class_sources.py (CLASS_SOURCE_ROLES)'),
        '/**',
        ' * Every role a class_source value can have. The concrete class_source ids',
        ' * are deployment-specific: fetch them from GET {prefix}/class_sources and',
        ' * switch on `role`, never on the id.',
        ' */',
        *_ts_string_array('CLASS_SOURCE_ROLES', list(CLASS_SOURCE_ROLES)),
        '',
        'export type ClassSourceRole = (typeof CLASS_SOURCE_ROLES)[number];',
        '',
        '/** One entry of GET {prefix}/class_sources. */',
        'export interface ClassSourceEntry {',
        '  id: string;',
        '  label: string;',
        '  role: ClassSourceRole;',
        '  short_label: string;',
        '}',
        '',
    ]
    return '\n'.join(lines)


# --- class names -----------------------------------------------------------


def render_class_names_ts() -> str:
    from src.utils.class_names import NON_SLUG_RUN

    lines = [
        _ts_header('src/utils/class_names.py (normalize_class_name)'),
        '/**',
        ' * The one class-name equality rule: the registry slug of a typed name. The backend',
        ' * stores a class under this slug and refuses a second class with the same slug, so a',
        ' * picker that compares typed text through it finds the class `Traffic light` means.',
        ' */',
        f'export const NON_SLUG_RUN = /{NON_SLUG_RUN.pattern}/g;',
        '',
        'export function normalizeClassName(text: string): string {',
        "  return text.trim().toLowerCase().replace(NON_SLUG_RUN, '_').replace(/^_+|_+$/g, '');",
        '}',
        '',
    ]
    return '\n'.join(lines)


# --- OpenAPI ---------------------------------------------------------------


def _collect_refs(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get('$ref')
        if isinstance(ref, str):
            out.add(ref)
        for value in node.values():
            _collect_refs(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect_refs(value, out)


def _subset_openapi(
    spec: dict[str, Any],
    *,
    keep: Callable[[str], bool],
    suffix: str,
    scope: str,
    marker: dict[str, str],
) -> dict[str, Any]:
    """The paths ``keep`` accepts and the transitive closure of the
    components they reference; everything else is dropped."""
    paths = {p: item for p, item in spec.get('paths', {}).items() if keep(p)}
    components = spec.get('components', {})
    kept: dict[str, dict[str, Any]] = {}
    pending: set[str] = set()
    _collect_refs(paths, pending)
    seen: set[str] = set()
    while pending:
        ref = pending.pop()
        if ref in seen:
            continue
        seen.add(ref)
        parts = ref.split('/')
        if len(parts) != 4 or parts[:2] != ['#', 'components']:
            raise ValueError(f'unsupported $ref in OpenAPI spec: {ref}')
        section, name = parts[2], parts[3]
        target = components[section][name]
        kept.setdefault(section, {})[name] = target
        _collect_refs(target, pending)
    return {
        'openapi': spec['openapi'],
        'info': {
            'title': f'{spec["info"]["title"]} {suffix}',
            # The app version is deliberately omitted so a release bump
            # doesn't register as contract drift; git history versions this file.
            'version': 'see git history',
            'description': (
                f'Generated by {SCRIPT_REL}: app.openapi() filtered to {scope} '
                'and the components they reference.'
            ),
        },
        **marker,
        'paths': paths,
        'components': kept,
    }


def _under(prefix: str) -> Callable[[str], bool]:
    return lambda p: p == prefix or p.startswith(prefix + '/')


def filter_openapi(spec: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Keep paths under ``prefix`` and the components they reference."""
    prefix = prefix.rstrip('/')
    return _subset_openapi(
        spec,
        keep=_under(prefix),
        suffix='curation API',
        scope=f'paths under {prefix}',
        marker={'x-api-prefix': prefix},
    )


def exclude_openapi(spec: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Keep every path outside ``prefix`` and the components they reference."""
    prefix = prefix.rstrip('/')
    inside = _under(prefix)
    return _subset_openapi(
        spec,
        keep=lambda p: not inside(p),
        suffix='core API',
        scope=f'paths outside {prefix}',
        marker={'x-excluded-prefix': prefix},
    )


def render_openapi_json(*, core: bool = False) -> str:
    from src.config import get_curation_config
    from src.main import app

    split = exclude_openapi if core else filter_openapi
    return _dump_json(split(app.openapi(), get_curation_config().api_prefix))


def _library_schemas() -> dict[str, Any]:
    """The gallery wire models as ``components.schemas``, sorted by name.

    Answers are exported in serialization mode (every field required) and requests in validation
    mode, the way FastAPI shows a route's response and body.
    """
    import importlib

    from pydantic.json_schema import models_json_schema

    from src.schemas.curation.config_common import JobRefWire
    from src.schemas.curation.library_organise import LibraryResponse

    models: list[type[BaseModel]] = [JobRefWire]
    for name in LIBRARY_MODEL_MODULES:
        models.extend(importlib.import_module(name).WIRE_MODELS)
    schemas: dict[str, Any] = {}
    modes: tuple[Literal['serialization', 'validation'], ...] = ('serialization', 'validation')
    for mode in modes:
        batch = [
            (m, mode)
            for m in models
            if (issubclass(m, LibraryResponse) or m is JobRefWire) == (mode == 'serialization')
        ]
        _, defs = models_json_schema(batch, ref_template='#/components/schemas/{model}')
        for name, schema in defs['$defs'].items():
            if schemas.setdefault(name, schema) != schema:
                raise ValueError(
                    f'library model {name} has a different shape as request and answer'
                )
    return dict(sorted(schemas.items()))


def render_library_models_json() -> str:
    """The gallery wire models as an OpenAPI 3.1 document with no paths."""
    return _dump_json(
        {
            'openapi': '3.1.0',
            'info': {'title': 'OpenProcessor library wire models', 'version': '1'},
            'paths': {},
            'components': {'schemas': _library_schemas()},
        }
    )


def render_library_wire_ts() -> str:
    """One TypeScript interface per gallery wire model, from the same schemas as the JSON."""
    schemas = _library_schemas()
    as_defs = json.loads(
        json.dumps({'$defs': schemas}).replace('#/components/schemas/', _DEF_REF_PREFIX)
    )
    lines = [
        _ts_header(
            'src/schemas/curation/library_*.py (WIRE_MODELS), contracts/openapi/library_models.json'
        ),
        *ts_interfaces(as_defs, set(schemas)),
    ]
    return '\n'.join(lines).rstrip('\n') + '\n'


def render_curation_wire_ts() -> str:
    """One TypeScript interface per near-duplicate and ingest schema of the curation API (and what they
    reference), from the same ``app.openapi()`` that ``openapi/curation.json`` is cut from. A ``Literal``
    field is its union of values. Every key is present, as in the library file."""
    from src.config import get_curation_config
    from src.main import app

    schemas = filter_openapi(app.openapi(), get_curation_config().api_prefix)['components'][
        'schemas'
    ]
    roots = {n for n in schemas if n.startswith(CURATION_WIRE_PREFIXES)}
    as_defs = json.loads(
        json.dumps({'$defs': schemas}).replace('#/components/schemas/', _DEF_REF_PREFIX)
    )
    lines = [
        _ts_header('contracts/openapi/curation.json (the NearDup* and ingest schemas)'),
        *ts_interfaces(as_defs, roots, literals=True),
    ]
    return '\n'.join(lines).rstrip('\n') + '\n'


def render_phone_lines_json() -> str:
    """The schema of one line of the phone feed: the tagged union, with its discriminator mapping."""
    from pydantic import TypeAdapter

    from src.schemas.curation.phone import SyncLine

    return _dump_json(TypeAdapter(SyncLine).json_schema(mode='serialization'))


# --- driver ----------------------------------------------------------------


def _render_item_wire() -> dict[Path, str]:
    facts = _item_wire_facts()
    return {ITEM_WIRE_JSON: render_item_wire_json(facts), ITEM_WIRE_TS: render_item_wire_ts(facts)}


def render_keymap_actions_json() -> str:
    from src.services.curation.keymap import _ACTIONS_JSON_PATH

    with _ACTIONS_JSON_PATH.open(encoding='utf-8') as f:
        raw = json.load(f)
    return _dump_json(
        {
            'generated_by': SCRIPT_REL,
            'source': 'src/config/keymap_actions.json',
            **raw,
        }
    )


GENERATORS: dict[str, Callable[[], dict[Path, str]]] = {
    'item-wire': _render_item_wire,
    'class-sources': lambda: {CLASS_SOURCES_TS: render_class_sources_ts()},
    'class-names': lambda: {CLASS_NAMES_TS: render_class_names_ts()},
    'openapi': lambda: {OPENAPI_JSON: render_openapi_json()},
    'core-openapi': lambda: {CORE_OPENAPI_JSON: render_openapi_json(core=True)},
    'library-models': lambda: {
        LIBRARY_MODELS_JSON: render_library_models_json(),
        LIBRARY_WIRE_TS: render_library_wire_ts(),
    },
    'curation-wire': lambda: {CURATION_WIRE_TS: render_curation_wire_ts()},
    'keymap-actions': lambda: {KEYMAP_ACTIONS_JSON: render_keymap_actions_json()},
    'frame-engine': lambda: {
        FRAME_ENGINE_JSON: frame_engine_contract.render_protocol_json(),
        FRAME_ENGINE_CASES_JSON: frame_engine_contract.render_plan_cases_json(),
        FRAME_ENGINE_SOURCE_CASES_JSON: frame_engine_contract.render_source_cases_json(),
    },
    'job-kinds': lambda: {JOB_KINDS_JSON: job_kinds_contract.render_job_kinds_json()},
    'phone-lines': lambda: {PHONE_LINES_JSON: render_phone_lines_json()},
}


def render(only: list[str] | None = None) -> dict[Path, str]:
    """Render ``{relative path: text}`` for the selected generators."""
    out: dict[Path, str] = {}
    for name in only or list(GENERATORS):
        out.update(GENERATORS[name]())
    return out


def check(rendered: dict[Path, str], out_dir: Path) -> list[str]:
    """Problems (empty when in sync) for ``rendered`` against ``out_dir``."""
    problems = []
    for rel, text in sorted(rendered.items()):
        target = out_dir / rel
        if not target.exists():
            problems.append(f'{target} does not exist')
        elif target.read_text(encoding='utf-8') != text:
            problems.append(f'{target} is out of sync')
    return problems


def write(rendered: dict[Path, str], out_dir: Path) -> None:
    for rel, text in sorted(rendered.items()):
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
        sys.stdout.write(f'wrote {target}\n')


def run(out_dir: Path, *, check_only: bool, only: list[str] | None = None) -> int:
    rendered = render(only)
    if not check_only:
        write(rendered, out_dir)
        return 0
    problems = check(rendered, out_dir)
    if problems:
        sys.stderr.write('\n'.join(problems) + '\n')
        sys.stderr.write('re-run: python3 scripts/codegen/generate_contracts.py\n')
        return 1
    sys.stdout.write(f'{len(rendered)} API contract file(s) in sync\n')
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--check', action='store_true', help='Do not write; exit 1 on drift.')
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=DEFAULT_OUT_DIR,
        help='Contracts root to write/check (default: contracts/).',
    )
    parser.add_argument(
        '--only',
        action='append',
        choices=sorted(GENERATORS),
        help='Limit to one generator (repeatable).',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not _contract_runtime.in_sandbox():
        child_argv = ['--out-dir', str(args.out_dir.resolve())]
        child_argv += ['--check'] if args.check else []
        for name in args.only or []:
            child_argv += ['--only', name]
        result: int = _contract_runtime.reexec(Path(__file__).resolve(), child_argv)
        return result
    return run(args.out_dir, check_only=args.check, only=args.only)


if __name__ == '__main__':
    sys.exit(main())
