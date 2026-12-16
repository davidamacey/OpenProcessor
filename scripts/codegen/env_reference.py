#!/usr/bin/env python3
"""Render the files that come from the env catalog, ``src/config/env_catalog.toml``.

The catalog is the one list of every environment variable the product reads: its class (A needed to
start, B operator setting with a safe default, C moving into the app's own settings, D deleted), the
group it is shown under, its default, one line of help and the rest of its text. Three files are
derived from it, so none of them can drift from the others:

* ``env.template``: the starter file, class A only, each name under its one-line summary;
* ``docs-site/docs/configuration/environment-reference.mdx``: every A and B setting grouped, the C
  settings under "Moving into the app", and the secret files;
* ``scripts/lib/env_managed_keys.sh``: the bash array ``ENV_MANAGED_KEYS`` of the B ``managed`` rows,
  the names the installer computes and keeps in ``.install/managed.env``.

``--check`` exits 1 when a committed file differs from what the catalog renders (a pre-commit hook).
The module is stdlib only (``tomllib``), so a bare ``python3`` runs it, and ``load`` is what
``tests/test_env_surface.py`` reads the catalog with.

Usage:

    python3 scripts/codegen/env_reference.py          # write
    python3 scripts/codegen/env_reference.py --check  # drift check
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = REPO_ROOT / 'src' / 'config' / 'env_catalog.toml'
PAGE = REPO_ROOT / 'docs-site' / 'docs' / 'configuration' / 'environment-reference.mdx'
TEMPLATE = REPO_ROOT / 'env.template'
MANAGED_KEYS = REPO_ROOT / 'scripts' / 'lib' / 'env_managed_keys.sh'
SCRIPT_REL = 'scripts/codegen/env_reference.py'
CATALOG_REL = 'src/config/env_catalog.toml'

CLASSES = ('A', 'B', 'C', 'D')
KINDS = ('managed', 'wiring', 'tuning', 'port', 'image', 'developer')
SUMMARY_MAX = 100
_NAME_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')
_PREFIX_RE = re.compile(r'^[A-Z][A-Z0-9_]*_$')
# A name that holds a secret file or the folder secret references resolve in: shown in the
# page's "Secrets" section, because secrets are files and never environment values.
_SECRET_NAME_RE = re.compile(r'(?:_FILE|SECRETS_DIR)$')


class CatalogError(ValueError):
    """The catalog breaks its own shape; the message names the row."""


@dataclass(frozen=True)
class Setting:
    name: str
    cls: str
    group: str
    default: str
    summary: str
    detail: str
    service: str
    kind: str = ''
    moves_to: str = ''
    card: str = ''
    active: bool = False


@dataclass(frozen=True)
class Pattern:
    """A family of names built from a dataclass: ``prefix`` plus a field name, upper-cased."""

    prefix: str
    source: str
    cls: str
    summary: str
    card: str


@dataclass(frozen=True)
class Internal:
    """A name code reads that is not a setting (toolchain, test and kit names)."""

    name: str
    reason: str


@dataclass(frozen=True)
class Catalog:
    settings: tuple[Setting, ...]
    patterns: tuple[Pattern, ...]
    internal: tuple[Internal, ...]

    def names(self) -> set[str]:
        return {s.name for s in self.settings}


def _text(row: dict[str, object], key: str, where: str, *, required: bool = True) -> str:
    value = row.get(key, '')
    if not isinstance(value, str):
        raise CatalogError(f'{where}: {key} must be a string')
    if required and not value:
        raise CatalogError(f'{where}: {key} is empty')
    return value


def _flag(row: dict[str, object], key: str, where: str, cls: str) -> bool:
    value = row.get(key, False)
    if not isinstance(value, bool):
        raise CatalogError(f'{where}: {key} must be true or false')
    if value and cls != 'A':
        raise CatalogError(f'{where}: only class A is in the starter template')
    return value


def _setting(row: dict[str, object]) -> Setting:
    name = _text(row, 'name', 'a [[setting]] row')
    where = f'[[setting]] {name}'
    if not _NAME_RE.match(name):
        raise CatalogError(f'{where}: not an environment variable name')
    cls = _text(row, 'class', where)
    if cls not in CLASSES:
        raise CatalogError(f'{where}: class {cls!r} is not one of {CLASSES}')
    kind = _text(row, 'kind', where, required=cls == 'B')
    if cls == 'B' and kind not in KINDS:
        raise CatalogError(f'{where}: kind {kind!r} is not one of {KINDS}')
    if cls != 'B' and kind:
        raise CatalogError(f'{where}: only class B has a kind')
    summary = _text(row, 'summary', where)
    if len(summary) > SUMMARY_MAX or '\n' in summary:
        raise CatalogError(f'{where}: summary must be one line of at most {SUMMARY_MAX} characters')
    moves_to = _text(row, 'moves_to', where, required=cls == 'C')
    card = _text(row, 'card', where, required=cls == 'C')
    return Setting(
        name=name,
        cls=cls,
        group=_text(row, 'group', where),
        default=_text(row, 'default', where, required=False),
        summary=summary,
        detail=_text(row, 'detail', where, required=False).strip(),
        service=_text(row, 'service', where),
        kind=kind,
        moves_to=moves_to,
        card=card,
        active=_flag(row, 'active', where, cls),
    )


def _pattern(row: dict[str, object]) -> Pattern:
    prefix = _text(row, 'prefix', 'a [[pattern]] row')
    where = f'[[pattern]] {prefix}'
    if not _PREFIX_RE.match(prefix):
        raise CatalogError(f'{where}: a prefix is upper case and ends in an underscore')
    cls = _text(row, 'class', where)
    if cls not in CLASSES:
        raise CatalogError(f'{where}: class {cls!r} is not one of {CLASSES}')
    return Pattern(
        prefix=prefix,
        source=_text(row, 'source', where),
        cls=cls,
        summary=_text(row, 'summary', where),
        card=_text(row, 'card', where, required=cls in {'C', 'D'}),
    )


def parse(text: str) -> Catalog:
    """The catalog of a TOML text, checked: unique names, known classes and kinds, short summaries."""
    document = tomllib.loads(text)
    settings = tuple(_setting(row) for row in document.get('setting', []))
    patterns = tuple(_pattern(row) for row in document.get('pattern', []))
    internal = tuple(
        Internal(
            name=_text(row, 'name', 'an [[internal]] row'),
            reason=_text(row, 'reason', f'[[internal]] {row.get("name", "?")}'),
        )
        for row in document.get('internal', [])
    )
    seen: set[str] = set()
    for name in [s.name for s in settings] + [i.name for i in internal]:
        if name in seen:
            raise CatalogError(f'{name} is in the catalog twice')
        seen.add(name)
    return Catalog(settings, patterns, internal)


def load(path: Path = CATALOG) -> Catalog:
    return parse(path.read_text(encoding='utf-8'))


_ROUTE_RE = re.compile(r'\b((?:GET|POST|PUT|PATCH|DELETE) /[^\s,;)`]*[^\s,;).`])')


def _escape_prose(text: str) -> str:
    """Prose for MDX: braces and angle brackets outside a code span would start JSX. A route
    (``GET /curation/projects/{project}/x``) goes into a code span first, so its braces stay a
    path the docs check can read."""
    parts = re.split(r'(`[^`]*`)', text)
    parts = [p if i % 2 else _ROUTE_RE.sub(r'`\1`', p) for i, p in enumerate(parts)]
    text = ''.join(parts)
    parts = re.split(r'(`[^`]*`)', text)
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append(part)
        else:
            out.append(
                part.replace('\\', '\\\\')
                .replace('{', '\\{')
                .replace('}', '\\}')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
            )
    return ''.join(out)


def _cell(text: str) -> str:
    return _escape_prose(text).replace('|', '\\|')


def _code(value: str) -> str:
    if not value:
        return 'unset'
    fence = '``' if '`' in value else '`'
    return f'{fence}{value.replace("|", "\\|")}{fence}'


def _paragraphs(detail: str) -> list[str]:
    return [' '.join(p.split()) for p in detail.split('\n\n') if p.strip()]


def _groups(rows: list[Setting]) -> list[tuple[str, list[Setting]]]:
    """The rows grouped by ``group``, groups in the order of their first row."""
    grouped: dict[str, list[Setting]] = {}
    for row in rows:
        grouped.setdefault(row.group, []).append(row)
    return list(grouped.items())


def _table(rows: list[Setting], *, with_kind: bool) -> list[str]:
    columns = ['Name', 'Default'] + (['Kind'] if with_kind else []) + ['Read by', 'What it does']
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for row in rows:
        cells = [_code(row.name), _code(row.default)]
        if with_kind:
            cells.append(row.kind)
        # an image reference such as valkey/valkey:9.2.1 reads like a key to the secret scan; an MDX comment
        # in the last cell is the scan's inline allow marker and renders nothing
        allow = ' {/* gitleaks:allow */}' if row.kind == 'image' else ''
        cells += [_cell(row.service), _cell(row.summary) + allow]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def _families(patterns: list[Pattern]) -> list[str]:
    """Names built from a dataclass field: the prefix, then the field name in upper case."""
    if not patterns:
        return []
    lines = ['### Families of names', '', '| Prefix | Fields of | What it does |', '|---|---|---|']
    lines += [
        f'| {_code(p.prefix + "<FIELD>")} | {_code(p.source)} | {_cell(p.summary)} |'
        for p in patterns
    ]
    return [*lines, '']


def _details(rows: list[Setting]) -> list[str]:
    lines: list[str] = []
    for row in rows:
        paragraphs = _paragraphs(row.detail)
        if not paragraphs:
            continue
        lines.append(f'**{_code(row.name)}**')
        lines.append('')
        for paragraph in paragraphs:
            lines.append(_escape_prose(paragraph))
            lines.append('')
    return lines


def _section(
    title: str, rows: list[Setting], patterns: list[Pattern], *, with_kind: bool
) -> list[str]:
    lines: list[str] = []
    for group, members in _groups(rows):
        lines += [f'### {_cell(group)}', '', *_table(members, with_kind=with_kind), '']
        lines += _details(members)
    lines += _families(patterns)
    return [f'## {title}', '', *lines] if lines else []


def render_page(catalog: Catalog) -> str:
    """The reference page: starter settings, operator settings, settings moving into the app, secrets."""
    a = [s for s in catalog.settings if s.cls == 'A']
    b = [s for s in catalog.settings if s.cls == 'B']
    c = [s for s in catalog.settings if s.cls == 'C']
    secrets = [s for s in a + b if _SECRET_NAME_RE.search(s.name)]
    out = [
        '---',
        'sidebar_position: 3',
        'title: Environment reference',
        '---',
        '',
        f'{{/* Generated by {SCRIPT_REL} from {CATALOG_REL}; edit the catalog, not this page. */}}',
        '',
        '# Environment reference',
        '',
        'Every environment variable the product reads, with its default. The starter `.env` holds only',
        'the first section; everything else has a safe default and is set only when you have a reason.',
        'Product choices a person changes while using the app are settings in the app, not variables',
        '(the third section lists the ones that moved). Secrets are files under `secrets/`, never',
        'values in `.env` (the last section lists them).',
        '',
    ]
    out += _section(
        'Starter settings', a, [p for p in catalog.patterns if p.cls == 'A'], with_kind=False
    )
    out += _section(
        'Operator settings', b, [p for p in catalog.patterns if p.cls == 'B'], with_kind=True
    )
    if c:
        out += ['## Moving into the app in 0.8.0', '']
        out += [
            'These are set in the app (Settings), with the same default. The variable is read until the',
            'upgrade has imported its value, then it is refused at start with the place it moved to.',
            '',
        ]
        out += ['| Name | Moves to | What it does |', '|---|---|---|']
        out += [f'| {_code(s.name)} | {_cell(s.moves_to)} | {_cell(s.summary)} |' for s in c]
        out += [
            f'| {_code(p.prefix + "<FIELD>")} | {_cell(p.source)} | {_cell(p.summary)} |'
            for p in catalog.patterns
            if p.cls == 'C'
        ] + ['']
    if secrets:
        out += ['## Secrets', '']
        out += [
            'A secret is a file, never an environment value. Compose mounts the files of `secrets/`',
            '(the folder `OP_SECRETS_DIR` names) into the containers; these variables name where.',
            '',
            '| Name | Default | What it does |',
            '|---|---|---|',
        ]
        out += [f'| {_code(s.name)} | {_code(s.default)} | {_cell(s.summary)} |' for s in secrets]
        out.append('')
    return '\n'.join(out).rstrip('\n') + '\n'


_TEMPLATE_GROUP_TITLES = {
    'Install': 'Install',
    'Network': 'Network',
    'GPUs': 'GPUs (nvidia-smi index; a list such as 0,2 where noted)',
    'Storage': 'Storage',
    'Models': 'Models',
}


def render_template(catalog: Catalog) -> str:
    """The starter ``env.template``: class A only. A name is commented out with its default, unless
    the row is ``active`` (then the line sets it); a default that is a sentence, not a value, leaves
    the line empty and goes into the comment."""
    a = [s for s in catalog.settings if s.cls == 'A']
    out = [
        '# OpenProcessor starter settings. Copy to .env (the installer does), or run ./scripts/setup.sh.',
        '# Every other setting has a safe default; each is documented in the environment reference',
        '# (docs-site/docs/configuration/environment-reference.mdx). Secrets are files under secrets/.',
        '# A running container keeps the values it started with; apply edits with `make dev-up`.',
    ]
    for group, rows in _groups(a):
        out += ['', f'# --- {_TEMPLATE_GROUP_TITLES.get(group, group)} ---']
        for row in rows:
            literal = bool(row.default) and ' ' not in row.default
            note = '' if literal or not row.default else f' Default: {row.default}.'
            out.append(f'# {row.summary}{note}')
            value = row.default if literal else ''
            out.append(f'{"" if row.active else "# "}{row.name}={value}')
    return '\n'.join(out) + '\n'


def render_managed_keys(catalog: Catalog) -> str:
    """The bash array of the names the installer computes (class B, kind managed), in catalog order."""
    keys = [s.name for s in catalog.settings if s.cls == 'B' and s.kind == 'managed']
    lines = [
        '#!/bin/bash',
        f'# Generated by {SCRIPT_REL} from {CATALOG_REL}; edit the catalog, not this file.',
        '# The settings the installer computes from the host (footprint, sizing, GPU plan, VLM catalog,',
        '# TLS state): it keeps their values in .install/managed.env, not in the .env a person edits.',
        '# shellcheck disable=SC2034 # read by the files that source this one',
        'ENV_MANAGED_KEYS=(',
        *[f'    {key}' for key in keys],
        ')',
    ]
    return '\n'.join(lines) + '\n'


def outputs(catalog: Catalog) -> dict[Path, str]:
    """Every generated file and its text."""
    return {
        TEMPLATE: render_template(catalog),
        PAGE: render_page(catalog),
        MANAGED_KEYS: render_managed_keys(catalog),
    }


def _rel(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def run(*, check_only: bool, catalog_path: Path = CATALOG) -> int:
    rendered = outputs(load(catalog_path))
    stale = [p for p, text in rendered.items() if not p.exists() or p.read_text('utf-8') != text]
    if check_only:
        for path in stale:
            sys.stderr.write(
                f'{_rel(path)} is out of sync with {CATALOG_REL}; re-run: python3 {SCRIPT_REL}\n'
            )
        return 1 if stale else 0
    for path, text in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        sys.stdout.write(f'wrote {_rel(path)}\n')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--check', action='store_true', help='Do not write; exit 1 on drift.')
    args = parser.parse_args(argv)
    try:
        return run(check_only=args.check)
    except CatalogError as error:
        sys.stderr.write(f'{CATALOG_REL}: {error}\n')
        return 1


if __name__ == '__main__':
    sys.exit(main())
