"""Guard against a mismatch between the code and the env catalog (``src/config/env_catalog.toml``).

The catalog is the one list of every environment variable the product reads (its classes and the files
generated from it are described in ``scripts/codegen/env_reference.py``). Two directions, for every
name, ``OP_*`` or not:

1. **Code to catalog.** Every name the code reads is a catalog row (a ``[[setting]]``, an
   ``[[internal]]`` name that is not a setting, or a name of a ``[[pattern]]`` family) or a key of
   ``RETIRED_ENV`` (read only to refuse it). The readers scanned are the direct reads and the
   ``*_ENV`` / ``*_VAR`` constants of Python, the Rust server's ``op_config::Env`` reads, the
   ``from_env``-built dataclasses, the pydantic ``Settings`` fields, the ``${VAR}`` of the compose files and
   the installer's ``read_env_var``.
2. **Catalog to code.** Every class A, B and C row has a reader in production code (outside tests and
   docs); a C or D row is transitional, so its name is not in ``RETIRED_ENV`` yet.

``env.template`` may only assign names that are catalog rows, so a lane cannot add a variable to the
template alone.
"""

from __future__ import annotations

import functools
import importlib.util
import re
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from scripts.curation.bakeoff.profile import BakeoffProfile
from src.config.detection_profile import DetectionProfile
from src.config.retired_env import RETIRED_ENV
from src.config.settings import Settings


REPO_ROOT = Path(__file__).resolve().parents[1]

_SPEC = importlib.util.spec_from_file_location(
    'env_reference', REPO_ROOT / 'scripts' / 'codegen' / 'env_reference.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
env_reference = importlib.util.module_from_spec(_SPEC)
sys.modules['env_reference'] = env_reference
_SPEC.loader.exec_module(env_reference)

_NAME = r'([A-Z][A-Z0-9_]*)'
_DIRECT_ENV_RE = re.compile(
    r'(?:os\.(?:environ\.get|getenv)|env_(?:str|optional_str|int|float|bool|path|optional_path|raw|is_set|choice))'
    rf"\(\s*['\"]{_NAME}['\"]"
)

# A variable named once in a module-level ``<NAME>_ENV`` or ``<NAME>_VAR`` constant (``= 'OP_...'``) and
# read through it (``env_int(REFRESH_INTERVAL_ENV, ...)``, ``env_bool(UPLOAD_DIRECT_VAR)``).
_ENV_CONSTANT_RE = re.compile(
    rf"^[A-Z0-9_]*_(?:ENV|VAR)(?::\s*Final)?\s*=\s*['\"]{_NAME}['\"]", re.M
)

# First-party Python this repo ships. ``docker/`` holds the side-car container
# sources (the trainer watcher, the test-harness fakes) -- they are not
# importable from ``src/`` but they read variables a deployment has to set,
# so leaving them unscanned would let the trainer's whole env surface drift out
# of the catalog unnoticed.
_SCANNED_ROOTS = ('src', 'scripts', 'docker', 'export')

# The Rust server reads settings through ``op_config::Env``: a literal passed to ``get``, ``require``,
# ``raw``, ``int``, ``float`` or ``boolean`` (``env.require::<u16>("OP_X")``), or a ``const NAME: &str = "OP_X"`` the crate keeps
# its key names in. Only code outside tests counts: a file under ``tests/`` is skipped, and a
# source file is cut at its trailing ``#[cfg(test)]`` module, whose literals are fixtures. A name has an
# underscore: ``.get("UINT8")`` on a map is not an environment read.
_RUST_NAME = r'([A-Z][A-Z0-9]*_[A-Z0-9_]+)'
_RUST_ENV_READ_RE = re.compile(
    rf'\.(?:get|require|raw|int|float|boolean)(?:::<[^>(]*>)?\(\s*"{_RUST_NAME}"'
)
_RUST_ENV_CONSTANT_RE = re.compile(
    rf"\bconst\s+[A-Z0-9_]+\s*:\s*&(?:'static\s+)?str\s*=\s*\"{_RUST_NAME}\""
)
_RUST_SKIP_DIRS = {'target', 'tests'}

_COMPOSE_VAR_RE = re.compile(r'(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)')
_COMPOSE_GLOBS = ('docker-compose*.yml', 'deploy/compose/docker-compose*.yml')
_INSTALLER_READ_RE = re.compile(rf'\bread_env_var\s+(?:"[^"]*"|\S+)\s+"?{_NAME}"?')
_INSTALLER_FILES = ('setup-openprocessor.sh', 'openprocessor')
_TEMPLATE_ASSIGN_RE = re.compile(r'^#?[ \t]*([A-Z][A-Z0-9_]*)=', re.M)

# Where production code (everything but tests and docs) may read a name: direction 2 asks for one hit
# of the name on a non-comment line of these. ``retired_env`` files name a variable only to refuse it.
_PRODUCTION_ROOTS = (
    'src',
    'scripts',
    'docker',
    'export',
    'engine',
    'deploy',
    'config_templates',
    'monitoring',
    'phone',
    'frontend/docker-entrypoint.sh',
    'frontend/nginx',
    'openprocessor',
    'setup-openprocessor.sh',
    'Makefile',
    'Dockerfile',
    'docker-compose.yml',
)
_PRODUCTION_SUFFIXES = {'.py', '.rs', '.sh', '.yml', '.yaml', '.tpl', '.conf', '.toml', '.cu', ''}
_SKIP_DIRS = {'target', 'tests', 'node_modules', '__pycache__', '.git', 'test'}
_SKIP_FILES = {'retired_env.py', 'retired_env.sh', 'Cargo.lock', 'env_catalog.toml'}
_TOKEN_RE = re.compile(r'\b[A-Z][A-Z0-9_]*\b')
_COMMENT_STARTS = ('#', '//', '*', '"""', "'''")


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith(_COMMENT_STARTS)


def _rust_env_vars_read_by_code() -> set[str]:
    found: set[str] = set()
    for path in (REPO_ROOT / 'engine').rglob('*.rs'):
        if _RUST_SKIP_DIRS & set(path.relative_to(REPO_ROOT / 'engine').parts):
            continue
        text = path.read_text(encoding='utf-8', errors='ignore').split('#[cfg(test)]')[0]
        found.update(_RUST_ENV_READ_RE.findall(text))
        found.update(_RUST_ENV_CONSTANT_RE.findall(text))
    return found


def _python_env_vars_read_by_code() -> set[str]:
    found: set[str] = set()
    for root in _SCANNED_ROOTS:
        for path in (REPO_ROOT / root).rglob('*.py'):
            text = path.read_text(encoding='utf-8', errors='ignore')
            found.update(_DIRECT_ENV_RE.findall(text))
            found.update(_ENV_CONSTANT_RE.findall(text))
    return found


def _compose_vars_read() -> set[str]:
    found: set[str] = set()
    for pattern in _COMPOSE_GLOBS:
        for path in REPO_ROOT.glob(pattern):
            for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
                if not _is_comment(line):
                    found.update(_COMPOSE_VAR_RE.findall(line))
    return found


def _installer_vars_read() -> set[str]:
    found: set[str] = set()
    paths = [REPO_ROOT / f for f in _INSTALLER_FILES] + list((REPO_ROOT / 'scripts').rglob('*.sh'))
    for path in paths:
        for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not _is_comment(line):
                found.update(_INSTALLER_READ_RE.findall(line))
    return found


def _settings_fields() -> set[str]:
    """The scalar fields of the pydantic ``Settings``: pydantic reads each from the variable of its
    upper-cased name (the nested ``models`` field is not one)."""
    return {
        name.upper()
        for name, field in Settings.model_fields.items()
        if field.annotation in {int, str, bool, float}
    }


def _from_env_derived_vars() -> set[str]:
    derived = set()
    for f in fields(DetectionProfile):
        for prefix in ('OP_INGEST_PRIMARY_', 'OP_INGEST_SECONDARY_', 'OP_REGION_DETECTION_'):
            derived.add(f'{prefix}{f.name.upper()}')
    for f in fields(BakeoffProfile):
        derived.add(f'OP_BAKEOFF_PROFILE_{f.name.upper()}')
    # CurationConfig.from_env uses manual per-field keys (not always the
    # field name uppercased, e.g. source_path_aliases -> OP_SOURCE_PATH_ALIASES)
    # -- regex-scan the classmethod's own source for the literal keys it
    # passes to its _str/_path/_int/_float/_bool helpers, rather than guessing.
    curation_src = (REPO_ROOT / 'src/config/curation.py').read_text()
    for m in re.finditer(r"_(?:str|path|int|float|bool)\(\s*'([A-Z0-9_]+)'", curation_src):
        derived.add(f'OP_{m.group(1)}')
    return derived


def _names_read_by_code() -> set[str]:
    """Every name a reader of the code names, before the catalog is asked about it."""
    return (
        _python_env_vars_read_by_code()
        | _rust_env_vars_read_by_code()
        | _compose_vars_read()
        | _installer_vars_read()
        | _settings_fields()
        | _from_env_derived_vars()
    )


@functools.cache
def _production_tokens() -> frozenset[str]:
    """Every upper-case token on a non-comment line of production code: a name that is a reader's own."""
    tokens: set[str] = set()
    for root in _PRODUCTION_ROOTS:
        base = REPO_ROOT / root
        paths = [base] if base.is_file() else sorted(p for p in base.rglob('*') if p.is_file())
        for path in paths:
            relative = path.relative_to(REPO_ROOT)
            if path.name in _SKIP_FILES or _SKIP_DIRS & set(relative.parts[:-1]):
                continue
            if path.suffix not in _PRODUCTION_SUFFIXES:
                continue
            for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
                if not _is_comment(line):
                    tokens.update(_TOKEN_RE.findall(line))
    return frozenset(tokens)


def names_missing_from_catalog(code_names: set[str], catalog: Any) -> list[str]:
    """Direction 1: the names code reads that no catalog row, pattern or retired entry covers."""
    covered = catalog.names() | {i.name for i in catalog.internal} | set(RETIRED_ENV)
    prefixes = tuple(p.prefix for p in catalog.patterns)
    return sorted(n for n in code_names if n not in covered and not n.startswith(prefixes))


def rows_without_a_reader(catalog: Any, read_names: set[str]) -> list[str]:
    """Direction 2: the A, B and C rows nothing in production code reads."""
    return sorted(
        s.name for s in catalog.settings if s.cls in {'A', 'B', 'C'} and s.name not in read_names
    )


def _real_catalog() -> Any:
    return env_reference.load()


def test_the_rust_scan_finds_the_storage_settings_and_ignores_test_fixtures() -> None:
    found = _rust_env_vars_read_by_code()
    assert {'OP_LANDING_ROOT', 'OP_SOURCE_ROOT'} <= found
    # op_config's own tests read made-up names such as OP_PORT and OP_ABSENT.
    assert not {'OP_PORT', 'OP_ABSENT', 'OP_BAD'} & found


def test_the_scans_read_names_without_the_op_prefix() -> None:
    found = _names_read_by_code()
    # a pydantic field, a TritonModelConfig read, a compose ${VAR} and an installer read_env_var
    assert {'LOG_LEVEL', 'YOLO_MODEL', 'PE_CROP_SIZE', 'API_PORT', 'VLM_CATALOG_ID'} <= found


def test_a_rust_map_lookup_is_not_an_environment_read() -> None:
    assert not {'BOOL', 'UINT8', 'FOGRA39'} & _rust_env_vars_read_by_code()


def test_a_catalog_without_a_name_the_code_reads_is_refused() -> None:
    catalog = env_reference.parse(
        '[[setting]]\nname = "OP_ONLY_ONE"\nclass = "B"\nkind = "tuning"\ngroup = "g"\n'
        'summary = "s"\nservice = "api"\n'
    )
    missing = names_missing_from_catalog({'OP_ONLY_ONE', 'YOLO_MODEL'}, catalog)
    assert missing == ['YOLO_MODEL']


def test_a_pattern_family_and_an_internal_name_and_a_retired_name_are_covered() -> None:
    catalog = env_reference.parse(
        '[[pattern]]\nprefix = "OP_FAMILY_"\nsource = "X"\nclass = "B"\nsummary = "s"\n'
        '[[internal]]\nname = "FAKE_PORT"\nreason = "a test fixture"\n'
    )
    retired = next(iter(RETIRED_ENV))
    assert names_missing_from_catalog({'OP_FAMILY_A', 'FAKE_PORT', retired}, catalog) == []


def test_a_catalog_row_nothing_reads_is_refused() -> None:
    catalog = env_reference.parse(
        '[[setting]]\nname = "OP_NOBODY_READS_THIS"\nclass = "B"\nkind = "tuning"\ngroup = "g"\n'
        'summary = "s"\nservice = "api"\n'
        '[[setting]]\nname = "OP_GONE_CARD"\nclass = "D"\ngroup = "g"\nsummary = "s"\nservice = "api"\n'
    )
    assert rows_without_a_reader(catalog, {'OP_SOMETHING_ELSE'}) == ['OP_NOBODY_READS_THIS']


def test_every_env_var_read_by_code_is_a_catalog_row() -> None:
    missing = names_missing_from_catalog(_names_read_by_code(), _real_catalog())
    assert not missing, (
        f'variables read by {", ".join(_SCANNED_ROOTS)}, engine/, the compose files and the installer '
        f'that are not rows of src/config/env_catalog.toml (add a [[setting]], or an [[internal]] '
        f'with its reason): {missing}'
    )


def test_every_catalog_row_is_read_by_code() -> None:
    read = set(_production_tokens()) | _names_read_by_code()
    orphaned = rows_without_a_reader(_real_catalog(), read)
    assert not orphaned, (
        f'rows of src/config/env_catalog.toml that no production code reads (stale or renamed?): {orphaned}'
    )


def test_a_moved_or_deleted_row_is_not_yet_a_retired_name() -> None:
    """C and D rows are transitional: when the card is done the row goes and the name is retired."""
    both = sorted(
        s.name for s in _real_catalog().settings if s.cls in {'C', 'D'} and s.name in RETIRED_ENV
    )
    assert not both, (
        f'catalog rows of a moved or deleted name that RETIRED_ENV already refuses: {both}'
    )


def test_a_retired_name_is_not_a_setting_row() -> None:
    both = sorted(n for n in _real_catalog().names() if n in RETIRED_ENV)
    assert not both, f'a retired name has a catalog row: {both}'


_SECRET_NAME_RE = re.compile(r'(PASSWORD|TOKEN|SECRET|API_KEY)$')


def test_no_setting_row_holds_a_secret_value() -> None:
    """A secret is a file under ``secrets/`` (the Docker secrets ``_FILE`` convention), never an environment
    value: no row whose name ends in ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``API_KEY`` (the file variants end in
    ``_FILE``, ``__FILE`` or ``_PATH`` and so do not match). A developer row is a person's own shell variable for a
    command-line client, never written to ``.env`` and never read by the server."""
    holders = sorted(
        s.name
        for s in _real_catalog().settings
        if _SECRET_NAME_RE.search(s.name) and getattr(s, 'kind', '') != 'developer'
    )
    assert not holders, f'catalog rows that take a secret as a value (use a file): {holders}'


def test_env_template_assigns_only_catalog_rows() -> None:
    """A lane that adds a variable adds its row; the template alone is not a place to document one."""
    catalog = _real_catalog()
    template = (REPO_ROOT / 'env.template').read_text(encoding='utf-8')
    assigned = set(_TEMPLATE_ASSIGN_RE.findall(template))
    prefixes = tuple(p.prefix for p in catalog.patterns)
    unknown = sorted(n for n in assigned if n not in catalog.names() and not n.startswith(prefixes))
    assert not unknown, f'env.template assigns names that are not catalog rows: {unknown}'


def test_the_starter_template_holds_class_a_only() -> None:
    """The starter holds the class A names, at most 25, each under a one-line comment."""
    catalog = _real_catalog()
    lines = (REPO_ROOT / 'env.template').read_text(encoding='utf-8').splitlines()
    assigned = [m.group(1) for line in lines if (m := _TEMPLATE_ASSIGN_RE.match(line))]
    class_a = {s.name for s in catalog.settings if s.cls == 'A'}
    assert len(assigned) == len(set(assigned)), 'a name is assigned twice'
    assert set(assigned) == class_a, (
        f'not class A: {sorted(set(assigned) - class_a)}; missing: {sorted(class_a - set(assigned))}'
    )
    assert len(assigned) <= 25
    for index, line in enumerate(lines):
        if _TEMPLATE_ASSIGN_RE.match(line):
            above = lines[index - 1] if index else ''
            message = f'{line!r} has no comment line above it'
            assert above.startswith('# '), message
            assert not _TEMPLATE_ASSIGN_RE.match(above), message


def test_the_catalog_has_class_a_rows_and_every_row_a_group() -> None:
    catalog = _real_catalog()
    assert [s for s in catalog.settings if s.cls == 'A'], 'the starter template needs class A rows'
    assert all(s.group for s in catalog.settings)


def test_bakeoff_profile_rows_name_real_fields() -> None:
    """``OP_BAKEOFF_PROFILE_<FIELD>`` rows must be real fields.

    The prefix is a pattern family, so the code-to-catalog direction does not ask for each field;
    this keeps the rows honest when a BakeoffProfile field is removed.
    """
    fields_ = {f'OP_BAKEOFF_PROFILE_{f.name.upper()}' for f in fields(BakeoffProfile)}
    rows = {n for n in _real_catalog().names() if n.startswith('OP_BAKEOFF_PROFILE_')}
    assert rows, 'the catalog should show at least one OP_BAKEOFF_PROFILE_<FIELD> row'
    assert rows <= fields_, sorted(rows - fields_)
    assert 'OP_BAKEOFF_PROFILE_CLASS_FILTER' in rows


def test_no_env_var_names_a_project_resource() -> None:
    """Every project's index names and data paths come from its persisted
    record (``resources_for_new``), ``default`` included: no env var may
    configure one project's index or registry/export/upload/eval path."""
    retired = {
        'OP_IMAGES_INDEX',
        'OP_ITEMS_INDEX',
        'OP_LABELS_CONFIRMED_INDEX',
        'OP_CLASSES_INDEX',
        'OP_CLUSTERS_INDEX',
        'OP_SETTINGS_INDEX',
        'OP_UMAP_STATE_INDEX',
        'OP_UMAP_VIZ_STATE_INDEX',
        'OP_ITEMS_INDEX_OVERRIDE',
        'OP_REGISTRY_PATH',
        'OP_EXPORT_ROOT',
        'OP_UPLOAD_ROOT',
        'OP_BAKEOFF_EVAL_ROOT',
    }
    assert not (retired & _from_env_derived_vars())
    assert not (retired & _real_catalog().names())
    offenders = sorted(
        f'{path.relative_to(REPO_ROOT)}: {var}'
        for root in ('src', 'scripts', 'docker')
        for path in (REPO_ROOT / root).rglob('*')
        if path.is_file() and path.suffix in {'.py', '.yml', '.yaml', '.sh'}
        for var in retired
        if re.search(rf'\b{var}\b', path.read_text(encoding='utf-8', errors='replace'))
    )
    assert offenders == []


def test_the_mail_account_is_a_server_setting_and_only_its_password_file_reaches_the_sender() -> (
    None
):
    """The mail account is the email section of the server settings, so no ``OP_SMTP_*`` account variable is
    passed to a service; only the periodic worker (the one that sends) is given the password file and the mount of
    its folder, and the API never is."""
    from tests.compose._helpers import _load_yaml

    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']

    def env_of(name: str) -> dict[str, str]:
        raw = services[name]['environment']
        return dict(item.split('=', 1) for item in raw)

    for name in ('api-py', 'periodic-worker'):
        passed = {v for v in env_of(name) if v.startswith('OP_SMTP_')}
        assert passed <= {'OP_SMTP_PASSWORD_FILE'}, (name, passed)
    assert 'OP_SMTP_PASSWORD_FILE' in _real_catalog().names()
    assert not {n for n in _real_catalog().names() if n.startswith('OP_SMTP_')} - {
        'OP_SMTP_PASSWORD_FILE'
    }
    assert 'OP_SMTP_PASSWORD_FILE' not in env_of('api-py')
    assert env_of('periodic-worker')['OP_SMTP_PASSWORD_FILE'] == '/run/secrets/op_smtp/password'
    mounting = sorted(
        name
        for name, service in services.items()
        if any('/run/secrets/op_smtp' in str(v) for v in service.get('volumes') or [])
    )
    assert mounting == ['periodic-worker']


def test_the_opentranscribe_token_file_is_documented_and_mounted_where_the_address_is_set() -> None:
    """Every service that is given ``OP_TRANSCRIBE_URL`` also gets ``OP_TRANSCRIBE_TOKEN_FILE`` and the read-only
    mount of the token's folder (nothing signs in with a token, so each caller reads the file itself)."""
    from tests.compose._helpers import _load_yaml

    assert 'OP_TRANSCRIBE_TOKEN_FILE' in _real_catalog().names()
    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']

    def names(service: dict[str, Any]) -> set[str]:
        raw = service.get('environment') or []
        return {str(item).split('=', 1)[0] for item in raw}  # a mapping iterates its keys

    callers = {n for n, s in services.items() if 'OP_TRANSCRIBE_URL' in names(s)}
    assert callers
    for name in callers:
        service = services[name]
        assert 'OP_TRANSCRIBE_TOKEN_FILE' in names(service), name
        assert any(
            str(v).endswith('/transcribe:/run/secrets/op_transcribe:ro')
            for v in service.get('volumes') or []
        ), name
