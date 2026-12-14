#!/usr/bin/env python3
"""Check the documentation against the code.

Ten checks, each reporting every miss (not just the first):

* routes  - every ``METHOD /path`` written in a doc exists in the generated
  OpenAPI (``contracts/openapi/*.json``) or, for non-curation routes, in the
  assembled FastAPI app.
* env     - every ``OP_*`` token written in a doc exists in code, ``env.template``,
  compose files or the installer scripts.
* compose - every ``${VAR}`` a root compose file reads is assigned in ``env.template``
  (commented counts, a prose mention does not), so an operator can find every knob.
  Names the installer and CLI refuse (``RETIRED_ENV_NAMES``) are exempt.
* template - every non-``OP_`` setting ``env.template`` assigns is read by a compose file,
  script or code, so nothing advertised does nothing.
* cli     - every ``./openprocessor <command>`` in a doc is a command of the CLI, and a
  ``--flag`` written in the same code span appears in the CLI sources.
* make    - every ``make <target>`` in a code span or fenced block is a Makefile target.
* screenshots - every ``<Screenshot name="...">`` names a file under
  ``docs-site/static/img/screenshots/``.
* envfiles - every ``NAME=`` line in a fenced block names a setting some compose file, script or
  code reads (a name the block itself expands as ``$NAME`` is a local shell variable).
* envnames - every non-``OP_`` variable a doc names in a code span, on a line that says env,
  variable or assigns it, is read by a compose file, script or code.
* links   - every relative link resolves to a file, and every ``#anchor`` that
  points into a markdown file matches a heading in that file.

Docs may write project-scoped paths without the ``/curation/projects/{project}``
prefix (the contract doc does); those are resolved against the prefixes below.

Usage:

    python3 scripts/docs/check_docs_vs_code.py            # all checks
    python3 scripts/docs/check_docs_vs_code.py routes env # a subset
    python3 scripts/docs/check_docs_vs_code.py --only docs/CURATION.md README.md

Exit status is 1 when any check finds a miss.
"""

from __future__ import annotations

import collections
import json
import re
import subprocess  # nosec B404 - fixed git invocation, no shell
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

# History and generated files describe things that no longer exist or are
# produced from the code; they are not part of the documentation surface.
_EXCLUDED_FILES = {'CHANGELOG.md'}
_SKIP_DIR_NAMES = {
    '.git',
    '.venv',
    'venv',
    'node_modules',
    '__pycache__',
    '.claude',
    'artifacts_local',
    'build',
    '.docusaurus',
}
_DOC_SUFFIXES = {'.md', '.mdx'}

_METHODS = ('GET', 'POST', 'PUT', 'PATCH', 'DELETE')
_ROUTE_RE = re.compile(r'(?<![A-Za-z])(' + '|'.join(_METHODS) + r')[ \t|`*]+(/[A-Za-z0-9_/{}.\-]*)')
_ENV_RE = re.compile(r'\bOP_[A-Z0-9]+(?:_[A-Z0-9]+)*\b(?![_*<{])')

# Docs of side-car services describe those services' own HTTP surface, and the
# README documents Triton's management API. Neither is an OpenProcessor route.
_EXTERNAL_DOC_PREFIXES = ('docker/',)
_EXTERNAL_ROUTE_PREFIXES = ('/v2/',)

# Resolution prefixes for abbreviated paths, tried in order.
_ROUTE_PREFIXES = ('', '/curation', '/curation/projects/{project}')

# Routes the Rust front serves that no generated contract holds (the front's own routes are not in
# the Python OpenAPI): ``(METHOD, path)`` from ``contracts/json/front_routes.json``.
_FRONT_ROUTES = tuple(
    (route['method'], route['path'])
    for route in json.loads((REPO_ROOT / 'contracts' / 'json' / 'front_routes.json').read_text())[
        'routes'
    ]
)

_CODE_ENV_ROOTS = (
    'src',
    'engine/crates/frame_engine/src',
    'scripts',
    'docker',
    'openprocessor',
    'config_templates',
    'frontend/e2e',
    'frontend/scripts',
)
_CODE_ENV_FILES = (
    'env.template',
    'setup-openprocessor.sh',
    'docker-compose.yml',
    'docker-compose.dev.yml',
    'docker-compose.gpu-arbiter.yml',
    'docker-compose.quarantine.yml',
    'docker-compose.home.yml',
    'Makefile',
    'Dockerfile',
)
# Test harness files that read a documented variable (CONTRIBUTING.md names OP_TEST_DATABASE_URL
# and OP_TEST_EVENTS_DATABASE_URL, which the database fixtures read; docker/test/README.md names
# the GPU tier's model-server address, which the GPU tier reads; no code under the scanned
# roots does). The whole of tests/ is not scanned: a variable only a test reads should still be
# named here on purpose.
_TEST_ENV_FILES = (
    'tests/fixtures/postgres.py',
    'tests/fixtures/postgres_events.py',
    'tests/fixtures/seed_cache.py',
    'tests/fixtures/seed_server.py',
    'tests/gpu/test_gpu_decode_parity.py',
    # The Rust engine's GPU and numerics tiers: CUDAKIT_REQUIRE_GPU and OP_NUMERICS_MEASURE are read by
    # their test harnesses, which the engine READMEs name as the way to run them. The GPU tests of the
    # OCR and encoder crates read OP_REAL_DET_DIR and OP_REAL_REC_DIR the same way (the second through its bench).
    'engine/crates/yolors/tests/device_gpu.rs',
    'engine/crates/gpu_nn/tests/common/mod.rs',
    'engine/crates/ppocr_rs/benches/shape_cost.rs',
    'engine/crates/ppocr_rs/tests/fp16_real_gpu.rs',
    'engine/crates/vit_rs/tests/fp16_gpu.rs',
)

_STATE: dict[str, list[Path] | None] = {'only': None}


def _rel(path: Path) -> Path:
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def _tracked_paths() -> set[Path] | None:
    """Paths git tracks, or ``None`` outside a git checkout.

    Untracked local files (private notes, gitignored artifacts) are not part
    of the published documentation, so the checks ignore them.
    """
    try:
        out = subprocess.run(  # nosec B603 B607
            ['git', 'ls-files', '-z'], cwd=REPO_ROOT, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {REPO_ROOT / p for p in out.decode().split('\0') if p}


def doc_files() -> list[Path]:
    """Every doc file the checks apply to (or only ``--only`` paths)."""
    only = _STATE['only']
    if only is not None:
        return list(only)
    files: list[Path] = []
    tracked = _tracked_paths()
    for path in REPO_ROOT.rglob('*'):
        if path.suffix not in _DOC_SUFFIXES and path.suffix != '.json':
            continue
        if tracked is not None and path not in tracked:
            continue
        rel = path.relative_to(REPO_ROOT)
        if set(rel.parts) & _SKIP_DIR_NAMES:
            continue
        if path.suffix == '.json':
            # Diagram specs are the only json that carries prose.
            if 'architecture-diagrams' not in rel.parts:
                continue
        elif path.name in _EXCLUDED_FILES:
            continue
        if rel.parts[0] == 'tests' or rel.parts[:2] == ('docs', 'security'):
            continue
        files.append(path)
    return sorted(files)


def _norm(path: str) -> str:
    path = path.rstrip('.,;:)').rstrip('/') or '/'
    return re.sub(r'\{[^}]*\}', '{}', path)


def known_routes() -> set[tuple[str, str]]:
    """``(METHOD, normalised path)`` from the OpenAPI contract, the app and the front's own routes."""
    routes: set[tuple[str, str]] = {(method, _norm(path)) for method, path in _FRONT_ROUTES}
    for spec in sorted((REPO_ROOT / 'contracts' / 'openapi').glob('*.json')):
        for path, ops in json.loads(spec.read_text())['paths'].items():
            for method in ops:
                if method.upper() in _METHODS:
                    routes.add((method.upper(), _norm(path)))
    sys.path.insert(0, str(REPO_ROOT))
    from fastapi.routing import APIRoute, iter_route_contexts

    from src.main import app

    for route in iter_route_contexts(app.routes):
        if (
            isinstance(route.original_route, APIRoute)
            and route.path is not None
            and route.methods is not None
            and not route.path.startswith('/curation')
        ):
            for method in route.methods & set(_METHODS):
                routes.add((method, _norm(route.path)))
    return routes


def route_mentions(text: str) -> list[tuple[str, str]]:
    found = []
    for m in _ROUTE_RE.finditer(text):
        path = m.group(2)
        if path == '/' or path.startswith('//'):
            continue
        found.append((m.group(1), _norm(path.split('?')[0])))
    return found


def check_routes() -> list[str]:
    known = known_routes()
    errors = []
    for doc in doc_files():
        if _is_design_doc(doc) or _rel(doc).as_posix().startswith(_EXTERNAL_DOC_PREFIXES):
            continue
        text = doc.read_text(encoding='utf-8', errors='replace')
        for method, path in route_mentions(text):
            if path.startswith(_EXTERNAL_ROUTE_PREFIXES):
                continue
            if any((method, _norm(prefix + path)) in known for prefix in _ROUTE_PREFIXES):
                continue
            errors.append(f'{_rel(doc)}: {method} {path} is not a route')
    return errors


def _env_corpus() -> str:
    parts = []
    for name in (*_CODE_ENV_FILES, *_TEST_ENV_FILES):
        p = REPO_ROOT / name
        if p.is_file():
            parts.append(p.read_text(encoding='utf-8', errors='replace'))
    for root in _CODE_ENV_ROOTS:
        base = REPO_ROOT / root
        for p in base.rglob('*'):
            if not p.is_file() or set(p.relative_to(REPO_ROOT).parts) & _SKIP_DIR_NAMES:
                continue
            if p.suffix in {'.py', '.rs', '.sh', '.mjs', '.yml', '.yaml', '.json', '.toml', ''}:
                parts.append(p.read_text(encoding='utf-8', errors='replace'))
    parts.extend(
        p.read_text(encoding='utf-8', errors='replace')
        for p in REPO_ROOT.glob('docker-compose*.yml')
    )
    return '\n'.join(parts)


def check_env() -> list[str]:
    corpus = _env_corpus()
    errors = []
    for doc in doc_files():
        if _is_design_doc(doc) or {'releases', 'research'} & set(doc.parts):
            continue  # historical notes name the variables of their day
        text = doc.read_text(encoding='utf-8', errors='replace')
        for var in sorted(set(_ENV_RE.findall(text))):
            if var not in corpus:
                errors.append(f'{_rel(doc)}: {var} is not read by any code')  # noqa: PERF401  # the append carries a formatted message built next to its check
    return errors


_COMPOSE_VAR_RE = re.compile(r'(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)')
_TEMPLATE_ASSIGN_RE = re.compile(r'^#?[ \t]*([A-Z][A-Z0-9_]*)=', re.M)
_RETIRED_BLOCK_RE = re.compile(r'RETIRED_ENV_NAMES=\((.*?)\)', re.S)
_WORD_RE = re.compile(r'\w+')


def _template_names() -> set[str]:
    """Names env.template assigns, commented out or not; prose mentions do not count."""
    text = (REPO_ROOT / 'env.template').read_text(encoding='utf-8', errors='replace')
    return set(_TEMPLATE_ASSIGN_RE.findall(text))


def _retired_env_names() -> set[str]:
    """Names the installer and CLI refuse in a .env (renamed); compose may still pass them through."""
    script = REPO_ROOT / 'scripts' / 'lib' / 'retired_env.sh'
    if not script.is_file():
        return set()
    block = _RETIRED_BLOCK_RE.search(script.read_text(encoding='utf-8', errors='replace'))
    return set(block.group(1).split()) if block else set()


def check_compose_vars() -> list[str]:
    documented = _template_names() | _retired_env_names()
    errors = []
    for compose in sorted(REPO_ROOT.glob('docker-compose*.yml')):
        text = compose.read_text(encoding='utf-8', errors='replace')
        for var in sorted(set(_COMPOSE_VAR_RE.findall(text))):
            if var not in documented:
                errors.append(  # noqa: PERF401  # the append carries a formatted message built next to its check
                    f'{_rel(compose)}: ${{{var}}} is not in env.template (commented is fine)'
                )
    return errors


def check_template_names() -> list[str]:
    """A non-OP_ setting in env.template that no compose file, script or code reads is
    advertised but does nothing (OP_ names are covered by tests/test_env_surface.py)."""
    template = (REPO_ROOT / 'env.template').read_text(encoding='utf-8', errors='replace')
    # One pass over each text: `\bNAME\b` matches exactly the `\w+` tokens equal to NAME, so
    # counting tokens once replaces a regex scan of the whole corpus per name.
    in_corpus = collections.Counter(_WORD_RE.findall(_env_corpus()))
    in_template = collections.Counter(_WORD_RE.findall(template))
    errors = []
    for name in sorted(_template_names()):
        if name.startswith('OP_'):
            continue
        if in_corpus[name] <= in_template[name]:
            errors.append(
                f'env.template: {name} is set by no compose file, script or code'
            )  # the append carries a formatted message built next to its check
    return errors


_LINK_RE = re.compile(r'(?<!\!)\]\(([^)\s]+)\)')
_HEADING_RE = re.compile(r'^#{1,6}\s+(.*?)\s*#*\s*$')


def slugify(heading: str) -> str:
    """GitHub-style heading anchor (also what Docusaurus produces)."""
    text = re.sub(r'`([^`]*)`', r'\1', heading)
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'<[^>]+>', '', text).strip().lower()
    text = re.sub(r'[^\w\- ]', '', text, flags=re.UNICODE)
    return text.replace(' ', '-')


def anchors_of(path: Path) -> set[str]:
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.lstrip().startswith('```'):
            in_fence = not in_fence
            continue
        m = None if in_fence else _HEADING_RE.match(line)
        if not m:
            continue
        slug = slugify(m.group(1))
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        anchors.add(slug if n == 0 else f'{slug}-{n}')
    for m in re.finditer(r'\{#([\w\-]+)\}', path.read_text(encoding='utf-8', errors='replace')):
        anchors.add(m.group(1))
    return anchors


def _resolve_link(doc: Path, path_part: str) -> Path | None:
    base = (
        REPO_ROOT / path_part.lstrip('/') if path_part.startswith('/') else doc.parent / path_part
    )
    for cand in (base, base.with_suffix('.md'), base.with_suffix('.mdx')):
        if cand.exists():
            return cand
    return None


def check_links() -> list[str]:
    errors = []
    for doc in doc_files():
        if doc.suffix not in _DOC_SUFFIXES:
            continue
        rel = _rel(doc)
        text = doc.read_text(encoding='utf-8', errors='replace')
        text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        for target in _LINK_RE.findall(text):
            if re.match(r'^[a-z][a-z0-9+.\-]*:', target):
                continue  # http:, https:, mailto:, pathname:, ...
            path_part, _, frag = target.partition('#')
            if path_part.startswith('/') and 'docs-site' in rel.parts:
                continue  # site-absolute routes are validated by the site build
            if not path_part:
                dest: Path = doc
            else:
                resolved = _resolve_link(doc, path_part)
                if resolved is None:
                    errors.append(f'{rel}: link target missing: {target}')
                    continue
                dest = resolved
            is_doc = dest.is_file() and dest.suffix in _DOC_SUFFIXES
            if frag and is_doc and frag not in anchors_of(dest):
                errors.append(f'{rel}: anchor not found: {target}')
    return errors


_DESIGN_DOCS = 'docs/design/'
_CLI_CMD_RE = re.compile(r'(?:\./|`)openprocessor[ \t]+([a-z][a-z-]*)')
_FLAG_RE = re.compile(r'(?<![\w-])(--[a-z][a-z-]*)')
_MAKE_RE = re.compile(r'^[ \t]*(?:\$ )?make[ \t]+([a-z][a-z0-9_-]*)(?![\w*-])', re.M)
_SCREENSHOT_RE = re.compile(r'<Screenshot\b[^>]*?\bname="([^"]+)"')
_FENCE_RE = re.compile(r'```[^\n]*\n(.*?)```', re.S)
_SPAN_RE = re.compile(r'`([^`\n]+)`')
_SHELL_ASSIGN_RE = re.compile(r'^[ \t]*(?:export[ \t]+)?([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*)=', re.M)


def _is_design_doc(path: Path) -> bool:
    """Design notes describe plans, so they name routes and settings that do not exist yet."""
    return _rel(path).as_posix().startswith(_DESIGN_DOCS)


def _user_docs() -> list[Path]:
    """Docs a reader follows (markdown only, no design notes)."""
    return [d for d in doc_files() if d.suffix in _DOC_SUFFIXES and not _is_design_doc(d)]


def _cli_commands() -> set[str]:
    main = (REPO_ROOT / 'openprocessor').read_text(encoding='utf-8').split('main() {', 1)[1]
    labels = re.findall(r'^ {8}([a-z\-| ]+)\)$', main, re.M)
    return {w for label in labels for w in map(str.strip, label.split('|')) if w[0].isalpha()}


def _cli_corpus() -> str:
    paths = [REPO_ROOT / 'openprocessor', REPO_ROOT / 'scripts' / 'setup.sh']
    paths += sorted((REPO_ROOT / 'scripts' / 'lib').glob('*.sh'))
    return '\n'.join(p.read_text(encoding='utf-8', errors='replace') for p in paths if p.is_file())


def check_cli() -> list[str]:
    commands = _cli_commands()
    corpus = _cli_corpus()
    errors: list[str] = []
    for doc in _user_docs():
        for line in doc.read_text(encoding='utf-8', errors='replace').splitlines():
            for m in _CLI_CMD_RE.finditer(line):
                if m.group(1) not in commands:
                    errors.append(
                        f'{_rel(doc)}: ./openprocessor {m.group(1)} is not a command'
                    )  # formatted message built next to its check
                span = line[m.end() :].split('`', 1)[0]
                errors.extend(
                    f'{_rel(doc)}: {flag} is not a flag of ./openprocessor'
                    for flag in _FLAG_RE.findall(span)
                    if flag not in corpus
                )
    return errors


def _code_texts(text: str) -> list[str]:
    return _FENCE_RE.findall(text) + _SPAN_RE.findall(re.sub(_FENCE_RE, '', text))


def check_make_targets() -> list[str]:
    targets = set(re.findall(r'^([A-Za-z][\w-]*):', (REPO_ROOT / 'Makefile').read_text(), re.M))
    errors: list[str] = []
    for doc in _user_docs():
        text = doc.read_text(encoding='utf-8', errors='replace')
        for code in _code_texts(text):
            errors.extend(
                f'{_rel(doc)}: make {name} is not a Makefile target'
                for name in _MAKE_RE.findall(code)
                if name not in targets
            )
    return errors


def check_screenshots() -> list[str]:
    root = REPO_ROOT / 'docs-site' / 'static' / 'img' / 'screenshots'
    errors: list[str] = []
    for doc in _user_docs():
        for name in _SCREENSHOT_RE.findall(doc.read_text(encoding='utf-8', errors='replace')):
            if '<' not in name and not (root / name).is_file():
                errors.append(f'{_rel(doc)}: screenshot {name} has no file under {_rel(root)}')  # noqa: PERF401  # formatted message built next to its check
    return errors


def check_envfiles() -> list[str]:
    corpus = _env_corpus()
    live = REPO_ROOT / 'tests' / 'live'
    if live.is_dir():
        corpus += '\n'.join(
            p.read_text(encoding='utf-8', errors='replace') for p in live.rglob('*.py')
        )
    errors: list[str] = []
    for doc in _user_docs():
        doc_text = doc.read_text(encoding='utf-8', errors='replace')
        for block in _FENCE_RE.findall(doc_text):
            for name in sorted(set(_SHELL_ASSIGN_RE.findall(block))):
                # A shell variable the page itself assigns and then uses, in this or a later block.
                local = re.search(rf'\$\{{?{name}\b', doc_text)
                if (
                    not name.startswith('OP_')
                    and name not in _FOREIGN_ENV_NAMES
                    and not local
                    and not re.search(rf'\b{name}\b', corpus)
                ):
                    errors.append(
                        f'{_rel(doc)}: {name}= is not read by any code'
                    )  # formatted message built next to its check
    return errors


_NAME_SPAN_RE = re.compile(r'`([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?:=[^`\n]*)?`')
_ENV_CONTEXT_RE = re.compile(r'\benv(?:ironment)?\b|\.env\b|variable|\bexport\b|=', re.I)
# Roots beyond _CODE_ENV_ROOTS that read variables (the export scripts, the Triton model parameters,
# the monitoring stack, the frontend build config).
_NAME_EXTRA_ROOTS = ('export', 'models', 'monitoring', 'frontend/src', 'frontend/static')
# Variables that belong to a tool the code does not read itself.
_FOREIGN_ENV_NAMES = frozenset(
    {
        'LD_LIBRARY_PATH',
        # The Packer DigitalOcean plugin reads its API token from this variable (deploy/cloud/digitalocean).
        'DIGITALOCEAN_TOKEN',
    }
)


def check_env_names() -> list[str]:
    """A non-``OP_`` variable a doc names as a variable (an inline code span on a line that says
    env, environment, variable, export or assigns it) must be read by a compose file, script or
    code, or be a known foreign name. Fenced ``NAME=`` lines are ``envfiles``; ``OP_`` names are
    ``env``."""
    parts = [
        _env_corpus(),
        (REPO_ROOT / 'env.template').read_text(encoding='utf-8', errors='replace'),
    ]
    for root in _NAME_EXTRA_ROOTS:
        base = REPO_ROOT / root
        parts.extend(
            p.read_text(encoding='utf-8', errors='replace')
            for p in base.rglob('*')
            if p.is_file()
            and not set(p.relative_to(REPO_ROOT).parts) & _SKIP_DIR_NAMES
            and p.suffix
            in {
                '.py',
                '.sh',
                '.ts',
                '.js',
                '.mjs',
                '.svelte',
                '.yml',
                '.yaml',
                '.json',
                '.pbtxt',
                '',
            }
        )
    corpus = '\n'.join(parts)
    errors: list[str] = []
    for doc in _user_docs():
        if 'releases' in doc.parts:  # historical notes name variables of their day
            continue
        text = re.sub(_FENCE_RE, '', doc.read_text(encoding='utf-8', errors='replace'))
        names = {
            name
            for line in text.splitlines()
            if _ENV_CONTEXT_RE.search(line)
            for name in _NAME_SPAN_RE.findall(line)
        }
        for name in sorted(names):
            if name.startswith('OP_') or name in _FOREIGN_ENV_NAMES:
                continue
            # Case-insensitive: pydantic settings read slow_request_threshold_ms as SLOW_REQUEST_THRESHOLD_MS.
            if not re.search(rf'\b{name}\b', corpus, re.I):
                errors.append(
                    f'{_rel(doc)}: {name} is not read by any code'
                )  # formatted message built next to its check
    return errors


CHECKS = {
    'routes': check_routes,
    'env': check_env,
    'compose': check_compose_vars,
    'template': check_template_names,
    'cli': check_cli,
    'make': check_make_targets,
    'screenshots': check_screenshots,
    'envfiles': check_envfiles,
    'envnames': check_env_names,
    'links': check_links,
}


def set_only(paths: list[Path] | None) -> None:
    _STATE['only'] = paths


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if '--only' in args:
        i = args.index('--only')
        set_only([(REPO_ROOT / a).resolve() for a in args[i + 1 :]])
        args = args[:i]
    names = args or list(CHECKS)
    failed = False
    for name in names:
        errors = CHECKS[name]()
        print(f'{name}: {len(errors)} problem(s)')
        for err in errors:
            print(f'  {err}')
        failed = failed or bool(errors)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
