"""Every process of the application that logs does it through the redacting setup.

``configure_logging`` (``src/core/logging.py``) masks a reading by name, scrubs the database detail
lines of an error after its traceback is formatted and strips the query string of the access line.
The API calls it at import, a Celery worker through its ``setup_logging`` signal. A script that a
compose service runs with ``python -m scripts.<name>`` is neither: the detection and the VLM worker
ran with structlog's defaults, so a failed write of a reading printed the row in its traceback. The
guard reads the compose files, so a new long-running script is held to the rule when it is added.
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILES = ('docker-compose.yml', 'docker/test/compose.yml')
CONFIGURING = {'configure_logging', 'configure_logging_from_settings'}
EXEMPT = {'scripts.db.migrate': 'a one-shot schema upgrade: it reads and writes no region text'}


def _scripts_run_by(command: Any) -> set[str]:
    tokens = command.split() if isinstance(command, str) else [str(t) for t in command or []]
    return {b for a, b in itertools.pairwise(tokens) if a == '-m' and b.startswith('scripts.')}


def entry_modules() -> set[str]:
    found: set[str] = set()
    for name in COMPOSE_FILES:
        services = yaml.safe_load((ROOT / name).read_text(encoding='utf-8')).get('services', {})
        for service in services.values():
            found |= _scripts_run_by(service.get('command'))
    return found


def _source_of(module: str) -> Path:
    base = ROOT.joinpath(*module.split('.'))
    return base.with_suffix('.py') if base.with_suffix('.py').exists() else base / '__main__.py'


def _configures_logging(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', '')
            if called in CONFIGURING:
                return True
    return False


def test_the_scan_finds_the_detection_and_the_vlm_worker() -> None:
    assert {'scripts.curation.worker', 'scripts.curation.vlm_worker'} <= entry_modules()


def test_every_script_a_compose_service_runs_sets_up_the_redacting_logging() -> None:
    missing = sorted(
        module
        for module in entry_modules() - EXEMPT.keys()
        if not _configures_logging(_source_of(module))
    )
    assert not missing, f'these entry points log without configure_logging: {missing}'
