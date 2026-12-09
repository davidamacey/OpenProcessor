"""The trainer image carries the job runtime and the database layer, not the web stack.

A fresh interpreter, started the way the image starts it (``/app`` holds the trainer's flat
modules and ``src`` side by side), imports ``celery_tasks`` and none of FastAPI, the OpenSearch
client, the services or the routers may be loaded (review R-2). The image also gets the C build
of psycopg like the api image (review R-27); the Dockerfile tests read and parse the `trainer` stage of the root
Dockerfile (no image is built). With ``OP_TRAINER_IMAGE=<tag>`` set, the same probe and the psycopg check also
run in that built image through ``docker run`` from host pytest (the image carries no pytest).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER = REPO_ROOT / 'docker' / 'trainer'

_PROBE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import celery_tasks
banned = ('fastapi', 'starlette', 'opensearchpy', 'tritonclient', 'torch', 'ultralytics')
loaded = sorted({m.split('.')[0] for m in sys.modules if m.split('.')[0] in banned})
layers = sorted(m for m in sys.modules if m.split('.')[:2] in (['src', 'services'], ['src', 'routers']))
print(','.join(loaded) + '|' + ','.join(layers))
"""


def test_importing_the_handler_module_loads_no_web_or_opensearch_code() -> None:
    result = subprocess.run(
        [sys.executable, '-I', '-c', _PROBE, str(REPO_ROOT), str(TRAINER)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip() == '|'


def _stage(name: str) -> str:
    """One stage of the root Dockerfile, by name (the trainer is its ``trainer`` target)."""
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    (stage,) = [b for b in re.split(r'(?m)^FROM ', text) if re.match(rf'\S+.* AS {name}\n', b)]
    return stage


def test_the_dockerfile_builds_psycopg_c_and_runs_it_on_libpq5() -> None:
    # The trainer inherits the compiled runtime site (builder, through runtime-base and ml-base)
    # and the libpq5 of the base stage.
    builder, base = _stage('builder'), _stage('base')
    assert 'libpq-dev' in builder  # the libpq headers psycopg compiles against
    assert 'gcc' in builder
    assert re.search(r'\blibpq5\b', base)
    requirements = (REPO_ROOT / 'requirements.txt').read_text(encoding='utf-8')
    assert re.search(r'(?m)^psycopg\[c\]==\d', requirements)
    assert 'psycopg[binary]' not in requirements
    assert not re.search(
        r'(?m)^psycopg', (TRAINER / 'requirements.txt').read_text(encoding='utf-8')
    )


def test_the_runtime_stage_copies_the_runtime_layers_and_not_the_web_ones() -> None:
    runtime = _stage('trainer')
    copied = re.findall(r'(?m)^COPY\s+(?:--\S+\s+)*(\S+)', runtime)
    for needed in ('src/tasks/runtime/', 'src/db/', 'src/config/', 'src/domain/', 'src/utils/'):
        assert needed in copied
    web = [c for c in copied if c.startswith(('src/routers', 'src/services/', 'src/app'))]
    assert web == ['src/services/training/augmentation_presets.py']  # the shared preset catalog


IMAGE = os.environ.get('OP_TRAINER_IMAGE')
needs_image = pytest.mark.skipif(
    not IMAGE, reason='set OP_TRAINER_IMAGE=<built trainer image tag> to probe the image'
)


def _in_image(*python_args: str) -> str:
    assert IMAGE
    result = subprocess.run(
        ['docker', 'run', '--rm', '--entrypoint', 'python', IMAGE, *python_args],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    return result.stdout.strip()


@needs_image
def test_inside_the_image_psycopg_is_the_c_build() -> None:
    assert _in_image('-c', 'import psycopg; print(psycopg.pq.__impl__)') == 'c'


@needs_image
def test_inside_the_image_the_handler_module_loads_no_web_or_opensearch_code() -> None:
    # /app holds the trainer's flat modules and src side by side (the image's PYTHONPATH).
    assert _in_image('-c', _PROBE, '/app', '/app') == '|'


_SCHEMA_PROBE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import celery_tasks
from celery.signals import worker_init
from src.db import schema_check

def stale():
    raise SystemExit('schema revision is not the code head')

schema_check.require_current_schema = stale
try:
    worker_init.send(sender=None)
except SystemExit as exc:
    print('refused:' + str(exc))
else:
    print('served')
"""


def test_a_stale_schema_stops_the_worker_at_init() -> None:
    result = subprocess.run(
        [sys.executable, '-I', '-c', _SCHEMA_PROBE, str(REPO_ROOT), str(TRAINER)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip() == 'refused:schema revision is not the code head'


_COMPARE_PROBE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import incumbent_compare
banned = ('fastapi', 'starlette', 'tritonclient', 'torch', 'ultralytics')
loaded = sorted({m.split('.')[0] for m in sys.modules if m.split('.')[0] in banned})
layers = sorted(m for m in sys.modules if m.split('.')[:2] in (['src', 'core'], ['src', 'services']))
print(','.join(loaded) + '|' + ','.join(layers))
"""


def test_the_incumbent_comparison_imports_only_what_the_trainer_image_carries() -> None:
    """``incumbent_compare`` asks the model resolver which server holds the incumbent; the resolver
    and the engine's address (``src.config``) must not drag the web stack into the image."""
    result = subprocess.run(
        [sys.executable, '-I', '-c', _COMPARE_PROBE, str(REPO_ROOT), str(TRAINER)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip() == '|'


def test_the_trainer_image_carries_the_model_resolver() -> None:
    assert 'src/clients/model_server.py ./src/clients/model_server.py' in _stage('trainer')
