"""The slim API image is enough for every service that runs on them.

The API image carries the runtime set only (requirements.txt): no PyTorch, Ultralytics, ONNX
Runtime, CuPy, OpenCLIP, timm, OpenCV, pandas, seaborn, Matplotlib or hdbscan. Two checks prove
the code asks for none of them where it runs on that image:

1. A child process refuses those names (``sys.modules[name] = None``, which makes ``import`` raise
   ``ImportError`` and ``importlib.util.find_spec(name)`` return ``None``, as in an image without
   the package; a ``sys.meta_path`` finder that raises would break libraries such as Transformers
   that probe with ``find_spec``) and imports the app, every Celery task module, the worker entry
   points and every module a compose service of the API image names in its command.
2. A static scan: no file the API image ships imports a blocked name unless it is on the written
   list below, each entry with the queue or image that runs it. The list is checked in both
   directions, so an entry for code that no longer imports a blocked name fails.

Python docs: https://docs.python.org/3/reference/import.html#the-module-cache (a ``None`` entry
in ``sys.modules`` makes the import raise ``ModuleNotFoundError``/``ImportError``).
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess  # nosec B404 - fixed argv, the project interpreter
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from _scan import parsed, text


REPO_ROOT = Path(__file__).resolve().parents[1]

# INTERFACE.md (chapter S) section 6, rule 2, plus beat_this: the render image's own package.
BLOCKED = (
    'torch',
    'torchvision',
    'ultralytics',
    'onnxruntime',
    'cupy',
    'open_clip',
    'timm',
    'cv2',
    'pandas',
    'seaborn',
    'matplotlib',
    'hdbscan',
    'beat_this',
)

# Entry points that are not compose commands: the curation worker CLIs, the migration runner.
_ENTRY_MODULES = (
    'src.main',
    'scripts.curation.worker',
    'scripts.curation.vlm_worker',
    'scripts.db.migrate',
)

# Services on this image are covered by the closure (compose `image:` starts with it).
_COVERED_IMAGES = ('${OP_API_IMAGE',)

# Files of the API image that import a blocked name lazily, and what runs them. A prefix ending in
# `/` names a package; `_EXCEPT` carves out what the API reaches inside it.
RUNS_ELSEWHERE: dict[str, str] = {
    'src/services/curation/probe_models.py': 'curation-probe-worker (ml image), queue gpu_probe',
    'src/services/models/model_export.py': (
        'model-export-worker (export image), queue gpu_export: validate_pytorch_model'
    ),
    'src/services/library/render/beats.py': (
        'library-render (render image), queue media_render: beat_this_tracker'
    ),
    'scripts/curation/bakeoff/': 'curation-evaluator (ml image), queue gpu_eval',
    'examples/bakeoff/': 'curation-evaluator (ml image), queue gpu_eval: bake-off profile backends',
    'scripts/curation/seed_docs_run_results.py': (
        'docs-screenshot seeding, run by `docker exec` in the ml image (matplotlib)'
    ),
    'scripts/bench/_eval_sets_edited.py': (
        'the OpenCV frame readers run in the completeness kit (ml image); the API and export images '
        'carry the module only for the health set builder, which calls edit_image (Pillow) and no reader'
    ),
    'src/services/curation/clustering/backend.py': (
        'the opt-in GPU clustering overlay (deploy/compose/docker-compose.gpu-clustering.yml): cupy is '
        'imported only after cuml, inside the same try/except'
    ),
}
# The API's bake-off router imports only the stdlib-only profile module of the package.
_EXCEPT = frozenset({'scripts/curation/bakeoff/profile.py'})

# Named by a compose command but not importable on its own; the static scan still covers each.
_NOT_IMPORTED = {
    # Flower loads it with --conf; it exits at import when its secret file is absent.
    'scripts.flower.flowerconfig': 'reads /run/secrets/op_flower/auth at import',
}

_CHILD = """
import importlib, importlib.util, json, sys
blocked = json.loads(sys.argv[1])
for name in blocked:
    sys.modules[name] = None
assert all(importlib.util.find_spec(n) is None for n in blocked), 'blocking does not hold'
modules = json.loads(sys.argv[2])
failed = {}
for name in modules:
    try:
        importlib.import_module(name)
    except BaseException as exc:  # report every module, not only the first
        failed[name] = f'{type(exc).__name__}: {exc}'[:300]
loaded = sorted(m for m in sys.modules if sys.modules[m] is not None)
print(json.dumps({'failed': failed, 'loaded': [m for m in loaded if m.startswith(('src.', 'scripts.'))]}))
"""


def _flat(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [s for item in value for s in _flat(item)]


def _compose_modules() -> set[str]:
    """Modules the commands, entrypoints and health checks of the covered services run."""
    compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text())['services']
    found: set[str] = set()
    for svc in compose.values():
        if not str(svc.get('image', '')).startswith(_COVERED_IMAGES):
            continue
        text = ' '.join(
            _flat(svc.get('command'))
            + _flat(svc.get('entrypoint'))
            + _flat((svc.get('healthcheck') or {}).get('test'))
        )
        found |= set(re.findall(r'(?:-m|-A)\s+([\w.]+)', text))
        found |= {m.rstrip('.') for m in re.findall(r'uvicorn\s+([\w.]+):', text)}
        found |= {
            p.replace('/', '.') for p in re.findall(r'/app/((?:src|scripts)/[\w/]+)\.py', text)
        }
    return {m for m in found if m.startswith(('src.', 'scripts.'))}


def _task_modules() -> tuple[str, ...]:
    out = subprocess.run(  # nosec B603 - fixed argv
        [sys.executable, '-c', 'from src.tasks.app import TASK_MODULES; print(*TASK_MODULES)'],
        cwd=REPO_ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return tuple(out.stdout.split())


def _env(extra_path: Path | None = None) -> dict[str, str]:
    path = os.pathsep.join([str(REPO_ROOT), *([str(extra_path)] if extra_path else [])])
    return {**os.environ, 'PYTHONPATH': path, 'OP_QUEUE_URL': 'redis://valkey:6379/0'}


def _import_with_blocked_names(
    modules: list[str], extra_path: Path | None = None
) -> dict[str, Any]:
    done = subprocess.run(  # nosec B603 - fixed argv, the project interpreter
        [sys.executable, '-c', _CHILD, json.dumps(BLOCKED), json.dumps(modules)],
        cwd=REPO_ROOT,
        env=_env(extra_path),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout.splitlines()[-1])


def _closure_modules() -> list[str]:
    return sorted({*_ENTRY_MODULES, *_task_modules(), *_compose_modules()} - set(_NOT_IMPORTED))


def test_the_closure_covers_the_entry_points_and_every_compose_command() -> None:
    modules = _closure_modules()
    assert 'src.tasks.jobs_a' in modules, 'the task modules were not read'
    assert 'scripts.healthcheck.celery_pool_healthcheck' in modules, 'compose was not read'
    assert 'src.tasks.app' in modules
    assert 'scripts.curation.worker' in modules


def test_the_app_and_every_worker_import_with_the_ml_stack_blocked() -> None:
    result = _import_with_blocked_names(_closure_modules())
    assert result['failed'] == {}, result['failed']


def test_the_guard_fails_when_a_module_imports_a_blocked_name(tmp_path: Path) -> None:
    """Red proof: the same runner reports a scratch module that does what src/routers/health.py
    did before chapter S (a module-level `import torch`)."""
    (tmp_path / 'scratch_blocked_import.py').write_text('import torch\n', encoding='utf-8')
    (tmp_path / 'scratch_clean_import.py').write_text('import json\n', encoding='utf-8')
    result = _import_with_blocked_names(
        ['scratch_blocked_import', 'scratch_clean_import'], extra_path=tmp_path
    )
    assert list(result['failed']) == ['scratch_blocked_import'], result
    assert 'torch' in result['failed']['scratch_blocked_import']


def test_blocking_makes_find_spec_answer_none_for_every_blocked_name() -> None:
    result = _import_with_blocked_names([])
    assert result['failed'] == {}


# ---------------------------------------------------------------------------------------------
# the static scan
# ---------------------------------------------------------------------------------------------


def _api_python_files() -> list[Path]:
    """Python files of the API image: what the `api` stage COPYs from the build context."""
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8').replace('\\\n', ' ')
    stage = text.split(' AS api', 1)[1]
    files: set[Path] = set()
    for line in stage.splitlines():
        if not line.startswith('COPY ') or '--from=' in line:
            continue
        sources = [w for w in line.split() if not w.startswith('--')][1:-1]
        for src in sources:
            path = REPO_ROOT / src
            if path.is_dir():
                files |= set(path.rglob('*.py'))
            elif path.suffix == '.py':
                files.add(path)
    return sorted(files)


class _BlockedImports(ast.NodeVisitor):
    """Blocked import roots in a file, lazy ones included, `if TYPE_CHECKING:` blocks excluded."""

    def __init__(self) -> None:
        self.hits: set[str] = set()

    def visit_If(self, node: ast.If) -> None:
        test = node.test
        guard = (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or (
            isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
        )
        for child in node.orelse if guard else [*node.body, *node.orelse]:
            self.visit(child)

    def visit_Import(self, node: ast.Import) -> None:
        self.hits |= {a.name.split('.')[0] for a in node.names} & set(BLOCKED)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self.hits |= {node.module.split('.')[0]} & set(BLOCKED)


def _blocked_imports(path: Path) -> set[str]:
    visitor = _BlockedImports()
    if not any(name in text(path) for name in BLOCKED):  # an import spells the module it names
        return visitor.hits
    visitor.visit(parsed(path))
    return visitor.hits


def _is_listed(rel: str) -> bool:
    if rel in _EXCEPT:
        return False
    return any(rel == p or (p.endswith('/') and rel.startswith(p)) for p in RUNS_ELSEWHERE)


def test_no_file_of_the_api_image_imports_a_blocked_name_unless_it_is_listed() -> None:
    files = _api_python_files()
    assert any(f.name == 'main.py' for f in files), 'the scan found nothing: not vacuous'
    offenders = {
        rel: sorted(hits)
        for f in files
        if (hits := _blocked_imports(f))
        and not _is_listed(rel := f.relative_to(REPO_ROOT).as_posix())
    }
    assert offenders == {}, (
        'these files of the API image import a package the API image does not carry; run them '
        f'on the ml or export image and add them to RUNS_ELSEWHERE with their queue: {offenders}'
    )


def test_every_listed_file_still_imports_a_blocked_name() -> None:
    """A stale entry hides nothing today but would excuse a future import."""
    rels = {f.relative_to(REPO_ROOT).as_posix(): f for f in _api_python_files()}
    stale = []
    for entry in RUNS_ELSEWHERE:
        members = [
            f
            for rel, f in rels.items()
            if _is_listed(rel) and (rel == entry or (entry.endswith('/') and rel.startswith(entry)))
        ]
        if not any(_blocked_imports(f) for f in members):
            stale.append(entry)
    assert stale == [], f'listed, but nothing there imports a blocked name any more: {stale}'


def test_the_scan_sees_a_blocked_import_in_a_scratch_file(tmp_path: Path) -> None:
    scratch = tmp_path / 'scratch.py'
    scratch.write_text(
        'from typing import TYPE_CHECKING\n'
        'if TYPE_CHECKING:\n    import torch\n'
        'def f():\n    import pandas\n    from ultralytics import YOLO\n',
        encoding='utf-8',
    )
    assert _blocked_imports(scratch) == {'pandas', 'ultralytics'}


@pytest.mark.parametrize('entry', sorted(RUNS_ELSEWHERE))
def test_every_listed_path_exists(entry: str) -> None:
    assert (REPO_ROOT / entry).exists(), entry
