"""Dockerfile and build-context rules: pinned bases, non-root runtime, slim stages, and a
`COPY scripts/...` set that covers what the container actually imports."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from _scan import scanned


REPO_ROOT = Path(__file__).resolve().parents[1]

# `COPY` instructions with a trailing backslash continuation are joined before parsing.
_INSTRUCTION_RE = re.compile(r'^(FROM|COPY|USER|RUN|ARG|ENV)\s+(.*)$', re.M)
_PINNED_RE = re.compile(r'@sha256:[0-9a-f]{64}\b')

# A final stage that sets no USER inherits one from its base: nginx-unprivileged runs as 101; the
# pgvector image's entrypoint starts as root only to own the data folder and read the mode-600 password
# file, then drops to the postgres user through gosu (tests/compose/test_image_policy.py checks that).
_USER_FROM_BASE = {
    'docs-site/Dockerfile': 'nginx-unprivileged sets USER 101',
    'docker/postgres/Dockerfile': 'the base entrypoint drops to the postgres user through gosu',
}

# Images built from the repository root; a path under an ignored tree cannot be COPY-ed there.
_ROOT_CONTEXT = ('Dockerfile',)


def _dockerfiles() -> list[str]:
    out = subprocess.run(  # nosec B603 B607 - fixed git invocation
        ['git', 'ls-files', '*Dockerfile*'],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return sorted(out)


def _instructions(rel: str) -> list[tuple[str, str]]:
    # Docker drops comment lines before it joins continuations, so a comment inside a RUN does not end it.
    lines = (REPO_ROOT / rel).read_text(encoding='utf-8').splitlines(keepends=True)
    text = ''.join(ln for ln in lines if not ln.lstrip().startswith('#')).replace('\\\n', ' ')
    return [(m.group(1), m.group(2)) for m in _INSTRUCTION_RE.finditer(text)]


def _stages(rel: str) -> list[list[tuple[str, str]]]:
    stages: list[list[tuple[str, str]]] = []
    for kind, rest in _instructions(rel):
        if kind == 'FROM':
            stages.append([])
        if stages:  # a global ARG may precede the first FROM
            stages[-1].append((kind, rest))
    return stages


# Images this repository builds itself, so they have no registry digest: the ffmpeg base, built from a source pinned
# by commit (scripts/release/build_ffmpeg_base.sh), and the round's own export image, which the py-export tier's test
# twin (docker/test/Dockerfile.export-test) extends with pytest in the same round.
_LOCAL_BASES = {
    'op-local/ffmpeg-base:': None,
    'op-local/openprocessor-export:': 'docker/test/Dockerfile.export-test',
}


@pytest.mark.parametrize('rel', _dockerfiles())
def test_every_base_image_is_pinned_by_digest(rel: str) -> None:
    stage_names = set()
    for kind, rest in _instructions(rel):
        if kind != 'FROM':
            continue
        words = [w for w in rest.split() if not w.startswith('--')]
        ref = words[0]
        if ref in stage_names or ref == 'scratch':
            pass
        else:
            # An ARG-built reference is pinned by a sha256 ARG default (hardened the frame engine).
            expanded = ref
            for name, default in re.findall(
                r'^ARG (\w+)=(\S+)$', (REPO_ROOT / rel).read_text(), re.M
            ):
                expanded = expanded.replace('${' + name + '}', default)
            local = next((p for p in _LOCAL_BASES if expanded.startswith(p)), None)
            if local is not None and _LOCAL_BASES[local] in (None, rel):
                continue
            assert _PINNED_RE.search(expanded), f'{rel}: FROM {ref} is not pinned by digest'
        if len(words) == 3 and words[1].upper() == 'AS':
            stage_names.add(words[2])


@pytest.mark.parametrize('rel', [r for r in _dockerfiles() if r not in _USER_FROM_BASE])
def test_final_stage_runs_as_a_non_root_user(rel: str) -> None:
    users = [rest.split()[0] for kind, rest in _stages(rel)[-1] if kind == 'USER']
    assert users, f'{rel}: the final stage never sets USER'
    assert users[-1] not in {'root', '0'}, f'{rel}: the final stage ends as root'


_UPGRADE_RE = re.compile(r'\b(?:apt-get|apk)\b[^;&|]*\bupgrade\b')
_REFRESH_ARG = 'OS_PACKAGES_REFRESH'


def _upgrading_dockerfiles() -> list[str]:
    return [
        r
        for r in _dockerfiles()
        if any(_UPGRADE_RE.search(rest) for k, rest in _instructions(r) if k == 'RUN')
    ]


def test_the_os_refresh_check_covers_every_release_image_dockerfile() -> None:
    assert {
        'Dockerfile',
        'docker/frame-engine/Dockerfile',
        'docker/op-server/Dockerfile',
        'docker/postgres/Dockerfile',
        'frontend/Dockerfile',
    } <= set(_upgrading_dockerfiles())


@pytest.mark.parametrize('rel', _upgrading_dockerfiles())
def test_an_os_package_upgrade_is_preceded_by_the_refresh_arg(rel: str) -> None:
    # A RUN's cache key is its command text plus the ARG values declared before it
    # (https://docs.docker.com/reference/dockerfile/#impact-on-build-caching), so without the ARG
    # a warm cache replays an old `apt-get upgrade` and a published fix never reaches the image.
    # The RUN names the ARG so the dependency does not rest on builder internals.
    for stage in _stages(rel):
        declared = False
        for kind, rest in stage:
            if kind == 'ARG' and rest.split('=')[0].strip() == _REFRESH_ARG:
                declared = True
            if kind == 'RUN' and _UPGRADE_RE.search(rest):
                assert declared, f'{rel}: an OS upgrade RUN comes before ARG {_REFRESH_ARG}'
                assert re.search(r'\$\{?' + _REFRESH_ARG + r'\b', rest), (
                    f'{rel}: the upgrade RUN does not use ${_REFRESH_ARG}'
                )


def test_postgres_holds_the_pgdg_packages_before_the_os_upgrade() -> None:
    # The base is digest-pinned to one PostgreSQL build that vchord is built and tested against. An
    # unqualified `apt-get upgrade` also pulls the server (and libpq) from the pgdg repository the base
    # configures, replacing the pinned build and re-adding ~100 MB in a new layer. Held packages are not
    # upgraded (https://manpages.debian.org/trixie/apt/apt-mark.8.en.html), so only Debian security fixes land.
    runs = [rest for kind, rest in _stages('docker/postgres/Dockerfile')[-1] if kind == 'RUN']
    upgrade = next(i for i, rest in enumerate(runs) if _UPGRADE_RE.search(rest))
    hold = [i for i, rest in enumerate(runs) if 'apt-mark hold' in rest]
    assert hold, 'docker/postgres/Dockerfile: no `apt-mark hold` for the pgdg packages'
    assert hold[0] <= upgrade, 'the pgdg hold must come before the upgrade'
    run = runs[hold[0]]
    if hold[0] == upgrade:
        upgrade_match = _UPGRADE_RE.search(run)
        assert upgrade_match is not None
        assert run.index('apt-mark hold') < upgrade_match.start()
    assert 'pgdg' in run, 'the hold must select the packages installed from the pgdg repository'
    # locales and libc-l10n are built from the glibc source package: a glibc CVE is fixed in them too
    # (CVE-2026-136270, fixed in 2.41-12+deb13u6), so they are upgraded with libc, never held at the base's build.
    assert not re.search(
        r'\b(locales|libc-l10n|libc6|libc-bin)\b', run.split('apt-get update')[0]
    ), 'the glibc packages are upgraded with the OS refresh, not held'
    assert 'showhold' in run, 'the build must assert that postgresql-18 is held'


# --- the root Dockerfile: one build graph, published targets -------------------------------
# Chapter S, INTERFACE.md section 3: stage -> parent stage (or the pinned python or rust image).
_STAGE_PARENTS = {
    'base': 'python',
    'builder': 'python',
    'builder-ml': 'builder',
    'builder-export': 'builder-ml',
    'builder-eval': 'builder-ml',
    'runtime-base': 'base',
    'ml-base': 'runtime-base',
    'export': 'ml-base',
    'ml': 'ml-base',
    'ffmpeg-base': '${FFMPEG_BASE_IMAGE}',
    'restic-build': 'golang',
    'builder-trainer': 'builder-ml',
    'trainer': 'ml-base',
    'builder-render': 'builder-ml',
    'weights': 'base',
    'render': 'ml-base',
    'op-print-build': 'rust',
    'op-server-build': 'rust',
    's6-fetch': 'builder',
    'api': 'runtime-base',
}
_STAGE_ORDER = list(_STAGE_PARENTS)
_TARGETS = ['api', 'export', 'ml', 'trainer', 'render']
_PUBLISHED_TARGETS = list(_TARGETS)
_RUNTIME_STAGES = [
    'base',
    'runtime-base',
    'ml-base',
    'export',
    'ml',
    'trainer',
    'render',
    'api',
]


def _named_stages(rel: str = 'Dockerfile') -> dict[str, list[tuple[str, str]]]:
    named: dict[str, list[tuple[str, str]]] = {}
    current: list[tuple[str, str]] = []
    for kind, rest in _instructions(rel):
        if kind == 'FROM':
            words = [w for w in rest.split() if not w.startswith('--')]
            assert len(words) == 3, f'{rel}: unnamed stage: {rest}'
            assert words[1].upper() == 'AS', f'{rel}: unnamed stage: {rest}'
            current = named.setdefault(words[2], [])
        current.append((kind, rest))
    return named


def test_root_dockerfile_stage_graph() -> None:
    assert list(_named_stages()) == _STAGE_ORDER, 'api must stay the last stage (untargeted builds)'
    parents = {
        name: next(w for w in stage[0][1].split() if not w.startswith('--'))
        for name, stage in _named_stages().items()
    }
    parents = {
        n: p.split(':', 1)[0] if p.startswith(('python:', 'rust:', 'golang:')) else p
        for n, p in parents.items()
    }
    assert parents == _STAGE_PARENTS


def test_ml_and_export_descend_from_ml_base_and_api_does_not() -> None:
    for target in ('ml', 'export', 'trainer', 'render'):
        assert 'ml-base' in _stage_chain(target)
    assert not {'ml-base', 'builder-ml'} & set(_stage_chain('api'))


def test_render_target_copies_the_one_ffmpeg_of_the_api_target_and_the_checked_checkpoint() -> None:
    copies = {
        tuple(w for w in r.split() if not w.startswith('--chown'))[:1] + tuple(r.split()[-2:])
        for k, r in _named_stages()['render']
        if k == 'COPY' and '--from=' in r
    }
    assert ('--from=ffmpeg-base', '/ffmpeg', '/opt/ffmpeg/ffmpeg') in copies
    assert ('--from=weights', '/out/final0.ckpt', '/opt/beat_this/final0.ckpt') in copies


def test_ml_set_is_one_copy_into_ml_base_and_nothing_else_copies_it() -> None:
    stages = _named_stages()
    copies = [
        (name, rest)
        for name, stage in stages.items()
        for kind, rest in stage
        if kind == 'COPY' and '--from=builder-ml' in rest
    ]
    assert [name for name, _ in copies] == ['ml-base'], copies
    assert copies[0][1].split()[-2:] == ['/delta/ml/', '/home/appuser/.local/']


@pytest.mark.parametrize('target', _PUBLISHED_TARGETS)
def test_every_published_target_ends_as_a_non_root_user(target: str) -> None:
    users = [rest.split()[0] for kind, rest in _named_stages()[target] if kind == 'USER']
    assert users, f'target {target} never sets USER'
    assert users[-1] not in {'root', '0'}, f'target {target} does not end non-root'


@pytest.mark.parametrize('stage', _RUNTIME_STAGES)
def test_no_runtime_stage_installs_packages_with_pip(stage: str) -> None:
    installs = [r for kind, r in _named_stages()[stage] if kind == 'RUN' and 'pip install' in r]
    assert installs == [], f'stage {stage} runs pip install; installs belong in builder stages'


@pytest.mark.parametrize('target', _PUBLISHED_TARGETS)
def test_build_sha_is_set_after_the_big_layers(target: str) -> None:
    """OP_BUILD_SHA changes every commit; declared early it would invalidate the cache of every
    layer below it (the multi-GB dependency copies) on each build."""
    stage = _named_stages()[target]
    sha_at = next(
        i for i, (k, r) in enumerate(stage) if k == 'ARG' and r.startswith('OP_BUILD_SHA')
    )
    last_copy = max(i for i, (k, _) in enumerate(stage) if k == 'COPY')
    assert sha_at > last_copy, f'target {target}: ARG OP_BUILD_SHA precedes a COPY'
    runtime_base = _named_stages()['runtime-base'] + _named_stages()['base']
    assert not [1 for k, r in runtime_base if k == 'ARG' and r.startswith('OP_BUILD_SHA')]


@pytest.mark.parametrize('stage', ['api', 'export', 'ml', 'trainer'])
def test_stage_puts_the_app_dir_on_the_import_path(stage: str) -> None:
    # Celery imports the app with the working directory on sys.path only for that import; a job
    # importing `scripts.` later needs /app on PYTHONPATH.
    envs = [rest for kind, rest in _named_stages()[stage] if kind == 'ENV']
    assert any(re.fullmatch(r'PYTHONPATH[= ]/app', e.strip()) for e in envs), stage


def test_api_target_carries_no_export_toolchain_models_or_venv() -> None:
    for kind, rest in _named_stages()['api']:
        if kind != 'COPY':
            continue
        assert '--from=builder-export' not in rest, rest
        assert '--from=builder-eval' not in rest, rest
        assert '--from=builder-ml' not in rest, rest
        sources = [w for w in rest.split() if not w.startswith('--')][:-1]
        assert not [s for s in sources if s.startswith(('export/', 'models/'))], rest
    assert not [1 for k, r in _named_stages()['api'] if '/opt/venv' in r]


def test_export_target_carries_the_toolchain_and_the_seed() -> None:
    stage = ' '.join(r for _, r in _named_stages()['export'])
    assert '--from=builder-export' in stage
    assert 'export/' in stage
    assert 'models/' in stage


def test_export_target_puts_the_cuda_runtime_wheel_on_the_loader_path() -> None:
    """ModelOpt's INT8 calibration (the DeepStream video tier) runs ONNX Runtime's CUDA provider, which loads
    the CUDA runtime from ``LD_LIBRARY_PATH``. The CUDA 13 wheels keep ``libcudart.so.13`` in
    ``site-packages/nvidia/cu13/lib`` (NVIDIA CUDA wheels), which the loader does not find on its own."""
    envs = [rest for kind, rest in _named_stages()['export'] if kind == 'ENV']
    paths = [
        value
        for env in envs
        for key, _, value in [env.partition('=')]
        if key.strip() == 'LD_LIBRARY_PATH'
    ]
    assert paths, 'the export stage sets no LD_LIBRARY_PATH'
    wheel_lib = '/home/appuser/.local/lib/python3.13/site-packages/nvidia/cu13/lib'
    assert wheel_lib in paths[-1].strip('"').split(':')


def test_export_target_puts_the_cudnn_wheel_on_the_loader_path() -> None:
    """ModelOpt's INT8 calibration runs ONNX Runtime's CUDA provider, which loads ``libcudnn.so.9`` through the
    loader path (ONNX Runtime CUDA execution provider requirements; cuDNN 9 install guide). The CUDA 13 cuDNN
    wheel keeps it in ``site-packages/nvidia/cudnn/lib``; without the folder on the path the calibration fell back
    to the CPU (about 28 minutes). The wheel is pinned in ``requirements-export.txt``."""
    envs = [rest for kind, rest in _named_stages()['export'] if kind == 'ENV']
    paths = [
        value
        for env in envs
        for key, _, value in [env.partition('=')]
        if key.strip() == 'LD_LIBRARY_PATH'
    ]
    cudnn_lib = '/home/appuser/.local/lib/python3.13/site-packages/nvidia/cudnn/lib'
    assert cudnn_lib in paths[-1].strip('"').split(':')
    exported = (REPO_ROOT / 'requirements' / 'requirements-export.txt').read_text(encoding='utf-8')
    assert re.search(r'^nvidia-cudnn-cu13==\d+(\.\d+)+', exported, re.M)


@pytest.mark.parametrize('rel', _dockerfiles())
def test_no_image_builds_a_second_python_environment(rel: str) -> None:
    """One Ultralytics version means one environment: the YOLO11 export runs in the main one."""
    text = (REPO_ROOT / rel).read_text(encoding='utf-8')
    assert 'venv-y11' not in text
    assert not re.search(r'python3?(\.\d+)? -m venv', text), 'a second environment is built'


def test_the_export_code_reads_no_second_toolchain_variable() -> None:
    banned = ('YOLO11_EXPORT_PYTHON', '_Y11_REEXEC', 'venv-y11', 'execv')
    hits = {
        f'{path.name}: {word}'
        for path in sorted((REPO_ROOT / 'export').glob('*.py'))
        for word in banned
        if word in path.read_text(encoding='utf-8')
    }
    assert not hits, sorted(hits)


def test_the_second_environment_requirements_file_is_gone() -> None:
    assert not (REPO_ROOT / 'requirements-export-y11.txt').exists()


def test_ml_target_takes_only_the_bakeoff_delta_and_starts_nothing_itself() -> None:
    """The ml image runs two workers (bake-off, probe): each compose service gives its command, so
    the image has no ENTRYPOINT, CMD or health check of its own."""
    stage = _named_stages()['ml']
    text = ' '.join(r for _, r in stage)
    assert '--from=builder-eval' in text
    assert '--from=builder-export' not in text
    assert '--from=builder-ml' not in text
    assert not [k for k, _ in stage if k in {'ENTRYPOINT', 'CMD', 'HEALTHCHECK'}]


# Each extra set installs under the freeze of its parent stage (pip constraints: they fix a
# version, they never add a package).
_FREEZE_OF_PARENT = {
    'builder-ml': 'runtime.freeze',
    'builder-export': 'ml.freeze',
    'builder-eval': 'ml.freeze',
    'builder-trainer': 'ml.freeze',
    'builder-render': 'ml.freeze',
}


@pytest.mark.parametrize('name', list(_FREEZE_OF_PARENT))
def test_extra_dependency_stages_install_under_their_parents_freeze(name: str) -> None:
    installs = [r for k, r in _named_stages()[name] if k == 'RUN' and 'pip install --user' in r]
    assert installs, name
    assert all(f'-c /tmp/{_FREEZE_OF_PARENT[name]}' in r for r in installs), name
    run = ' '.join(installs)
    assert f'comm -23 /tmp/{_FREEZE_OF_PARENT[name]}' in run, 'no superset check'
    assert 'site_delta.sh delta' in run


def test_perception_models_installs_in_the_export_builder_only() -> None:
    """Only the export scripts import `core`; the API tokenizes the PE text tower without it."""
    holders = [
        name
        for name, stage in _named_stages().items()
        if any('perception_models' in r for k, r in stage if k == 'RUN')
    ]
    assert holders == ['builder-export']


def test_evaluator_dockerfile_is_gone() -> None:
    assert not (REPO_ROOT / 'docker' / 'evaluator').exists()


def test_root_dockerignore_excludes_trees_no_build_needs() -> None:
    ignored = {
        ln.strip().rstrip('/')
        for ln in (REPO_ROOT / '.dockerignore').read_text().splitlines()
        if ln.strip() and not ln.startswith(('#', '!'))
    }
    for entry in ('artifacts_local', 'docs-site', 'frontend', '.claude', '.install', 'export_*'):
        assert entry in ignored, f'.dockerignore does not exclude {entry}/'
    for rel in _ROOT_CONTEXT:
        for kind, rest in _instructions(rel):
            if kind != 'COPY' or '--from=' in rest:
                continue
            for src in [w for w in rest.split() if not w.startswith('--')][:-1]:
                assert src.split('/')[0] not in ignored, f'{rel}: COPY {src} is dockerignored'


def _copied_scripts(rel: str, target: str | None = None) -> tuple[set[str], set[str]]:
    """(directories, files) under scripts/ that the Dockerfile (or one stage of it) copies."""
    dirs: set[str] = set()
    files: set[str] = set()
    instructions = _named_stages(rel)[target] if target else _instructions(rel)
    for kind, rest in instructions:
        if kind != 'COPY' or '--from=' in rest:
            continue
        words = [w for w in rest.split() if not w.startswith('--')]
        for src in words[:-1]:
            if src == 'scripts/':
                dirs.add('scripts')
            elif src.startswith('scripts/') and src.endswith('/'):
                dirs.add(src.rstrip('/'))
            elif src.startswith('scripts/'):
                files.add(src)
    return dirs, files


def _covered(path: str, dirs: set[str], files: set[str]) -> bool:
    return path in files or any(path == d or path.startswith(d + '/') for d in dirs)


def _scripts_modules_imported(roots: list[str]) -> set[str]:
    """Repo-relative files under scripts/ reachable by import from the given trees."""
    seen: set[Path] = set()
    todo = [
        p
        for r in roots
        for p in ([REPO_ROOT / r] if r.endswith('.py') else (REPO_ROOT / r).rglob('*.py'))
    ]
    needed: set[str] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module, *[f'{node.module}.{a.name}' for a in node.names]]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if name.split('.')[0] != 'scripts':
                    continue
                base = REPO_ROOT / name.replace('.', '/')
                for cand in (base.with_suffix('.py'), base / '__init__.py'):
                    if cand.is_file():
                        needed.add(str(cand.relative_to(REPO_ROOT)))
                        todo.append(cand)
    return needed


_SHELL_LIBS = {'scripts/lib/config.sh'}
# `./openprocessor backup restore --offline` runs it in backup-worker (this image) with `python -m`.
_OFFLINE_RESTORE = {'scripts/backup/restore.py'}
_COCO_SAMPLE = {
    'scripts/datasets/fetch_coco_subset.py',
    'scripts/datasets/manifests/coco_va_200.json',
    'scripts/datasets/manifests/coco_va_800.json',
}


def _with_sourced_libs(needed: set[str]) -> set[str]:
    for lib in sorted(needed):
        if lib.endswith('.sh'):
            text = (REPO_ROOT / lib).read_text()
            needed |= {
                f'scripts/lib/{m}' for m in re.findall(r'source "\$\{\w+\}/(\w+\.sh)"', text)
            }
    return needed


def test_api_image_copies_every_scripts_file_it_imports_or_sources() -> None:
    dirs, files = _copied_scripts('Dockerfile', 'api')
    assert 'scripts' not in dirs, 'the api image must copy a runtime subset of scripts/'
    needed = _scripts_modules_imported(['src', 'config_templates', 'scripts/curation'])
    needed |= _scripts_modules_imported(
        [
            'scripts/backup',
            'scripts/datasets',
            'scripts/admin',
            'scripts/db',
            'scripts/healthcheck',
            'scripts/flower',
            'scripts/library/install_places.py',
            'scripts/library/fetch_geonames.py',
        ]
    )
    needed |= _COCO_SAMPLE | _SHELL_LIBS | _OFFLINE_RESTORE
    missing = sorted(n for n in _with_sourced_libs(needed) if not _covered(n, dirs, files))
    assert missing == [], f'api target does not COPY: {missing}'


def _flat_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [s for item in value for s in _flat_strings(item)]


def _services_runtime_paths(image_prefix: str) -> dict[str, set[str]]:
    """``path under /app -> services`` for what each service of one image runs in compose.

    docker-compose.yml bind-mounts no source, so a path its command, entrypoint or healthcheck
    names under /app, or the file of a ``python -m`` module, must be baked into the image. A
    module that reads ``alembic.ini`` relative to the repository root needs that file too.
    """
    compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text())['services']
    found: dict[str, set[str]] = {}
    for name, svc in compose.items():
        if not str(svc.get('image', '')).startswith(image_prefix):
            continue
        text = ' '.join(
            _flat_strings(svc.get('command'))
            + _flat_strings(svc.get('entrypoint'))
            + _flat_strings((svc.get('healthcheck') or {}).get('test'))
        )
        paths = {p.rstrip('/.') for p in re.findall(r'/app/([\w./-]+)', text)}
        for module in re.findall(r'python3?\s+-m\s+([\w.]+)', text):
            base = Path(*module.split('.'))
            for cand in (base.with_suffix('.py'), base / '__init__.py'):
                if (REPO_ROOT / cand).is_file():
                    paths.add(cand.as_posix())
                    if 'alembic.ini' in (REPO_ROOT / cand).read_text():
                        paths.add('alembic.ini')
        for path in paths - {'data'}:
            found.setdefault(path, set()).add(name)
    return found


def _copied_sources(target: str) -> tuple[set[str], set[str]]:
    """(directories, files) a target COPYs from the build context (not from another stage)."""
    copied = [
        w
        for kind, rest in _named_stages()[target]
        if kind == 'COPY' and '--from=' not in rest
        for w in [x for x in rest.split() if not x.startswith('--')][:-1]
    ]
    return {c.rstrip('/') for c in copied if c.endswith('/')}, {
        c for c in copied if not c.endswith('/')
    }


def test_api_image_copies_every_path_its_compose_services_run() -> None:
    needed = _services_runtime_paths('${OP_API_IMAGE')
    assert 'scripts/flower/flowerconfig.py' in needed, 'the scan found nothing: not vacuous'
    dirs, files = _copied_sources('api')
    missing = {
        p: sorted(users) for p, users in sorted(needed.items()) if not _covered(p, dirs, files)
    }
    assert missing == {}, f'api target does not COPY paths its services run: {missing}'


_CLI_SHELL = (
    'openprocessor',
    *sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / 'scripts/lib').glob('*.sh')),
)
_DC_RUN = re.compile(r'\bdc\s+(?:run|exec)\b(?P<args>[^|;&]*)')
_PY_MODULE = re.compile(r'\bpython3?\s+-m\s+(scripts(?:\.\w+)+)')


def _service_targets() -> dict[str, str]:
    """``compose service -> root Dockerfile target`` from each service's image name
    (openprocessor -> api, openprocessor-<target> -> that target)."""
    compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text())['services']
    out: dict[str, str] = {}
    for name, svc in compose.items():
        m = re.search(r'/openprocessor(?:-(\w+))?:', str(svc.get('image', '')))
        if m and (m.group(1) or 'api') in _TARGETS:
            out[name] = m.group(1) or 'api'
    return out


def _cli_script_modules() -> list[tuple[str, str, str]]:
    """``(shell file, module, service)`` for every ``python -m scripts.x`` the CLI runs in a service.

    A call goes through ``dc run|exec <service>`` directly or through a shell function whose
    body does (model_setup.sh's ``_ms_export``).
    """
    services = _service_targets()
    texts = {rel: (REPO_ROOT / rel).read_text(encoding='utf-8') for rel in _CLI_SHELL}
    # compose_files.sh's Python-service helpers pick `api` (home) or `api-py` (scale) at run time; both run the
    # Dockerfile's `api` target, so a call through them is a call into api-py's image.
    wrappers: dict[str, str] = {'dc_py_run': 'api-py', 'dc_py_exec': 'api-py'}
    for text in texts.values():
        for fn, body in re.findall(r'^(\w+)\(\)\s*\{(.*)$', text, re.M):
            for m in _DC_RUN.finditer(body):
                svc = next((w for w in m.group('args').split() if w in services), None)
                if svc:
                    wrappers[fn] = svc
    found: list[tuple[str, str, str]] = []
    for rel, text in texts.items():
        for line in text.splitlines():
            mod = _PY_MODULE.search(line)
            if not mod or line.lstrip().startswith('#'):
                continue
            svc = None
            dc = _DC_RUN.search(line)
            if dc:
                svc = next((w for w in dc.group('args').split() if w in services), None)
            svc = svc or next(
                (s for fn, s in wrappers.items() if re.search(rf'\b{fn}\b', line)), None
            )
            if svc:
                found.append((rel, mod.group(1), svc))
    return found


def test_every_script_module_the_cli_runs_is_copied_into_its_service_image() -> None:
    """`openprocessor faces purge`, `ocr purge`, `places install` and the like run
    ``python -m scripts.x`` in a container; an image target that does not COPY the file fails
    them with ModuleNotFoundError."""
    calls = _cli_script_modules()
    assert {m for _, m, _ in calls} >= {
        'scripts.purge_face_data',
        'scripts.library.install_places',
        'scripts.datasets.fetch_coco_subset',  # reached through the _ms_export wrapper
    }
    targets = _service_targets()
    missing = []
    for rel, module, svc in calls:
        path = module.replace('.', '/') + '.py'
        dirs, files = _copied_scripts('Dockerfile', targets[svc])
        if 'scripts' not in dirs and not _covered(path, dirs, files):
            missing.append(f'{rel}: {module} in {svc} (target {targets[svc]}) needs {path}')
    assert missing == [], missing


def test_export_image_copies_every_scripts_file_it_imports_or_sources() -> None:
    """`openprocessor models install` and `sample coco` run in this image
    (scripts/lib/model_setup.sh)."""
    dirs, files = _copied_scripts('Dockerfile', 'export')
    assert 'scripts' not in dirs
    needed = _scripts_modules_imported(['export', 'models', 'config_templates'])
    needed |= _scripts_modules_imported(['scripts/datasets'])
    needed |= _COCO_SAMPLE | _SHELL_LIBS
    missing = sorted(n for n in _with_sourced_libs(needed) if not _covered(n, dirs, files))
    assert missing == [], f'export target does not COPY: {missing}'


def test_ml_image_copies_every_scripts_file_it_imports() -> None:
    dirs, files = _copied_scripts('Dockerfile', 'ml')
    assert 'scripts' not in dirs
    needed = _scripts_modules_imported(['src', 'scripts/curation/bakeoff'])
    missing = sorted(n for n in needed if not _covered(n, dirs, files))
    assert missing == [], f'ml target does not COPY: {missing}'


def test_ml_image_copies_every_path_its_compose_services_run() -> None:
    needed = _services_runtime_paths('${OP_ML_IMAGE')
    assert 'scripts/healthcheck/celery_pool_healthcheck.py' in needed, 'not vacuous'
    dirs, files = _copied_sources('ml')
    missing = {
        p: sorted(users) for p, users in sorted(needed.items()) if not _covered(p, dirs, files)
    }
    assert missing == {}, f'ml target does not COPY paths its services run: {missing}'


def test_ml_image_carries_the_version_file_settings_reads() -> None:
    _, files = _copied_sources('ml')
    assert 'VERSION' in files


def _src_closure(roots: list[str]) -> tuple[set[str], set[str]]:
    """(repo files under src/, top-level third-party import names) reachable from ``roots``.

    ``roots`` are repo-relative files or directories; every import inside a file counts, lazy and
    TYPE_CHECKING ones too, so the answer errs towards more files, never fewer.
    """
    todo = [
        p
        for r in roots
        for p in ((REPO_ROOT / r).rglob('*.py') if (REPO_ROOT / r).is_dir() else [REPO_ROOT / r])
    ]
    seen: set[Path] = set()
    third_party: set[str] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module, *[f'{node.module}.{a.name}' for a in node.names]]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                top = name.split('.')[0]
                if top == 'src':
                    base = REPO_ROOT / name.replace('.', '/')
                    todo += [
                        c for c in (base.with_suffix('.py'), base / '__init__.py') if c.is_file()
                    ]
                elif top not in sys.stdlib_module_names and top != 'scripts':
                    third_party.add(top)
    return {str(p.relative_to(REPO_ROOT)) for p in seen}, third_party


def _import_time_src_files(roots: list[str]) -> set[str]:
    """Repo files under src/ that importing ``roots`` loads: the module-level imports, relative ones
    and the ``__init__.py`` of every parent package included; function bodies and
    ``if TYPE_CHECKING`` blocks left out, since a missing file there never stops a module loading."""

    def import_statements(nodes: list[Any]) -> list[ast.stmt]:
        found: list[ast.stmt] = []
        for node in nodes:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if isinstance(node, ast.If) and 'TYPE_CHECKING' in ast.unparse(node.test):
                found += import_statements(node.orelse)
                continue
            if isinstance(node, ast.Import | ast.ImportFrom):
                found.append(node)
            for field in ('body', 'orelse', 'finalbody', 'handlers'):
                found += import_statements(getattr(node, field, []))
        return found

    def names_of(node: ast.stmt, path: Path) -> list[str]:
        if isinstance(node, ast.Import):
            return [a.name for a in node.names]
        assert isinstance(node, ast.ImportFrom)
        module = node.module or ''
        if node.level:  # relative to the package that holds the file
            package = path.relative_to(REPO_ROOT).with_suffix('').parts[:-1]
            module = '.'.join(
                [*package[: len(package) - (node.level - 1)], *([module] if module else [])]
            )
        return [module, *[f'{module}.{a.name}' for a in node.names]]

    todo = [
        p
        for r in roots
        for p in ((REPO_ROOT / r).rglob('*.py') if (REPO_ROOT / r).is_dir() else [REPO_ROOT / r])
    ]
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in import_statements(tree.body):
            for name in names_of(node, path):
                parts = name.split('.')
                if parts[0] != 'src':
                    continue
                for i in range(1, len(parts) + 1):
                    base = REPO_ROOT.joinpath(*parts[:i])
                    todo += [
                        c for c in (base.with_suffix('.py'), base / '__init__.py') if c.is_file()
                    ]
    return {str(p.relative_to(REPO_ROOT)) for p in seen if p.is_relative_to(REPO_ROOT / 'src')}


def _requirement_names(rel: str) -> set[str]:
    return {
        m.group(1).lower().replace('_', '-')
        for ln in (REPO_ROOT / rel).read_text(encoding='utf-8').splitlines()
        if (m := re.match(r'([A-Za-z0-9][A-Za-z0-9._-]*)', ln))
    }


def _distribution_names(import_name: str) -> set[str]:
    from importlib.metadata import packages_distributions

    return {d.lower().replace('_', '-') for d in packages_distributions().get(import_name, [])}


_STORE_IMAGES = [
    *[('Dockerfile', t, 'requirements/requirements.txt') for t in _TARGETS],
]


@pytest.mark.parametrize(('rel', 'target', 'requirements'), _STORE_IMAGES)
def test_every_image_copies_and_installs_the_whole_import_closure_of_the_object_store(
    rel: str, target: str | None, requirements: str
) -> None:
    """The trainer and the evaluator open the bucket store at run time: the image must carry every
    src file the store imports (src/clients/s3_client.py was missing from the trainer) and every
    third-party package those files import (boto3 was missing from the trainer requirements)."""
    files, third_party = _src_closure(['src/clients/storage'])
    assert 'src/clients/s3_client.py' in files, 'the scan found nothing: not vacuous'
    copied = [
        w
        for kind, rest in (_named_stages(rel)[target] if target else _instructions(rel))
        if kind == 'COPY' and '--from=' not in rest
        for w in [x for x in rest.split() if not x.startswith('--')][:-1]
    ]
    dirs = {c.rstrip('/') for c in copied if c.endswith('/')}
    exact = {c for c in copied if not c.endswith('/')}
    missing = sorted(f for f in files if not _covered(f, dirs, exact))
    assert missing == [], f'{rel} ({target}) does not COPY: {missing}'
    required = _requirement_names(requirements)
    absent = sorted(t for t in third_party if not _distribution_names(t) & required)
    assert absent == [], f'{requirements} does not install: {absent}'


# Images that copy only part of src/ import their own entry points from the build context's
# docker/ folders; every other target copies all of src/.
_PARTIAL_SRC_ENTRY_ROOTS = {
    'trainer': ['docker/trainer'],
}


@pytest.mark.parametrize('target', _PUBLISHED_TARGETS)
def test_every_image_carries_the_src_files_its_entry_points_import(target: str) -> None:
    """An image that copies a selection of src/ must hold every src file its entry points import when
    they load (the trainer image lacked src/schemas: ModuleNotFoundError, a restart loop); an image
    that copies all of src/ needs no check."""
    dirs, files = _copied_sources(target)
    roots = _PARTIAL_SRC_ENTRY_ROOTS.get(target)
    if roots is None:
        assert 'src' in dirs, f'{target} copies a part of src/ but has no entry roots in this test'
        return
    src_files = _import_time_src_files(roots)
    if target == 'trainer':
        assert 'src/schemas/__init__.py' in src_files, 'the scan found nothing: not vacuous'
    missing = sorted(f for f in src_files if not _covered(f, dirs, files))
    assert missing == [], f'{target} does not COPY what its entry points import: {missing}'


def test_api_target_carries_the_one_ffmpeg_binary_its_licence_and_the_cuda_cache_folder() -> None:
    """GPL-3.0 ffmpeg is a separate program in the api image (a child process, never linked): the
    binary comes from the pinned fdk-aac-free ffmpeg-base image (a build argument, declared before the
    first FROM), ffprobe of the same build is shipped beside it for the video burn-in (plan 15 section
    4.11), the licence text is, the labels name both licences, and no `media` target is left to build."""
    stages = _named_stages()
    assert 'media' not in stages
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8').replace('\\\n', ' ')
    first_from = text.index('\nFROM ')
    assert re.search(r'^ARG FFMPEG_BASE_IMAGE=\S+$', text[:first_from], re.M)
    assert stages['ffmpeg-base'] == [('FROM', '${FFMPEG_BASE_IMAGE} AS ffmpeg-base')]
    # restic and the two s6-overlay tarballs, each named in _PINNED_DOWNLOADS below
    assert len(re.findall(r'ADD --checksum=sha256:[0-9a-f]{64}\s+https://\S+', text)) == 3, (
        'only restic and the s6-overlay tarballs are fetched by hash; ffmpeg comes from the ffmpeg-base image'
    )
    copies = [r for k, r in stages['api'] if k == 'COPY' and '--from=ffmpeg-base' in r]
    assert any(r.endswith('/ffmpeg /opt/ffmpeg/ffmpeg') for r in copies)
    assert any(r.endswith('/usr/share/doc/media/COPYING.GPLv3') for r in copies)
    assert any(r.endswith('/ffprobe /opt/ffmpeg/ffprobe') for r in copies)
    api_text = text.split('AS api', 1)[1]
    assert 'org.opencontainers.image.licenses="AGPL-3.0-or-later AND GPL-3.0-or-later"' in api_text
    assert 'jellyfin-ffmpeg 8.1.3-2' in api_text
    assert 'tree/v8.1.3-2' in api_text
    # The CUDA kernel cache folder is made while still root, so the named volume mounted there by the
    # two media workers inherits the app user as its owner.
    stage = stages['api']
    made = next(
        i for i, (k, r) in enumerate(stage) if k == 'RUN' and '/home/appuser/.nv/ComputeCache' in r
    )
    user = max(i for i, (k, _) in enumerate(stage) if k == 'USER')
    assert made < user


def test_api_target_carries_the_checksum_pinned_restic_binary() -> None:
    """restic is a separate program run as a child process by src/clients/restic.py: the release
    source tarball of the tag is fetched with ADD --checksum (a differing byte fails the build), restic
    is built from it on a pinned Go image with golang.org/x/net raised, and only the api image copies
    the one binary."""
    stages = _named_stages()
    assert re.fullmatch(
        r'golang:1\.27\.\d+-alpine@sha256:[0-9a-f]{64} AS restic-build',
        stages['restic-build'][0][1],
    )
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8').replace('\\\n', ' ')
    fetch = text.split('AS restic-build', 1)[1].split('AS builder-trainer', 1)[0]
    assert 'ARG RESTIC_VERSION=0.20.0' in fetch
    assert re.search(
        r'--checksum=sha256:[0-9a-f]{64}\s+https://github\.com/restic/restic/archive/refs/tags/'
        r'v\$\{RESTIC_VERSION\}\.tar\.gz',
        fetch,
    )
    assert 'go get golang.org/x/net@v0.64.0' in fetch
    assert 'go run build.go' in fetch
    copies = {
        t: [r for k, r in stages[t] if k == 'COPY' and '--from=restic-build' in r] for t in _TARGETS
    }
    assert [r for r in copies['api'] if r.endswith('/out/restic /usr/local/bin/restic')]
    assert not [r for t in _TARGETS if t != 'api' for r in copies[t]]


def test_trainer_sets_its_build_identity_after_the_big_layers() -> None:
    stage = _named_stages()['trainer']
    sha_at = next(
        i for i, (k, r) in enumerate(stage) if k == 'ARG' and r.startswith('OP_BUILD_SHA')
    )
    sha_pin = next(
        i for i, (k, r) in enumerate(stage) if k == 'ARG' and r.startswith('ULTRALYTICS_SHA')
    )
    last_copy = max(i for i, (k, _) in enumerate(stage) if k == 'COPY')
    assert sha_at > last_copy
    assert sha_pin > last_copy


def test_trainer_gets_the_stripped_pip_and_the_python_of_the_root_graph() -> None:
    """The trainer runs on the root graph's Python 3.13 (note RS answer 9) and inherits the
    stripped base, so its own stage runs no pip removal."""
    assert {'base', 'ml-base'} <= set(_stage_chain('trainer'))
    base = ' '.join(r for k, r in _named_stages()['base'] if k == 'RUN')
    assert re.search(r'rm -rf /usr/local/lib/python3\.13/site-packages/pip\b', base)
    assert not [1 for k, r in _named_stages()['trainer'] if k == 'RUN' and 'pip' in r]
    assert 'YOLO_AUTOINSTALL=False' in ' '.join(r for k, r in _named_stages()['base'] if k == 'ENV')


def test_the_api_image_silences_the_transformers_no_torch_advisory() -> None:
    """The API image has no PyTorch on purpose (transformers is only the CLIP tokenizer), and each of
    its ~30 workers printed transformers' "PyTorch was not found" advisory at start. It is logged with
    ``logger.warning_advice``, which ``TRANSFORMERS_NO_ADVISORY_WARNINGS`` turns off and
    ``TRANSFORMERS_VERBOSITY`` would not without hiding real warnings (Transformers docs, "Logging":
    https://huggingface.co/docs/transformers/main_classes/logging)."""
    assert 'base' in _stage_chain('api')
    env = ' '.join(r for k, r in _named_stages()['base'] if k == 'ENV')
    assert 'TRANSFORMERS_NO_ADVISORY_WARNINGS=1' in env


def test_trainer_dockerfile_is_gone_and_nothing_names_it() -> None:
    assert not (REPO_ROOT / 'docker' / 'trainer' / 'Dockerfile').exists()
    tracked = subprocess.run(  # nosec B603 B607 - fixed git invocation
        ['git', 'ls-files'], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.split()
    # .test_durations is pytest-split's timing cache: it keeps the ids of tests that no longer exist.
    skip = (
        'docs/',
        'docs-site/',
        'artifacts_local/',
        'CHANGELOG.md',
        '.test_durations',
        Path(__file__).name,
    )
    naming = [
        rel
        for rel in tracked
        if not rel.startswith(skip)
        and not rel.endswith(skip)
        and (REPO_ROOT / rel).is_file()
        and 'docker/trainer/Dockerfile' in (REPO_ROOT / rel).read_text(errors='ignore')
    ]
    assert naming == [], naming


def _stage_text(name: str) -> str:
    """The raw text of one stage of the root Dockerfile (ENTRYPOINT, HEALTHCHECK and LABEL
    included, which ``_instructions`` does not parse), continuations joined, comments dropped."""
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    blocks = re.split(r'^FROM ', text, flags=re.M)
    (mine,) = [b for b in blocks if re.match(rf'\S+(?: --\S+)* AS {re.escape(name)}\n', b)]
    lines = [ln for ln in mine.splitlines(keepends=True) if not ln.lstrip().startswith('#')]
    return ''.join(lines).replace('\\\n', ' ')


def test_trainer_stage_keeps_what_the_old_image_ran() -> None:
    """The keep-list of the standalone trainer Dockerfile: queue, one pool child per run, health
    check, run folders, environment, the flat module copy and the recipe commit."""
    text = _stage_text('trainer')
    entry = re.search(r'^ENTRYPOINT (\[.*\])$', text, re.M)
    assert entry, 'the trainer stage has no ENTRYPOINT'
    assert '"celery_tasks:app"' in entry.group(1)
    assert '"gpu_train"' in entry.group(1)
    assert '"--concurrency=1"' in entry.group(1)
    assert '"--max-tasks-per-child=1"' in entry.group(1)
    assert re.search(r'^HEALTHCHECK .*inspect ping', text, re.M)
    assert 'mkdir -p /var/lib/openprocessor/training_runs' in text
    assert 'OP_TRAIN_RUNS_ROOT=/var/lib/openprocessor/training_runs' in text
    assert 'YOLO_CONFIG_DIR=/home/appuser/.config/Ultralytics' in text
    assert 'docker/trainer/*.py' in text
    assert 'ENV ULTRALYTICS_SHA=${ULTRALYTICS_SHA}' in text
    assert 'org.opencontainers.image.title="OpenProcessor Curation Trainer"' in text
    assert '--from=builder-trainer' in text
    assert '--from=builder-ml' not in text, 'the ML set arrives once, through ml-base'


def _stage_chain(target: str) -> list[str]:
    named = _named_stages()
    chain = [target]
    while True:
        first = named[chain[-1]][0][1].split()
        parent = next(w for w in first if not w.startswith('--'))
        if parent not in named:
            return chain
        chain.append(parent)


def _apt_packages(stage: str) -> set[str]:
    text = ' '.join(rest for kind, rest in _named_stages()[stage] if kind == 'RUN')
    return set(re.findall(r'[a-z][a-z0-9+.-]+', text))


@pytest.mark.parametrize('target', ['export', 'ml'])
def test_psycopg_c_has_a_compiler_and_libpq_in_the_image_chain(target: str) -> None:
    """psycopg[c] compiles in the builder and links libpq5 at run time (R-27)."""
    text = (REPO_ROOT / 'requirements' / 'requirements.txt').read_text(encoding='utf-8')
    requirement = re.search(r'^psycopg\[([^\]]+)\]', text, re.M)
    assert requirement is not None
    assert requirement.group(1) == 'c', 'requirements.txt must install psycopg[c]'
    assert 'runtime-base' in _stage_chain(target)
    # The compiled site comes from `builder` through runtime-base; libpq5 is in `base`.
    assert any(k == 'COPY' and '--from=builder ' in r for k, r in _named_stages()['runtime-base'])
    assert {'build-essential', 'gcc', 'libpq-dev'} <= _apt_packages('builder')
    assert 'libpq5' in _apt_packages('base')


def _stage_dockerfiles() -> list[str]:
    return [d for d in _dockerfiles() if (REPO_ROOT / d).is_file()]


# Docker, "Building best practices" and "Optimize cache usage": a layer's cache key includes the
# ARG values in scope, so a per-commit or per-release ARG above an install reruns the install.
_PER_BUILD_ARGS = {'OP_BUILD_SHA', 'VERSION', 'REVISION', 'BUILD_TIME', 'BUILD_DATE', 'VCS_REF'}
_INSTALL_RE = re.compile(r'\b(pip install|npm ci|apt-get install|apk add|apk upgrade)\b')


@pytest.mark.parametrize('rel', _stage_dockerfiles())
def test_per_build_args_come_after_the_dependency_installs(rel: str) -> None:
    for stage in _stages(rel):
        installs = [i for i, (k, r) in enumerate(stage) if k == 'RUN' and _INSTALL_RE.search(r)]
        late = [
            i
            for i, (k, r) in enumerate(stage)
            if k == 'ARG' and r.split('=')[0].strip() in _PER_BUILD_ARGS
        ]
        assert not installs or not late or min(late) > max(installs), (
            f'{rel}: a per-build ARG precedes an install RUN in the same stage'
        )


@pytest.mark.parametrize('rel', _stage_dockerfiles())
def test_no_recursive_chown_over_a_tree_an_earlier_copy_wrote(rel: str) -> None:
    """`chown -R`/`chmod -R` over copied files rewrites each into a second layer; use
    `COPY --chown/--chmod` (Dockerfile reference, COPY)."""
    for stage in _stages(rel):
        dests: list[str] = []
        for kind, rest in stage:
            if kind == 'COPY':
                dests.append(rest.split()[-1].rstrip('/'))
            elif kind == 'RUN':
                for m in re.finditer(r'\b(?:chown|chmod)\s+-R\s+(?:\S+\s+)((?:/\S+\s*)+)', rest):
                    paths = [p.rstrip('/') for p in m.group(1).split() if p.startswith('/')]
                    clash = [p for p in paths for d in dests if d == p or d.startswith(p + '/')]
                    assert not clash, f'{rel}: recursive chown/chmod over copied {clash}'


# Package installs take BuildKit cache mounts (RUN --mount=type=cache).
@pytest.mark.parametrize('rel', _stage_dockerfiles())
def test_package_installs_use_a_cache_mount_not_no_cache_dir(rel: str) -> None:
    for kind, rest in _instructions(rel):
        if kind != 'RUN' or not re.search(r'\b(pip install|npm ci)\b', rest):
            continue
        assert '--mount=type=cache' in rest, (
            f'{rel}: install RUN without a cache mount: {rest[:60]}'
        )
        assert '--no-cache-dir' not in rest, f'{rel}: --no-cache-dir defeats the cache mount'


def test_root_dockerignore_excludes_runtime_data_and_unread_trees() -> None:
    ignored = {
        ln.strip().rstrip('/')
        for ln in (REPO_ROOT / '.dockerignore').read_text().splitlines()
        if ln.strip() and not ln.startswith(('#', '!'))
    }
    for entry in ('data', 'secrets', 'contracts', 'monitoring', 'docker/bench', 'docker/test'):
        assert entry in ignored, f'.dockerignore does not exclude {entry}/'


def test_api_ships_the_license_and_notices_the_about_routes_serve() -> None:
    # GET /curation/about/license and /about/notices read LICENSE and ATTRIBUTION.md (src/services/about.py);
    # AGPL section 13 offers the source to network users, so the running API must carry both files.
    copies = [rest for kind, rest in _named_stages()['api'] if kind == 'COPY']
    assert any('LICENSE' in c.split() and 'ATTRIBUTION.md' in c.split() for c in copies), (
        'the api stage must copy LICENSE and ATTRIBUTION.md next to VERSION'
    )


_FORMATS_TABLE_SOURCES = ('src/', 'src/config/', 'src/domain/')


def _copy_sources(stage: list[tuple[str, str]]) -> list[str]:
    return [
        next(w for w in rest.split() if not w.startswith('--'))
        for kind, rest in stage
        if kind == 'COPY' and '--from' not in rest
    ]


def test_every_stage_that_copies_src_config_or_domain_copies_the_accepted_formats_table() -> None:
    # src/domain/accepted_formats.py reads examples/formats/accepted.tsv at import, and
    # src.config imports it, so a stage with src but no table fails its first import.
    missing = []
    for name, stage in _named_stages().items():
        sources = {s.rstrip('/') + '/' for s in _copy_sources(stage)}
        if not sources & set(_FORMATS_TABLE_SOURCES):
            continue
        if not sources & {'examples/', 'examples/formats/'}:
            missing.append(name)
    assert not missing, f'stages import src but do not copy examples/formats/: {missing}'


def _cargo_build_runs() -> list[tuple[str, str]]:
    return [
        (rel, rest)
        for rel in _dockerfiles()
        for kind, rest in _instructions(rel)
        if kind == 'RUN' and 'cargo build' in rest
    ]


_TARGET_MOUNT = re.compile(r'--mount=type=cache,([^\s]*target=/repo/engine/target[^\s]*)')


def test_a_cargo_build_never_mounts_a_shared_target_cache() -> None:
    # cargo rebuilds by file mtime (cargo fingerprint docs); a COPY keeps the checkout's mtimes, so
    # one target dir shared across checkouts let an older one reuse newer artifacts and fail. The cache
    # id must carry CARGO_CACHE_SCOPE (BuildKit cache mounts: id, sharing), one value per build line.
    runs = _cargo_build_runs()
    assert runs, 'no cargo build found: the check would pass vacuously'
    bad = []
    for rel, rest in runs:
        mount = _TARGET_MOUNT.search(rest.split('cargo build')[0])
        opts = mount.group(1) if mount else ''
        if (
            not re.search(r'(^|,)id=[^,]*\$\{CARGO_CACHE_SCOPE\}', opts)
            or 'sharing=locked' not in opts
        ):
            bad.append(rel)
    assert not bad, f'cargo target cache missing, unscoped or not sharing=locked in {bad}'


_FRESH_SOURCES = 'find /repo -path /repo/engine/target -prune -o -type f -exec touch {} +'


def test_a_cargo_build_on_a_cached_target_first_makes_the_sources_newer_than_any_artifact() -> None:
    # The scope keeps checkouts apart, not two commits of one line: `git archive` (the release script)
    # gives every file the commit time, so a later build of a commit older than the last build's run
    # had sources older than the cached artifacts and cargo (mtime freshness, checksum freshness is
    # nightly-only on 1.100) shipped the previous binary. Touching every input under /repo, the target
    # mount excepted, in the same RUN makes the workspace crates rebuild; registry crates stay cached.
    runs = _cargo_build_runs()
    assert runs, 'no cargo build found: the check would pass vacuously'
    bad = [
        rel
        for rel, rest in runs
        if _FRESH_SOURCES not in rest.split('cargo build')[0]
        or '/repo/engine/target' not in rest.split('cargo build')[0]
    ]
    assert not bad, f'cargo build reuses a target cache without touching the sources first in {bad}'


def test_a_scoped_cargo_cache_has_its_scope_arg_declared_with_a_default() -> None:
    for rel in {rel for rel, _ in _cargo_build_runs()}:
        args = [rest for kind, rest in _instructions(rel) if kind == 'ARG']
        assert 'CARGO_CACHE_SCOPE=default' in args, f'{rel} lacks ARG CARGO_CACHE_SCOPE=default'


def test_a_cargo_build_mounts_the_registry_cache_locked() -> None:
    """The release script builds the images side by side: one registry cache under a lock would make every
    Rust build wait for the others, and one without a lock is not safe (cargo's lock file is outside it)."""
    mount = r'--mount=type=cache,id=(cargo-registry-[a-z-]+),target=/usr/local/cargo/registry,sharing=locked\s'
    ids = [
        m[1] if (m := re.search(mount, rest)) else f'none in {rel}'
        for rel, rest in _cargo_build_runs()
    ]
    assert not [i for i in ids if i.startswith('none')], ids
    assert len(ids) == len(set(ids)) == 5


_VIDEO_ENGINE = 'docker/video-engine/Dockerfile'


def _video_engine_runtime_run() -> str:
    return ' '.join(rest for kind, rest in _stages(_VIDEO_ENGINE)[-1] if kind == 'RUN')


@pytest.mark.parametrize('pkg', ['build-essential', 'cmake', 'g++', 'gcc', 'linux-libc-dev'])
def test_video_engine_runtime_purges_dev_packages(pkg: str) -> None:
    run = _video_engine_runtime_run()
    assert re.search(
        rf'(?:apt-get|dpkg)\b[^&|;]*\bpurge\b[^&|;]*(?<![\w+-]){re.escape(pkg)}(?![\w+-])', run
    ), f'{_VIDEO_ENGINE}: the runtime stage must purge {pkg}'


def test_video_engine_runtime_drops_the_deepstream_samples_tree() -> None:
    assert re.search(r'rm -rf\s+\S*deepstream-[\d.]+/samples\b', _video_engine_runtime_run())


def test_video_engine_engine_reads_nothing_under_deepstream_samples() -> None:
    sources = [
        path
        for path in scanned(REPO_ROOT / 'engine/video_engine', '**/*')
        if path.suffix in {'.cpp', '.hpp', '.txt', '.yml', '.sh'}
    ]
    assert sources
    for path in sources:
        assert 'deepstream/samples' not in path.read_text(errors='ignore'), str(path)


@pytest.mark.parametrize('pkg', ['anyio', 'certifi'])
def test_video_engine_runtime_pins_fixed_python_packages(pkg: str) -> None:
    assert re.search(rf'pip3 install\b[^&|;]*\b{pkg}==', _video_engine_runtime_run())


_MOBILECLIP_PIN = re.compile(
    r'mobileclip @ git\+https://github\.com/apple/ml-mobileclip\.git@(?P<sha>[0-9a-f]{40})'
)


def test_mobileclip_installs_in_the_export_builder_only_at_a_pinned_commit_without_deps() -> None:
    """The MobileCLIP converter reads Apple's checkpoint through Apple's own `mobileclip` package (MIT,
    github.com/apple/ml-mobileclip, installed from git as its README says). Its requirements pull
    benchmark and dataset libraries the image does not want, so it goes in with --no-deps."""
    holders = {
        name: [r for k, r in stage if k == 'RUN' and 'mobileclip' in r]
        for name, stage in _named_stages().items()
    }
    assert [n for n, runs in holders.items() if runs] == ['builder-export']
    (run,) = holders['builder-export']
    match = _MOBILECLIP_PIN.search(run)
    assert match, 'the install is not pinned to a commit'
    assert '--no-deps' in run.split(match.group(0))[0].rsplit('pip install', 1)[-1]
    pyproject = (REPO_ROOT / 'pyproject.toml').read_text()
    assert match.group(0) in pyproject, 'pyproject.toml does not carry the same pin'


def test_the_export_preflight_checks_that_mobileclip_imports() -> None:
    text = (REPO_ROOT / 'export' / 'preflight.py').read_text()
    assert "import_module('mobileclip')" in text


# --- the s6-overlay supervisor and the Rust front in the api image ------------------------------
# docs/design/v080_rust/07_deployment_layouts_plan.md section 3.6. The digests are the lines of the release's
# own .sha256 files (https://github.com/just-containers/s6-overlay/releases/tag/v3.2.3.2), compared again
# when they were written here.
_PINNED_DOWNLOADS = {
    'v${RESTIC_VERSION}.tar.gz': (
        'restic-build',
        '7def5bbe05e62640f7b030b865b6f304701fd876f7836f5a6a603b56e1f4e30a',
    ),
    's6-overlay-noarch.tar.xz': (
        's6-fetch',
        '5379750ed30a84bbd2e2dd74847ba6b5bd29cd0b2e3ea2ec58049b57eb2eda12',
    ),
    's6-overlay-x86_64.tar.xz': (
        's6-fetch',
        'e6befcc96a437a3831386ecfc51808c5d3e939dc5fe3c02ae9284599e8aa2408',
    ),
}


def _adds(stage: str | None = None) -> list[tuple[str, str]]:
    """``(checksum or '', url)`` of every ADD, from the whole Dockerfile or one named stage."""
    lines = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8').splitlines(keepends=True)
    text = ''.join(ln for ln in lines if not ln.lstrip().startswith('#')).replace('\\\n', ' ')
    found: list[tuple[str, str]] = []
    current = ''
    for ln in text.splitlines():
        if ln.startswith('FROM '):
            current = ln.split()[-1]
        match = re.match(r'^ADD\s+(.*)$', ln)
        if match and (stage is None or current == stage):
            words = match.group(1).split()
            checksum = next((w.split('=', 1)[1] for w in words if w.startswith('--checksum=')), '')
            url = next(w for w in words if w.startswith('http'))
            found.append((checksum, url))
    return found


def test_the_only_downloads_are_restic_and_the_two_s6_tarballs_each_pinned_by_a_literal_digest() -> (
    None
):
    adds = _adds()
    assert len(adds) == len(_PINNED_DOWNLOADS), adds
    for checksum, url in adds:
        name = url.rsplit('/', 1)[1]
        stage, digest = _PINNED_DOWNLOADS[name]
        assert checksum == f'sha256:{digest}', f'{name}: the digest is not the pinned literal'
        assert (checksum, url) in _adds(stage), f'{name} is not fetched in stage {stage}'


def test_the_s6_tarballs_come_from_the_pinned_release_tag() -> None:
    for _, url in _adds('s6-fetch'):
        assert url.startswith(
            'https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/'
        )
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    assert 'ARG S6_OVERLAY_VERSION=3.2.3.2\n' in text


def test_the_api_target_copies_the_front_the_supervisor_and_the_members_and_ends_as_appuser() -> (
    None
):
    api = _named_stages()['api']
    copies = [rest for kind, rest in api if kind == 'COPY']
    assert '--from=op-server-build /out/ /' in copies
    assert '--from=s6-fetch /out/ /' in copies
    # folder by folder: the tarball's own files under /etc/s6-overlay (user-bundles.d/user/type) stay outside
    # every copy root of docker/app, so the pre-publish image audit sees only tracked files there
    assert 'docker/app/s6-rc.d/ /etc/s6-overlay/s6-rc.d/' in copies
    assert (
        'docker/app/user-bundles.d/user/contents.d/ /etc/s6-overlay/user-bundles.d/user/contents.d/'
        in copies
    )
    assert 'docker/app/lib/ /etc/s6-overlay/lib/' in copies
    assert 'docker/app/ /etc/s6-overlay/' not in copies
    users = [rest.split()[0] for kind, rest in api if kind == 'USER']
    assert users[-1] == 'appuser'
    # the root-owned copies come before the last USER, and nothing after it installs anything
    last_user = max(i for i, (kind, _) in enumerate(api) if kind == 'USER')
    assert not [1 for kind, _ in api[last_user:] if kind in {'COPY', 'RUN'}]
    # no ENTRYPOINT: a plain `docker run` starts what it always did, the overlay sets /init
    assert not [1 for kind, rest in api if kind == 'ENTRYPOINT']


def test_the_front_in_the_api_image_is_built_the_way_the_scale_layouts_front_image_is() -> None:
    mine = dict(_named_stages()['op-server-build'])
    theirs = _instructions('docker/op-server/Dockerfile')
    their_from = next(rest for kind, rest in theirs if kind == 'FROM')
    my_from = next(rest for kind, rest in _named_stages()['op-server-build'] if kind == 'FROM')
    assert my_from.split()[0] == their_from.split()[0], (
        'a different Rust image than the front image'
    )
    assert mine['ENV'] == 'RUSTUP_TOOLCHAIN=1.100.0'
    my_copies = {rest for kind, rest in _named_stages()['op-server-build'] if kind == 'COPY'}
    their_build_copies = {
        rest for kind, rest in theirs[: [k for k, _ in theirs].index('FROM', 1)] if kind == 'COPY'
    }
    assert my_copies == their_build_copies
    my_run = ' '.join(r for k, r in _named_stages()['op-server-build'] if k == 'RUN')
    assert 'cargo build --release --locked --manifest-path engine/Cargo.toml -p op_server' in my_run
    assert 'cargo-target-${CARGO_CACHE_SCOPE}-op-server-api' in my_run


def test_the_api_image_carries_the_packages_the_front_image_installs() -> None:
    """ExifTool and Perl read the capture metadata of the front's ingest path: the member must find the
    same ones, not an older set."""
    # The ExifTool stage, not the Rust build stage (whose apt-get only adds the C++ compiler LibRaw needs).
    exiftool = next(
        stage
        for stage in _stages('docker/op-server/Dockerfile')
        if stage[0][1].split()[-1] == 'exiftool'
    )
    front_run = next(rest for kind, rest in exiftool if kind == 'RUN' and 'apt-get install' in rest)
    listed = re.search(r'--no-install-recommends\s+(.*?)\s+&&', front_run)
    assert listed, 'the front image installs no packages: not vacuous'
    wanted = set(listed.group(1).split())
    base_run = next(
        rest
        for kind, rest in _named_stages()['base']
        if kind == 'RUN' and 'apt-get install' in rest
    )
    assert wanted <= set(base_run.split())
