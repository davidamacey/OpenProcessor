"""The API image's dependency set must stay resolvable.

perception_models' own requirements exact-pin timm==1.0.15 (and ~30 research
packages), which conflicts with open-clip-torch>=3.2 (timm>=1.0.17, the first
release with MobileCLIP2-S2). It is installed with --no-deps in the Dockerfile
instead; listing it in requirements.txt makes `docker compose build` fail with
ResolutionImpossible.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _requirement_lines() -> list[str]:
    lines = (ROOT / 'requirements' / 'requirements.txt').read_text(encoding='utf-8').splitlines()
    return [ln.split('#', 1)[0].strip() for ln in lines if ln.split('#', 1)[0].strip()]


def test_perception_models_not_resolved_with_its_own_pins() -> None:
    assert not [ln for ln in _requirement_lines() if ln.startswith('perception_models')]


def test_dockerfile_installs_pinned_perception_models_without_deps() -> None:
    dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    match = re.search(
        r'--no-deps\s*\\?\s*"perception_models @ git\+\S+@([0-9a-f]{40})"', dockerfile
    )
    assert match, 'perception_models must be installed --no-deps at a pinned commit'


def test_pe_encoder_runtime_deps_declared() -> None:
    """The API runs the torch-free PE text path (src/utils/cache.py: CLIPTokenizer, ftfy); the
    tower's own libraries (einops, timm, OpenCLIP) belong to the export image."""
    names = {re.split(r'[<>=\[ ;@]', ln, maxsplit=1)[0].lower() for ln in _requirement_lines()}
    assert {'regex', 'ftfy', 'huggingface_hub', 'transformers'} <= names
    assert not {'einops', 'timm', 'open-clip-torch'} & names
    assert {'einops', 'timm', 'open-clip-torch'} <= set(
        _file_specs('requirements/requirements-export.txt')
    )


def test_the_image_pins_fastapi_as_the_tests_do() -> None:
    """The committed OpenAPI contract and the route warm-up's test (which reads FastAPI's
    included-router internals) are checked against the test pin; an unpinned image could
    serve another FastAPI where both differ unnoticed."""
    test_lines = (
        (ROOT / 'requirements' / 'requirements-test.txt').read_text(encoding='utf-8').splitlines()
    )
    (tested,) = [ln.split('#', 1)[0].strip() for ln in test_lines if ln.startswith('fastapi')]
    assert tested in _requirement_lines()


_EXPORT_ONLY = (
    'tensorrt',
    'nvidia-modelopt',
    'onnxsim',
    'onnxslim',
    'onnx-graphsurgeon',
    'onnxscript',
)


def test_runtime_requirements_carry_no_export_toolchain() -> None:
    """The slim runtime image (API + workers) must not install the engine-build toolchain;
    it lives in requirements-export.txt and ships only in the export image."""
    names = {re.split(r'[<>=\[ ;@]', ln, maxsplit=1)[0].lower() for ln in _requirement_lines()}
    leaked = sorted(n for n in names if n.startswith(_EXPORT_ONLY))
    assert leaked == []
    assert {'onnx', 'nvidia-ml-py', 'faiss-cpu'} <= names
    assert 'tritonclient[grpc]' in ' '.join(_requirement_lines())


# What the runtime set (API and every Celery worker on the API image) must not carry: the ML set
# (requirements-ml.txt), the export set, and the packages note RS dropped
# (docs/research/image_slim_note.md, last table). A prefix names a family (`torch` and
# `torchvision`, `opencv-python` and its headless wheel).
_ML_STACK = (
    'torch',
    'ultralytics',
    'onnxruntime',
    'opencv-python',
    'matplotlib',
    'pandas',
    'timm',
    'open-clip-torch',
    'einops',
    'seaborn',
    'tabulate',
    'hdbscan',
    'cupy',
    'faiss-gpu',
    'polars',
)


def test_runtime_requirements_carry_no_ml_stack() -> None:
    """The API image imports no CUDA machine-learning library: the ML set lives in
    requirements-ml.txt and ships only in the ml and export images."""
    runtime = set(_file_specs('requirements/requirements.txt'))
    leaked = sorted(n for n in runtime if n.startswith(_ML_STACK))
    assert leaked == []
    own = set(_file_specs('requirements/requirements-ml.txt')) | set(
        _file_specs('requirements/requirements-export.txt')
    )
    assert sorted(runtime & own) == [], 'a package is in the runtime set and in an extra set'
    ml = set(_file_specs('requirements/requirements-ml.txt'))
    assert {'torch', 'torchvision', 'onnxruntime-gpu', 'opencv-python-headless'} <= ml
    assert any(n.startswith('ultralytics') for n in ml)


def test_bakeoff_requirements_repeat_no_package_of_their_parents() -> None:
    """builder-eval installs under the ML freeze: a package the runtime, ML or export sets pin
    must not be pinned a second time (a second pin can only disagree)."""
    parents: set[str] = set()
    for path in ('requirements/requirements.txt', 'requirements/requirements-ml.txt'):
        parents |= set(_file_specs(path))
    own = set(_file_specs('scripts/curation/bakeoff/requirements.txt'))
    assert sorted(own & parents) == []


def _ultralytics_specs() -> dict[str, str]:
    """The release each manifest pins, as ``ultralytics==X``. The ML set installs the headless
    distribution of the same release (``ultralytics-opencv-headless``: the plain one requires the
    GUI OpenCV wheel, which would sit beside ``opencv-python-headless`` and both own ``cv2/``)."""
    specs = {}
    for path in ('requirements/requirements-ml.txt', 'requirements/requirements-test.txt'):
        for ln in (ROOT / path).read_text(encoding='utf-8').splitlines():
            spec = ln.split('#', 1)[0].strip()
            if spec.startswith('ultralytics'):
                specs[path] = spec.replace('ultralytics-opencv-headless', 'ultralytics')
    ml_extra = _pyproject_specs('ml')
    specs['pyproject.toml'] = 'ultralytics' + ml_extra['ultralytics-opencv-headless']
    return specs


def _trainer_ultralytics() -> tuple[str, list[str]]:
    """The release the trainer stage documents and the recipe commit SHAs it declares.

    The trainer gets the PyPI release of every image through ``ml-base``; the SHA of the release
    tag stays as ``ARG ULTRALYTICS_SHA`` and is recorded in each run's manifest. It names the
    recipe, not the installed bytes. ``# ULTRALYTICS_VERSION=<X>`` next to the ARG names the release.
    """
    text = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    (stage,) = [
        b for b in re.split(r'^FROM ', text, flags=re.M) if b.startswith('ml-base AS trainer')
    ]
    (version,) = re.findall(r'^# ULTRALYTICS_VERSION=(\S+)$', stage, re.M)
    return version, re.findall(r'^ARG ULTRALYTICS_SHA=(\S+)$', stage, re.M)


def test_ultralytics_is_one_exact_version_everywhere() -> None:
    """A range lets each image build resolve a different release, and the export head
    changed inside 8.4.x without notice (#447). The ML, test and pyproject manifests carry the
    same ``==``; the trainer stage documents the same release next to the recipe commit."""
    specs = _ultralytics_specs()
    assert set(specs) == {
        'requirements/requirements-ml.txt',
        'requirements/requirements-test.txt',
        'pyproject.toml',
    }
    assert all(re.fullmatch(r'ultralytics==\d+\.\d+\.\d+', s) for s in specs.values()), specs
    assert len(set(specs.values())) == 1, specs
    trainer_version, trainer_shas = _trainer_ultralytics()
    assert f'ultralytics=={trainer_version}' in specs.values(), (trainer_version, specs)
    assert len(trainer_shas) == 1, trainer_shas
    assert re.fullmatch(r'[0-9a-f]{40}', trainer_shas[0]), trainer_shas


def test_the_trainer_installs_no_second_ultralytics_from_git() -> None:
    """The recipe commit is metadata: no line of the root Dockerfile or the trainer extras
    installs Ultralytics from a git URL (the installed bytes are the one PyPI release)."""
    assert 'ultralytics.git' not in (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    extras = (ROOT / 'docker' / 'trainer' / 'requirements.txt').read_text(encoding='utf-8')
    assert not re.search(r'^\s*ultralytics', extras, re.M)


# ---------------------------------------------------------------------------
# Exact pins, identical across manifests (ENV-11; docs/design/v070_rebuild/01_package_pins.md
# section 5). pip-style requirement lines are parsed by hand: `packaging` is not a test dep
# and only name, extras and the `==` version matter here.
# ---------------------------------------------------------------------------

_REQ_RE = re.compile(
    r'^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[(?P<extras>[^\]]*)\])?\s*(?P<spec>.*)$'
)

# One distribution family, one version: the extra or build differs, the release must not.
_VERSION_FAMILIES = {
    'onnxruntime-gpu': 'onnxruntime',
    'opencv-python-headless': 'opencv-python',
    'ultralytics-opencv-headless': 'ultralytics',
}
# CPU and CUDA builds of faiss are versioned independently and never share a venv.
_NO_SHARED_VERSION = frozenset({'faiss-cpu', 'faiss-gpu-cu12'})


def _parse(line: str) -> tuple[str, str] | None:
    text = line.split('#', 1)[0].strip()
    if not text or text.startswith('-'):
        return None
    match = _REQ_RE.match(text.split(';', 1)[0].strip())
    assert match, text
    name = match['name'].lower().replace('_', '-')
    return name, match['spec'].replace(' ', '')


def _file_specs(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in (ROOT / path).read_text(encoding='utf-8').splitlines():
        if parsed := _parse(ln):
            out[parsed[0]] = parsed[1]
    return out


def _pyproject_specs(group: str | None = None) -> dict[str, str]:
    with (ROOT / 'pyproject.toml').open('rb') as f:
        project = tomllib.load(f)['project']
    deps = project['dependencies'] if group is None else project['optional-dependencies'][group]
    return dict(p for d in deps if (p := _parse(d)))


def _runtime_manifests() -> dict[str, dict[str, str]]:
    return {
        'requirements.txt': _file_specs('requirements/requirements.txt'),
        'pyproject.toml': _pyproject_specs(),
        'requirements-test.txt': _file_specs('requirements/requirements-test.txt'),
    }


def _pinned_manifests() -> dict[str, dict[str, str]]:
    """Every manifest whose exact pins must agree: the runtime ones, the ML set, the export set and the e2e suite's."""
    return {
        **_runtime_manifests(),
        'requirements-ml.txt': _file_specs('requirements/requirements-ml.txt'),
        'pyproject.toml[ml]': _pyproject_specs('ml'),
        'requirements-export.txt': _file_specs('requirements/requirements-export.txt'),
        'pyproject.toml[export]': _pyproject_specs('export'),
        'frontend/e2e/requirements.txt': _file_specs('frontend/e2e/requirements.txt'),
    }


def _family(name: str) -> str:
    return _VERSION_FAMILIES.get(name, name)


def test_exact_pins_are_identical_across_runtime_manifests() -> None:
    versions: dict[str, dict[str, str]] = {}
    for manifest, specs in _pinned_manifests().items():
        for name, spec in specs.items():
            if spec.startswith('==') and name not in _NO_SHARED_VERSION:
                versions.setdefault(_family(name), {})[manifest] = spec
    differing = {n: v for n, v in versions.items() if len(set(v.values())) > 1}
    assert not differing, differing


def test_dev_tools_match_between_pyproject_and_the_test_requirements() -> None:
    dev = _pyproject_specs('dev')
    tests = _file_specs('requirements/requirements-test.txt')
    differing = {n: (s, tests[n]) for n, s in dev.items() if n in tests and s != tests[n]}
    assert not differing, differing


def test_ruff_pin_equals_the_pre_commit_rev() -> None:
    config = (ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8')
    (rev,) = re.findall(r'ruff-pre-commit\s*\n\s*rev:\s*[0-9a-f]{40} # frozen: v(\S+)', config)
    assert _pyproject_specs('dev')['ruff'] == f'=={rev}'
    assert _file_specs('requirements/requirements-test.txt')['ruff'] == f'=={rev}'


def _loose_runtime_lines() -> set[str]:
    """Names with a floor, a range or no version in any pinned manifest."""
    loose = set()
    groups = [
        *_runtime_manifests().values(),
        _pyproject_specs('dev'),
        _pyproject_specs('export'),
        _pyproject_specs('ml'),
        _file_specs('requirements/requirements-export.txt'),
        _file_specs('requirements/requirements-ml.txt'),
        _file_specs('docker/trainer/requirements.txt'),
    ]
    for specs in groups:
        loose |= {n for n, s in specs.items() if not re.fullmatch(r'==[^,<>=!~]+', s)}
    return loose


def test_no_floor_and_no_unpinned_runtime_line() -> None:
    loose = sorted(_loose_runtime_lines())
    assert not loose, f'pin these with == (owner rule, 01_package_pins.md): {loose}'


def test_pydantic_is_declared_explicitly_in_every_runtime_manifest() -> None:
    """fastapi only constrains pydantic loosely; the OpenAPI contract depends on the exact one."""
    for manifest, specs in _runtime_manifests().items():
        assert specs.get('pydantic', '').startswith('=='), manifest


def test_mlflow_client_pins_equal_the_server_image_release() -> None:
    compose = (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
    (tag,) = re.findall(r'MLFLOW_IMAGE:-ghcr\.io/mlflow/mlflow:v(\S+?)\}', compose)
    assert _file_specs('docker/trainer/requirements.txt')['mlflow'] == f'=={tag}'
    assert _file_specs('scripts/curation/bakeoff/requirements.txt')['mlflow-skinny'] == f'=={tag}'


def test_the_bakeoff_installs_the_mlflow_client_not_the_server() -> None:
    """The bake-off only logs params, metrics and one dict to a tracking server it reaches over
    HTTP (report.py log_mlflow). ``mlflow-skinny`` is the same ``mlflow`` module without the server,
    UI, SQL store and data-science dependencies (PyPI metadata of mlflow 3.18.0: the full package
    adds pyarrow, flask, graphene, scikit-learn, scipy ...); the full package put 167 MB of pyarrow
    into the ml image for nothing the bake-off imports."""
    specs = _file_specs('scripts/curation/bakeoff/requirements.txt')
    assert 'mlflow' not in specs
    assert 'mlflow-skinny' in specs
