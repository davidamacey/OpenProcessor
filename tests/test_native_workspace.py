"""The native (Rust) workspace under ``engine/`` is wired into every gate that must see it.

Plan: docs/design/v070_rebuild/17_native_engine_plan.md section 3.1. These checks read the
configuration files only (no cargo, no network); the Rust gates themselves run in their hooks and
in the CI job ``native``.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from _tiers import resolve_tier_markers


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'engine'
PRE_COMMIT = yaml.safe_load((ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8'))
WORKFLOW = yaml.safe_load((ROOT / '.github' / 'workflows' / 'ci.yml').read_text(encoding='utf-8'))
DEPENDABOT = yaml.safe_load((ROOT / '.github' / 'dependabot.yml').read_text(encoding='utf-8'))
PYPROJECT = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
DENY = tomllib.loads((NATIVE / 'deny.toml').read_text(encoding='utf-8'))
CARGO = tomllib.loads((NATIVE / 'Cargo.toml').read_text(encoding='utf-8'))

HOOK_WRAPPER = 'scripts/dev/native_cargo.sh'
# The device tests (`#![cfg(feature = ...)]`) are compiled by none of the other gates, because no gate
# turns their features on. This one only compiles them (no card), so a break in a test, a rig or a
# config struct they use is caught before a wave runs them.
DEVICE_TESTS_CHECK = (
    'cargo check --workspace --tests --locked --features '
    'frame_engine/gpu-tests,gpu_nn/kernels,yolors/kernels,faces_rs/kernels,ppocr_rs/kernels,'
    'vit_rs/kernels,gpu_track/gpu-tests,gpu_video/gpu-tests'
)
# The cargo command of each gate, run from engine/ (the hook through the wrapper, CI through
# `working-directory`) so rustup resolves engine/rust-toolchain.toml.
CARGO_HOOKS = {
    'cargo-fmt': 'cargo fmt --all -- --check',
    'cargo-check-device-tests': DEVICE_TESTS_CHECK,
    'cargo-deny': 'cargo deny check licenses bans sources',
}
ADVISORIES = 'cargo deny check advisories'
# The three scoped gates (plan 11 section 2.2): the hook passes the changed files to the scoped wrapper,
# which runs this command on the affected crates (`$scope` is `-p a -p b` or `--workspace`).
SCOPED_WRAPPER = 'scripts/dev/native_cargo_scoped.sh'
SCOPED_HOOKS = {
    'cargo-clippy': ('clippy', 'cargo clippy $scope --all-targets --locked -- -D warnings'),
    'cargo-doc': ('doc', 'cargo doc $scope --no-deps --locked'),
    'cargo-test': ('test', 'cargo nextest run $scope --locked'),
}


def _hooks() -> dict[str, dict[str, Any]]:
    return {h['id']: h for repo in PRE_COMMIT['repos'] for h in repo['hooks']}


@pytest.mark.parametrize(('hook_id', 'command'), sorted(CARGO_HOOKS.items()))
def test_cargo_hook_runs_its_documented_command_on_native_only(hook_id: str, command: str) -> None:
    hook = _hooks()[hook_id]
    assert command in hook['entry']
    assert hook['entry'].startswith(f'{HOOK_WRAPPER} ')
    assert hook['files'] == '^engine/'
    assert hook['pass_filenames'] is False
    assert hook['language'] == 'system'
    assert 'stages' not in hook, 'the four gates run at commit time'


@pytest.mark.parametrize(('hook_id', 'mode_and_command'), sorted(SCOPED_HOOKS.items()))
def test_scoped_cargo_hook_passes_its_files_to_the_scoped_wrapper(
    hook_id: str, mode_and_command: tuple[str, str]
) -> None:
    mode, command = mode_and_command
    hook = _hooks()[hook_id]
    assert hook['entry'] == f'{SCOPED_WRAPPER} {mode}'
    # the engine's tests also parse the tracked model configs, so their hook watches them too
    watched = r'^(engine/|models/[^/]+/config\.pbtxt$)' if mode == 'test' else '^engine/'
    assert hook['files'] == watched
    assert hook['pass_filenames'] is True
    assert hook['require_serial'] is True
    assert hook['language'] == 'system'
    assert 'stages' not in hook, 'the four gates run at commit time'
    assert command in (ROOT / SCOPED_WRAPPER).read_text(encoding='utf-8')


def test_advisories_run_before_push_on_native_only() -> None:
    hook = _hooks()['cargo-deny-advisories']
    assert hook['entry'] == f'{HOOK_WRAPPER} {ADVISORIES}'
    assert hook['stages'] == ['pre-push']
    assert hook['files'] == '^engine/'


def test_ci_native_job_runs_the_gates_once_on_native_changes() -> None:
    job = WORKFLOW['jobs']['native']
    assert 'changes' in job['needs']
    assert 'needs.changes.outputs.native' in job['if']
    cargo_steps = {
        step['run']: step for step in job['steps'] if step.get('run', '').startswith('cargo ')
    }
    for command in [
        *CARGO_HOOKS.values(),
        ADVISORIES,
        'cargo build --workspace --release --locked',
    ]:
        step = next(s for run, s in cargo_steps.items() if run.startswith(command))
        assert step['working-directory'] == 'engine', f'{command} must run in engine/'
    run = '\n'.join(step.get('run', '') for step in job['steps'])
    assert 'cargo install --locked cargo-deny@0.20.2' in run
    # path-wide: a native-marked test outside tests/native/ must not be left out
    assert "pytest tests/ -q --no-cov -m 'native'" in resolve_tier_markers(run)


def test_ci_pre_commit_job_skips_the_hooks_the_native_job_runs() -> None:
    # one SKIP list for both hook stages, on the job; the hooks it names that run in other jobs than `native` are
    # proven there by tests/codegen/test_hook_config.py
    skipped = set(WORKFLOW['jobs']['pre-commit']['env']['SKIP'].split(','))
    # cargo-shear runs in the native job too (`cargo shear --deny-warnings --locked`)
    assert {*CARGO_HOOKS, *SCOPED_HOOKS, 'cargo-deny-advisories', 'cargo-shear'} <= skipped


def test_dependabot_watches_the_native_workspace() -> None:
    entry = next(
        e
        for e in DEPENDABOT['updates']
        if e['package-ecosystem'] == 'cargo' and e['directory'] == '/engine'
    )
    assert entry['schedule']['interval'] == 'weekly'
    assert {'applies-to': 'security-updates', 'patterns': ['*']} in entry['groups'].values()


def test_native_pytest_marker_is_registered() -> None:
    markers = '\n'.join(PYPROJECT['tool']['pytest']['ini_options']['markers'])
    assert re.search(r'^native: ', markers, re.MULTILINE)


def _offline_selectors() -> dict[str, list[str]]:
    sources = {
        'Makefile': ROOT / 'Makefile',
        'CLAUDE.md': ROOT / 'CLAUDE.md',
        'CONTRIBUTING.md': ROOT / 'CONTRIBUTING.md',
        'ci.yml': ROOT / '.github' / 'workflows' / 'ci.yml',
        'PULL_REQUEST_TEMPLATE.md': ROOT / '.github' / 'PULL_REQUEST_TEMPLATE.md',
    }
    found = {
        name: re.findall(
            r"pytest [^\n]*?-m '(not live[^']*)'",
            resolve_tier_markers(path.read_text(encoding='utf-8')),
        )
        for name, path in sources.items()
    }
    addopts = PYPROJECT['tool']['pytest']['ini_options']['addopts']
    found['pyproject.toml'] = [addopts[addopts.index('-m') + 1]]
    return found


def _leaves_out(expression: str, marker: str) -> bool:
    """Whether a ``-m`` expression is a plain conjunction with ``not <marker>`` among its terms.

    The place of the term does not matter: a marker added after it (``... and not differential``)
    leaves the tier out just the same.
    """
    if ' or ' in expression or '(' in expression:
        return False
    return f'not {marker}' in expression.split(' and ')


@pytest.mark.parametrize(
    'source',
    [
        'Makefile',
        'CLAUDE.md',
        'CONTRIBUTING.md',
        'ci.yml',
        'PULL_REQUEST_TEMPLATE.md',
        'pyproject.toml',
    ],
)
def test_every_offline_selector_leaves_out_native(source: str) -> None:
    expressions = _offline_selectors()[source]
    assert expressions, f'{source} has no offline pytest selector'
    for expression in expressions:
        assert _leaves_out(expression, 'native'), (source, expression)


@pytest.mark.parametrize(
    ('expression', 'expected'),
    [
        ('not live and not native', True),
        ('not live and not native and not differential', True),
        ('not native', True),
        ('not live and not families', False),
        ('not live and not native_gpu', False),
        ('not live and native', False),
        ('not live or not native', False),
    ],
)
def test_a_selector_leaves_a_marker_out_only_as_a_term_of_its_conjunction(
    expression: str, expected: bool
) -> None:
    assert _leaves_out(expression, 'native') is expected


def test_contributing_documents_the_native_tier() -> None:
    text = (ROOT / 'CONTRIBUTING.md').read_text(encoding='utf-8')
    assert re.search(r'^\| `native` \| `native` \|', text, re.MULTILINE)
    assert '-m native' in text


def test_toolchain_is_pinned_exactly_with_the_gate_components() -> None:
    toolchain = tomllib.loads((NATIVE / 'rust-toolchain.toml').read_text(encoding='utf-8'))
    assert re.fullmatch(r'\d+\.\d+\.\d+', toolchain['toolchain']['channel'])
    assert {'rustfmt', 'clippy'} <= set(toolchain['toolchain']['components'])


def test_workspace_denies_the_lints_the_plan_names_and_every_member_inherits_them() -> None:
    assert CARGO['workspace']['lints']['rust']['unsafe_op_in_unsafe_fn'] == 'deny'
    clippy = CARGO['workspace']['lints']['clippy']
    assert clippy['undocumented_unsafe_blocks'] == 'deny'
    assert clippy['unwrap_used'] == 'deny'
    assert CARGO['workspace']['package']['license'] == PYPROJECT['project']['license']['text']
    for member in CARGO['workspace']['members']:
        manifest = tomllib.loads((NATIVE / member / 'Cargo.toml').read_text(encoding='utf-8'))
        assert manifest['lints'] == {'workspace': True}, member
    clippy_config = tomllib.loads((NATIVE / 'clippy.toml').read_text(encoding='utf-8'))
    assert clippy_config['allow-unwrap-in-tests'] is True


def test_deny_allows_only_licences_that_fit_an_agpl_repository() -> None:
    allowed = set(DENY['licenses']['allow'])
    assert not [lic for lic in allowed if re.search(r'GPL|SSPL|BUSL|Commons-Clause|CC-BY-NC', lic)]
    assert {'MIT', 'Apache-2.0', 'BSD-3-Clause'} <= allowed
    assert DENY['sources']['unknown-registry'] == 'deny'
    assert DENY['sources']['unknown-git'] == 'deny'
    assert DENY['sources']['allow-git'] == []


def test_build_output_is_not_tracked_or_sent_to_a_docker_build() -> None:
    assert '/engine/target/' in (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines()
    assert 'engine/target/' in (ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()


@pytest.mark.parametrize(
    'path',
    [
        'contracts/json/frame_engine_v1.json',
        'contracts/json/frame_engine_plan_cases.json',
        'src/domain/frame_engine_wire.py',
        'scripts/codegen/frame_engine_contract.py',
        'scripts/codegen/frame_engine_plan_cases.py',
    ],
)
def test_the_contract_drift_hook_runs_when_a_frame_engine_contract_input_changes(path: str) -> None:
    pattern = _hooks()['api-contracts-drift']['files']
    assert re.search(pattern, path), path


def test_engine_image_builds_the_gpu_runtime_and_carries_cublas() -> None:
    """The image's engine opens the kernel tiers and cuBLAS at run time.

    Without the `kernels` feature the GPU pipeline refuses to start ("PTX tier sm80 ... is not compiled
    in"), and without libcublasLt.so.13 a model with a linear layer does not load (Gate 2, 9 Dec 2026).
    """
    dockerfile = (ROOT / 'docker' / 'frame-engine' / 'Dockerfile').read_text(encoding='utf-8')
    build = next(
        line
        for line in dockerfile.splitlines()
        if line.strip().removeprefix('&& ').startswith('cargo build --release')
    )
    assert '-p frame_engine --features kernels' in build
    features = tomllib.loads(
        (NATIVE / 'crates' / 'frame_engine' / 'Cargo.toml').read_text(encoding='utf-8')
    )['features']
    assert features['kernels'] == ['gpu_nn/kernels']
    pins = (ROOT / 'docker' / 'frame-engine' / 'cuda-pins.txt').read_text(encoding='utf-8')
    assert re.search(r'^nvidia-cublas==', pins, re.MULTILINE)
    wheels_stage = dockerfile.split('AS wheels')[1].split('AS build')[0]
    assert 'cublas' in wheels_stage
