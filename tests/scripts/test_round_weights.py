"""What a round reuses of an earlier one's fresh install, and what `--true-fresh` makes again (lib/weights_store.sh)."""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_nodes import lib_shell
from tests.scripts.test_round_sh import (
    REPO,
    _flag,
    _stage_lines,
    command_lines,
    make_sandbox,
    plan_lines,
    run_round,
)


if TYPE_CHECKING:
    from pathlib import Path


STORE_LIB = 'source scripts/test/lib/weights_store.sh && '
KEY, OLD_KEY = 'a' * 64, 'b' * 64


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


def installed_models(root: Path) -> Path:
    """A model repository after an install: two converted pairs, a config, an engine and a pair without its weights."""
    for name, text in {
        'det/1/model.json': 'det manifest',
        'det/1/model.safetensors': 'det weights',
        'det/1/trt/k/a.engine': 'engine',
        'det/config.pbtxt': 'config',
        'face/1/model.json': 'face manifest',
        'face/1/model.safetensors': 'face weights',
        'half/1/model.json': 'no weights beside it',
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())


def test_the_converted_pairs_of_one_install_seed_the_next_and_nothing_else_does(
    tmp_path: Path,
) -> None:
    models, store, target = installed_models(tmp_path / 'models'), tmp_path / 's', tmp_path / 'next'
    (store / OLD_KEY).mkdir(parents=True)
    (store / OLD_KEY / 'complete').write_text('')
    (store / 'not-ours').mkdir()
    done = lib_shell(STORE_LIB + f'weights_save {store} {KEY} {models}')
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in store.iterdir()) == [KEY, 'not-ours'], 'one key is kept'
    assert lib_shell(STORE_LIB + f'weights_seed {store} {KEY} {target}/models').returncode == 0
    assert files(target / 'models') == [
        'det/1/model.json', 'det/1/model.safetensors', 'face/1/model.json', 'face/1/model.safetensors',
    ]  # fmt: skip
    assert (target / 'models/det/1/model.safetensors').read_text() == 'det weights'


def test_another_key_seeds_nothing_and_a_model_folder_that_exists_is_left_alone(
    tmp_path: Path,
) -> None:
    models, store = installed_models(tmp_path / 'models'), tmp_path / 's'
    assert lib_shell(STORE_LIB + f'weights_save {store} {KEY} {models}').returncode == 0
    other = tmp_path / 'other'
    assert lib_shell(STORE_LIB + f'weights_seed {store} {OLD_KEY} {other}').returncode == 0
    assert not other.exists()
    other.mkdir()
    assert lib_shell(STORE_LIB + f'weights_seed {store} {KEY} {other}').returncode == 0
    assert files(other) == []


def test_an_install_without_a_converted_model_saves_nothing(tmp_path: Path) -> None:
    (tmp_path / 'models').mkdir()
    done = lib_shell(STORE_LIB + f'weights_save {tmp_path}/s {KEY} {tmp_path}/models')
    assert done.returncode != 0
    assert not (tmp_path / 's' / KEY).exists()


def test_the_key_follows_the_converter_and_only_the_converter(tmp_path: Path) -> None:
    sources = lib_shell(STORE_LIB + 'printf "%s\\n" "${WEIGHTS_SOURCES[@]}"').stdout.split()
    assert 'export' in sources
    repo = tmp_path / 'repo'
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t']
    for name in [*sources, 'README.md']:
        path = repo / (f'{name}/pins.py' if name == 'export' else name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('one')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)

    def key() -> str:
        subprocess.run([*git, 'add', '-A'], check=True)
        subprocess.run([*git, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'x'], check=True)
        done = lib_shell(STORE_LIB + f'weights_key {repo}')
        assert re.fullmatch(r'[0-9a-f]{64}\n', done.stdout), done.stderr
        return done.stdout

    first = key()
    (repo / 'README.md').write_text('two')
    assert key() == first
    (repo / 'export' / 'pins.py').write_text('two')
    second = key()
    assert second != first
    (repo / 'Dockerfile').write_text('two')
    assert key() not in {first, second}
    (repo / 'Dockerfile').unlink()
    subprocess.run([*git, 'commit', '-qam', 'gone', '--no-gpg-sign'], check=True)
    assert lib_shell(STORE_LIB + f'weights_key {repo}').returncode != 0, (
        'no key of half a converter'
    )


def test_the_key_covers_every_module_the_conversion_imports() -> None:
    sources = lib_shell(STORE_LIB + 'printf "%s\\n" "${WEIGHTS_SOURCES[@]}"').stdout.split()
    assert all((REPO / name).exists() for name in sources), sources
    todo = [*(REPO / 'export' / 'weights').glob('*.py'), REPO / 'export' / 'install_weights.py']
    todo += [REPO / name for name in sources if name.startswith('src/')]
    imported = {
        match.replace('.', '/') + '.py'
        for path in todo
        for match in re.findall(r'^\s*from (src\.[\w.]+) import', path.read_text(), re.M)
    }
    assert imported
    assert imported <= set(sources), 'add the module to WEIGHTS_SOURCES (lib/weights_store.sh)'


# -- the round's plan --------------------------------------------------------------------------------------------


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    (tmp_path / 'cache').mkdir()
    file = tmp_path / 'inputs.env'
    file.write_text(f'OP_R3_MODEL_CACHE={tmp_path / "cache"}\n')
    return file


def test_the_fresh_install_is_seeded_and_the_small_one_converts_in_an_empty_folder(
    sandbox: Path, inputs: Path
) -> None:
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    lines = _stage_lines(plan, 'installs-fresh')
    at = {name: i for i, ln in enumerate(lines) for name in [ln.split('] ')[1].split(':')[0]]}
    assert at['weights-seed'] < at['install'] < at['weights-save']
    # the installer refuses a folder it did not make unless told; the seed is a models/ folder alone
    assert '--force-existing-dir' in lines[at['install']]
    small = [ln.replace('\\', '') for ln in plan_lines(plan, 'installs-small')]
    assert not [ln for ln in small if 'weights_s' in ln or '--force-existing-dir' in ln]


def test_without_a_model_cache_the_fresh_install_starts_from_nothing(sandbox: Path) -> None:
    plan = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    assert 'weights_s' not in plan
    assert '--force-existing-dir' not in plan


def test_true_fresh_reuses_nothing_of_an_earlier_round(sandbox: Path, inputs: Path) -> None:
    args = ('--dry-run', '--true-fresh', '--inputs', str(inputs))
    plan = run_round(sandbox, *args, check_returncode=True).stdout.replace('\\', '')
    for word in ('weights_s', '--force-existing-dir', '--model-cache', 'cache_copy'):
        assert word not in plan, word


# -- one run of the supervision checks, faster polls, the browser sweep ---------------------------------------------


def acceptance_line(plan: str, tier: str) -> str:
    return next(ln for ln in plan_lines(plan, tier) if '] acceptance:' in ln).replace('\\', '')


def test_the_supervision_checks_run_once_on_the_small_install(sandbox: Path) -> None:
    plan = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    assert '--no-layout-supervision' in acceptance_line(plan, 'acceptance')
    assert _flag(acceptance_line(plan, 'acceptance'), '--layout') == 'home'
    assert '--no-layout-supervision' not in acceptance_line(plan, 'acceptance-small')


def test_the_fresh_install_does_the_supervision_checks_when_the_small_one_does_not_run(
    sandbox: Path,
) -> None:
    plan = run_round(sandbox, '--dry-run', '--only', 'acceptance', check_returncode=True).stdout
    assert '--no-layout-supervision' not in acceptance_line(plan, 'acceptance')


def test_the_read_only_browser_sweep_runs_on_workers_and_the_writes_do_not(sandbox: Path) -> None:
    plan = run_round(
        sandbox, '--dry-run', '--only', 'fe-live,fe-live-writes', check_returncode=True
    ).stdout
    lines = [ln.replace('\\', '') for ln in command_lines(plan)]
    sweep = next(ln for ln in lines if ln.startswith('[fe-live] pytest:'))
    assert ' -n 4 --dist worksteal ' in sweep
    others = [ln for ln in lines if ln.startswith(('[fe-live-writes] ', '[fe-live] collect'))]
    assert others
    assert not [ln for ln in others if '--dist' in ln]


# -- the room on the install cards ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('used', 'tiers', 'up', 'fails'),
    [
        ('16800', 'install-trt', '', 1),
        ('16800', 'fresh-card-24', '', 1),
        ('9000', 'install-trt fresh-card-24', '', 0),
        ('12000', 'install-trt fresh-card-24', '', 1),
        ('16800', 'acceptance', '', 0),
        ('40000', 'install-trt', 'op-r3-inst', 0),
        ('[N/A]', 'install-trt', '', 0),
    ],
    ids=['full', 'standard', 'fits', 'full-only', 'small', 'own-install-up', 'unknown'],
)
def test_the_preflight_refuses_a_card_that_other_work_has_taken(
    tmp_path: Path, used: str, tiers: str, up: str, fails: int
) -> None:
    """RR16: another project held 16.8 GB of the card, and two card cells were refused by the GPU plan two hours in."""
    (tmp_path / '.up').mkdir()
    if up:
        (tmp_path / '.up' / up).write_text('')
    done = lib_shell(
        f'source scripts/test/lib/round_preflight.sh; OUT={tmp_path}; UPGRADE_CARD=2; '
        f'tier_selected() {{ [[ " {tiers} " == *" $1 "* ]]; }}; '
        f'nvidia-smi() {{ echo "{used}, 49140"; }}; '
        'pf_card_room; echo "fails=$PREFLIGHT_FAILS"'
    )
    assert done.stdout.strip() == f'fails={fails}', done.stderr
    if fails:
        assert 'GPU 2' in done.stderr
