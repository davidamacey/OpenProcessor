"""The converted models and engines a round's installs start with, and what `--true-fresh` makes again (lib/engine_store.sh)."""

from __future__ import annotations

import json
import re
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
    import subprocess
    from pathlib import Path


STORE_LIB = 'source scripts/test/lib/engine_store.sh && '
CARD, OTHER_CARD = 'Card A', 'Card B'
SMI = f'nvidia-smi() {{ echo "{CARD}"; }}; '


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


def model(root: Path, name: str, weights: str, engines: dict[str, str]) -> None:
    """One converted model with its engines, given as key and card."""
    version = root / name / '1'
    version.mkdir(parents=True)
    (version / 'model.json').write_text(f'{name} manifest')
    (version / 'model.safetensors').write_text(weights)
    for key, card in engines.items():
        (version / 'trt' / key).mkdir(parents=True)
        (version / 'trt' / key / 'engine.json').write_text(json.dumps({'card': {'name': card}}))
        (version / 'trt' / key / 'engine.plan').write_text(f'{key} plan')


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / 'store'
    model(root, 'det', 'det weights', {'k1': CARD, 'k2': OTHER_CARD})
    model(root, 'face', 'face weights', {})
    model(root, 'extra', 'not an install model', {'k3': CARD})
    (root / 'det' / 'config.pbtxt').write_text('the store has its own profile')
    return root


def files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())


def seed(store: Path, models: Path, *names: str) -> subprocess.CompletedProcess[str]:
    return lib_shell(STORE_LIB + SMI + f'engine_store_seed {store} {models} 1 {" ".join(names)}')


def test_an_install_gets_its_models_and_the_engines_of_its_card_and_nothing_else(
    store: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'inst' / 'models'
    done = seed(store, models, 'det', 'face', 'absent')
    assert done.returncode == 0, done.stderr
    assert files(models) == [
        'det/1/model.json', 'det/1/model.safetensors', 'det/1/trt/k1/engine.json', 'det/1/trt/k1/engine.plan',
        'face/1/model.json', 'face/1/model.safetensors',
    ]  # fmt: skip
    copied = models / 'det/1/trt/k1/engine.plan'
    assert copied.read_text() == 'k1 plan'
    assert not copied.is_symlink()
    assert copied.stat().st_nlink == 1, 'an install that writes its file must not change the store'
    assert 'no absent; the install converts it' in done.stdout


def test_a_seed_adds_engines_to_an_install_and_replaces_nothing(
    store: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'models'
    model(models, 'det', 'det weights', {})
    model(models, 'face', 'converted another way', {})
    (store / 'face/1/trt/k4').mkdir(parents=True)
    (store / 'face/1/trt/k4/engine.json').write_text(json.dumps({'card': {'name': CARD}}))
    (store / 'face/1/trt/k4/engine.plan').write_text('of other weights')
    assert seed(store, models, 'det', 'face').returncode == 0
    assert (models / 'det/1/trt/k1/engine.plan').read_text() == 'k1 plan'
    assert (models / 'face/1/model.safetensors').read_text() == 'converted another way'
    assert not (models / 'face/1/trt').exists(), 'an engine of other weights'
    (models / 'det/1/trt/k1/engine.plan').write_text('the install built it')
    assert seed(store, models, 'det').returncode == 0
    assert (models / 'det/1/trt/k1/engine.plan').read_text() == 'the install built it'


def test_an_engine_an_install_had_to_build_is_saved_once(store: Path, tmp_path: Path) -> None:
    models = tmp_path / 'models'
    model(models, 'det', 'det weights', {'k1': CARD, 'new': CARD})
    model(models, 'face', 'converted another way', {'k9': CARD})
    model(models, 'uploaded', 'a model of the test', {'k8': CARD})
    (models / 'det/1/trt/k1/engine.plan').write_text('built again')
    half = models / 'det/1/trt/half'
    half.mkdir()
    (half / 'engine.json').write_text('{}')
    before = files(store)
    done = lib_shell(STORE_LIB + f'engine_store_save {store} {models} here')
    assert done.returncode == 0, done.stderr
    assert files(store) == before, 'a device test reads every engine of the store'
    kept = store.with_name('store-installs')
    assert files(kept) == ['det/1/trt/new/engine.json', 'det/1/trt/new/engine.plan']
    # the next install gets it, and a second save changes nothing
    target = tmp_path / 'next' / 'models'
    assert seed(store, target, 'det').returncode == 0
    assert (target / 'det/1/trt/new/engine.plan').read_text() == 'new plan'
    again = lib_shell(STORE_LIB + f'engine_store_save {store} {target} here')
    assert '0 new engines' in again.stdout, again.stderr


def test_a_store_that_is_not_there_stops_the_step(tmp_path: Path) -> None:
    done = seed(tmp_path / 'none', tmp_path / 'models', 'det')
    assert done.returncode != 0
    assert 'is missing' in done.stderr


def test_the_models_of_an_install_come_from_its_tiers() -> None:
    done = lib_shell(STORE_LIB + 'engine_store_models core,cropwright,render,curation')
    names = done.stdout.split()
    assert {'yolo26_small_trt', 'pe_image_encoder', 'plate_detector'} <= set(names), done.stderr
    assert names == sorted(set(names))
    assert 'mobileclip2_s2_image_encoder' not in names


# -- the round's plan --------------------------------------------------------------------------------------------


@pytest.fixture
def inputs(store: Path, tmp_path: Path) -> Path:
    file = tmp_path / 'inputs.env'
    file.write_text(f'OP_TRT_TEST_MODELS={store}\n')
    return file


def steps(lines: list[str]) -> dict[str, int]:
    return {ln.split('] ', 1)[1].split(':', 1)[0]: i for i, ln in enumerate(lines)}


@pytest.mark.parametrize(
    ('tier', 'install', 'folder', 'seeds', 'saves'),
    [
        # runs on the rust executor: it only passes the engines on to install-trt
        ('installs-fresh', 'install', 'fresh', True, False),
        ('install-trt', 'reinstall', 'fresh', False, True),
        ('installs-small', 'install', 'small', True, True),
        ('upgrade-card-48', 'reinstall', 'v070', True, True),
        ('upgrade-card-12', 'reinstall', 'v070', True, True),
    ],
)
def test_every_installer_run_finds_the_engines_that_are_built_already(
    sandbox: Path, inputs: Path, tier: str, install: str, folder: str, seeds: bool, saves: bool
) -> None:
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    lines = [ln.replace('\\', '') for ln in command_lines(plan) if ln.startswith(f'[{tier}] ')]
    at = steps(lines)
    assert ('engines-seed' in at) is seeds
    if seeds:
        assert at['engines-seed'] < at[install]
        assert f'/inst/{folder}/models' in lines[at['engines-seed']]
    assert ('engines-save' in at) is saves
    if saves:
        assert at[install] < at['engines-save']
        assert f'/inst/{folder}/models' in lines[at['engines-save']]
    # the installer refuses a folder it did not make unless told; the seed is a models/ folder alone
    if install == 'install':
        assert '--force-existing-dir' in lines[at[install]]


def test_the_upgrade_makes_the_persons_own_detector_itself(sandbox: Path, inputs: Path) -> None:
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    (line,) = _stage_lines(plan, 'installs-v070-engines')
    left_out = re.search(r'grep -vxE -- (\S+) ?<<<', line.replace('\\', ''))
    assert left_out, line
    # the upgrade moves a model of an old name to its new one and refuses when that folder is there
    renames = (REPO / 'scripts/lib/model_renames.sh').read_text()
    new_names = set(re.findall(r'^    "\w+\|(\w+)"$', renames, re.MULTILINE))
    assert new_names
    assert new_names <= set(left_out[1].split('|'))
    assert plan.index('[installs-v070-engines] ') < plan.index('== tier acceptance-upgrade ')
    assert plan.index('== tier acceptance-upgrade ') < plan.index('[installs-v070-engines-save] ')


# A `docker run` of the step, without Docker: its script on the two folders it mounts.
DOCKER = r"""docker() {
    local src dst name script
    while (($#)); do
        case "$1" in
            -v) case "$2" in *:/src:ro) src=${2%:/src:ro} ;; *:/dst) dst=${2%:/dst} ;; esac; shift ;;
            -c) script=$2; name=$4; break ;;
        esac
        shift
    done
    script=${script//\/src/$src}
    sh -c "${script//\/dst/$dst}" sh "$name"
}; """
QWEN = 'models--Qwen--Qwen3-VL-4B-Instruct'
CATALOG_LINES = (REPO / 'examples/vlm/catalog.tsv').read_text().splitlines()
QWEN_REVISION = next(
    dict(zip(CATALOG_LINES[0].split('\t'), ln.split('\t'), strict=True))['revision']
    for ln in CATALOG_LINES
    if ln.startswith('qwen3-vl-4b\t')
)


def vlm_seed(
    store: Path, cache: Path, name: str = 'qwen3-vl-4b'
) -> subprocess.CompletedProcess[str]:
    return lib_shell(STORE_LIB + DOCKER + f'vlm_store_seed {store} {cache} {name} image')


def test_the_vlm_an_upgrade_switches_to_comes_from_the_store(tmp_path: Path) -> None:
    kept, cache = tmp_path / 'store/vllm/hub' / QWEN, tmp_path / 'inst/cache'
    assert vlm_seed(tmp_path / 'store', cache).returncode == 0, 'the install downloads it then'
    assert not cache.exists()
    (kept / 'blobs').mkdir(parents=True)
    (kept / 'blobs/b1').write_text('weights')
    (kept / 'snapshots/older').mkdir(parents=True)
    done = vlm_seed(tmp_path / 'store', cache)
    assert done.returncode == 0
    assert QWEN_REVISION in done.stdout
    assert not cache.exists(), 'another revision does not save the download'
    snapshot = kept / 'snapshots' / QWEN_REVISION
    snapshot.mkdir()
    (snapshot / 'model.safetensors').symlink_to('../../blobs/b1')
    # a copy that was stopped half way, and one that fails: neither may pass for the whole model
    copied = cache / 'vllm/hub' / QWEN
    (cache / 'vllm/.seed' / QWEN / 'blobs').mkdir(parents=True)
    (cache / 'vllm/.seed' / QWEN / 'blobs/part').write_text('wei')
    (kept / 'blobs/b1').chmod(0)
    assert vlm_seed(tmp_path / 'store', cache).returncode != 0
    assert not copied.exists()
    (kept / 'blobs/b1').chmod(0o644)
    done = vlm_seed(tmp_path / 'store', cache)
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in (cache / 'vllm').iterdir()) == ['hub']
    assert [p.name for p in (copied / 'blobs').iterdir()] == ['b1']
    weights = copied / 'snapshots' / QWEN_REVISION / 'model.safetensors'
    assert weights.read_text() == 'weights'
    assert weights.resolve().is_relative_to(cache)
    (copied / 'blobs/b1').write_text('the install has its own')
    assert vlm_seed(tmp_path / 'store', cache).returncode == 0
    assert (copied / 'blobs/b1').read_text() == 'the install has its own'
    assert vlm_seed(tmp_path / 'store', cache, 'no-such-vlm').returncode != 0


def test_the_upgrade_gets_its_second_vlm_before_it_starts(sandbox: Path, inputs: Path) -> None:
    with inputs.open('a') as handle:
        handle.write('OP_R3_MODEL_STORE=/public/store\nOP_R3_VLM_ID=qwen3-vl-4b\n')
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    (line,) = [ln for ln in _stage_lines(plan, 'installs-v070-engines') if '] vlm-seed:' in ln]
    assert 'vlm_store_seed /public/store' in line.replace('\\', '')
    assert '/inst/v070/cache qwen3-vl-4b' in line.replace('\\', '')
    assert plan.index('] vlm-seed:') < plan.index('== tier acceptance-upgrade ')


@pytest.mark.parametrize('flags', [(), ('--true-fresh',)])
def test_an_install_starts_from_nothing_without_the_input_and_in_a_true_fresh_round(
    sandbox: Path, inputs: Path, flags: tuple[str, ...]
) -> None:
    args = (*flags, '--inputs', str(inputs)) if flags else ()
    plan = run_round(sandbox, '--dry-run', *args, check_returncode=True).stdout.replace('\\', '')
    for word in ('engine_store', '--force-existing-dir', '--model-cache'):
        assert word not in plan, word


def test_only_the_round_before_a_publish_downloads_a_model_as_a_new_user_does(
    sandbox: Path, inputs: Path
) -> None:
    """Every install reads the model store, so without this step no round would prove that a download works."""
    args = ('--dry-run', '--inputs', str(inputs))
    assert '] model-download:' not in run_round(sandbox, *args, check_returncode=True).stdout
    plan = run_round(sandbox, *args, '--true-fresh', check_returncode=True).stdout
    lines = [ln.replace('\\', '') for ln in plan_lines(plan, 'installs-small')]
    (step,) = [ln for ln in lines if '] model-download:' in ln]
    assert 'install_weights.py --models-dir /work/models --source-dir /work/sources' in step
    assert 'mktemp -d' in step, 'an empty folder, never the store'
    assert 'rm -rf' in step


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
