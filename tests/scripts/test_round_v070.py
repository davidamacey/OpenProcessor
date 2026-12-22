"""The frozen 0.7.0 install of the round (lib/v070_snapshot.sh), its model cache and its key names, on fakes."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET  # nosec B405  reads a file this test wrote

import pytest

from tests.scripts.test_round_nodes import lib_shell
from tests.scripts.test_round_real import FAKE_NOOP, Round, make_executable, status_codes
from tests.scripts.test_round_sh import command_lines, make_sandbox, plan_lines, run_round


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def rnd(tmp_path: Path) -> Round:
    return Round(tmp_path)


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


# -- the frozen 0.7.0 install (plan 32 section 5.4 item 3) ---------------------------------------------------------------

# The acceptance run of the sandbox: `--prepare-only` is the fake 0.7.0 installer, anything else writes a green report.
FAKE_ACCEPTANCE = r"""#!/bin/bash
echo "acceptance_run $*" >> "$FAKE_LOG"
prepare=0 dir='' report=''
while (($#)); do
    case "$1" in
        --prepare-only) prepare=1 ;;
        --install-dir) dir=$2; shift ;;
        --report) report=$2; shift ;;
    esac
    shift
done
if ((prepare)); then
    echo "prepare VLM_REASONING_PARSER=[${VLM_REASONING_PARSER-unset}]" >> "$FAKE_LOG"
    mkdir -p "$dir/.install" "$dir/models"
    printf '{\n  "version": "v0.7.0",\n  "project": "op-r3-v070",\n  "install_dir": "%s",\n  "footprint": "standard",\n  "tiers": "core curation cropwright vlm trainer",\n  "gpu_plan": "triton=2,vlm=2,trainer=2",\n  "ports": "API_PORT=4903"\n}\n' "$dir" > "$dir/.install/state.json"
    printf 'MODELS=%s/models\nGPU_PROFILE=standard\n' "$dir" > "$dir/.env"
    printf 'engine\n' > "$dir/models/engine.plan"
    cat > "$dir/openprocessor" << 'CLI'
#!/bin/bash
echo "cli $* VLM_REASONING_PARSER=[${VLM_REASONING_PARSER-unset}] OP_SECRETS_DIR=[${OP_SECRETS_DIR-unset}]" >> "$FAKE_LOG"
case $1 in
    start) : > "$FAKE_VOLUMES/.running" ;;
    stop) [[ -n ${FAKE_STUCK:-} ]] || rm -f "$FAKE_VOLUMES/.running" ;;
esac
CLI
    : > "$FAKE_VOLUMES/.running"
    chmod +x "$dir/openprocessor"
    exit "${FAKE_PREPARE_RC:-0}"
else
    printf '{"phases": [{"name": "health", "status": "pass"}]}\n' > "$report"
    # a finished round removes its installs: the upgrade run leaves the test a copy of the one it read
    if [[ -n $dir && -n ${FAKE_SAVED:-} ]]; then rm -rf -- "$FAKE_SAVED"; cp -a "$dir" "$FAKE_SAVED"; fi
fi
"""
FAKE_BUNDLE = r"""#!/bin/bash
mkdir -p "$3"
: > "$3/SHA256SUMS"
"""
FAKE_GH = r"""#!/bin/bash
if [[ $1 == release && $2 == download ]]; then
    dest=''
    while (($#)); do
        [[ $1 == -D ]] && dest=$2
        shift
    done
    echo "0000  setup-openprocessor.sh" > "$dest/SHA256SUMS"
fi
exit 0
"""
# Named volumes are folders of $FAKE_VOLUMES and .running there says that the stack is up: only the install's own CLI
# stops all of it (the compose file of another folder names other services), and a copy of a running one is refused. `run` runs the named program on the host with the mounts substituted.
FAKE_VOLUME_DOCKER = r"""#!__PYTHON__
import os, shutil, subprocess, sys
from pathlib import Path

args = sys.argv[1:]
Path(os.environ['FAKE_LOG']).open('a').write('docker ' + ' '.join(args) + '\n')
volumes = Path(os.environ['FAKE_VOLUMES'])
if args[:2] == ['compose', 'version']:
    print('Docker Compose version v5.0.0')
elif args[:1] == ['compose'] and 'down' in args:
    project = args[args.index('-p') + 1]
    for folder in volumes.glob(project + '_*'):
        shutil.rmtree(folder)
    (volumes / '.running').unlink(missing_ok=True)
elif args[:2] == ['ps', '-q'] and not any('service=' in a for a in args):
    if (volumes / '.running').exists():
        print('c1')
elif args[:2] == ['volume', 'ls'] and '-q' in args:
    project = args[-1].rpartition('=')[2]
    print('\n'.join(sorted(p.name for p in volumes.glob(project + '_*'))))
elif args[:2] == ['volume', 'create']:
    (volumes / args[-1]).mkdir(parents=True, exist_ok=True)
elif args[:1] == ['run']:
    if '-cpf' in args and (volumes / '.running').exists():
        sys.exit('a copy of a stack that runs')
    mounts, entry, i = [], None, 1
    while args[i].startswith('-'):
        if args[i] == '-v':
            source, target = args[i + 1].split(':')[:2]
            source = source if source.startswith('/') else str(volumes / source)
            mounts.append((target, source))
        if args[i] == '--entrypoint':
            entry = args[i + 1]
        i += 1 if args[i] == '--rm' else 2

    def host(word):
        for target, source in sorted(mounts, key=lambda m: -len(m[0])):
            word = word.replace(target + '/', source + '/').replace(' ' + target + ' ', ' ' + source + ' ')
            if word == target:
                word = source
        return word

    sys.exit(subprocess.run([entry, *map(host, args[i + 1 :])], check=False).returncode)
"""


class V070Round:
    """Rounds of the upgrade tier alone, with a fake 0.7.0 installer, fake volumes and one snapshot folder."""

    def __init__(self, rnd: Round) -> None:
        self.rnd = rnd
        base = rnd.root.parent
        self.store, self.volumes = base / 'store', base / 'volumes'
        # the install as the last upgrade run saw it
        self.saved = base / 'saved-install'
        self.store.mkdir()
        self.volumes.mkdir()
        rnd.inputs.write_text(f'OP_R3_V070_SNAPSHOT={self.store}\n')
        release = rnd.root / 'scripts' / 'release'
        make_executable(release / 'acceptance_run.sh', FAKE_ACCEPTANCE)
        make_executable(release / 'build_deploy_bundle.sh', FAKE_BUNDLE)
        (rnd.root / 'scripts' / 'bench').mkdir()
        (rnd.root / 'scripts' / 'bench' / 'gpu_memory_budget.py').write_text('')
        git = ['git', '-C', str(rnd.root), '-c', 'user.name=t', '-c', 'user.email=t@t']
        subprocess.run([*git, 'add', '-A'], check=True)
        subprocess.run([*git, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fakes'], check=True)
        make_executable(rnd.bin / 'gh', FAKE_GH)
        make_executable(rnd.bin / 'curl', FAKE_NOOP)
        make_executable(
            rnd.bin / 'docker', FAKE_VOLUME_DOCKER.replace('__PYTHON__', sys.executable)
        )
        make_executable(
            rnd.bin / 'nvidia-smi',
            '#!/bin/bash\n[[ $* == *name,driver_version* ]] && echo "Card A, ${FAKE_DRIVER:-550.1}"\n'
            '[[ $* == *--query-gpu=index* && $1 == -i ]] && echo "$2"\nexit 0\n',
        )

    def round(self, name: str, **env: str) -> subprocess.CompletedProcess[str]:
        rnd = self.rnd
        rnd.out = rnd.root.parent / name
        (rnd.out / '.built').mkdir(parents=True)
        (rnd.out / '.built' / 'images').write_text('')
        (rnd.out / '.built' / 'test-images').write_text('')
        rnd.log.write_text('')
        # a volume the fake install "has": what a started stack keeps outside its folder
        if not env.pop('NO_VOLUME', ''):
            (self.volumes / 'op-r3-v070_openprocessor-pg').mkdir(exist_ok=True)
            (self.volumes / 'op-r3-v070_openprocessor-pg' / 'row').write_text(name)
        return subprocess.run(
            rnd.command('--only', 'acceptance-upgrade'),
            env=rnd.env(FAKE_VOLUMES=str(self.volumes), FAKE_SAVED=str(self.saved), **env),
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )

    def installed(self) -> bool:
        return '--prepare-only' in self.rnd.calls()


@pytest.fixture
def v070(rnd: Round) -> V070Round:
    return V070Round(rnd)


def test_the_second_round_restores_the_0_7_0_install_and_a_changed_key_installs_again(
    v070: V070Round,
) -> None:
    first = v070.round('r1')
    assert v070.installed(), first.stdout + first.stderr
    saved = [p for p in v070.store.iterdir() if (p / 'complete').is_file()]
    assert len(saved) == 1, first.stdout + first.stderr

    assert 'prepare VLM_REASONING_PARSER=[]' in v070.rnd.calls()

    second = v070.round('r2', NO_VOLUME='1')
    assert not v070.installed(), second.stdout + second.stderr
    install = v070.rnd.out / 'inst' / 'v070'
    assert (v070.saved / 'models' / 'engine.plan').is_file()
    assert f'MODELS={install}/models\n' in (v070.saved / '.env').read_text(), (
        'paths follow the folder'
    )
    assert (v070.rnd.out / 'keys' / 'op-r3-v070' / 'owner.key').is_file()
    calls = v070.rnd.calls()
    assert 'docker volume create' in calls
    assert 'round_owner_key.py' not in calls, 'the restored install has its owner already'
    assert 'cli start' in calls
    # 0.7.0 never writes the key and its compose file then asks for the parser of another model family
    assert 'cli start VLM_REASONING_PARSER=[]' in calls
    assert status_codes(v070.rnd.out)['installs-v070'] == '0'

    # no engine container answers in the sandbox: the memory bar is a failed case of its own, never a silent pass
    suite = ET.parse(v070.rnd.out / 'acceptance-upgrade.xml').getroot()
    failed = [c.get('name') for c in suite.iter('testcase') if c.find('failure') is not None]
    assert 'budget' in failed, ET.tostring(suite, encoding='unicode')

    third = v070.round('r3', FAKE_DRIVER='600.1')
    assert v070.installed(), third.stdout + third.stderr
    kept = [p for p in v070.store.iterdir() if (p / 'complete').is_file()]
    assert len(kept) == 1, 'one snapshot at a time'
    assert kept[0].name != saved[0].name


def test_an_existing_0_7_0_install_is_adopted_once_when_it_matches_the_key(v070: V070Round) -> None:
    first = v070.round('r1')
    assert v070.installed(), first.stdout + first.stderr
    existing = v070.rnd.root.parent / 'existing'
    shutil.copytree(v070.saved, existing)
    shutil.rmtree(v070.store)
    v070.store.mkdir()

    second = v070.round('r2', NO_VOLUME='1', ROUND_SNAPSHOT_FROM=str(existing))
    assert not v070.installed(), second.stdout + second.stderr
    assert (v070.saved / 'models' / 'engine.plan').is_file()
    assert 'round_owner_key.py' in v070.rnd.calls()
    assert [p for p in v070.store.iterdir() if (p / 'complete').is_file()]


def test_an_install_that_does_not_match_the_key_is_not_adopted(v070: V070Round) -> None:
    first = v070.round('r1')
    assert v070.installed(), first.stdout + first.stderr
    existing = v070.rnd.root.parent / 'existing'
    shutil.copytree(v070.saved, existing)
    state = existing / '.install' / 'state.json'
    state.write_text(state.read_text().replace('trainer=2', 'trainer=0'))
    shutil.rmtree(v070.store)
    v070.store.mkdir()

    second = v070.round('r2', ROUND_SNAPSHOT_FROM=str(existing))
    assert v070.installed(), second.stdout + second.stderr


def saved_snapshots(v070: V070Round) -> list[str]:
    return sorted(p.name for p in v070.store.iterdir() if (p / 'complete').is_file())


def test_a_failed_install_of_0_7_0_saves_nothing_and_keeps_the_good_snapshot(
    v070: V070Round,
) -> None:
    first = v070.round('r1')
    good = saved_snapshots(v070)
    assert len(good) == 1, first.stdout + first.stderr
    second = v070.round('r2', NO_VOLUME='1', FAKE_DRIVER='600.1', FAKE_PREPARE_RC='1')
    assert v070.installed(), second.stdout + second.stderr
    assert saved_snapshots(v070) == good
    assert status_codes(v070.rnd.out)['installs-v070'] != '0'


def test_the_snapshot_is_taken_with_every_container_of_the_install_stopped(v070: V070Round) -> None:
    """`docker compose -p NAME stop` in the checkout reads the checkout's compose file: the services 0.8.0 no longer
    has and those of a profile that is off go on writing. The install's own command stops them all."""
    first = v070.round('r1')
    assert len(saved_snapshots(v070)) == 1, first.stdout + first.stderr
    calls = v070.rnd.calls()
    assert 'cli stop' in calls
    assert 'OP_SECRETS_DIR=[unset]' in next(ln for ln in calls.splitlines() if 'cli stop' in ln)
    assert calls.index('cli stop') < calls.index('install.tar') < calls.index('cli start')


def test_an_install_that_does_not_stop_is_not_saved_and_runs_on(v070: V070Round) -> None:
    done = v070.round('r1', FAKE_STUCK='1')
    assert v070.installed(), done.stdout + done.stderr
    assert saved_snapshots(v070) == []
    assert not (v070.store / '.new').exists()
    assert 'install.tar' not in v070.rnd.calls()
    assert 'cli start' in v070.rnd.calls()
    assert 'still running' in (v070.rnd.out / 'installs-v070-key.log').read_text()


def existing_install(v070: V070Round) -> Path:
    """A 0.7.0 install folder of an earlier round, with no snapshot of it."""
    first = v070.round('r1')
    assert v070.installed(), first.stdout + first.stderr
    existing = v070.rnd.root.parent / 'existing'
    shutil.copytree(v070.saved, existing)
    shutil.rmtree(v070.store)
    v070.store.mkdir()
    return existing


def test_an_install_of_another_gpu_profile_is_not_adopted(v070: V070Round) -> None:
    existing = existing_install(v070)
    env = existing / '.env'
    env.write_text(env.read_text().replace('GPU_PROFILE=standard', 'GPU_PROFILE=full'))
    second = v070.round('r2', NO_VOLUME='1', ROUND_SNAPSHOT_FROM=str(existing))
    assert v070.installed(), second.stdout + second.stderr


def test_an_install_made_under_another_driver_is_not_adopted(v070: V070Round) -> None:
    existing = existing_install(v070)
    second = v070.round('r2', NO_VOLUME='1', FAKE_DRIVER='600.1', ROUND_SNAPSHOT_FROM=str(existing))
    assert v070.installed(), second.stdout + second.stderr


def test_an_install_is_not_adopted_onto_volumes_that_already_hold_data(v070: V070Round) -> None:
    """The copy takes the folder only: what was ingested is in the project's volumes, which compose would attach."""
    existing = existing_install(v070)
    second = v070.round('r2', ROUND_SNAPSHOT_FROM=str(existing))
    assert not v070.installed(), second.stdout + second.stderr
    assert 'volumes of op-r3-v070 exist' in (v070.rnd.out / 'installs-v070.log').read_text()
    assert status_codes(v070.rnd.out)['installs-v070'] != '0'
    assert saved_snapshots(v070) == []


def test_the_model_cache_copy_adds_what_is_missing_and_never_overwrites(tmp_path: Path) -> None:
    bin_dir, volumes = tmp_path / 'bin', tmp_path / 'volumes'
    bin_dir.mkdir()
    volumes.mkdir()
    make_executable(bin_dir / 'docker', FAKE_VOLUME_DOCKER.replace('__PYTHON__', sys.executable))
    source, target = tmp_path / 'from', tmp_path / 'to'
    for root, name, text in (
        (source, 'engines/k1/a.plan', 'new'),
        (source, 'prepared/m/k1/g.onnx', 'graph'),
        (source, 'huggingface/token', 'not a cache entry'),
        (target, 'engines/k1/a.plan', 'kept'),
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    done = lib_shell(
        f'source scripts/test/lib/v070_snapshot.sh && cache_copy {source} {target} img',
        PATH=f'{bin_dir}:{os.environ["PATH"]}',
        FAKE_LOG=str(tmp_path / 'docker.log'),
        FAKE_VOLUMES=str(volumes),
    )
    assert done.returncode == 0, done.stderr
    assert (target / 'engines/k1/a.plan').read_text() == 'kept'
    assert (target / 'prepared/m/k1/g.onnx').read_text() == 'graph'
    assert not (target / 'huggingface').exists()


def test_the_frozen_0_7_0_install_is_restored_only_when_the_inputs_name_its_folder(
    sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, cache, kept = tmp_path / 'store', tmp_path / 'cache', tmp_path / 'kept'
    for folder in (store, cache, kept):
        folder.mkdir()
    plan = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    assert 'v070_fill' not in plan
    assert 'v070_save' not in plan
    assert 'cache_copy' not in plan
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_R3_V070_SNAPSHOT={store}\nOP_R3_MODEL_CACHE={cache}\n')
    monkeypatch.setenv('ROUND_SNAPSHOT_FROM', str(kept))
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    setup = [ln.replace('\\', '') for ln in plan_lines(plan, 'installs-v070')]
    assert [ln.split('] ', 1)[1].split(':', 1)[0] for ln in setup] == ['restore', 'prepare', 'card']
    assert 'v070_fill' in setup[0]
    assert str(store) in setup[0]
    assert str(kept) in setup[0]
    save = next(ln for ln in plan_lines(plan, 'installs-v070-key') if '] snapshot:' in ln)
    assert 'v070_save' in save
    unquoted = [ln.replace('\\', '') for ln in command_lines(plan)]
    copies = [ln for ln in unquoted if 'cache_copy ' in ln]
    assert len(copies) == 2
    assert f'cache_copy {cache}/fresh ' in copies[0]
    assert '/inst/v070/cache' in copies[0]
    assert f' {cache}/v070 ' in copies[1].split('/inst/v070/cache', 1)[1]
    assert plan.index(copies[0].split(' ')[0]) < plan.index('== tier acceptance-upgrade ')
