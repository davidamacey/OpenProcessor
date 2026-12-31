"""The round's node scheduler and install tracks (scripts/test/round.sh), read from its tables and its dry run."""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_sh import (
    REPO,
    ROUND_TIERS,
    SCRIPTS,
    _flag,
    _stage_lines,
    command_lines,
    make_sandbox,
    plan_lines,
    run_round,
    tier_headers,
)


if TYPE_CHECKING:
    from pathlib import Path


# -- the scheduler: nodes, what each waits for, and the three install tracks (plan 32 section 5.4) --------------------


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


@pytest.fixture(scope='module')
def full_plan(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The dry run of a whole round, made once for the read-only checks."""
    root = make_sandbox(tmp_path_factory.mktemp('plan') / 'repo')
    return run_round(root, '--dry-run', check_returncode=True).stdout


def bash_table(name: str) -> dict[str, list[str]]:
    """One `declare -A NAME=(...)` table of round_core.sh, as bash itself reads it."""
    script = (
        f'ROOT={REPO}; source {SCRIPTS}/lib/round_core.sh; '
        f'for k in "${{!{name}[@]}}"; do printf "%s\\t%s\\n" "$k" "${{{name}[$k]}}"; done'
    )
    done = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    rows = (line.split('\t') for line in done.stdout.splitlines())
    return {key: value.split() for key, value in rows}


def before(after: dict[str, list[str]], node: str) -> set[str]:
    """Every node that has ended when `node` starts."""
    found: set[str] = set()
    todo = list(after.get(node, []))
    while todo:
        step = todo.pop()
        assert step != node, f'{node} waits for itself'
        if step not in found:
            found.add(step)
            todo += after.get(step, [])
    return found


def test_pinned_cores_of_nodes_that_can_run_together_never_overlap() -> None:
    after, cores = bash_table('NODE_AFTER'), bash_table('TRACK_CORES')
    spans = {}
    for node, value in cores.items():
        low, high = value[0].split('-')
        spans[node] = set(range(int(low), int(high) + 1))
    assert len(spans) >= 7
    for one, first in spans.items():
        for two, second in spans.items():
            if one < two and first & second:
                assert one in before(after, two) or two in before(after, one), (one, two)


# the host's cards and the nodes that use each (round_install.sh V070_GPU, INST_GPU, SMALL_GPU)
CARD_NODES = {
    0: ['engines-0', 'gpu0'],
    1: ['engines-1', 'stack-gpu', 'inst-small', 'inst-v070-card12'],
    2: ['fresh-setup', 'inst-fresh', 'v070-setup', 'inst-v070', 'inst-v070-card12'],
}


def test_two_nodes_of_one_card_never_run_together() -> None:
    after = bash_table('NODE_AFTER')
    for card, nodes in CARD_NODES.items():
        for one in nodes:
            for two in nodes:
                if one < two:
                    assert one in before(after, two) or two in before(after, one), (card, one, two)


# -- the card of the 0.7.0 install (OP_ROUND_UPGRADE_CARD) ------------------------------------------------------------


@pytest.mark.parametrize(
    ('chosen', 'card', 'device', 'follows_device_tests'),
    [('', '2', '0', False), ('0', '0', '0', True), ('', '2', '', True)],
    ids=['card-2', 'card-0', 'card-2-shared-with-the-device-tests'],
)
def test_the_upgrade_install_follows_the_card_it_is_given(
    sandbox: Path,
    monkeypatch: pytest.MonkeyPatch,
    chosen: str,
    card: str,
    device: str,
    follows_device_tests: bool,
) -> None:
    monkeypatch.setenv('OP_ROUND_UPGRADE_CARD', chosen)
    monkeypatch.setenv('OP_ROUND_DEVICE_CARD', device)
    out = run_round(
        sandbox,
        '--dry-run',
        '--only',
        'rust-gpu-device,acceptance-upgrade,upgrade-card-48',
        check_returncode=True,
    ).stdout
    prepare = next(ln for ln in plan_lines(out, 'installs-v070') if '] prepare:' in ln)
    old = prepare.replace('\\', '').split('--old-install-args ')[1]
    assert _flag(old, '--gpu-plan') == f'triton={card},vlm={card},trainer={card}'
    upgrade = next(ln for ln in plan_lines(out, 'acceptance-upgrade') if '] acceptance:' in ln)
    assert _flag(upgrade, '--train-gpu') == card
    budget = next(ln for ln in plan_lines(out, 'upgrade-card-48') if '] budget:' in ln)
    assert _flag(budget, '--gpu') == card
    line = node_lines(out)['v070-setup']
    assert ('gpu0' in line) == follows_device_tests, line
    assert 'v070-setup' in waits(out, 'inst-v070')


@pytest.mark.parametrize('chosen', ['1', '3', 'two'])
def test_an_upgrade_card_without_room_for_the_48_gb_cell_is_refused(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, chosen: str
) -> None:
    monkeypatch.setenv('OP_ROUND_UPGRADE_CARD', chosen)
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 2
    assert 'OP_ROUND_UPGRADE_CARD' in done.stderr


def test_the_two_installs_of_one_card_take_turns_in_the_plan(full_plan: str) -> None:
    lines = [line.replace('\\', '') for line in command_lines(full_plan)]

    def at(prefix: str) -> int:
        (found,) = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        return found

    assert at('[installs-fresh-stop] stop:') < at('[installs-v070] prepare:')
    assert at('[installs-v070-stop] stop:') < at('[installs-fresh-start] start:')
    assert 'env -u OP_SECRETS_DIR' in lines[at('[installs-v070-stop] stop:')]


def v070_track(
    tmp_path: Path, track: str, card: int, *marks: str, card12: bool = False
) -> list[str]:
    """The stages and tiers a 0.7.0 track reaches, in order, with the given files in its out folder."""
    for mark in marks:
        (tmp_path / mark).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / mark).write_text('')
    active = "NODE_ACTIVE['inst-v070-card12']=1;" if card12 else ''
    done = lib_shell(
        'ROOT=$PWD; declare -A NODE_ACTIVE=(); source scripts/test/lib/round_core.sh;'
        f' UPGRADE_CARD={card}; source scripts/test/lib/round_install.sh; OUT={tmp_path}; DRY=0; {active}'
        ' stage_run() { echo "$1"; }; tier_run() { echo "$1"; }; input_value() { :; };'
        f' {track}'
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def v070_tracks(tmp_path: Path, card: int, *marks: str, card12: bool = False) -> list[str]:
    """The 0.7.0 install's setup, then its tiers: the two nodes in the order the scheduler gives them."""
    setup = v070_track(tmp_path, 'track_v070_setup', card, *marks, card12=card12)
    return setup + v070_track(tmp_path, 'track_inst_v070', card, *marks, card12=card12)


@pytest.mark.parametrize('mark', ['.keep-installs', '.keep/inst-op-r3-inst'])
def test_a_fresh_install_that_is_still_wanted_comes_back_after_the_upgrade(
    tmp_path: Path, mark: str
) -> None:
    ran = v070_tracks(tmp_path, 2, '.up/op-r3-inst', mark)
    assert ran[0] == 'installs-fresh-stop'
    assert ran[-2:] == ['installs-v070-stop', 'installs-fresh-start']


def test_the_12_gb_cell_ends_the_upgrade_before_the_fresh_install_comes_back(
    tmp_path: Path,
) -> None:
    marks = ('.up/op-r3-inst', '.keep-installs')
    first = v070_tracks(tmp_path, 2, *marks, card12=True)
    assert first[0] == 'installs-fresh-stop'
    assert 'installs-fresh-start' not in first
    last = v070_track(tmp_path, 'track_inst_v070_card12', 2, *marks, card12=True)
    assert last[-2:] == ['installs-v070-stop', 'installs-fresh-start']


def test_a_fresh_install_nobody_waits_for_stays_stopped(tmp_path: Path) -> None:
    ran = v070_tracks(tmp_path, 2, '.up/op-r3-inst')
    assert ran[0] == 'installs-fresh-stop'
    assert 'installs-fresh-start' not in ran


@pytest.mark.parametrize(('card', 'marks'), [(0, ('.up/op-r3-inst', '.keep-installs')), (2, ())])
def test_an_upgrade_that_shares_no_card_stops_nothing(
    tmp_path: Path, card: int, marks: tuple[str, ...]
) -> None:
    ran = v070_tracks(tmp_path, card, *marks)
    assert not [stage for stage in ran if stage.endswith(('-stop', '-start'))], ran


def test_every_hard_need_of_a_node_is_one_of_its_waits() -> None:
    after, needs = bash_table('NODE_AFTER'), bash_table('NODE_NEEDS')
    for node, hard in needs.items():
        assert set(hard) <= set(after[node]), node


def test_every_tier_starts_after_what_it_needs_is_built() -> None:
    after = bash_table('NODE_AFTER')
    for tier in ROUND_TIERS:
        node = tier['round']
        if node == 'build':
            continue
        waited = before(after, node)
        for need in tier['needs']:
            kind, _, name = need.partition(':')
            wanted = {
                'images': ['images', 'test-images'],
                'engines': [f'engines-{name}'],
                'archive': [f'archive-{name}'],
                'install': ['images', 'bundle'],
                'harness': ['images'],
            }.get(kind, [])
            for item in wanted:
                assert item in waited, (tier['name'], need, node, item)


def node_lines(plan: str) -> dict[str, str]:
    return {ln.split()[2]: ln for ln in plan.splitlines() if ln.startswith('== node ')}


def test_every_node_that_runs_the_images_waits_for_their_scan() -> None:
    after, needs = bash_table('NODE_AFTER'), bash_table('NODE_NEEDS')
    nodes = {
        t['round']
        for t in ROUND_TIERS
        if any(n == 'images' or n.startswith('install:') for n in t['needs'])
    }
    assert len(nodes) >= 7
    for node in nodes:
        assert 'scan' in before(after, node), node
        assert 'scan' in needs[node], node


def test_an_install_is_made_beside_the_scan_and_its_tiers_wait_for_it() -> None:
    """A setup runs no tier, so nothing is proven on images whose scan has not passed (rr18: 9 minutes)."""
    after = bash_table('NODE_AFTER')
    for setup, tiers in (('fresh-setup', 'inst-fresh'), ('v070-setup', 'inst-v070')):
        assert 'scan' not in after[setup], setup
        assert not [t['name'] for t in ROUND_TIERS if t['round'] == setup]
        assert {'scan', setup} <= set(after[tiers]), tiers
    assert 'scan' not in before(after, 'fresh-setup')


def test_the_stack_of_the_12_gb_card_waits_for_no_core_set(full_plan: str) -> None:
    """None of its steps is pinned; rr17 held the card back 33 minutes for the cores of py-offline."""
    assert 'stack-gpu' not in bash_table('TRACK_CORES')
    assert not {n for n in before(bash_table('NODE_AFTER'), 'stack-gpu') if n.startswith('cpu-')}
    for tier in (t['name'] for t in ROUND_TIERS if t['round'] == 'stack-gpu'):
        assert not [ln for ln in plan_lines(full_plan, tier) if 'taskset' in ln], tier


def test_the_0_7_0_install_on_its_own_card_is_made_beside_the_fresh_one(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its tiers still wait for the fresh install, whose key names the key-set check reads."""
    monkeypatch.setenv('OP_ROUND_UPGRADE_CARD', '0')
    monkeypatch.setenv('OP_ROUND_DEVICE_CARD', '2')
    only = 'rust-gpu-device,acceptance,acceptance-upgrade'
    plan = run_round(sandbox, '--dry-run', '--only', only, check_returncode=True).stdout
    assert waits(plan, 'v070-setup') == ['images', 'bundle']
    assert {'scan', 'fresh-setup', 'v070-setup'} <= set(waits(plan, 'inst-v070'))
    monkeypatch.setenv('OP_ROUND_UPGRADE_CARD', '2')
    shared = run_round(sandbox, '--dry-run', '--only', only, check_returncode=True).stdout
    assert 'inst-fresh' in waits(shared, 'v070-setup')


def test_nothing_waits_for_the_size_check(full_plan: str) -> None:
    """It gates nothing (an image past its budget is reported), so it runs beside the tiers."""
    assert node_lines(full_plan)['sizes'].endswith('(phase 0, unpinned, after: images)')
    for table in ('NODE_AFTER', 'NODE_NEEDS'):
        assert not [node for node, waits in bash_table(table).items() if 'sizes' in waits]


def test_a_node_that_takes_a_card_over_names_the_stacks_that_must_be_down_first() -> None:
    takes = bash_table('NODE_TAKES_OVER')
    assert takes['inst-small'] == ['op-r3-gpu']
    assert takes['inst-v070-card12'] == ['op-r3-gpu', 'inst-op-r3-small']


@pytest.mark.parametrize('tiers', ['acceptance-upgrade', 'upgrade-card-12', 'fresh-card-24'])
def test_an_install_tier_chosen_alone_still_scans_the_images_it_installs(
    sandbox: Path, tiers: str
) -> None:
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_build.sh'
    lib.write_text(
        lib.read_text()
        + 'BUILD_ITEMS=(images scan test-images)\nbuild_scan() { stepn scan 60 true; }\nscan_reopen() { :; }\n'
    )
    plan = run_round(sandbox, '--dry-run', '--only', tiers, check_returncode=True).stdout
    assert '== node scan ' in plan


def test_the_dry_run_prints_what_each_node_waits_for(full_plan: str) -> None:
    nodes = node_lines(full_plan)
    assert nodes['images'].endswith('(phase 0, unpinned, after: nothing)')
    # the real segmenter of py-gpu is on the device card by default: the stack waits for the device tests
    assert nodes['stack-gpu'].endswith(
        '(phase 2, unpinned, after: images, scan, test-images, engines-1, archive-cpu, gpu0)'
    )
    assert nodes['inst-small'].endswith(
        '(phase 3, unpinned, after: images, scan, bundle, stack-gpu)'
    )
    plain = {'partition', 'gpu0', 'scale', 'mac', 'image', 'bundle'}
    tracks = {'cpu-a', 'cpu-b', 'cpu-c', 'cpu-d', 'stack-live', 'fresh-setup'}
    installs = {'inst-fresh', 'v070-setup', 'inst-v070', 'inst-v070-card12'}
    assert plain | tracks | installs <= set(nodes)


def test_a_node_that_is_not_part_of_the_run_passes_its_waits_on(sandbox: Path) -> None:
    """Without stack-gpu the small install still waits for the images it runs."""
    out = run_round(
        sandbox, '--dry-run', '--only', 'acceptance-small', check_returncode=True
    ).stdout
    nodes = node_lines(out)
    assert list(nodes) == ['images', 'scan', 'sizes', 'bundle', 'inst-small']
    assert nodes['inst-small'].endswith('after: images, scan, bundle)')


def test_an_archive_a_node_does_not_read_never_holds_it_back(sandbox: Path) -> None:
    """With the stack's tiers green already, the small install waited for the Rust archive that only they read."""
    only = 'py-offline,rust-host,acceptance-small'
    plan = run_round(sandbox, '--dry-run', '--only', only, check_returncode=True).stdout
    assert 'archive-cpu' in node_lines(plan)
    assert waits(plan, 'inst-small') == ['images', 'scan', 'bundle']


def test_a_phase_runs_the_nodes_of_that_phase_alone(sandbox: Path) -> None:
    out = run_round(sandbox, '--dry-run', '--phase', '2', check_returncode=True).stdout
    assert list(node_lines(out)) == ['stack-gpu', 'stack-live', 'image']
    assert node_lines(out)['stack-gpu'].endswith('after: nothing)')


def test_the_small_install_is_a_fresh_one_on_the_12_gb_card_and_goes_down_before_the_upgrade_takes_the_card(
    full_plan: str,
) -> None:
    line = next(ln for ln in plan_lines(full_plan, 'installs-small') if '] install:' in ln)
    line = line.replace('\\', '')
    assert _flag(line, '--footprint') == 'auto'
    assert _flag(line, '--executor') == 'auto'
    assert _flag(line, '--project') == 'op-r3-small'
    assert _flag(line, '--gpu-plan') == 'engine=1,trainer=1'
    heads = [ln for ln in full_plan.splitlines() if ln.startswith(('== tier ', '== stage '))]
    names = [ln.split()[2] for ln in heads]
    assert (
        names.index('installs-small')
        < names.index('installs-small-key')
        < names.index('acceptance-small')
        < names.index('vram-budget-small')
        < names.index('installs-small-down')
        < names.index('upgrade-card-12')
    )
    acceptance = next(
        ln for ln in plan_lines(full_plan, 'acceptance-small') if '] acceptance:' in ln
    )
    assert _flag(acceptance, '--train-gpu') == '1'
    assert _flag(acceptance, '--project-name') == 'op-r3-small'
    budget = next(ln for ln in plan_lines(full_plan, 'vram-budget-small') if '] budget:' in ln)
    assert 'config_templates/profiles/small.json' in budget
    ingest = next(ln for ln in plan_lines(full_plan, 'vram-budget-small') if '] ingest:' in ln)
    assert 'library_ingest' in ingest


def test_the_12_gb_install_asks_for_no_local_vlm_and_labels_without_one(full_plan: str) -> None:
    """No catalog VLM fits a 12 GB card: the installer refuses the tier there."""
    install = next(ln for ln in plan_lines(full_plan, 'installs-small') if '] install:' in ln)
    assert 'vlm' not in _flag(install, '--tiers')
    assert 'vlm=' not in _flag(install, '--gpu-plan')
    run = next(ln for ln in plan_lines(full_plan, 'acceptance-small') if '] acceptance:' in ln)
    assert '--skip vlm_label,loop' in run.replace('\\', '')
    # the photos come in through a library, as on the fresh install (rr18: three phases skipped themselves)
    assert '--with-library' in run
    assert '--vlm-switch-id' not in run
    assert '--vlm-live' not in run


def test_each_install_track_sets_up_and_keys_its_install_in_order(full_plan: str) -> None:
    heads = [ln for ln in full_plan.splitlines() if ln.startswith('== stage installs-')]
    assert [ln.split()[2] for ln in heads] == [
        'installs-prepare',
        'installs-fresh',
        'installs-fresh-key',
        'installs-fresh-seed',
        'installs-fresh-stop',
        'installs-v070',
        'installs-v070-key',
        'installs-small-key',
        'installs-small-down',
        'installs-v070-stop',
        'installs-fresh-start',
    ]


@pytest.mark.parametrize(
    ('tier', 'project'),
    [
        ('acceptance', 'op-r3-inst'),
        ('acceptance-small', 'op-r3-small'),
        ('acceptance-upgrade', 'op-r3-v070'),
    ],
)
def test_each_full_acceptance_run_can_sign_in_as_the_owner(
    full_plan: str, tier: str, project: str
) -> None:
    """The phase that turns a model off needs a signed-in administrator; an API key is not one."""
    line = next(ln for ln in plan_lines(full_plan, tier) if '] acceptance:' in ln).replace('\\', '')
    assert 'OP_LIVE_OWNER_EMAIL="$(< ' in line
    assert f'/keys/{project}/owner.email)' in line
    assert re.search(rf'OP_LIVE_OWNER_PASSWORD_FILE=\S*/keys/{project}/owner\.password', line)


def lib_shell(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **env},
        cwd=REPO,
    )


def test_a_cold_small_install_has_the_time_to_build_its_engines_and_a_failed_one_is_not_waited_for(
    tmp_path: Path,
) -> None:
    # a loaded host built eight of the nine engines of the 12 GB card in 90 minutes
    done = lib_shell(
        'ROOT=$PWD; source scripts/test/lib/round_core.sh; source scripts/test/lib/round_install.sh;'
        f' OUT={tmp_path}; CUR_TIER=installs-small; DRY=0; LOCAL_REPO=local; ROUND_IMAGE_TAG=t; SMALL_EXTRA_ARGS=();'
        ' register_down() { :; }; _inst_down_text() { :; }; install_alive() { return 1; }; small_url() { echo u; };'
        ' _model_cache_args() { :; }; stepn() { echo "$1 $2"; LAST_RC=124; }; _setup_small'
    )
    assert done.stdout.split() == ['install', '10800'], done.stdout + done.stderr


def test_the_kept_key_set_of_the_fresh_install_holds_names_and_no_value(tmp_path: Path) -> None:
    install = tmp_path / 'inst' / 'fresh'
    (install / '.install').mkdir(parents=True)
    (install / '.env').write_text('# NOTE=1\nHF_TOKEN=secret-value\n  export PORT=4700\n\n')
    (install / '.install' / 'managed.env').write_text('OP_EXECUTOR=rust\n')
    done = lib_shell(
        'ROOT=$PWD; source scripts/test/lib/round_core.sh; source scripts/test/lib/round_install.sh;'
        f' OUT={tmp_path}; step_sh() {{ bash -c "$3"; }}; _fresh_keyset'
    )
    assert done.returncode == 0, done.stderr
    kept = tmp_path / 'keyset' / 'fresh'
    assert (kept / '.env').read_text() == 'HF_TOKEN=\nPORT=\n'
    assert (kept / '.install' / 'managed.env').read_text() == 'OP_EXECUTOR=\n'


def test_the_kept_key_set_of_the_fresh_install_keeps_the_shape_it_was_installed_in(
    tmp_path: Path,
) -> None:
    """The key-set check derives the names only one footprint and layout write."""
    install = tmp_path / 'inst' / 'fresh'
    (install / '.install').mkdir(parents=True)
    (install / '.env').write_text('HF_TOKEN=secret-value\n')
    (install / '.install' / 'state.json').write_text(
        '{"footprint": "small", "layout": "home", "install_dir": "/some/where"}'
    )
    done = lib_shell(
        'ROOT=$PWD; source scripts/test/lib/round_core.sh; source scripts/test/lib/round_install.sh;'
        f' OUT={tmp_path}; step_sh() {{ bash -c "$3"; }}; _fresh_keyset'
    )
    assert done.returncode == 0, done.stderr
    kept = tmp_path / 'keyset' / 'fresh' / '.install' / 'state.json'
    assert json.loads(kept.read_text()) == {'footprint': 'small', 'layout': 'home'}


def test_the_0_7_0_track_registers_what_its_install_alone_records(tmp_path: Path) -> None:
    """Where the install came from and the card it was made on, saved before the teardown can take them."""
    done = lib_shell(
        'ROOT=$PWD; source scripts/test/lib/round_core.sh; source scripts/test/lib/round_install.sh;'
        f' OUT={tmp_path}; DRY=0; CUR_TIER=installs-v070; mkdir -p "$OUT/v070" "$(INST_DIR v070)/.install";'
        ' install_alive() { return 0; }; _setup_v070; echo adopted > "$OUT/v070/from";'
        ' echo "Card A" > "$(INST_DIR v070)/.install/round-card"; echo secret > "$OUT/v070/key";'
        ' mkdir "$OUT/dest"; EVIDENCE_DIR="$OUT/dest" bash "$OUT/.evidence/inst-op-r3-v070.sh"'
    )
    assert done.returncode == 0, done.stderr
    kept = {p.name for p in (tmp_path / 'dest').iterdir()}
    assert kept == {'from', 'round-card'}, 'the key of the snapshot is never evidence'


def test_an_install_tier_chosen_alone_still_gets_its_install(sandbox: Path) -> None:
    out = run_round(
        sandbox, '--dry-run', '--only', 'acceptance-small', check_returncode=True
    ).stdout
    assert '== stage installs-small-up' in out
    assert '== tier installs-small ' not in out


# tier: (installer flags the re-run carries, engine card, memory bar of the budget step)
CARD_CELLS = {
    'fresh-card-24': ({'--footprint': 'standard', '--profile': 'standard'}, '2', '--budget-mib 23040'),
    'upgrade-card-48': ({'--profile': 'full'}, '2', '--budget-mib 46000'),
    'upgrade-card-12': (
        {'--footprint': 'auto'},
        '1',
        '--profile-json config_templates/profiles/small.json',
    ),
    'install-trt': ({'--executor': 'tensorrt', '--profile': 'full'}, '2', '--budget-mib 46000'),
}  # fmt: skip


@pytest.mark.parametrize('tier', sorted(CARD_CELLS))
def test_each_card_cell_reinstalls_loads_every_model_and_holds_its_memory_bar(
    full_plan: str, tier: str
) -> None:
    flags, card, bar = CARD_CELLS[tier]
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, tier)]
    labels = [ln.split('] ', 1)[1].split(':', 1)[0] for ln in lines]
    assert labels == ['reinstall', 'health', 'cell', 'models-work', 'budget']
    for name, value in flags.items():
        assert _flag(lines[0], name) == value, name
    assert dict(kv.split('=') for kv in _flag(lines[0], '--gpu-plan').split(','))['engine'] == card
    assert _flag(lines[3], '--only') == 'health,models_work'
    assert bar in lines[4]
    assert f'--gpu {card} ' in lines[4]
    assert 'label=com.docker.compose.service=frame-engine' in lines[4]


def test_the_upgrade_is_held_to_the_24_gb_bar_after_the_acceptance_run(full_plan: str) -> None:
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, 'acceptance-upgrade')]
    labels = [ln.split('] ', 1)[1].split(':', 1)[0] for ln in lines]
    assert labels == ['acceptance', 'installs-env-diff', 'cell', 'budget']
    # the installer picks a profile from the card when it is given a placement; this cell is the 24 GB one
    assert '--profile standard' in lines[0]
    assert '--budget-mib 23040' in lines[3]
    diff = lines[1]
    assert 'scripts/release/env_keyset_diff.py' in diff
    assert _flag(diff, '--upgraded').endswith('/inst/v070')
    assert _flag(diff, '--fresh').endswith('/keyset/fresh')
    assert _flag(diff, '--allow') == 'scripts/release/env_keyset_allow.tsv'
    kept = next(ln for ln in plan_lines(full_plan, 'installs-fresh-key') if '] keyset:' in ln)
    assert '/keyset/fresh' in kept


def test_the_key_set_check_needs_the_fresh_install_of_the_round(sandbox: Path) -> None:
    out = run_round(
        sandbox, '--dry-run', '--only', 'acceptance-upgrade', check_returncode=True
    ).stdout
    assert 'env_keyset_diff' not in out
    assert 'keyset' not in out


def test_the_upgrade_acceptance_has_six_hours(full_plan: str) -> None:
    """It upgrades, converts the legacy detectors, re-runs the installer and then runs every phase: four hours did
    not hold them."""
    run = next(ln for ln in plan_lines(full_plan, 'acceptance-upgrade') if '] acceptance:' in ln)
    assert '--kill-after=60 21600 ' in run


def test_the_fresh_card_tier_runs_before_the_tensorrt_reinstall(full_plan: str) -> None:
    headers = tier_headers(full_plan)
    assert headers.index('example-wheel') < headers.index('fresh-card-24')
    assert headers.index('fresh-card-24') < headers.index('install-trt')
    assert headers.index('acceptance-upgrade') < headers.index('upgrade-card-48')
    assert headers.index('upgrade-card-48') < headers.index('upgrade-card-12')


def test_the_wheel_example_gives_its_jobs_time_for_a_promote_that_exports(full_plan: str) -> None:
    line = next(ln for ln in plan_lines(full_plan, 'example-wheel') if '] wheel-example:' in ln)
    assert _flag(line, '--job-timeout') == '1800'
    bound = re.search(r'--kill-after=60 (\d+) ', line)
    assert bound is not None
    assert int(bound.group(1)) >= 900 * 2 + 900 + 1800 + 1800


def test_the_seed_must_find_its_faces_when_a_browser_tier_reads_them(sandbox: Path) -> None:
    for only, wanted in (('acceptance', False), ('fe-live', True)):
        out = run_round(sandbox, '--dry-run', '--only', only, check_returncode=True).stdout
        folder = next(ln for ln in _stage_lines(out, 'installs-fresh') if '] seed-folder:' in ln)
        assert ('--require-faces' in folder) is wanted, only


# what each cell's install must record: footprint, GPU profile, executor (a card-size proof is of the profile that ran)
CELLS = {
    'installs-small': ('inst/small', 'small small auto'),
    'fresh-card-24': ('inst/fresh', 'standard standard rust'),
    'upgrade-card-12': ('inst/v070', 'standard small auto'),
    'acceptance-upgrade': ('inst/v070', 'standard standard auto'),
    'upgrade-card-48': ('inst/v070', 'standard full auto'),
    'install-trt': ('inst/fresh', 'small full tensorrt'),
}


@pytest.mark.parametrize('tier', sorted(CELLS))
def test_each_card_cell_checks_the_profile_its_install_records(full_plan: str, tier: str) -> None:
    folder, wanted = CELLS[tier]
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, tier)]
    check = next(ln for ln in lines if '] cell:' in ln)
    assert re.search(rf'cell_state \S*/{folder} {wanted}\b', check), check


def test_the_tensorrt_install_names_its_footprint(full_plan: str) -> None:
    """``fresh-card-24`` moves the same install to ``standard``, and a re-run keeps what it finds."""
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, 'install-trt')]
    line = next(ln for ln in lines if '] reinstall:' in ln)
    assert '--footprint small' in line, line


def installed(folder: Path, footprint: str, profile: str, executor: str | None) -> Path:
    (folder / '.install').mkdir(parents=True)
    (folder / '.install' / 'state.json').write_text(
        f'{{"footprint": "{footprint}", "gpu_plan": "engine=1,vlm=1,profile={profile}"}}\n'
    )
    line = f'OP_FRAME_ENGINE_EXECUTOR={executor}\n' if executor else ''
    # the installer keeps the settings it computes in managed.env; .env is what a person sets
    (folder / '.install' / 'managed.env').write_text(f'OP_FRAME_ENGINE_LANES=1\n{line}')
    (folder / '.env').write_text('HF_TOKEN=secret-value\n')
    return folder


@pytest.mark.parametrize(
    ('have', 'ok'),
    [
        (('standard', 'small', None), True),
        (('standard', 'small', 'auto'), True),
        (('standard', 'full', 'auto'), False),
        (('small', 'small', 'auto'), False),
        (('standard', 'small', 'rust'), False),
    ],
)
def test_the_cell_check_reads_the_record_of_the_install(
    tmp_path: Path, have: tuple[str, str, str | None], ok: bool
) -> None:
    folder = installed(tmp_path / 'install', *have)
    done = lib_shell(
        f'source scripts/test/lib/cell_state.sh && cell_state {folder} standard small auto'
    )
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert 'secret-value' not in done.stdout + done.stderr
    if not ok:
        assert have[1] in done.stderr, 'the message says what the install records'


def test_the_cell_check_takes_a_persons_setting_over_the_installers(tmp_path: Path) -> None:
    folder = installed(tmp_path / 'install', 'standard', 'small', 'rust')
    (folder / '.env').write_text('OP_FRAME_ENGINE_EXECUTOR=auto\n')
    done = lib_shell(
        f'source scripts/test/lib/cell_state.sh && cell_state {folder} standard small auto'
    )
    assert done.returncode == 0, done.stdout + done.stderr


def _store(tmp_path: Path) -> Path:
    for name in ('pytorch_models', 'huggingface', 'vllm', 'sam3'):
        (tmp_path / 'store' / name).mkdir(parents=True)
    return tmp_path / 'store'


@pytest.mark.parametrize('flags', [(), ('--true-fresh',)])
def test_every_install_reads_the_published_models_from_the_one_store(
    sandbox: Path, tmp_path: Path, flags: tuple[str, ...]
) -> None:
    """No round downloads or copies them again, the last one before a publish included."""
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_R3_MODEL_STORE={_store(tmp_path)}\nOP_R3_MODEL_CACHE={tmp_path}/cache\n')
    plan = run_round(
        sandbox, '--dry-run', *flags, '--inputs', str(inputs), check_returncode=True
    ).stdout
    small = [ln.replace('\\', '') for ln in plan_lines(plan, 'installs-small')]
    for lines in (_stage_lines(plan, 'installs-fresh'), small):
        link = next(i for i, ln in enumerate(lines) if '] model-store:' in ln)
        install = next(i for i, ln in enumerate(lines) if '] install:' in ln)
        assert link < install
        folder = _flag(lines[install], '--model-cache')
        assert folder.startswith(f'{tmp_path}/cache/') is not bool(flags)
        assert f'{tmp_path}/store {folder} ' in lines[link]
        assert not flags or '/inst/model-cache/' in folder, 'it goes with the installs of the round'


def test_the_store_is_linked_and_a_second_copy_is_refused_not_removed(tmp_path: Path) -> None:
    store, cache = _store(tmp_path), tmp_path / 'cache'
    (store / 'vllm' / 'model').write_text('weights')
    (cache / 'sam3').mkdir(parents=True)
    call = (
        'OUT=/nonexistent; source scripts/test/lib/round_install.sh;'
        f' model_store_link {store} {cache} "${{MODEL_STORE_FOLDERS[@]}}"'
    )
    for _ in range(2):
        done = lib_shell(call)
        assert done.returncode == 0, done.stdout + done.stderr
    assert (cache / 'vllm').readlink() == store / 'vllm'
    assert (cache / 'vllm' / 'model').read_text() == 'weights'
    assert (cache / 'sam3').is_symlink()
    (cache / 'vllm').unlink()
    (cache / 'vllm').mkdir()
    (cache / 'vllm' / 'model').write_text('a copy')
    done = lib_shell(call)
    assert done.returncode != 0
    assert 'its own copy' in done.stderr
    assert (cache / 'vllm' / 'model').read_text() == 'a copy'


def test_the_engine_builds_read_the_sources_of_the_store(sandbox: Path, tmp_path: Path) -> None:
    inputs = tmp_path / 'inputs.env'
    store = _store(tmp_path)
    inputs.write_text(f'OP_R3_MODEL_STORE={store}\n')
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    calls = [
        ln.replace('\\', '')
        for ln in command_lines(plan)
        if 'build_test_engines.sh' in ln or 'model_vram_table.sh' in ln
    ]
    assert calls
    for call in calls:
        assert f'--sources {store}/pytorch_models' in call, call


@pytest.mark.parametrize(('store_held', 'passes'), [(True, True), (False, False)])
def test_the_preflight_of_the_engine_build_looks_in_the_store(
    tmp_path: Path, store_held: bool, passes: bool
) -> None:
    store = tmp_path / 'store'
    if store_held:
        (store / 'pytorch_models').mkdir(parents=True)
    done = lib_shell(
        'source scripts/test/lib/round_preflight.sh; pf_needed() { return 0; }; '
        f'input_value() {{ [[ $1 != OP_R3_MODEL_STORE ]] || echo {store}; }}; '
        f'MAIN_ROOT={tmp_path}/none; pf_fail() {{ echo "$*"; exit 1; }}; pf_engine_cache'
    )
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert passes or f'{store}/pytorch_models' in done.stdout


def test_the_two_fresh_installs_keep_separate_model_caches(sandbox: Path, tmp_path: Path) -> None:
    """They run side by side, and the engine builds of one cache folder would take each other's scratch folders."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_R3_MODEL_CACHE={cache}\n')
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    small = next(ln for ln in plan_lines(plan, 'installs-small') if '] install:' in ln)
    fresh = next(ln for ln in _stage_lines(plan, 'installs-fresh') if '] install:' in ln)
    assert _flag(small.replace('\\', ''), '--model-cache') == f'{cache}/small'
    assert _flag(fresh, '--model-cache') == f'{cache}/fresh'
    copies = [ln.replace('\\', '') for ln in command_lines(plan) if 'cache_copy' in ln]
    into = [c for c in copies if '] engine-cache:' in c]
    back = [c for c in copies if '] engine-cache-back:' in c]
    assert len(into) == 1
    assert f'cache_copy {cache}/fresh ' in into[0]
    assert f'cache_copy {cache}/v070 ' in into[0]
    assert len(back) == 1
    assert f' {cache}/v070 ' in back[0]
    assert f'{cache}/fresh' not in back[0], 'nothing writes a cache that another install is using'


# -- the device tests' card (OP_ROUND_DEVICE_CARD) -------------------------------------------------------------------


def device_plan(sandbox: Path, card: str | None, only: str) -> str:
    env = {k: v for k, v in os.environ.items() if k != 'OP_ROUND_DEVICE_CARD'}
    if card is not None:
        env['OP_ROUND_DEVICE_CARD'] = card
    done = subprocess.run(
        [
            'bash',
            str(sandbox / 'scripts' / 'test' / 'round.sh'),
            '--dry-run',
            '--out',
            str(sandbox / 'out'),
            '--only',
            only,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=110,
        env={**env, 'ROUND_CARGO_ROOT': str(sandbox / 'cargo')},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def waits(plan: str, node: str) -> list[str]:
    line = next(ln for ln in plan.splitlines() if ln.startswith(f'== node {node} '))
    return line.split('after: ', 1)[1].rstrip(')').split(', ')


DEVICE_TIERS = 'rust-gpu-device,native-parity-real'


def test_the_device_tests_run_on_the_card_the_environment_names(sandbox: Path) -> None:
    lines = [ln.replace('\\', '') for ln in command_lines(device_plan(sandbox, '2', DEVICE_TIERS))]
    engines = next(ln for ln in lines if ln.startswith('[build-engines-0] '))
    assert 'build_test_engines.sh --card 2 ' in engines
    runner = next(ln for ln in lines if ln.startswith('[rust-gpu-device] runner:'))
    assert 'gpu_device_tests.sh --gpu 2 ' in runner
    parity = next(ln for ln in lines if ln.startswith('[native-parity-real] run-real:'))
    assert 'run_real.py --gpu 2 ' in parity


def test_the_device_tests_run_on_card_2_unless_the_environment_names_one(sandbox: Path) -> None:
    """Card 0 is other projects' on this host: the round takes it only when told."""
    plan = device_plan(sandbox, None, DEVICE_TIERS + ',acceptance')
    lines = [ln.replace('\\', '') for ln in command_lines(plan)]
    engines = next(ln for ln in lines if ln.startswith('[build-engines-0] '))
    assert 'build_test_engines.sh --card 2 ' in engines
    runner = next(ln for ln in lines if ln.startswith('[rust-gpu-device] runner:'))
    assert 'gpu_device_tests.sh --gpu 2 ' in runner
    assert 'gpu0' in waits(plan, 'fresh-setup')


def test_the_fresh_install_waits_for_the_device_tests_that_share_its_card(sandbox: Path) -> None:
    plan = device_plan(sandbox, '2', DEVICE_TIERS + ',acceptance')
    assert 'gpu0' in waits(plan, 'fresh-setup')
    assert 'gpu0' not in waits(
        device_plan(sandbox, '0', DEVICE_TIERS + ',acceptance'), 'fresh-setup'
    )


def test_on_the_stack_card_the_device_tests_run_alone_and_the_engines_are_built_once(
    sandbox: Path,
) -> None:
    plan = device_plan(sandbox, '1', 'rust-gpu-device,py-gpu,acceptance-small')
    assert 'gpu0' in waits(plan, 'stack-gpu')
    assert 'engines-1' in waits(plan, 'engines-0')
    calls = [ln.replace('\\', '') for ln in command_lines(plan) if 'build_test_engines.sh' in ln]
    weights, build = calls  # the repository's missing models once, then the one engine build
    assert '--weights-only' in weights
    assert '--card 1 ' in build
    alone = device_plan(sandbox, '1', 'rust-gpu-device')
    assert 'build_test_engines.sh --card 1 ' in alone.replace('\\', '')


def test_the_device_card_is_a_card_number(sandbox: Path) -> None:
    done = subprocess.run(
        ['bash', str(sandbox / 'scripts' / 'test' / 'round.sh'), '--dry-run'],
        check=False,
        capture_output=True,
        text=True,
        timeout=110,
        env={**os.environ, 'OP_ROUND_DEVICE_CARD': 'two'},
    )
    assert done.returncode == 2
    assert 'OP_ROUND_DEVICE_CARD' in done.stderr


def test_the_native_engine_is_built_before_its_tests(sandbox: Path) -> None:
    # built inside the first test's setup, the engine had that test's time limit and a loaded host overran it
    done = run_round(sandbox, '--dry-run', '--only', 'py-native')
    assert done.returncode == 0, done.stderr
    build = done.stdout.find('cargo build --release --locked -p frame_engine')
    tests = done.stdout.find('[py-native] pytest:')
    assert 0 <= build < tests, done.stdout
