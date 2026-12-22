"""The tiers loader (scripts/test/tiers.py): the one reader of the tier list in scripts/test."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'test' / 'tiers.py'
spec = importlib.util.spec_from_file_location('tiers', SCRIPT)
assert spec is not None
assert spec.loader is not None
tiers = importlib.util.module_from_spec(spec)
sys.modules['tiers'] = tiers
spec.loader.exec_module(tiers)

ONE = """
[[tier]]
name = "py-offline"
kind = "pytest"
select = "pyproject"
paths = ["tests/"]
round = "cpu-a"
ci = "ci.yml#pytest"
needs = ["input:OP_X"]
junit = "py-offline.xml"
covers_hooks = ["ruff"]
unknown_key = 1

[[tier]]
name = "py-live"
kind = "pytest"
select = "live and not live_s3"
round = "live"
ci = "none: needs the harness stack"
junit = "py-live.xml"
"""
PYPROJECT = (
    '[tool.pytest.ini_options]\naddopts = ["-v", "-m", "not live and not db", "--tb=short"]\n'
)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'tiers.toml'
    path.write_text(text)
    return path


def test_a_tier_list_loads_with_its_fields_and_keeps_unknown_keys(tmp_path):
    loaded = tiers.load(write(tmp_path, ONE))
    first = loaded[0]
    assert [t.name for t in loaded] == ['py-offline', 'py-live']
    assert first.paths == ('tests/',)
    assert first.needs == ('input:OP_X',)
    assert first.covers_hooks == ('ruff',)
    assert first.extra == {'unknown_key': 1}
    assert first.in_round
    assert loaded[1].in_round


@pytest.mark.parametrize(
    ('edit', 'message'),
    [
        ('kind = "pytest"', 'kind = "cobol"'),
        ('junit = "py-offline.xml"\n', ''),
        ('ci = "none: needs the harness stack"', 'ci = "none"'),
        ('ci = "none: needs the harness stack"', 'ci = "none:  "'),
        (
            'round = "live"\nci = "none: needs the harness stack"',
            'round = "none: no card here"\nci = "none: no card here"',
        ),
        ('name = "py-live"', 'name = "py-offline"'),
        ('paths = ["tests/"]', 'paths = "tests/"'),
    ],
)
def test_an_invalid_tier_list_is_refused(tmp_path, edit, message):
    text = ONE.replace(edit, message)
    assert text != ONE
    with pytest.raises(tiers.TiersError):
        tiers.load(write(tmp_path, text))


def test_the_pyproject_selector_resolves_to_the_addopts_marker_expression(tmp_path):
    pyproject = tmp_path / 'pyproject.toml'
    pyproject.write_text(PYPROJECT)
    loaded = tiers.load(write(tmp_path, ONE))
    assert tiers.marker_expression(loaded[0], pyproject) == 'not live and not db'
    assert tiers.marker_expression(loaded[1], pyproject) == 'live and not live_s3'
    pyproject.write_text('[tool.pytest.ini_options]\naddopts = ["-v"]\n')
    with pytest.raises(tiers.TiersError):
        tiers.marker_expression(loaded[0], pyproject)


def test_the_cli_lists_gets_and_resolves(tmp_path):
    path = write(tmp_path, ONE)
    (tmp_path / 'pyproject.toml').write_text(PYPROJECT)

    def cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), '--tiers', str(path), '--pyproject',
             str(tmp_path / 'pyproject.toml'), *args],
            capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip

    assert cli('list').stdout.split() == ['py-offline', 'py-live']
    assert cli('get', 'py-offline', 'needs').stdout.split() == ['input:OP_X']
    assert cli('marker', 'py-offline').stdout.strip() == 'not live and not db'
    assert cli('get', 'nothing', 'junit').returncode == 2


SETS = '\n[sets]\nsmoke = ["py-offline", "py-live"]\n'


def test_a_named_set_lists_its_tiers_and_an_unknown_one_is_refused(tmp_path):
    path = write(tmp_path, ONE + SETS)
    assert tiers.load_sets(path) == {'smoke': ('py-offline', 'py-live')}

    def cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), '--tiers', str(path), *args],
            capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip

    assert cli('set', 'smoke').stdout.split() == ['py-offline', 'py-live']
    unknown = cli('set', 'nothing')
    assert unknown.returncode == 2
    assert 'no set named nothing' in unknown.stderr


@pytest.mark.parametrize(
    'sets', ['smoke = "py-offline"', 'smoke = []', 'smoke = ["py-live", "py-live"]', 'smoke = [1]']
)
def test_a_set_that_is_not_a_list_of_distinct_names_is_refused(tmp_path, sets):
    with pytest.raises(tiers.TiersError):
        tiers.load_sets(write(tmp_path, f'{ONE}\n[sets]\n{sets}\n'))


@pytest.mark.parametrize(
    ('member', 'message'),
    [
        ('no-such-tier', "tier set smoke: names an unknown tier 'no-such-tier'"),
        ('fe-mutation', "tier set smoke: 'fe-mutation' runs in no round track"),
    ],
)
def test_the_matrix_check_refuses_a_set_that_names_a_tier_a_round_cannot_run(
    tmp_path, member, message
):
    real = (ROOT / 'scripts' / 'test' / 'tiers.toml').read_text(encoding='utf-8')
    text = real.replace('[sets]\n', f'[sets]\nsmoke = ["{member}"]\n')
    assert text != real
    done = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'codegen' / 'check_tier_matrix.py'),
         '--tiers', str(write(tmp_path, text))],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 1
    assert message in done.stderr


def test_the_recorded_set_of_the_targeted_round_holds_its_eighteen_tiers():
    assert len(tiers.load_sets()['rr14']) == 18
    in_round = {t.name for t in tiers.load() if t.in_round}
    assert set(tiers.load_sets()['rr14']) <= in_round


SPEED_TIERS = {'speed-image', 'speed-video', 'leak-check', 'leak-check-small'}


def test_the_speed_tiers_run_on_request_and_are_in_no_full_round_or_set():
    loaded = {t.name: t for t in tiers.load()}
    assert {n for n, t in loaded.items() if t.on_request} == SPEED_TIERS
    assert all(t.in_round and not t.in_full_round for t in loaded.values() if t.on_request)
    listed = subprocess.run(
        [sys.executable, str(SCRIPT), 'list', '--round'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert 'py-offline' in listed
    assert not SPEED_TIERS & set(listed)
    assert not SPEED_TIERS & {m for members in tiers.load_sets().values() for m in members}


@pytest.mark.parametrize(
    ('line', 'round_value'),
    [('on_request = "yes"', 'speed'), ('on_request = true', 'none: by hand')],
)
def test_on_request_is_a_flag_of_a_tier_on_a_track(tmp_path, line, round_value):
    path = tmp_path / 'tiers.toml'
    path.write_text(
        f'[[tier]]\nname = "a"\nkind = "script"\nselect = "all"\nround = "{round_value}"\n'
        f'ci = "ci.yml#pytest"\njunit = "a.xml"\n{line}\n'
    )
    with pytest.raises(tiers.TiersError, match='on_request'):
        tiers.load(path)


def test_the_release_set_and_the_first_run_paths_are_recorded():
    sets = tiers.load_sets()
    release, first = set(sets['release-0.8.0']), set(sets['first-run-paths'])
    assert len(release) == 36
    assert first <= release
    assert not release & {
        'db-scale',
        'ios-device',
        'fe-mutation',
        'py-live-burn',
        'video-engine-ctest',
    }
    full = {t.name for t in tiers.load() if t.in_full_round}
    assert release <= full
