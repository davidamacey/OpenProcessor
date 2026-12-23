"""A tier's green result is reused only for the same content (`scripts/test/tier_keys.py`, `tier_reuse.py`)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'test'))

import tier_keys
import tier_reuse


REPO = Path(__file__).resolve().parents[2]
TIERS = """
[[tier]]
name = "unit"
kind = "script"
select = "all"
paths = ["api/"]
round = "cpu-a"
ci = "none: x"
junit = "unit.xml"
[[tier]]
name = "web"
kind = "script"
select = "all"
paths = ["web/"]
round = "cpu-b"
ci = "none: x"
needs = ["input:PHOTOS"]
junit = "web.xml"
[[tier]]
name = "live"
kind = "script"
select = "all"
round = "cpu-b"
ci = "none: x"
needs = ["images"]
junit = "live.xml"
[[tier]]
name = "phone"
kind = "script"
select = "all"
round = "cpu-b"
ci = "none: x"
junit = "phone.xml"
"""
INPUTS = """
[areas]
web = ["web/"]
api = ["api/"]
harness = ["scripts/"]
[views.api]
ignores = ["web"]
[views.web]
ignores = ["api"]
[tiers]
unit = { view = "api", max_age_days = 3 }
web = { view = "web" }
live = {}
phone = { view = "api", never = "a cabled phone" }
"""
GREEN = '<testsuite><testcase classname="c" name="a"/></testsuite>'


class Repo:
    """A small repository, an inputs file, a store and one round folder."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / 'repo'
        self.photos = tmp / 'photos'
        self.photos.mkdir()
        (self.photos / 'a.jpg').write_text('a')
        self.inputs = tmp / 'inputs.env'
        self.inputs.write_text(f'PHOTOS={self.photos}\n')
        self.store = tmp / 'store'
        self.out = tmp / 'out'
        self.out.mkdir()
        self.root.mkdir()
        self.git('init', '-q', '-b', 'main')
        self.write('scripts/test/tiers.toml', TIERS)
        self.write('scripts/test/tier_inputs.toml', INPUTS)
        self.write('.gitignore', '.venv\n')
        self.write('api/a.py', '1')
        self.write('web/a.ts', '1')
        self.base = self.commit()

    def git(self, *args: str) -> str:
        return subprocess.run(
            ['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self) -> str:
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', 'x')
        return self.git('rev-parse', 'HEAD')

    def edit(self, rel: str, text: str = '2') -> str:
        self.write(rel, text)
        return self.commit()

    def run(self, *args: str) -> tuple[int, str, str]:
        done = subprocess.run(
            [
                sys.executable, str(REPO / 'scripts/test/tier_reuse.py'), '--root', str(self.root),
                '--store', str(self.store), '--inputs', str(self.inputs), *args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )  # fmt: skip
        return done.returncode, done.stdout, done.stderr

    def key(self, tier: str, *facts: str) -> str:
        code, out, err = self.run('key', tier, *facts)
        assert code == 0, err
        return out.strip()

    def record(self, tier: str, junit: str = GREEN, key: str | None = None) -> tuple[int, str]:
        (self.out / f'{tier}.xml').write_text(junit)
        (self.out / f'ids_{tier}.txt').write_text('c::a\n')
        code, _, err = self.run(
            'record', tier, '--key', key or self.key(tier), '--out', str(self.out)
        )
        return code, err

    def plan(self, *tiers: str) -> dict[str, str]:
        code, out, err = self.run('plan', *tiers)
        assert code == 0, err
        return {row.split('\t')[0]: row.split('\t')[1] for row in out.splitlines()}


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


# -- reuse ----------------------------------------------------------------------------------------------------------


def test_a_green_tier_is_reused_on_a_later_head_that_changed_nothing_it_reads(repo: Repo) -> None:
    assert repo.record('unit') == (0, '')
    repo.edit('web/a.ts')
    assert repo.plan('unit', 'web') == {'unit': repo.base}
    repo.edit('api/a.py')
    code, out, err = repo.run('plan', 'unit')
    assert (code, out) == (0, '')
    assert 'api/a.py' in err
    repo.edit('api/a.py', '1')
    assert repo.plan('unit') == {'unit': repo.base}, 'the same content again has the same key'


@pytest.mark.parametrize('path', ['new_folder/x', 'scripts/test/round.sh'])
def test_an_unclassified_path_and_the_harness_end_the_reuse(repo: Repo, path: str) -> None:
    repo.record('unit')
    repo.edit(path)
    assert repo.plan('unit') == {}


def test_the_tiers_own_row_is_in_its_key_and_another_tiers_is_not(repo: Repo) -> None:
    text = INPUTS.replace('harness = ["scripts/"]', 'lists = ["scripts/test/"]').replace(
        '["web"]', '["web", "lists"]'
    )
    repo.edit('scripts/test/tier_inputs.toml', text)
    head = repo.git('rev-parse', 'HEAD')
    repo.record('unit')
    repo.edit('scripts/test/tiers.toml', TIERS.replace('round = "cpu-b"', 'round = "cpu-c"'))
    assert repo.plan('unit') == {'unit': head}
    repo.edit('scripts/test/tiers.toml', TIERS.replace('select = "all"', 'select = "some"', 1))
    assert repo.plan('unit') == {}


def test_a_fact_of_the_command_is_in_the_key(repo: Repo) -> None:
    assert repo.key('unit', '--fact', 'unit:card=1') != repo.key('unit', '--fact', 'unit:card=2')
    assert repo.key('unit') == repo.key('unit', '--fact', 'web:card=2')


def test_what_an_input_names_outside_the_repository_is_in_the_key(repo: Repo) -> None:
    before = repo.key('web')
    assert before == repo.key('web')
    (repo.photos / 'b.jpg').write_text('b')
    assert repo.key('web') != before
    unit = repo.key('unit')
    repo.inputs.write_text(repo.inputs.read_text() + 'OTHER=1\n')
    assert repo.key('unit') != unit, 'every tier gets the shared inputs'


def test_a_tier_whose_outside_inputs_cannot_be_named_has_no_key(repo: Repo) -> None:
    code, out, err = repo.run('key', 'live')
    assert (code, out) == (3, '')
    assert 'OP_R3_OS_REFRESH' in err
    code, out, err = repo.run('key', 'phone')
    assert (code, out) == (3, '')
    assert 'a cabled phone' in err
    repo.inputs.write_text('PHOTOS=/no/such/folder\n')
    assert repo.run('key', 'web')[0] == 3


def test_a_result_older_than_the_tiers_limit_is_not_reused(repo: Repo) -> None:
    repo.record('unit')
    record = next(repo.store.glob('unit/*/record.json'))
    data = json.loads(record.read_text())
    for days, reused in ((2, True), (4, False)):
        at = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
        record.write_text(json.dumps({**data, 'recorded_at': at.isoformat()}))
        assert bool(repo.plan('unit')) is reused


# -- what is recorded -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('junit', 'why'),
    [
        ('<testsuite><testcase classname="c" name="a"><failure/></testcase></testsuite>', 'failed'),
        ('<testsuite/>', 'no test'),
        ('<testsuite', 'unreadable'),
        (
            GREEN.replace(
                '</testsuite>', '<testcase classname="c" name="b"><skipped message="no card"/>'
            )
            + '</testcase></testsuite>',
            'skipped',
        ),
        ('<testsuite><testcase classname="c" name="z"/></testsuite>', 'never ran'),
    ],
)
def test_only_a_measured_green_is_recorded(repo: Repo, junit: str, why: str) -> None:
    code, err = repo.record('unit', junit)
    assert code == 3
    assert why in err
    assert repo.plan('unit') == {}


def test_a_missing_report_a_dirty_tree_and_a_changed_input_are_not_recorded(repo: Repo) -> None:
    key = repo.key('unit')
    assert repo.run('record', 'unit', '--key', key, '--out', str(repo.out))[0] == 3
    repo.write('web/a.ts', 'uncommitted')
    code, err = repo.record('unit')
    assert code == 3
    assert 'not clean' in err
    repo.edit('api/a.py')
    code, err = repo.record('unit', key=key)
    assert code == 3
    assert 'changed while' in err


def test_a_red_forgets_an_older_green_of_the_same_content(repo: Repo) -> None:
    repo.record('unit')
    assert repo.run('forget', 'unit', '--key', repo.key('unit'))[0] == 0
    assert repo.plan('unit') == {}


def test_restore_brings_the_report_and_the_ids_back(repo: Repo) -> None:
    repo.record('unit')
    key = repo.key('unit')
    for file in repo.out.iterdir():
        file.unlink()
    code, _, err = repo.run('restore', 'unit', '--key', key, '--out', str(repo.out))
    assert code == 0, err
    assert (repo.out / 'unit.xml').read_text() == GREEN
    assert (repo.out / 'ids_unit.txt').read_text() == 'c::a\n'


def test_the_store_keeps_the_latest_results_only(repo: Repo) -> None:
    for i in range(tier_reuse.KEEP + 2):
        repo.edit('api/a.py', f'v{i}')
        repo.record('unit')
    assert len(list(repo.store.glob('unit/*/record.json'))) == tier_reuse.KEEP
    assert repo.plan('unit')


# -- affected ---------------------------------------------------------------------------------------------------------


def affected(repo: Repo, *args: str) -> dict[str, str]:
    code, out, err = repo.run('affected', '--base', repo.base, *args)
    assert code == 0, err
    return {ln.split()[1]: ln for ln in out.splitlines() if ln.startswith('run ')}


def test_affected_names_the_tiers_a_change_reaches_and_the_file_that_did(repo: Repo) -> None:
    repo.edit('web/a.ts')
    rows = affected(repo)
    assert set(rows) == {'web', 'live', 'phone'}
    assert 'web/a.ts (web)' in rows['web']
    assert 'always: a cabled phone' in rows['phone']


def test_affected_runs_everything_for_a_path_in_no_area_and_for_a_deletion(repo: Repo) -> None:
    (repo.root / 'web/a.ts').rename(repo.root / 'api/moved.ts')
    repo.commit()
    assert set(affected(repo)) == {'unit', 'web', 'live', 'phone'}
    repo.base = repo.git('rev-parse', 'HEAD')
    repo.edit('new_folder/x')
    rows = affected(repo)
    assert set(rows) == {'unit', 'web', 'live', 'phone'}
    assert 'in no area' in rows['unit']


def test_affected_counts_uncommitted_files_too(repo: Repo) -> None:
    repo.write('web/new.ts', '1')
    assert 'web/new.ts' in affected(repo)['web']


def test_affected_adds_up_the_measured_minutes(repo: Repo, tmp_path: Path) -> None:
    status = tmp_path / 'status.tsv'
    status.write_text(
        'unit\t0\t2026-12-22T17:00:00Z\t2026-12-22T17:30:00Z\n'
        'web\t0\t2026-12-22T17:00:00Z\t2026-12-22T17:12:00Z\n'
        'live\t4\tNOT RUN: x\n'
    )
    repo.edit('web/a.ts')
    out = repo.run('affected', '--base', repo.base, '--times', str(status))[1]
    assert 'affected: 12 of 42 measured tier minutes' in out
    assert 'no time: live, phone' in out


def test_the_paths_a_round_writes_are_inputs_the_example_file_names() -> None:
    example = (REPO / 'scripts/test/test_inputs.env.example').read_text(encoding='utf-8')
    missing = [n for n in tier_keys.WRITTEN_BY_THE_ROUND if f'{n}=' not in example]
    assert not missing
