"""The chapter 11 kit after the gate's second run: a fresh install, the readable tree, the rollback's project, a restore
held in maintenance, a read-only pack (lane EK11).

Every expected value is written out by hand. Nothing here needs docker.
"""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench._eval_api import EXIT_PRECONDITION
from scripts.bench.backup_eval_rows import (
    context as cx,
    rows_repo,
    rows_restore,
    stack as stk,
    wire,
)
from src.services.backup import sources
from tests.scripts._backup_eval_fakes import Rollback, StubProbe, World, good_ticks


if TYPE_CHECKING:
    from pathlib import Path

S3 = stk.TargetSpec(
    's3:http://s3-local:9000/ch11-backup/restic', '/run/secrets/op_backup/s3/repository_password'
)


class TwoPlaces(World):
    """A stack that serves the default place and an s3 one."""

    def overview(self) -> dict[str, Any]:
        return {
            'targets': [
                {'target_id': 't-local', 'name': 'local', 'state': 'ok'},
                {'target_id': 't-s3', 'name': 's3', 'state': 'ok'},
            ]
        }


def _words(world: World) -> list[str]:
    """Each recorded command as one string, to find an order."""
    return [' '.join(call) for call in world.calls]


def _index(commands: list[str], needle: str) -> int:
    return next(i for i, c in enumerate(commands) if needle in c)


def test_a_fresh_install_makes_the_default_place_before_the_restore(tmp_path: Path) -> None:
    world = World()
    rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    commands = _words(world)
    assert _index(commands, 'backup init') < _index(commands, 'backup restore')
    assert _index(commands, ' up -d') < _index(commands, 'backup init')


def test_a_fresh_install_adds_the_s3_place_by_the_worker_before_it_restores_from_it(
    tmp_path: Path,
) -> None:
    world = TwoPlaces()
    ctx = world.ctx(tmp_path, walk_cmd='walk.sh --go')
    ctx.targets['s3'] = S3
    ctx.selected = ['s3']
    rows_restore.row_roundtrip(ctx)
    commands = _words(world)
    add = _index(commands, 'scripts.backup.cli target add s3')
    assert f'--repository {S3.repository}' in commands[add]
    assert 'backup-worker' in commands[add]
    assert _index(commands, 'backup init') < add < _index(commands, 'backup restore')


def test_the_walk_command_gets_its_own_target_and_stamp_for_every_target(tmp_path: Path) -> None:
    world = TwoPlaces()
    ctx = world.ctx(tmp_path, walk_cmd='walk.sh --project acc-{n} --workdir /w/{n}/{target}')
    ctx.targets['s3'] = S3
    ctx.selected = ['local', 's3']
    rows_restore.row_roundtrip(ctx)
    assert ctx.run_stamp == 1_780_000_000  # tfrksg in base 36
    assert [c for c in world.calls if c[0] == 'walk.sh'] == [
        ['walk.sh', '--project', 'acc-tfrksg0', '--workdir', '/w/tfrksg0/local'],
        ['walk.sh', '--project', 'acc-tfrksg1', '--workdir', '/w/tfrksg1/s3'],
    ]


def test_the_local_place_is_not_added_again_it_is_the_one_init_makes(tmp_path: Path) -> None:
    world = World()
    rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    assert not [c for c in _words(world) if 'target add' in c]


def test_the_readable_path_of_the_snapshot_is_the_code_s_folder_in_the_store() -> None:
    assert f'{wire.STORE_ROOT_IN_STACK}/{sources.READABLE_FOLDER}' == wire.READABLE_IN_SNAPSHOT


def test_a_library_that_keeps_no_readable_tree_has_no_tree_to_compare(tmp_path: Path) -> None:
    world = World()
    world.tree_links = 0
    world.tree_extra = ['e' * 64]  # would differ if a tree were read
    got = {
        v['bar']: v['verdict']
        for v in rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    }
    assert got['roundtrip_readable_tree_differences'] == 'pass'
    assert not [c for c in _words(world) if 'latest:' in c]


def test_a_library_with_a_readable_tree_reads_it_from_the_snapshot_path(tmp_path: Path) -> None:
    world = World()
    rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    assert [c for c in _words(world) if f'latest:{wire.READABLE_IN_SNAPSHOT}' in c]


@pytest.fixture
def stub_probe(monkeypatch: pytest.MonkeyPatch) -> type[StubProbe]:
    monkeypatch.setattr('scripts.bench.backup_eval_rows.rows_restore.probing.Probe', StubProbe)
    StubProbe.ticks = good_ticks()
    return StubProbe


def test_the_rollback_trains_in_the_workspace_project_never_the_library(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    ctx = world.ctx(tmp_path)
    workspace = world.papi()
    ctx.wapi = workspace
    rows_restore.row_rollback(ctx)
    assert [c for c in workspace.calls if c[:2] == ('POST', wire.TRAIN_START)]
    assert not [c for c in ctx.papi.calls if c[:2] == ('POST', wire.TRAIN_START)]


def test_the_rollback_without_a_workspace_project_stops_before_it_changes_anything(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    ctx = world.ctx(tmp_path)
    ctx.wapi = None
    with pytest.raises(SystemExit) as exc:
        rows_restore.row_rollback(ctx)
    assert exc.value.code == EXIT_PRECONDITION
    assert not [c for c in ctx.papi.calls if c[0] == 'POST']
    assert world.restores == 0


class MaintenanceApi:
    """``GET /jobs/<id>`` answers the maintenance 503 for ``held`` calls, then the job."""

    def __init__(self, held: int, status: str = 'completed') -> None:
        self.held, self.status, self.asked = held, status, 0

    def get(self, path: str, **params: Any) -> Any:
        self.asked += 1
        if self.asked <= self.held:
            request = httpx.Request('GET', f'http://front/curation{path}')
            body = {'error': wire.MAINTENANCE_ERROR, 'level': 'offline'}
            raise httpx.HTTPStatusError(
                'maintenance',
                request=request,
                response=httpx.Response(503, json=body, request=request),
            )
        return {'status': self.status}


def test_a_restore_job_is_waited_for_through_the_maintenance_503(tmp_path: Path) -> None:
    world = World()
    ctx = world.ctx(tmp_path)
    api = MaintenanceApi(held=3)
    ctx.api = api
    assert cx.finish_job(ctx, {wire.JOB_ID: 'j1'}, 600.0, through_maintenance=True) == 'completed'
    assert api.asked == 4


def test_any_other_503_or_an_ordinary_wait_still_raises(tmp_path: Path) -> None:
    ctx = World().ctx(tmp_path)
    ctx.api = MaintenanceApi(held=1)
    with pytest.raises(httpx.HTTPStatusError):
        cx.finish_job(ctx, {wire.JOB_ID: 'j1'}, 600.0)


def test_a_restore_that_never_ends_stops_at_its_deadline(tmp_path: Path) -> None:
    ctx = World().ctx(tmp_path)
    ctx.api = MaintenanceApi(held=10**6)
    with pytest.raises(stk.StackError):
        cx.finish_job(ctx, {wire.JOB_ID: 'j1'}, 30.0, through_maintenance=True)


def test_the_flip_script_corrupts_a_read_only_pack_through_a_copy_and_repairs_it(
    tmp_path: Path,
) -> None:
    """restic writes a pack read-only: the script must not open it for writing."""
    pack = tmp_path / 'data' / '00' / 'pack1'
    pack.parent.mkdir(parents=True)
    original = bytes(range(256)) * 2
    pack.write_bytes(original)
    pack.chmod(0o400)
    run = [sys.executable, '-c', rows_repo.FLIP_SCRIPT, str(tmp_path), str(rows_repo.FLIP_OFFSET)]
    subprocess.run(run, capture_output=True, text=True, timeout=30, check=True)
    damaged = pack.read_bytes()
    assert [i for i, (a, b) in enumerate(zip(original, damaged, strict=True)) if a != b] == [
        rows_repo.FLIP_OFFSET
    ]
    assert oct(pack.stat().st_mode & 0o777) == '0o400'
    subprocess.run(run, capture_output=True, text=True, timeout=30, check=True)
    assert pack.read_bytes() == original
    assert oct(pack.stat().st_mode & 0o777) == '0o400'
    assert sorted(p.name for p in pack.parent.iterdir()) == ['pack1']
