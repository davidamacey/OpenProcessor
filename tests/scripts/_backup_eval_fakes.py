"""Stand-ins for the chapter 11 kit tests: a scripted command runner, a fake clock and a world that holds a library (lane EK11)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _eval_wire_ch9 as wire_ch9
from scripts.bench._eval_run_ch9 import score
from scripts.bench.backup_eval_rows import (
    apple_sample,
    bars,
    context as cx,
    probe,
    rows_apple,
    rows_crash,
    rows_repo,
    rows_restore,
    snapshot,
    stack as stk,
    wire,
)
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import pytest


class FakeClock:
    """Time that only moves when something sleeps, so a bounded wait ends at once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeRunner:
    """A command runner: ``answer(argv)`` returns a ``Result`` (or ``None`` for an empty success); every call is kept."""

    def __init__(self, answer: Callable[[Sequence[str]], stk.Result | None] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.answer = answer or (lambda argv: None)

    def __call__(self, argv: Sequence[str], timeout: float) -> stk.Result:
        self.calls.append(list(argv))
        assert timeout > 0
        return self.answer(argv) or stk.Result(0)


def make_stack(
    tmp_path: Path, runner: FakeRunner | None = None, project: str = 'op-test'
) -> stk.Stack:
    return stk.Stack(project, tmp_path, tmp_path, runner or FakeRunner(), FakeClock())


RUN_STAMP = 1_780_000_000


def make_ctx(
    stack: stk.Stack, tmp_path: Path, api: Any = None, papi: Any = None, **options: Any
) -> cx.Ctx:
    return cx.Ctx(
        stack=stack, api=api or FakeApi(), papi=papi or FakeApi(), base_url='http://front', op_project='gate',
        work=tmp_path, targets={'local': stk.TargetSpec('/backup/local/repository', '/run/pw')}, bad_targets={},
        selected=['local'], options=cx.Options(**options), run_stamp=RUN_STAMP,
    )  # fmt: skip


def row_verdicts(*pairs: tuple[str, int, int]) -> list[dict[str, Any]]:
    registered = bars.bars_for('roundtrip')
    return [score(registered, name, k, n) for name, k, n in pairs]


JOB = '/jobs/{job_id}'

TABLES = (
    'photos', 'claims', 'entities', 'exclusion_rules', 'config_documents', 'training_runs', 'events', 'jobs',
    'backup_runs', 'faces', 'gpu_reservations', 'sum_deltas', 'sum_timeline', 'audit_events', 'auth_flows',
)  # fmt: skip

GROUPS = ('claims', 'albums', 'people', 'exclusions', 'config_documents', 'training_runs')

ORIGINAL_NAMES = ('aa11', 'bb22', 'cc33')

CREATED_ALBUM = 'album-of-this-run'


def library() -> dict[str, Any]:
    return {
        'counts': {t: i + 3 for i, t in enumerate(TABLES)},
        'hashes': {g: f'hash-{g}' for g in GROUPS},
        'folded': {v.view: f'fold-{v.view}' for v in snapshot.FOLDED_VIEWS},
        'originals': {n: n * 16 for n in ORIGINAL_NAMES},
    }


class World:
    """A stack that holds one library; ``docker compose`` verbs and ``psql`` answer from it.

    A backup saves the library and its manifest; ``down -v`` empties it; the offline restore command brings the saved
    one back through ``tamper`` (a planted difference), so a row's verdicts can be read against known differences.
    """

    def __init__(self) -> None:
        self.live = library()
        self.saved: dict[str, Any] = {}
        self.manifest: dict[str, Any] | None = None
        self.running = True
        self.walk_rc = 0
        self.tamper: Callable[[dict[str, Any]], None] = lambda lib: None
        self.tree_extra: list[str] = []
        self.tree_links = 1
        self.calls: list[list[str]] = []
        self.on_run: Callable[[str], None] | None = None
        self.events: list[str] = []
        self.db_snapshot = 'dbsnap'
        self.files_snapshots = ['f1', 'f2']

    def backup(self) -> None:
        self.saved = json.loads(json.dumps(self.live))
        self.manifest = {wire.MANIFEST_ROW_COUNTS: dict(self.live['counts'])}

    def restore(self) -> None:
        self.live = json.loads(json.dumps(self.saved))
        # what the account restore writes: sign-in flows emptied, one ``session_revoked`` audit row appended
        self.live['counts']['auth_flows'] = 0
        self.live['counts']['audit_events'] += 1
        self.live['new_audit_kinds'] = ['session_revoked']
        self.tamper(self.live)

    def sql(self, sql: str) -> str:
        lib = self.live
        if sql == snapshot.TABLES_SQL:
            return '\n'.join(f'public\t{t}' for t in TABLES)
        if sql.startswith("SELECT 'photos'"):
            return '\n'.join(
                f'{t}\t{lib["counts"][t]}' for t in re.findall(r"SELECT '([\w.]+)'", sql)
            )
        if 'FROM information_schema.columns' in sql:
            return 'created_at'
        if sql.startswith('SELECT storage_key FROM photos'):
            named = lib.get('named', list(lib['originals']))
            return '\n'.join(f'store/projects/1/originals/{n[:2]}/{n}' for n in named)
        folded = re.search(r'FROM "(\w+_now)" GROUP BY', sql)
        if folded:
            return lib['folded'][folded.group(1)]
        if sql.startswith('SELECT coalesce(md5'):
            table = re.search(r'FROM "(\w+)" t', sql).group(1)  # type: ignore[union-attr]
            kind = re.search(r"kind = '(\w+)'", sql)
            names = {'album': 'albums', 'person': 'people'}
            group = (
                names[kind.group(1)]
                if kind
                else {'exclusion_rules': 'exclusions'}.get(table, table)
            )
            return lib['hashes'][group]
        if 'db_snapshot' in sql:
            run_id = re.search(r"run_id = '([^']+)'", sql)
            assert run_id, sql
            assert run_id.group(1) == self.run_row('t-local')['run_id'], sql
            return f'{self.db_snapshot}\t{",".join(self.files_snapshots)}'
        if 'FROM backup_runs' in sql:
            return json.dumps(self.manifest) if self.manifest else ''
        raise AssertionError(f'unscripted sql: {sql}')

    def __call__(self, argv: Sequence[str], timeout: float) -> stk.Result:
        a = list(argv)
        self.calls.append(a)
        if a[:2] == ['docker', 'ps']:
            return stk.Result(0, 'c1\n' if self.running else '')
        if a[0] == 'env' and a[2].endswith('openprocessor') and a[3:5] == ['backup', 'restore']:
            self.restore()
            return stk.Result(0)
        if a[0] == 'walk.sh':
            return stk.Result(self.walk_rc)
        if a[:3] != ['docker', 'compose', '-p']:
            return stk.Result(0)
        verb, rest = a[4], a[5:]
        if verb == 'down':
            self.live = {'counts': {}, 'hashes': {}, 'folded': {}, 'originals': {}}
        if verb == 'exec':
            return self.exec(rest)
        return stk.Result(0, 'c1\n' if verb == 'ps' else '')

    def exec(self, rest: list[str]) -> stk.Result:
        service = next(x for x in rest[1:] if not x.startswith('-') and '=' not in x)
        command = rest[rest.index(service) + 1 :]
        if service == 'postgres':
            sql = command[command.index('-c') + 1]
            newest = re.fullmatch(
                r'SELECT kind FROM audit_events ORDER BY id DESC LIMIT (\d+)', sql
            )
            if newest:
                kinds = self.live.get('new_audit_kinds', [])[: int(newest.group(1))]
                return stk.Result(0, '\n'.join(kinds))
            return stk.Result(0, self.sql(sql))
        if service == 'api':
            return stk.Result(
                0,
                ''.join(
                    f'{v}  /s/projects/p/originals/ab/{k}\n'
                    for k, v in self.live['originals'].items()
                ),
            )
        if command[:1] == ['find']:
            hashes = [*self.live['originals'].values(), *self.tree_extra]
            return stk.Result(
                0, ''.join(f'{h}  /scratch/x/{i}.jpg\n' for i, h in enumerate(hashes))
            )
        return stk.Result(0)

    def api(self) -> FakeApi:
        api = FakeApi()
        api.on('GET', wire.BACKUP, lambda _p: self.overview())
        api.on('GET', wire.MAINTENANCE, lambda _p: {'level': 'off'})
        api.on('GET', JOB, lambda _p, job_id: self.global_job(job_id))
        api.on('GET', wire.TARGET_RUNS, lambda _p, target_id: {'runs': [self.run_row(target_id)]})
        api.on('POST', wire.TARGET_RUN, self.run_target)
        return api

    def overview(self) -> dict[str, Any]:
        return {'targets': [{'target_id': 't-local', 'name': 'local', 'state': 'ok'}]}

    def global_job(self, job_id: str) -> dict[str, Any]:
        return {
            'status': self.job_status(job_id),
            'progress': {'stage': self.job_stage(job_id)},
        }

    def job_status(self, job_id: str) -> str:
        return 'completed'

    def job_stage(self, job_id: str) -> str | None:
        return None

    def run_row(self, target_id: str) -> dict[str, Any]:
        return {'run_id': 'r1'}

    def run_target(self, _body: Any, target_id: str) -> dict[str, Any]:
        self.events.append('backup')
        if self.on_run:
            self.on_run(target_id)
        else:
            self.backup()
        return {wire.JOB_ID: 'job1'}

    def ctx(self, tmp_path: Path, **options: Any) -> cx.Ctx:
        runner = self
        stack = stk.Stack('op-test', tmp_path, tmp_path, runner, FakeClock())
        papi = FakeApi()
        papi.on('GET', wire.STORAGE_TREE, lambda _p: {'enabled': True, 'n_links': self.tree_links})
        return make_ctx(stack, tmp_path, api=self.api(), papi=papi, **options)


def planted(
    change: Callable[[dict[str, Any]], None], bar: str
) -> Callable[[Path], list[dict[str, Any]]]:
    def run(tmp_path: Path) -> list[dict[str, Any]]:
        world = World()
        world.tamper = change
        verdicts = rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
        return [v for v in verdicts if v['verdict'] != 'pass' or v['bar'] == bar]

    return run


def tick(
    before: str, write: int, error: str | None, read: int, after: str | None = None
) -> probe.Tick:
    return probe.Tick(before, write, error, read, after or before)


MAINT = 'maintenance'


def good_ticks() -> list[probe.Tick]:
    return [
        *[tick('read_only', 503, MAINT, 200) for _ in range(12)],
        *[tick('offline', 503, MAINT, 503) for _ in range(3)],
        tick('off', 200, None, 200),  # before the restore began: not judged
    ]


class StubProbe:
    """The probe thread replaced by recorded ticks (its own tests are above)."""

    ticks: list[probe.Tick] = []

    def __init__(
        self, base_url: str, project: str, image_id: str, headers: dict[str, str] | None = None
    ) -> None:
        self.ticks = list(StubProbe.ticks)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class Rollback(World):
    """The world of the rollback row: a library with 25 photos, a restore that swaps in the saved one."""

    def __init__(self) -> None:
        super().__init__()
        self.kept = False
        self.before: dict[str, Any] = {}
        self.trash_after: list[str] = []
        self.trash_moves_summaries = False
        self.albums_after: list[str] = []  # ids of the albums the library lists after the restore
        self.train_status = 'interrupted'  # what the restored row reads
        self.train_phase = 'running'  # what the live run reads until the restore
        self.train_ends_at_backup = False
        self.kept_dbs: list[str] = []
        self.restores = 0
        self.restore_points = 1
        self.photo_count = 25
        self.exports: list[str] = ['20261204T000000Z']
        self.export_refused = False

    def api(self) -> FakeApi:
        api = super().api()
        api.on('GET', wire.TARGET_POINTS, lambda _p, target_id: {'points': self.points()})
        api.on('POST', wire.RESTORE, self.swap_in)
        api.on('POST', wire.RESTORE_UNDO, self.undo)
        api.on('POST', wire.RESTORE_DISCARD, self.discard)
        return api

    def overview(self) -> dict[str, Any]:
        return {**super().overview(), 'kept_database': {'name': 'x'} if self.kept else None}

    def global_job(self, job_id: str) -> dict[str, Any]:
        if (
            job_id == 'train1'
        ):  # the deployment route answers 404 for a project's job (GET /curation/jobs/{id})
            request = httpx.Request('GET', f'http://front/curation/jobs/{job_id}')
            response = httpx.Response(404, json={'error': 'job_not_found'}, request=request)
            raise httpx.HTTPStatusError('job_not_found', request=request, response=response)
        return super().global_job(job_id)

    def job_status(self, job_id: str) -> str:
        if job_id != 'train1':
            return 'completed'
        if self.restores:
            return self.train_status
        if self.train_ends_at_backup and 'backup' in self.events:
            return 'completed'
        self.events.append(f'train_{self.train_phase}')
        return self.train_phase

    def points(self) -> list[dict[str, Any]]:
        first = {'run_id': 'r1', 'confirm_phrase': 'RESTORE 2026-11-30'}
        return [first, *({'run_id': f'x{i}'} for i in range(1, self.restore_points))]

    def swap_in(self, body: dict[str, Any]) -> dict[str, Any]:
        assert body == {'target_id': 't-local', 'run_id': 'r1', 'confirm': 'RESTORE 2026-11-30'}
        self.restores += 1
        self.before = json.loads(json.dumps(self.live))
        self.restore()
        self.kept = True
        return {wire.JOB_ID: 'job1'}

    def undo(self, _body: Any) -> dict[str, Any]:
        self.live, self.kept = self.before, False
        self.tamper_undo(self.live)
        return {wire.JOB_ID: 'job1'}

    def tamper_undo(self, lib: dict[str, Any]) -> None:
        pass

    def discard(self, _body: Any) -> dict[str, Any]:
        self.kept = False
        return {wire.JOB_ID: 'job1'}

    def trash(self, _body: Any) -> dict[str, Any]:
        if self.trash_moves_summaries:
            self.live['folded']['sum_items_now'] = 'after-the-persons-changes'
        return {}

    def train_start(self, _body: Any) -> dict[str, Any]:
        self.events.append('train_start')
        return {'job_id': 'train1'}

    def export_yolo(self, _body: Any) -> dict[str, Any]:
        if self.export_refused:
            request = httpx.Request('POST', 'http://front/export/yolo')
            response = httpx.Response(422, json={'detail': 'nothing to export: x'}, request=request)
            raise httpx.HTTPStatusError('refused', request=request, response=response)
        self.exports.append('20261204T000001Z')
        return {'status': 'success', 'export_name': self.exports[-1]}

    def papi(self) -> FakeApi:
        api = FakeApi()
        api.on(
            'GET',
            wire_ch9.BUCKETS,
            lambda _p: {'buckets': [{'key': '2020-01'}], 'undated_count': 0},
        )
        api.on(
            'GET',
            wire_ch9.TIMELINE_PHOTOS,
            lambda _p: {
                'photos': [{'image_id': f'img-{i:02d}'} for i in range(self.photo_count)],
                'next_cursor': None,
            },
        )
        api.on(
            'GET', JOB, lambda _p, job_id: {'status': self.job_status(job_id)}
        )  # the project's job route
        api.on('POST', wire.TRASH, self.trash)
        api.on('POST', wire.ALBUMS, lambda _b: {'album_id': CREATED_ALBUM})
        api.on('POST', wire.TRAIN_START, self.train_start)
        api.on(
            'GET',
            wire.EXPORT_DATASETS,
            lambda _p: {
                'datasets': [{'export_name': n} for n in self.exports],
                'count': len(self.exports),
            },
        )
        api.on('POST', wire.EXPORT_YOLO, self.export_yolo)
        api.on(
            'GET',
            wire.TRASH_LIST,
            lambda _p: {'photos': [{'image_id': i} for i in self.trash_after], 'next_cursor': None},
        )
        api.on(
            'GET',
            wire.ALBUMS,
            lambda _p: {
                'albums': [
                    {'album_id': i, 'title': rows_restore.ALBUM_TITLE} for i in self.albums_after
                ],
                'next_cursor': None,
            },
        )
        return api

    def sql(self, sql: str) -> str:
        if 'FROM pg_database' in sql:
            return '\n'.join(self.kept_dbs)
        return super().sql(sql)

    def ctx(self, tmp_path: Path, **options: Any) -> cx.Ctx:
        ctx = super().ctx(tmp_path, **options)
        ctx.papi = self.papi()
        ctx.wapi = ctx.papi
        return ctx


def rollback_verdicts(world: Rollback, tmp_path: Path) -> dict[str, str]:
    return {
        v['bar']: v['verdict']
        for v in rows_restore.row_rollback(world.ctx(tmp_path, train_gpu='1'))
    }


def state(step: int | None, level: str = 'offline') -> dict[str, Any]:
    return {'state': {'level': level}, 'journal': None if step is None else {'step': step}}


class CrashWatch:
    """A scripted watch: the maintenance file and the database names answer in turn; the kill is recorded."""

    def __init__(self, files: list[dict[str, Any] | None], names: list[list[str]]) -> None:
        self.files, self.names, self.kills, self.reads = iter(files), iter(names), 0, 0

    def read(self) -> dict[str, Any] | None:
        self.reads += 1
        return next(self.files, None)

    def databases(self, ctx: cx.Ctx) -> list[str]:
        return next(self.names, ['openprocessor'])

    def kill(self) -> None:
        self.kills += 1


def watch_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: CrashWatch, seconds: float = 120
) -> cx.Ctx:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, restore_seconds=seconds)
    ctx.api.on('POST', wire.RESTORE, lambda _body: {wire.JOB_ID: 'job1'})
    monkeypatch.setattr(ctx.stack, 'read_maintenance_file', watch.read)
    monkeypatch.setattr(ctx.stack, 'kill_worker', watch.kill)
    monkeypatch.setattr(rows_crash, 'databases', watch.databases)
    return ctx


POINT = {wire.RUN_ID: 'r1', wire.CONFIRM_PHRASE: 'RESTORE X'}

LIVE = ['openprocessor']


def crash_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    per_step: Callable[[int], rows_crash.StepResult],
) -> cx.Ctx:
    ctx = Rollback().ctx(tmp_path)
    monkeypatch.setattr(rows_crash, 'crash_once', lambda c, step, tid, point: per_step(step))
    monkeypatch.setattr(rows_crash, 'databases', lambda c: ['openprocessor'])
    monkeypatch.setattr(rows_crash, 'settle_quietly', lambda c: None)
    return ctx


def clean_step(step: int) -> rows_crash.StepResult:
    return rows_crash.StepResult(
        rows_crash.StepDetail(
            step, killed_at=step, kill_seconds=1.5, finished=True, names_seen={'openprocessor'}
        ),
        polls=5,
        killed_at_step=1,
        finished=1,
    )


def xid_papi(preview: int, runs: list[list[int]], taken: set[str] | None = None) -> FakeApi:
    """``taken``: keywords already on every matching photo; the preview of a rule adding one of them is 0 photos."""
    taken = set() if taken is None else taken
    api = FakeApi()
    api.on(
        'POST',
        wire.AUTOMATION_PREVIEW,
        lambda body, rule_id: {
            'n_photos': 0 if body['actions'][0]['keyword'] in taken else preview
        },
    )

    def put(body: dict[str, Any], rule_id: str) -> dict[str, Any]:
        taken.add(body['actions'][0]['keyword'])
        return {}

    api.on('PUT', wire.AUTOMATION, put)
    answers = iter(runs)
    api.on(
        'GET',
        wire.AUTOMATION_RUNS,
        lambda _p, rule_id: {'runs': [{'n_photos': n} for n in next(answers, [0])]},
    )
    return api


REPO_RUN_ID = '2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92'


class Repo(Rollback):
    """The repository side: restic's check answers by whether a byte is flipped, runs carry a verified time."""

    def __init__(self) -> None:
        super().__init__()
        self.flipped = False
        self.check_when_flipped = 1  # restic's exit code on a damaged share (0: restic is blind)
        self.check_groups = 4  # the target's t: the product reads one share n/t per check run
        self.next_group = 1
        self.damaged_shares: set[int] = {1}  # shares n of t that hold the flipped pack
        self.product_fails_on: set[int] | None = (
            None  # shares the product reports damaged (None: the damaged ones)
        )
        self.share_served = ''
        self.verify_passed = False  # the newest run is a verify run whose own result this is
        self.verify_bodies: list[dict[str, Any]] = []
        self.run_error: dict[str, str] = {}
        self.state: dict[str, str] = {}
        self.config_exists = False
        self.dump_text = ''
        self.listing = ''
        self.run_extra: dict[str, Any] = {}
        self.running_polls = 0
        self.job_polls = 0
        self.finishing_after: int | None = (
            None  # polls of job1 before its progress says `finishing`
        )
        self.confirmed: list[int] = []
        self.bucket_calls: list[list[str]] = []

    def exec(self, rest: list[str]) -> stk.Result:
        if 'python' in rest:
            self.flipped = not self.flipped
            return stk.Result(0, '/repo/data/00/pack1\n')
        if 'check' in rest:
            subset = next((a for a in rest if a.startswith('--read-data-subset=')), None)
            if subset is None:
                hit = bool(self.damaged_shares)
            else:
                hit = int(subset.split('=')[1].split('/')[0]) in self.damaged_shares
            return stk.Result(self.check_when_flipped if self.flipped and hit else 0)
        if rest[-3:-1] == ['test', '-d'] or 'test' in rest:
            return stk.Result(0 if '-d' in rest or ('-e' in rest and self.config_exists) else 1)
        if 'sh' in rest and 'pg_restore' in ' '.join(rest):
            return stk.Result(0, self.dump_text)
        if 'ls' in rest and 'restic' in rest:
            return stk.Result(0, self.listing)
        return super().exec(rest)

    def api(self) -> FakeApi:
        api = super().api()
        api.on('POST', wire.TARGET_VERIFY, self.start_verify)
        return api

    def start_verify(self, body: dict[str, Any], target_id: str) -> dict[str, str]:
        self.verify_bodies.append(body)
        if body.get('mode') == 'check':
            self.share_served = f'{self.next_group}/{self.check_groups}'
            self.next_group = self.next_group % self.check_groups + 1
        return {wire.JOB_ID: 'job1'}

    def overview(self) -> dict[str, Any]:
        return {
            'targets': [
                {
                    'target_id': 't-local',
                    'name': 'local',
                    'state': self.state.get('local', 'ok'),
                    'bucket_versioning': 'Enabled',
                },
                {'target_id': 't-bad', 'name': 'bad', 'state': self.state.get('bad', 'ok')},
            ],
            'kept_database': None,
        }

    def papi(self) -> FakeApi:
        api = super().papi()
        api.on('POST', wire.TRASH_EMPTY, self.trash_empty)
        return api

    def trash_empty(self, body: dict[str, Any]) -> dict[str, Any]:
        """The route's contract: a real call must confirm the count a dry run answers (else 422)."""
        if body.get('dry_run'):
            return {'dry_run': True, 'n_photos': 1, 'n_videos': 1, 'n_tracks': 1}
        if body.get('confirm_count') is None:
            raise AssertionError('422: confirm_count is required unless dry_run')
        self.confirmed.append(body['confirm_count'])
        return {}

    def job_status(self, job_id: str) -> str:
        if job_id == 'job1':
            self.job_polls += 1
        if job_id == 'job1' and self.running_polls:
            self.running_polls -= 1
            return 'running'
        return super().job_status(job_id)

    def job_stage(self, job_id: str) -> str | None:
        if job_id == 'job1' and self.finishing_after is not None:
            return 'finishing' if self.job_polls >= self.finishing_after else 'database'
        return None

    def run_row(self, target_id: str) -> dict[str, Any]:
        asked = self.verify_bodies[-1].get('mode', 'restore') if self.verify_bodies else 'restore'
        # A restore test restores from the dump and never reads the damaged pack; only a data check sees it.
        passed = self.verify_passed or (self.flipped and asked == 'restore')
        verify: dict[str, Any] = {'passed': passed}
        if asked == 'check':
            n = int(self.share_served.split('/')[0])
            fails = self.damaged_shares if self.product_fails_on is None else self.product_fails_on
            passed = self.verify_passed or not (self.flipped and n in fails)
            verify = {'passed': passed, 'read_subset': self.share_served}
            if not passed:
                verify['error_code'] = 'verify_mismatch'
        return {
            'run_id': REPO_RUN_ID, 'kind': 'verify', 'verified_at': None, 'verify': verify,
            'error_code': self.run_error.get(target_id),
            **self.run_extra,
        }  # fmt: skip


def repo_ctx(world: Repo, tmp_path: Path, **options: Any) -> cx.Ctx:
    ctx = world.ctx(tmp_path, **options)
    ctx.stack.clock = FakeClock()
    return ctx


def targets_ctx(world: Repo, tmp_path: Path) -> cx.Ctx:
    ctx = repo_ctx(world, tmp_path, extra={'full_mount': '/backup/full'})
    ctx.bad_targets = {'wrong_password': 'bad', 'target_missing': 'bad', 'target_full': 'bad'}
    ctx.targets['bad'] = stk.TargetSpec('/backup/missing/repository', '/pw')
    world.run_error = {'t-bad': 'x'}
    return ctx


PHOTOS_COPY = (
    'SET x = 1;\nCOPY public.photos (photo_key, content_sha256, storage_key) FROM stdin;\n'
    '1\taaa\tk1\n2\tbbb\tk2\n\\.\nCOPY public.claims (a) FROM stdin;\n9\n\\.\n'
)


def bracket_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Repo, cx.Ctx]:
    world = Repo()
    world.running_polls = 24
    ctx = repo_ctx(world, tmp_path, job_seconds=500)
    seen: list[str] = []

    def upload(
        api: Any, files: list[tuple[str, Path]], source: str
    ) -> dict[str, tuple[str | None, str | None]]:
        seen.append(files[0][0])
        world.events.append('upload')
        return {files[0][0]: (f'img-{len(seen)}', None)}

    monkeypatch.setattr(rows_repo, 'ingest_files', upload)
    world.run_extra = {'note': 'x'}
    return world, ctx


def expected_shas(tmp_path: Path, count: int) -> list[str]:
    folder = tmp_path / 'bracket'
    folder.mkdir(parents=True, exist_ok=True)
    return [
        rows_repo.tiny_jpeg(folder / f'b{i:05d}.jpg', RUN_STAMP * rows_repo.SEED_SPAN + i)
        for i in range(1, count + 1)
    ]


BRACKET_RUN_UPLOADS = 24  # one per poll of the job while it reads `running` (see ``bracket_world``)
BRACKET_TOTAL = rows_repo.BRACKET_LEAD + BRACKET_RUN_UPLOADS


def run_bracket(
    world: Repo,
    ctx: cx.Ctx,
    tmp_path: Path,
    *,
    drop: set[str],
    unreported: bool,
    total: int = BRACKET_TOTAL,
) -> dict[str, str]:
    shas = expected_shas(tmp_path, total)
    erased = {
        shas[i - 1]
        for i in range(rows_repo.BRACKET_LEAD + 1, total + 1)
        if i % rows_repo.ERASE_EVERY == 0
    }
    world.dump_text = (
        'COPY public.photos (photo_key, content_sha256, storage_key) FROM stdin;\n'
        + ''.join(
            f'{i}\t\\\\x{s}\tk{i}\n' for i, s in enumerate(shas)
        )  # bytea as COPY prints it: \\x<hex>
        + '\\.\n'
    )
    present = set(shas) - drop
    world.listing = '\n'.join(
        json.dumps({'path': f'/data/store/projects/p/originals/aa/{s}', 'type': 'file'})
        for s in present
    )
    if not unreported:
        world.run_extra['note'] = ' '.join(sorted(erased & drop))
    return {v['bar']: v['verdict'] for v in rows_repo.row_bracket(ctx)}


BUCKET_BYTES = b'an original held only by the bucket'
BUCKET_SHA = hashlib.sha256(BUCKET_BYTES).hexdigest()
BUCKET_KEY = f'store/projects/1/originals/{BUCKET_SHA[:2]}/{BUCKET_SHA}'


def bucket_ctx(
    world: Repo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    named: bool,
    first_verify_passes: bool = True,
    verify_passes_after_delete: bool = False,
    put_restores: bool = True,
    source: bytes | None = BUCKET_BYTES,
) -> cx.Ctx:
    """A bucket row on a library whose one original is held by the bucket; ``source`` is the file of ``--work`` that
    is named by its SHA-256 (``None`` for no such file); ``world.bucket_calls`` records the commands run on the bucket."""
    world.live['originals'] = {BUCKET_SHA: BUCKET_SHA}
    if source is not None:
        (tmp_path / 'sources').mkdir(exist_ok=True)
        (tmp_path / 'sources' / f'{BUCKET_SHA}.jpg').write_bytes(source)
    ctx = repo_ctx(
        world, tmp_path, bucket_rm_cmd='rm-object {key}', bucket_put_cmd='put-object {key} {file}'
    )
    world.verify_passed = first_verify_passes
    world.bucket_calls.clear()
    original_run = ctx.stack.run

    def run(argv: Sequence[str], timeout: float) -> stk.Result:
        if argv[0] == 'rm-object':
            world.bucket_calls.append(list(argv))
            world.run_extra['note'] = argv[1] if named else ''
            world.verify_passed = verify_passes_after_delete
            return stk.Result(0)
        if argv[0] == 'put-object':
            world.bucket_calls.append(list(argv))
            world.run_extra['note'] = ''
            world.verify_passed = put_restores
            return stk.Result(0)
        return original_run(argv, timeout)

    ctx.stack.run = run
    return ctx


def rows_repo_failed(rows: list[dict[str, Any]]) -> set[str]:
    return {v['bar'] for v in rows if v['verdict'] == 'fail'}


TRUTH = {
    'a.jpg': {
        'taken_local': '2018-01-01T08:00:00',
        'albums': ['Album 01'],
        'favourite': True,
        'description': 'a & b',
    },
    'b.jpg': {
        'taken_local': '2019-07-04T15:30:00',
        'albums': [],
        'favourite': False,
        'description': None,
    },
}


class AppleWorld:
    """A library the sample is ingested into; the import script run is a recorded command that fills the details."""

    def __init__(self, tmp_path: Path) -> None:
        self.src = tmp_path / 'public'
        self.src.mkdir(parents=True)
        for i in range(300):
            (self.src / f'p{i:03d}.jpg').write_bytes(f'photo {i}'.encode())
        self.details: dict[str, dict[str, Any]] = {}
        self.runs = 0
        self.after_first: Callable[[dict[str, dict[str, Any]]], None] = lambda d: None
        self.after_second: Callable[[dict[str, dict[str, Any]]], None] = lambda d: None

    def papi(self, truth_of: Callable[[], dict[str, dict[str, Any]]]) -> FakeApi:
        api = FakeApi()
        api.on(
            'POST',
            '/ingest/image',
            lambda body: {
                'status': 'success',
                'image_id': 'id-' + body['path'].rsplit('/', 1)[-1].split('.')[0],
            },
        )
        api.on('GET', wire_ch9.PHOTO, lambda _p, key: self.details[key])
        self.truth_of = truth_of
        return api

    def run(self, argv: Sequence[str], timeout: float) -> stk.Result:
        assert argv[1:3] == ['-m', rows_apple.SCRIPT_MODULE]
        self.runs += 1
        for name, t in self.truth_of().items():
            self.details['id-' + name.split('.')[0]] = {
                'capture': {'taken_local': t['taken_local']},
                'albums': [{'title': a} for a in t['albums']],
                'annotations': {'favourite': t['favourite']},
                'caption': t['description'],
            }
        (self.after_first if self.runs == 1 else self.after_second)(self.details)
        return stk.Result(0)


def apple_ctx(world: AppleWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> cx.Ctx:
    holder: dict[str, dict[str, Any]] = {}
    papi = world.papi(lambda: holder['truth'])
    runner = FakeRunner()
    stack = stk.Stack('op-test', tmp_path, tmp_path, runner, FakeClock())
    stack.run = world.run
    ctx = make_ctx(stack, tmp_path / 'work', papi=papi, apple_data_root=world.src)
    original = apple_sample.make_apple_sample

    def capture(tree: Any, photos: Any, seed: int) -> dict[str, dict[str, Any]]:
        holder['truth'] = original(tree, photos, seed)
        return holder['truth']

    monkeypatch.setattr(rows_apple, 'make_apple_sample', capture)
    return ctx
