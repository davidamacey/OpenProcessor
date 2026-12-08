"""Rows ``roundtrip``, ``rollback`` and ``undo``: back up, lose the library, get it back, compare (lane EK11)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import JOB_POLL_SECONDS, TERMINAL, paged, refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench._eval_wire_ch9 import first_filtered
from scripts.bench.backup_eval_rows import context as cx, probe as probing, snapshot, wire
from scripts.bench.backup_eval_rows.bars import RESTORE_TRASHED, bars_for
from scripts.bench.backup_eval_rows.stack import StackError, poll


if TYPE_CHECKING:
    from scripts.bench.backup_eval_rows.context import Ctx

ALBUM_TITLE = 'ek11-gate-album'
READY_SECONDS = 600.0
SWAP_POLL_SECONDS = 2.0
KEPT_PREFIX = f'{wire.DB_NAME}_before_'
KEPT_DATABASES_SQL = "SELECT datname FROM pg_database WHERE datname LIKE 'openprocessor_before_%'"


def row_roundtrip(ctx: Ctx) -> list[dict[str, Any]]:
    """Back up to every ``--target``; per target destroy every volume, install fresh, restore offline, compare."""
    if not ctx.options.walk_cmd:
        refuse(
            'the roundtrip row needs --walk-cmd (the label-and-train walk run on the restored stack)'
        )
    if not ctx.selected:
        refuse('the roundtrip row needs at least one --target')
    bars = bars_for('roundtrip')
    before = snapshot.take(ctx.stack)
    tree_kept = int(ctx.papi.get(wire.STORAGE_TREE)['n_links']) > 0
    manifests = {}
    for name in ctx.selected:
        cx.back_up(ctx, name)
        manifests[name] = snapshot.manifest_counts(ctx.stack)
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(ctx.selected):
        ctx.stack.down_with_volumes()
        ctx.stack.up()
        install_fresh(ctx, name)
        # `backup restore --offline` is refused while the API answers (scripts/lib/cli_backup.sh)
        ctx.stack.compose('stop', wire.API_SERVICE)
        ctx.stack.cli(
            'backup', 'restore', 'latest', '--offline', '--fresh', '--target', name, '--yes',
            timeout=ctx.options.restore_seconds,
        )  # fmt: skip
        wait_maintenance_off(ctx)
        after = snapshot.take(ctx.stack)
        extra = {'target': name}
        count_diffs = snapshot.differences(manifests[name], after.counts, snapshot.COUNT_IGNORE)
        account_diffs = snapshot.account_restore_differences(
            ctx.stack, manifests[name], after.counts
        )
        folded_diffs = snapshot.differences(before.folded, after.folded)
        hash_diffs = snapshot.differences(before.person_hashes, after.person_hashes)
        original_diffs = snapshot.original_differences(before, after)
        walk = ctx.stack.run(cx.walk_argv(ctx, name, index), ctx.options.restore_seconds)
        tree_diffs = (
            readable_tree_differences(ctx, name, set(after.originals.values()))
            if tree_kept
            else set()  # the library kept no readable tree, so no snapshot holds one to compare
        )
        rows += [
            score(bars, 'roundtrip_table_count_differences', len(count_diffs), len(manifests[name]), listed=count_diffs, **extra),
            score(bars, 'roundtrip_account_restore_writes', len(account_diffs), len(snapshot.ACCOUNT_RESTORE_WRITES), listed=account_diffs, **extra),
            score(bars, 'roundtrip_folded_summary_differences', len(folded_diffs), len(before.folded), listed=folded_diffs, **extra),
            score(bars, 'roundtrip_person_table_hash_differences', len(hash_diffs), len(before.person_hashes), listed=hash_diffs, **extra),
            score(bars, 'roundtrip_original_hash_differences', len(original_diffs), len(before.named), orphans_before=len(before.orphans), orphans_after=len(after.orphans), **extra),
            score(bars, 'roundtrip_walk_failures', int(walk.returncode != 0), 1, **extra),
            score(bars, 'roundtrip_readable_tree_differences', len(tree_diffs), max(len(after.originals), 1), **extra),
        ]  # fmt: skip
    return rows


def install_fresh(ctx: Ctx, name: str) -> None:
    """What a fresh install does before it can restore: ``backup init`` makes the default place; any other place is
    named again (its secret files are in the install folder, which ``down -v`` does not touch)."""
    ctx.stack.cli('backup', 'init')
    if name != wire.DEFAULT_TARGET:
        ctx.stack.backup_cli(
            'target', 'add', name, '--repository', ctx.target(name).repository,
            timeout=ctx.options.restore_seconds,
        )  # fmt: skip


def readable_tree_differences(ctx: Ctx, name: str, originals: set[str]) -> set[str]:
    """Restore the readable tree with restic alone and compare its file hashes with the originals' (both ways)."""
    target = f'{wire.SCRATCH_IN_STACK}/ek11-readable-{name}'
    spec = ctx.target(name)
    ctx.stack.exec(wire.WORKER_SERVICE, 'rm', '-rf', target)
    ctx.stack.restic(
        spec, 'restore', f'latest:{wire.READABLE_IN_SNAPSHOT}', '--tag', 'files', '--host', 'openprocessor',
        '--target', target, timeout=ctx.options.restore_seconds,
    )  # fmt: skip
    listing = ctx.stack.exec(
        wire.WORKER_SERVICE, 'find', target, '-type', 'f', '-exec', 'sha256sum', '{}', '+',
        timeout=snapshot.HASH_TIMEOUT,
    )  # fmt: skip
    ctx.stack.exec(wire.WORKER_SERVICE, 'rm', '-rf', target)
    return originals ^ set(snapshot.parse_sha256sum(listing.stdout).values())


def maintenance_level(ctx: Ctx) -> str:
    return str(ctx.api.get(wire.MAINTENANCE)[wire.LEVEL])


def wait_maintenance_off(ctx: Ctx) -> None:
    def off() -> bool | None:
        try:
            return True if maintenance_level(ctx) == wire.LEVEL_OFF else None
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
        ):  # the API is still starting: the poll's deadline bounds the wait
            return None

    poll(
        ctx.stack.clock,
        off,
        READY_SECONDS,
        'the API to answer with maintenance off',
        SWAP_POLL_SECONDS,
    )


def restore_and_wait(ctx: Ctx, tid: str, point: dict[str, Any]) -> None:
    """Ask for the restore with the point's served phrase; wait for the prepare job, then the swap to settle."""
    ref = ctx.api.post(
        wire.RESTORE,
        {'target_id': tid, 'run_id': point[wire.RUN_ID], 'confirm': point[wire.CONFIRM_PHRASE]},
    )
    status = cx.finish_job(ctx, ref, ctx.options.restore_seconds, through_maintenance=True)
    if status != cx.DONE:
        raise StackError(f'the restore job ended {status}')
    settle(ctx)


def settle(ctx: Ctx) -> None:
    """Wait until maintenance is off again and the overview serves the kept database.

    While the swap runs the overview answers the documented maintenance ``503``: that is "not yet", like the job
    route in ``cx.finish_job``; any other failure raises.
    """

    def settled() -> bool | None:
        try:
            kept = cx.overview(ctx).get(wire.KEPT_DATABASE)
            return True if kept and maintenance_level(ctx) == wire.LEVEL_OFF else None
        except httpx.HTTPStatusError as exc:
            if cx.is_maintenance_503(exc):
                return None
            raise

    poll(
        ctx.stack.clock,
        settled,
        ctx.options.restore_seconds,
        'the swap to settle',
        SWAP_POLL_SECONDS,
    )


def trashed_ids(ctx: Ctx) -> set[str]:
    return {r['image_id'] for r in paged(ctx.papi, wire.TRASH_LIST, 'photos')}


def album_ids(ctx: Ctx) -> set[str]:
    return {a['album_id'] for a in paged(ctx.papi, wire.ALBUMS, 'albums')}


def ensure_export(ctx: Ctx) -> None:
    """Make the workspace's dataset export when it has none: a training run reads one, and ``down -v`` wipes them."""
    if int(ctx.wapi.get(wire.EXPORT_DATASETS)['count']) > 0:
        return
    try:
        ctx.wapi.post(wire.EXPORT_YOLO, {})  # synchronous: the response is the finished export
    except httpx.HTTPStatusError as exc:
        refuse(
            f'the rollback row trains from a dataset export and the workspace has none; '
            f'POST {wire.EXPORT_YOLO} answered {exc.response.status_code}: {exc.response.text[:200]}'
        )


def start_training(ctx: Ctx) -> str:
    """The acceptance walk's smallest training request, in the workspace project (a library refuses training)."""
    spec = {
        'profile': 'probe', 'model_size': 'n', 'cuda_visible_devices': ctx.options.train_gpu,
        'hyperparameters': {'epochs': 2}, 'submitted_by': 'backup-eval',
    }  # fmt: skip
    body = ctx.wapi.post(wire.TRAIN_START, spec)
    return str(body['job_id'])


def training_status(ctx: Ctx, job_id: str) -> str:
    """The run's status from the workspace project's own job route (``GET /curation/projects/<slug>/jobs/<id>``):
    the deployment route ``GET /curation/jobs/<id>`` answers 404 ``job_not_found`` for a project's job."""
    return str(ctx.wapi.get(cx.path(wire.JOB, job_id=job_id))['status'])


def wait_training_running(ctx: Ctx, job_id: str) -> None:
    """Wait (bounded) until the run is ``running``; a run that ended first is no measure of the restore."""

    def running() -> bool | None:
        status = training_status(ctx, job_id)
        if status in TERMINAL:
            raise StackError(f'the training run ended {status} before the backup point was taken')
        return True if status == 'running' else None

    poll(
        ctx.stack.clock,
        running,
        ctx.options.job_seconds,
        'the training run to start',
        JOB_POLL_SECONDS,
    )


def row_rollback(ctx: Ctx) -> list[dict[str, Any]]:
    """A training run is running when the backup point is taken; then trash 20 photos, add an album, restore.

    The restore stops a run that was ``running`` at the point (``src/services/backup/post_restore.py``); a run
    started after the point has no row in the restored database, so the run starts first.
    """
    if not ctx.selected:
        refuse('the rollback row needs --target')
    if ctx.wapi is None:
        refuse(
            'the rollback row trains in a workspace project (a library refuses training: 409 project_is_library): '
            'pass --workspace-project <slug>'
        )
    bars = bars_for('rollback')
    name = ctx.selected[0]
    photos = first_filtered(ctx.papi, {}, RESTORE_TRASHED)
    if len(photos) < RESTORE_TRASHED:
        refuse(
            f'the rollback row needs {RESTORE_TRASHED} photos to trash, the library lists {len(photos)}'
        )
    ensure_export(ctx)
    train_job = start_training(ctx)
    wait_training_running(ctx, train_job)
    cx.back_up(ctx, name)
    if training_status(ctx, train_job) in TERMINAL:
        raise StackError('the training run ended before the backup point was taken')
    manifest = snapshot.manifest_counts(ctx.stack)
    folded_at_point = snapshot.take_folded(ctx.stack)
    tid = cx.target_id(ctx, name)
    point = cx.newest_point(ctx, tid)
    ctx.papi.post(wire.TRASH, {'selection': {'image_ids': photos}})
    album_id = ctx.papi.post(wire.ALBUMS, {'title': ALBUM_TITLE})[
        'album_id'
    ]  # an earlier run's leftover shares the title
    ctx.shared['rollback'] = {
        'name': name,
        'tid': tid,
        'point': point,
        'counts': snapshot.take_counts(ctx.stack),
        'folded_after_changes': snapshot.take_folded(ctx.stack),
    }
    probe = probing.Probe(ctx.base_url, ctx.op_project, photos[0], headers=ctx.headers)
    probe.start()
    try:
        restore_and_wait(ctx, tid, point)
    finally:
        probe.stop()
    verdict = probing.judge(probe.ticks)
    after = snapshot.take_counts(ctx.stack)
    diffs = snapshot.differences(manifest, after, snapshot.COUNT_IGNORE)
    folded_diffs = snapshot.differences(folded_at_point, snapshot.take_folded(ctx.stack))
    still_trashed = len(set(photos) & trashed_ids(ctx))
    album_left = int(album_id in album_ids(ctx))
    interrupted = training_status(ctx, train_job) == 'interrupted'
    return [
        score(bars, 'rollback_read_only_writes_accepted', verdict['writes_accepted'], verdict['checked_write']),
        score(bars, 'rollback_offline_requests_served', verdict['served'], verdict['checked_offline']),
        score(bars, 'rollback_levels_seen', verdict['levels_seen'], 2),
        score(bars, 'rollback_count_differences', len(diffs), len(manifest), listed=diffs),
        score(bars, 'rollback_folded_summary_differences', len(folded_diffs), len(folded_at_point), listed=folded_diffs),
        score(bars, 'rollback_photos_still_trashed', still_trashed, len(photos)),
        score(bars, 'rollback_album_still_present', album_left, 1),
        score(bars, 'rollback_training_runs_not_interrupted', int(not interrupted), 1),
    ]  # fmt: skip


def row_undo(ctx: Ctx) -> list[dict[str, Any]]:
    """Undo the rollback row's restore (counts equal the ones before it), then restore again and discard."""
    state = ctx.shared.get('rollback')
    if not state:
        # `--row undo` without `--row rollback` is refused when the arguments are read, so this is a rollback that
        # did not complete: a missed bar of this row, never an exit before the report is written
        raise StackError(
            'the undo row needs the restore of the rollback row, which did not complete'
        )
    bars = bars_for('undo')
    status = cx.finish_job(
        ctx,
        ctx.api.post(wire.RESTORE_UNDO, {}),
        ctx.options.restore_seconds,
        through_maintenance=True,
    )
    if status != cx.DONE:
        raise StackError(f'the undo job ended {status}')
    wait_maintenance_off(ctx)
    diffs = snapshot.differences(
        state['counts'], snapshot.take_counts(ctx.stack), snapshot.COUNT_IGNORE
    )
    folded_diffs = snapshot.differences(
        state['folded_after_changes'], snapshot.take_folded(ctx.stack)
    )
    restore_and_wait(ctx, state['tid'], cx.newest_point(ctx, state['tid']))
    status = cx.finish_job(
        ctx,
        ctx.api.post(wire.RESTORE_DISCARD, {}),
        ctx.options.restore_seconds,
        through_maintenance=True,
    )
    if status != cx.DONE:
        raise StackError(f'the discard job ended {status}')
    left = ctx.stack.psql(KEPT_DATABASES_SQL, database='postgres')
    return [
        score(
            bars_for('undo'),
            'undo_count_differences',
            len(diffs),
            len(state['counts']),
            listed=diffs,
        ),
        score(
            bars,
            'undo_folded_summary_differences',
            len(folded_diffs),
            len(state['folded_after_changes']),
            listed=folded_diffs,
        ),
        score(bars, 'undo_kept_databases_left_after_discard', len(left), 1),
    ]
