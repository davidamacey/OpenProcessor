"""Rows ``roundtrip``, ``rollback`` and ``undo``: back up, lose the library, get it back, compare (lane EK11)."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench.backup_eval_rows import context as cx, snapshot, wire
from scripts.bench.backup_eval_rows.bars import bars_for
from scripts.bench.backup_eval_rows.stack import poll


if TYPE_CHECKING:
    from scripts.bench.backup_eval_rows.context import Ctx

READY_SECONDS = 600.0
SWAP_POLL_SECONDS = 2.0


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
    manifests = {}
    for name in ctx.selected:
        cx.back_up(ctx, name)
        manifests[name] = snapshot.manifest_counts(ctx.stack)
    rows: list[dict[str, Any]] = []
    for name in ctx.selected:
        ctx.stack.down_with_volumes()
        ctx.stack.up()
        ctx.stack.cli(
            'backup', 'restore', 'latest', '--offline', '--fresh', '--target', name, '--yes',
            timeout=ctx.options.restore_seconds,
        )  # fmt: skip
        wait_maintenance_off(ctx)
        after = snapshot.take(ctx.stack)
        extra = {'target': name}
        count_diffs = snapshot.differences(manifests[name], after.counts, snapshot.RESTORE_WRITES)
        hash_diffs = snapshot.differences(before.person_hashes, after.person_hashes)
        original_diffs = snapshot.differences(before.originals, after.originals)
        walk = ctx.stack.run(shlex.split(ctx.options.walk_cmd), ctx.options.restore_seconds)
        tree_diffs = readable_tree_differences(ctx, name, set(after.originals.values()))
        rows += [
            score(bars, 'roundtrip_table_count_differences', len(count_diffs), len(manifests[name]), listed=count_diffs, **extra),
            score(bars, 'roundtrip_person_table_hash_differences', len(hash_diffs), len(before.person_hashes), listed=hash_diffs, **extra),
            score(bars, 'roundtrip_original_hash_differences', len(original_diffs), len(before.originals), **extra),
            score(bars, 'roundtrip_walk_failures', int(walk.returncode != 0), 1, **extra),
            score(bars, 'roundtrip_readable_tree_differences', len(tree_diffs), max(len(after.originals), 1), **extra),
        ]  # fmt: skip
    return rows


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
