#!/usr/bin/env python3
"""Restore the library from a backup with the stack stopped: the offline path of ``./openprocessor backup restore``.

Runs inside ``backup-worker`` (``docker compose run --rm --no-deps backup-worker python -m scripts.backup.restore``)
with PostgreSQL and Valkey up and every other service stopped, the API too. It is the restore job and the restore's
executor in one process, with no job row (the database may be a new install's):

1. Refuse while a restore holds the install (the maintenance file) or a pooler sits in front of the database.
2. The target by its name, then the reconcile: the repository's restore points into the live database, which may
   never have seen them.
3. The point by its run id (or ``latest``) and its manifest: the row's, else the ``manifest.json`` of its last file
   copy; a point with neither is refused, never restored without its counts and size.
4. The prepare beside the live database (``services/backup/restore.prepare``), then the executor's steps 1 to 11
   (``services/backup/swap.run``) here, not through the queue. A restore that could not put back some originals
   says which before it says it is done.

``--fresh`` is the empty-machine path: the live database is a new install's (the role bootstrap and the migrations
ran, ``backup init`` or ``target add`` wrote the target). It is refused when the live database holds photos, so it
is never run over a library by mistake; the empty database is kept as ``<live>_before_<stamp>`` like any other.

Exit codes: 0 restored, 2 refused before anything was changed (the message says why; the CLI then says the library
is as it was), 1 failed (the message says where; ``./openprocessor backup maintenance status`` shows a stopped
restore's step, and the library may be only partly restored).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import SQLAlchemyError

from src.clients.restic import ResticError
from src.clients.storage.scratch import ScratchFolder
from src.config.database import DatabaseSettings
from src.db.engine import run_with_engine
from src.domain import backup_words as words
from src.services.backup import command_line, reconcile, restore, restore_files, swap, targets
from src.services.projects.script_binding import bind_script_actor
from src.utils import maintenance_state


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow

LATEST: Final = 'latest'
APPLICATION: Final = 'op-restore-offline'
EXIT_REFUSED: Final = 2
EXIT_FAILED: Final = 1
_REASON = 'offline restore: the targets and the points are deployment-wide'


class RestoreRefusedError(Exception):
    """The restore is not started: the message is the sentence for the person."""


@dataclass(frozen=True)
class Chosen:
    target: TargetRow
    point: RunRow
    live_targets: tuple[Mapping[str, Any], ...]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--target', required=True, help='The backup place by its name (`local`, ...).'
    )
    parser.add_argument(
        '--run', required=True, help=f'The restore point: a backup run id, or `{LATEST}`.'
    )
    parser.add_argument(
        '--fresh',
        action='store_true',
        help="The live database is a new install's (refused when it holds photos).",
    )
    return parser.parse_args(argv)


def library_is_empty(estimates: Mapping[str, int]) -> bool:
    """Whether the catalogue counts no photo (``-1``: a table never analysed, which a library's is)."""
    return estimates.get('photos', 0) <= 0


async def _point(target: TargetRow, wanted: str) -> RunRow:
    if wanted == LATEST:
        point = await command_line.newest_point(target.target_key)
    else:
        try:
            run_id = uuid.UUID(wanted)
        except ValueError:
            raise RestoreRefusedError(f'{wanted!r} is not a restore point id.') from None
        point = await command_line.point(target.target_key, run_id)
    if point is None:
        raise RestoreRefusedError(
            f'The backup place {target.name} holds no restore point {wanted}.'
        )
    return point


async def choose(target_name: str, wanted: str, *, fresh: bool) -> Chosen:
    """Steps 2 and 3 before the manifest: the target, the reconcile, the point.

    Raises:
        RestoreRefusedError: no such target or point, or ``fresh`` over a library that holds photos.
    """
    rows, estimates = await command_line.targets_and_estimates(with_estimates=fresh)
    if fresh and not library_is_empty(estimates):
        raise RestoreRefusedError(words.RESTORE_FRESH_NOT_EMPTY)
    target = next((t for t in rows if t.name == target_name), None)
    if target is None:
        raise RestoreRefusedError(f'There is no backup place {target_name!r} on this server.')
    await reconcile.reconcile(targets.restic_client_for(target), target.target_key)
    return Chosen(
        target=target,
        point=await _point(target, wanted),
        live_targets=tuple(restore.target_document(t) for t in rows),
    )


def _refusal(settings: DatabaseSettings) -> str | None:
    if maintenance_state.restore_held():
        return words.ERROR_WORDS['restore_running']
    if restore.pooler_in_path(settings):
        return words.ERROR_WORDS['pooler_in_path']
    return None


def run(args: argparse.Namespace) -> swap.Outcome:
    """The whole offline restore (steps 1 to 4).

    Raises:
        RestoreRefusedError: a refusal before anything was made.
        restore.PrepareError: the prepare stopped (it removed what it made).
        swap.SwapStoppedError: a step from the renames on failed every try.
    """
    settings = DatabaseSettings.from_env()
    refused = _refusal(settings)
    if refused is not None:
        raise RestoreRefusedError(refused)
    chosen = asyncio.run(
        run_with_engine(choose(args.target, args.run, fresh=args.fresh), APPLICATION, one_shot=True)
    )
    run_id = uuid.uuid4()
    request = restore.PrepareRequest(
        run_id=run_id,
        target=chosen.target,
        point=chosen.point,
        live=settings.name,
        stamp=dt.datetime.now(dt.UTC).strftime(swap.STAMP_FORMAT),
        live_targets=chosen.live_targets,
    )
    with ScratchFolder(f'restore-offline-{run_id}') as scratch:
        client = targets.restic_client_for(chosen.target)
        request = restore.with_manifest(request, client, scratch.path)
        live = restore.LiveDeps(settings, chosen.target, scratch.path)
        # The executor runs here, below: nothing is sent to the stopped backup-worker, and with the app
        # stopped there is no request or job to drain.
        restore.prepare(
            request,
            replace(live.deps(), drain=lambda _paused: None, send_swap=lambda _run_id: None),
        )
    outcome = swap.run(swap.swap_deps(settings))
    if outcome == 'done':
        _say_what_is_missing(chosen.target.target_id, run_id)
    return outcome


def _say_what_is_missing(target_id: uuid.UUID, run_id: uuid.UUID) -> None:
    """Print the originals the restore could not put back, from the restore's row in the restored database. The
    restore is done by now, so a row that cannot be read never fails the command."""
    try:
        detail = asyncio.run(
            run_with_engine(
                restore_files.restore_detail(target_id, run_id), APPLICATION, one_shot=True
            )
        )
    except (SQLAlchemyError, OSError) as exc:
        sys.stderr.write(
            f'whether every original came back could not be read ({type(exc).__name__}); '
            'see the Backup page\n'
        )
        return
    missing = words.restore_left_out(detail)
    if missing is not None:
        sys.stdout.write(f'{missing}\n')


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bind_script_actor(_REASON)
    try:
        outcome = run(args)
    except RestoreRefusedError as exc:
        sys.stderr.write(f'restore refused: {exc}\n')
        return EXIT_REFUSED
    except restore.PrepareError as exc:
        sys.stderr.write(f'restore not prepared ({exc.code or "failed"}): {exc}\n')
        return EXIT_REFUSED if exc.code else EXIT_FAILED
    except (swap.SwapStoppedError, swap.SwapError, ResticError, OSError) as exc:
        sys.stderr.write(f'restore failed: {exc}\n')
        return EXIT_FAILED
    sys.stdout.write(f'restore {outcome}\n')
    return 0 if outcome == 'done' else EXIT_FAILED


if __name__ == '__main__':
    sys.exit(main())
