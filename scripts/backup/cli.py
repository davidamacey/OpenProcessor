"""The server-side half of ``./openprocessor backup``: runs inside ``backup-worker``.

``docker compose run --rm backup-worker python -m scripts.backup.cli <command>``; the shell half
(``scripts/lib/cli_backup.sh``) writes the secrets, asks the questions and starts the right services.

Commands: ``init``; ``target add|list|remove``; ``recovery-sheet``; ``now``; ``list``; ``verify``;
``restore``; ``maintenance status|resume``. ``now``, ``list``, ``verify`` and ``restore`` go through the API's
routes; ``--offline`` calls the same services directly (the shell refuses it while the API answers). The
offline restore of a stopped stack is ``scripts/backup/restore.py``.

restic: ``init`` makes a repository (https://restic.readthedocs.io/en/stable/030_preparing_a_new_repo.html);
a target that already exists is opened with ``cat config`` and never initialised. Losing a repository
password loses the data (https://restic.readthedocs.io/en/stable/070_encryption.html), so the recovery sheet
says where each password file is and never prints one.

Exit codes: 0 done, 1 failed (the message says why), 2 refused or a bad request.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import time
from typing import TYPE_CHECKING, Final

from scripts.backup import gateway
from scripts.lib import api_auth
from src.clients import task_queue
from src.clients.restic import CREDENTIAL_VARIABLES, RepositoryMissingError, ResticError
from src.db.engine import run_with_engine
from src.domain import backup_policy as policy
from src.domain.maintenance import STEPS_TOTAL
from src.services.backup import command_line, maintenance_writer, swap, targets
from src.services.projects.script_binding import bind_script_actor
from src.utils import maintenance_state


if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping, Sequence

    from src.db.repos.backup_targets import TargetRow

DEFAULT_TARGET: Final = 'local'
DEFAULT_REPOSITORY: Final = '/backup/local/repository'
LOCAL_ROOT: Final = '/backup/local'
NAS_ROOT: Final = '/backup/nas'
"""Where deploy/compose/docker-compose.backup-nas.yml mounts the NAS folder (OP_BACKUP_NAS_DIR) into the worker."""
LOCAL_ROOTS: Final = (LOCAL_ROOT, NAS_ROOT)
SECRETS_FOLDER: Final = 'secrets/backup'
"""Where the secrets are on the server, below the install folder (the worker sees them at ``BACKUP_SECRETS_DIR``)."""
KEEP_ALSO: Final = ('secrets/', '.env', '.install/managed.env')
NOT_IN_THE_COPY: Final = (
    'Not in this copy: `secrets/`, and `.env` unless "Server settings" is switched on for this place. Keep your '
    'own copy of both away from this server; ./openprocessor backup recovery-sheet lists the files.'
)
RESTIC_TIMEOUT_S: Final = 120.0
DATABASE_READ_TIMEOUT_S: Final = 30.0
"""How long a read of the targets table may take before the command says the database does not answer."""
POLL_S: Final = 3.0
WAIT_S: Final = 6 * 3600
EXIT_FAILED: Final = 1
EXIT_REFUSED: Final = 2
_NAME = re.compile(policy.TARGET_NAME_PATTERN)
_REASON = 'backup command line: the targets are deployment-wide'
_KINDS: Final = {'s3': 's3', 'rest': 'rest'}


class CliError(Exception):
    """A request the command line refuses; the message is the sentence for the person."""

    def __init__(self, message: str, code: int = EXIT_REFUSED) -> None:
        super().__init__(message)
        self.code = code


def say(text: str = '') -> None:
    sys.stdout.write(f'{text}\n')


def kind_of(repository: str) -> str:
    """``s3:`` and ``rest:`` repositories are those kinds; a folder below the mounted ``/backup/local`` (or
    ``/backup/nas``, the NAS folder) is local.

    Raises:
        CliError: any other repository (the worker can reach no other folder).
    """
    scheme = repository.partition(':')[0]
    if scheme in _KINDS and ':' in repository:
        return _KINDS[scheme]
    if any(repository == root or repository.startswith(f'{root}/') for root in LOCAL_ROOTS):
        return 'local'
    raise CliError(
        f'The repository {repository!r} is not one this server can reach: use s3:..., rest:..., a '
        f'folder below {LOCAL_ROOT} (the folder OP_BACKUP_DIR points at) or one below {NAS_ROOT} '
        f'(the NAS folder OP_BACKUP_NAS_DIR points at).'
    )


def password_path(name: str) -> str:
    return f'{SECRETS_FOLDER}/{name}/{targets.REPOSITORY_KEY_FILE}'


def host_repository(repository: str, host_folders: Mapping[str, str]) -> str:
    """The repository as a person on the host knows it: the container folders ``/backup/local`` and
    ``/backup/nas`` are the install's ``OP_BACKUP_DIR`` and ``OP_BACKUP_NAS_DIR``, which the CLI passes in
    (``--host-dir``, ``--nas-host-dir``). Any other repository (``s3:``, ``rest:``) is returned as it is."""
    for root, host in host_folders.items():
        if repository == root or repository.startswith(f'{root}/'):
            return host.rstrip('/') + repository[len(root) :]
    return repository


def _host_folders(args: argparse.Namespace) -> dict[str, str]:
    named = ((LOCAL_ROOT, args.host_dir), (NAS_ROOT, args.nas_host_dir))
    return {root: host for root, host in named if host}


def recovery_sheet(
    rows: Sequence[TargetRow],
    credential_files: dict[str, list[str]],
    host_folders: Mapping[str, str] | None = None,
) -> str:
    """The sheet to print and keep elsewhere: where each target is and which files open it, never a secret.

    A local place is named by its folder on the host (``host_folders``), the one a person on a new machine
    must find and copy, not the path inside the worker's container.
    """
    lines = [
        'RECOVERY SHEET: keep a copy of this page and of the files it names OFF this server.',
        '',
        'Your library is copied to the places below. Each copy is locked with a password; without its',
        'password file the copy cannot be opened, and nobody can get it back (restic repository passwords',
        'cannot be recovered).',
        '',
    ]
    for row in rows:
        lines += [
            f'Backup place: {row.name} ({row.kind})',
            f'  where it is:   {host_repository(row.repository, host_folders or {})}',
            f'  password file: {password_path(row.name)}  (in your install folder)',
        ]
        for variable in credential_files.get(row.name, []):
            lines.append(f'  access file:   {SECRETS_FOLDER}/{row.name}/{variable}')
        lines.append('')
    lines += [
        'Also keep: '
        + ' and '.join(f'`{item}`' for item in KEEP_ALSO)
        + ' in your install folder.',
        'On a new machine, install first, then give each place its old password and restore:',
        '  ./openprocessor backup target password NAME --file PATH_TO_THE_SAVED_repository_password',
        '  ./openprocessor backup restore latest --offline --fresh',
        'The photo folders you import from are not part of this copy: back them up separately.',
    ]
    return '\n'.join(lines)


def _credential_files(name: str) -> list[str]:
    folder = targets.BACKUP_SECRETS_DIR / name
    return [v for v in sorted(CREDENTIAL_VARIABLES) if (folder / v).is_file()]


async def _bounded_list() -> list[TargetRow]:
    try:
        async with asyncio.timeout(DATABASE_READ_TIMEOUT_S):
            return await command_line.list_targets()
    except TimeoutError:
        raise CliError(
            f'The database did not answer within {DATABASE_READ_TIMEOUT_S:.0f} s. Start the stack '
            '(./openprocessor start) and look at ./openprocessor logs postgres.',
            EXIT_FAILED,
        ) from None


def _all() -> list[TargetRow]:
    return asyncio.run(run_with_engine(_bounded_list(), gateway.APPLICATION, one_shot=True))


def _write[T](work: Awaitable[T]) -> T:
    return asyncio.run(run_with_engine(work, gateway.APPLICATION, one_shot=True))


async def _insert(name: str, kind: str, repository: str) -> TargetRow:
    try:
        return await command_line.add_target(name, kind, repository)
    except command_line.TargetNameTakenError:
        raise CliError(f'A backup place named {name!r} already exists.') from None


def _open_or_create(row: TargetRow, *, create: bool) -> str:
    """Open the repository (``cat config``); with ``create`` a missing one is initialised.

    Returns ``created`` or ``opened``.

    Raises:
        CliError: the password file is missing, or the repository cannot be opened (or does not exist
            and ``create`` is off).
    """
    if not (targets.BACKUP_SECRETS_DIR / row.name / targets.REPOSITORY_KEY_FILE).is_file():
        raise CliError(
            f'There is no password file {password_path(row.name)}; '
            'run ./openprocessor backup init (or target add) so it is written.'
        )
    client = targets.restic_client_for(row)
    try:
        client.cat_config(timeout_s=RESTIC_TIMEOUT_S)
    except RepositoryMissingError:
        if not create:
            raise CliError(
                f'No repository exists at {row.repository}. Use --create to make one there.'
            ) from None
        client.init(timeout_s=RESTIC_TIMEOUT_S)
        return 'created'
    except ResticError as exc:
        raise CliError(
            f'The repository {row.repository} cannot be opened: {exc}', EXIT_FAILED
        ) from exc
    return 'opened'


def _find(rows: Sequence[TargetRow], name: str) -> TargetRow | None:
    return next((r for r in rows if r.name == name), None)


def cmd_init(args: argparse.Namespace) -> int:
    """The default target: its row, its repository, then the sheet. Running it again changes nothing."""
    rows = _all()
    row = _find(rows, DEFAULT_TARGET)
    if row is None:
        row = _write(_insert(DEFAULT_TARGET, 'local', DEFAULT_REPOSITORY))
        rows = [*rows, row]
    outcome = _open_or_create(row, create=True)
    hosts = _host_folders(args)
    say(
        f'Backup place {row.name}: repository {outcome} at {host_repository(row.repository, hosts)}.'
    )
    say()
    say(recovery_sheet(rows, {r.name: _credential_files(r.name) for r in rows}, hosts))
    return 0


def cmd_target_add(args: argparse.Namespace) -> int:
    if not _NAME.fullmatch(args.name):
        raise CliError(
            'A name is 1 to 32 characters: a-z, 0-9, _ and -, starting with a letter or digit.'
        )
    kind = kind_of(args.repository)
    row = _write(_insert(args.name, kind, args.repository))
    try:
        outcome = _open_or_create(row, create=args.create)
    except CliError:
        _write(command_line.remove_target(args.name))
        raise
    say(f'Backup place {args.name} added ({kind}): repository {outcome}.')
    say(
        f'Keep {password_path(args.name)} safe and off this server too: without it the copies cannot be opened.'
    )
    return 0


def cmd_target_list(_args: argparse.Namespace) -> int:
    rows = _all()
    if not rows:
        say('No backup place is set up. Run ./openprocessor backup init.')
    for row in rows:
        enabled = 'on' if row.enabled else 'off'
        say(f'{row.name}\t{row.kind}\t{enabled}\t{row.repository}')
    return 0


def cmd_target_remove(args: argparse.Namespace) -> int:
    if not _write(command_line.remove_target(args.name)):
        raise CliError(f'There is no backup place {args.name!r}.')
    say(
        f'Backup place {args.name} removed from this server. Its repository and its password file '
        f'({password_path(args.name)}) were not touched.'
    )
    return 0


def cmd_recovery_sheet(args: argparse.Namespace) -> int:
    rows = _all()
    if not rows:
        raise CliError('No backup place is set up. Run ./openprocessor backup init.')
    say(
        recovery_sheet(rows, {r.name: _credential_files(r.name) for r in rows}, _host_folders(args))
    )
    return 0


def _gateway(args: argparse.Namespace) -> gateway.Gateway:
    return gateway.DirectGateway() if args.offline or args.direct else gateway.ApiGateway(args=args)


def _choose(gate: gateway.Gateway, name: str | None) -> gateway.Target:
    found = gate.targets()
    if not found:
        raise CliError('No backup place is set up. Run ./openprocessor backup init.')
    if name is None:
        if len(found) > 1:
            names = ', '.join(t.name for t in found)
            raise CliError(f'Several backup places exist ({names}); choose one with --target.')
        return found[0]
    chosen = next((t for t in found if t.name == name), None)
    if chosen is None:
        raise CliError(f'There is no backup place {name!r}.')
    return chosen


def _follow(gate: gateway.Gateway, job_id: str, what: str) -> int:
    """Print the job's stage as it changes until it ends; the exit code says how."""
    deadline = time.monotonic() + WAIT_S
    shown = ''
    while time.monotonic() < deadline:
        state = gate.job(job_id)
        if state.stage and state.stage != shown:
            shown = state.stage
            say(f'{what}: {shown}')
        if state.finished:
            if state.ok:
                say(f'{what}: done ({state.result.get("status", state.status)}).')
                return 0
            say(f'{what} failed: {state.error_message or state.error_code or state.status}')
            return EXIT_FAILED
        time.sleep(POLL_S)
    raise CliError(
        f'{what} is still running after {WAIT_S // 3600} hours; the job {job_id} carries on.',
        EXIT_FAILED,
    )


def cmd_now(args: argparse.Namespace) -> int:
    gate = _gateway(args)
    target = _choose(gate, args.target)
    say(f'Backing up to {target.name}...')
    code = _follow(gate, gate.start_run(target), 'backup')
    if code == 0:
        say(NOT_IN_THE_COPY)
    return code


def cmd_verify(args: argparse.Namespace) -> int:
    gate = _gateway(args)
    target = _choose(gate, args.target)
    say(f'Checking the copy in {target.name}...')
    return _follow(gate, gate.start_verify(target, args.run_id), 'check')


def cmd_list(args: argparse.Namespace) -> int:
    gate = _gateway(args)
    found = [_choose(gate, args.target)] if args.target else gate.targets()
    if not found:
        raise CliError('No backup place is set up. Run ./openprocessor backup init.')
    for target in found:
        say(f'{target.name}:')
        points = gate.points(target)
        if not points:
            say('  no restore point yet')
        for point in points:
            checked = 'checked' if point.verified else 'not checked'
            say(f'  {point.run_id}  {point.label}  {point.size_bytes} bytes  {checked}')
    return 0


def pick_point(points: Sequence[gateway.Point], wanted: str) -> gateway.Point:
    """``latest`` is the newest point (the list is newest first); anything else is a run id."""
    if not points:
        raise CliError('This backup place holds no restore point yet.')
    if wanted == 'latest':
        return points[0]
    found = next((p for p in points if p.run_id == wanted), None)
    if found is None:
        raise CliError(
            f'The backup place holds no restore point {wanted}; ./openprocessor backup list shows them.'
        )
    return found


def cmd_restore(args: argparse.Namespace) -> int:
    """Through the API: the person's own ``--yes`` (or the shell's question) stands for the typed phrase."""
    gate = gateway.ApiGateway(args=args)
    target = _choose(gate, args.target)
    point = pick_point(gate.points(target), args.point)
    say(
        f'Restoring {point.label} from {target.name}; the library is closed to changes while it runs.'
    )
    job_id = gate.start_restore(target, point.run_id, point.confirm_phrase)
    # The swap closes the API itself; a lost answer while it switches is the restore working.
    try:
        return _follow(gate, job_id, 'restore')
    except gateway.GatewayError:
        say(
            'The server is switching to the restored library. Check with ./openprocessor backup maintenance status.'
        )
        return 0


def cmd_maintenance_status(_args: argparse.Namespace) -> int:
    held = maintenance_state.load(maintenance_state.state_path())
    if held is None or held.state.level == 'off':
        say('The library is not in maintenance.')
        return 0
    state = held.state
    say(f'{state.label} ({state.level}); step {state.step} of {state.steps_total or STEPS_TOTAL}.')
    say(state.message)
    if held.journal is not None:
        say(f'Restore {held.journal.run_id} is at step {held.journal.step}.')
        if held.journal.error:
            say(f'It stopped: {held.journal.error}')
    return 0


def cmd_maintenance_resume(_args: argparse.Namespace) -> int:
    """Send the executor again from its journal's step; with no journal, leave maintenance."""
    held = maintenance_state.load(maintenance_state.state_path())
    if held is None or held.state.level == 'off':
        say('The library is not in maintenance.')
        return 0
    if held.journal is None:
        try:
            maintenance_writer.leave()
        except maintenance_writer.MaintenanceWriteError as exc:
            raise CliError(str(exc)) from exc
        say('No restore was under way; maintenance is off.')
        return 0
    task_queue.enqueue(swap.SWAP_TASK, job_id=held.journal.run_id)
    say(
        f'The restore carries on from step {held.journal.step}; watch it with ./openprocessor backup maintenance status.'
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    for name, run, text in (
        ('init', cmd_init, 'Make the default place and print the recovery sheet.'),
        ('recovery-sheet', cmd_recovery_sheet, 'Print the recovery sheet.'),
    ):
        sheet = commands.add_parser(name, help=text)
        sheet.add_argument('--host-dir', help='the host folder of /backup/local (OP_BACKUP_DIR)')
        sheet.add_argument(
            '--nas-host-dir', help='the host folder of /backup/nas (OP_BACKUP_NAS_DIR)'
        )
        sheet.set_defaults(run=run)
    target = commands.add_parser('target', help='Add, list or remove a backup place.')
    actions = target.add_subparsers(dest='action', required=True)
    add = actions.add_parser('add')
    add.add_argument('name')
    add.add_argument('--repository', required=True)
    add.add_argument('--create', action='store_true')
    add.set_defaults(run=cmd_target_add)
    actions.add_parser('list').set_defaults(run=cmd_target_list)
    remove = actions.add_parser('remove')
    remove.add_argument('name')
    remove.set_defaults(run=cmd_target_remove)
    for name, run in (
        ('now', cmd_now),
        ('verify', cmd_verify),
        ('list', cmd_list),
        ('restore', cmd_restore),
    ):
        sub = commands.add_parser(name)
        sub.add_argument('--target')
        api_auth.add_api_key_argument(sub)
        if name != 'restore':
            sub.add_argument('--offline', action='store_true')
            sub.add_argument('--direct', action='store_true')
        sub.set_defaults(run=run)
        if name == 'verify':
            sub.add_argument(
                '--run', dest='run_id', help='The restore point to check (default: the newest).'
            )
        if name == 'restore':
            sub.add_argument('point', help='A backup run id, or `latest`.')
    maintenance = commands.add_parser('maintenance')
    maint = maintenance.add_subparsers(dest='action', required=True)
    maint.add_parser('status').set_defaults(run=cmd_maintenance_status)
    maint.add_parser('resume').set_defaults(run=cmd_maintenance_resume)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bind_script_actor(_REASON)
    try:
        return int(args.run(args))
    except CliError as exc:
        sys.stderr.write(f'{exc}\n')
        return exc.code
    except (gateway.GatewayError, ResticError, maintenance_state.MaintenanceUnreadableError) as exc:
        sys.stderr.write(f'{exc}\n')
        return EXIT_FAILED


if __name__ == '__main__':
    sys.exit(main())
