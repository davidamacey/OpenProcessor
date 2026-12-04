"""Rows ``corruption``, ``targets``, ``bracket`` and ``bucket``: the repository and its targets under fault (lane EK11).

Not here, and why: "a truncated dump fails the verify" and "a dump from a newer schema is `schema_too_new`" need a
crafted restore point that no route of INTERFACE section 7 can plant; their bars are held by
``tests/backup/test_verify.py`` and ``tests/backup/test_restic_client.py`` (L-VF, L-RX), the commands of that gate row.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from typing import TYPE_CHECKING, Any

from PIL import Image

from scripts.bench._eval_api import TERMINAL, refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench.backup_eval_rows import context as cx, snapshot, wire
from scripts.bench.backup_eval_rows.bars import BRACKET_UPLOADS, bars_for
from scripts.bench.backup_eval_rows.stack import StackError
from scripts.library._import_common import ingest_files


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from scripts.bench.backup_eval_rows.context import Ctx
    from scripts.bench.backup_eval_rows.stack import TargetSpec

FLIP_OFFSET = 100  # inside the first pack's encrypted payload
# restic writes a pack read-only: the byte is flipped in a copy that takes the pack's place with the pack's mode
FLIP_SCRIPT = (
    'import glob, os, shutil, sys\n'
    'packs = sorted(glob.glob(os.path.join(sys.argv[1], "data", "*", "*")))\n'
    'if not packs: raise SystemExit("no pack file under " + sys.argv[1])\n'
    'pack = packs[0]; copy = pack + ".flip"; mode = os.stat(pack).st_mode & 0o777\n'
    'shutil.copyfile(pack, copy); os.chmod(copy, 0o600)\n'
    'with open(copy, "r+b") as f:\n'
    '    f.seek(int(sys.argv[2])); byte = f.read(1); f.seek(int(sys.argv[2])); f.write(bytes([byte[0] ^ 255]))\n'
    'os.chmod(copy, mode); os.replace(copy, pack)\n'
    'print(pack)\n'
)
ERASE_EVERY = 5
BRACKET_LEAD = BRACKET_UPLOADS  # uploads made before the backup is asked for, so the run meets a library mid-write
DUMP_DONE_STAGE = (
    'finishing'  # the job's progress stage once the dump is done (src/services/backup/runs.py)
)
UPLOAD_PACE_SECONDS = 1.0
BRACKET_SOURCE = 'backup-eval-bracket'
SNAPSHOT_FILE = 'openprocessor.dump'


def local_repository(spec: TargetSpec) -> str:
    """The folder of a local repository; any other kind of repository is not one the kit can corrupt."""
    if ':' in spec.repository.split('/', 1)[0]:
        refuse(f'the corruption row flips a byte in a local repository, not in {spec.repository!r}')
    return spec.repository


def flip_pack_byte(ctx: Ctx, spec: TargetSpec) -> str:
    out = ctx.stack.exec(
        wire.WORKER_SERVICE, 'python', '-c', FLIP_SCRIPT, local_repository(spec), str(FLIP_OFFSET)
    )
    return out.stdout.strip()


def check_run(ctx: Ctx, tid: str) -> dict[str, Any]:
    """One verify of mode ``check``, finished; the verify result of the run it wrote."""
    cx.finish_job(
        ctx,
        ctx.api.post(
            cx.path(wire.TARGET_VERIFY, target_id=tid), {wire.VERIFY_MODE: wire.MODE_CHECK}
        ),
    )
    run = cx.newest_run(ctx, tid)
    verify = dict(run.get(wire.RUN_VERIFY) or {})
    return {**verify, wire.VERIFY_PASSED: cx.verify_passed(run)}


def split_share(share: str | None) -> tuple[int, int]:
    """``(n, t)`` of a served ``read_subset`` "n/t"; a check run that serves none cannot be judged."""
    match = re.fullmatch(r'(\d+)/(\d+)', share or '')
    if match is None:
        raise StackError(f'the check run served no read_subset "n/t": {share!r}')
    return int(match[1]), int(match[2])


def damaged_shares(ctx: Ctx, spec: TargetSpec, groups: int) -> list[int]:
    """The shares ``n`` of ``groups`` whose ``restic check --read-data-subset=n/groups`` fails."""
    return [
        n
        for n in range(1, groups + 1)
        if ctx.stack.restic(
            spec, 'check', f'--read-data-subset={n}/{groups}', check=False
        ).returncode
    ]


def row_corruption(ctx: Ctx) -> list[dict[str, Any]]:
    """Flip a byte in a pack file: ``check --read-data`` fails and, within one rotation, the product's data check
    (verify mode ``check``, not the restore test, which never reads the pack) leaves a run not verified.

    The product reads one rotating share ``n/t`` of the repository per check run (restic's ``--read-data-subset``,
    https://restic.readthedocs.io/en/stable/045_working_with_repos.html#checking-integrity-and-consistency), so the
    first run alone need not meet the pack. The first check run is made right after the flip: its ``read_subset``
    gives ``t``; restic then names the damaged shares itself; check runs follow one at a time, at most ``t`` in all,
    up to the first one not verified. The byte is flipped back at the end."""
    if not ctx.selected:
        refuse('the corruption row needs --target')
    bars = bars_for('corruption')
    name = ctx.selected[0]
    spec = ctx.target(name)
    tid = cx.target_id(ctx, name)
    cx.back_up(ctx, name)
    pack = flip_pack_byte(ctx, spec)
    try:
        damaged = ctx.stack.restic(spec, 'check', '--read-data', check=False)
        runs = [check_run(ctx, tid)]
        groups = split_share(runs[0].get(wire.VERIFY_READ_SUBSET))[1]
        bad_shares = damaged_shares(ctx, spec, groups)
        while runs[-1][wire.VERIFY_PASSED] and len(runs) < groups:
            runs.append(check_run(ctx, tid))
    finally:
        ctx.stack.exec(
            wire.WORKER_SERVICE,
            'python',
            '-c',
            FLIP_SCRIPT,
            local_repository(spec),
            str(FLIP_OFFSET),
        )
    repaired = ctx.stack.restic(spec, 'check', '--read-data', check=False)
    last = runs[-1]
    failed = not last[wire.VERIFY_PASSED]
    earlier = runs[:-1] if failed else runs
    served = [split_share(r.get(wire.VERIFY_READ_SUBSET)) for r in runs]
    detail = {
        'check_runs': len(runs),
        'damaged_shares': bad_shares,
        'shares_read': [f'{n}/{t}' for n, t in served],
    }
    return [
        score(bars, 'corruption_check_read_data_failed', int(damaged.returncode != 0), 1, pack=pack.rsplit('/', 1)[-1], **detail),
        score(bars, 'corruption_run_verified_after_flip', int(not failed), 1, **detail),
        score(bars, 'corruption_failed_run_code_is_verify_mismatch', int(failed and last.get(wire.VERIFY_ERROR_CODE) == wire.VERIFY_MISMATCH), 1),
        score(bars, 'corruption_failed_share_is_damaged', int(failed and served[-1][1] == groups and served[-1][0] in bad_shares), 1),
        score(bars, 'corruption_earlier_runs_read_clean_shares', int(all(r[wire.VERIFY_PASSED] and n not in bad_shares for r, (n, _) in zip(earlier, served, strict=False))), 1),
        score(bars, 'corruption_check_failed_after_repair', int(repaired.returncode != 0), 1),
    ]  # fmt: skip


def run_refused(ctx: Ctx, target: str, code: str) -> tuple[bool, int]:
    """Ask a run of ``target``; True when the run's error code and the target's state both say ``code``.

    The second value is the number of restore points the target holds afterwards.
    """
    tid = cx.target_id(ctx, target)
    cx.finish_job(ctx, ctx.api.post(cx.path(wire.TARGET_RUN, target_id=tid), {}))
    run = cx.newest_run(ctx, tid)
    state = next(t for t in cx.overview(ctx)[wire.TARGETS] if t[wire.TARGET_ID] == tid)[
        wire.TARGET_STATE
    ]
    points = ctx.api.get(cx.path(wire.TARGET_POINTS, target_id=tid), limit=500)[wire.POINTS_LIST]
    return run.get(wire.RUN_ERROR_CODE) == code and state == code, len(points)


def row_targets(ctx: Ctx) -> list[dict[str, Any]]:
    """The runbook's three prepared targets (wrong password, unmounted folder, 200 MB full loop file) each refuse."""
    bars = bars_for('targets')
    bad = ctx.bad_targets
    for code in ('wrong_password', 'target_missing', 'target_full'):
        if code not in bad:
            refuse(f'the targets row needs bad_targets.{code} in the targets file')
    full_mount = ctx.options.extra.get('full_mount')
    if (
        not full_mount
        or ctx.stack.exec(
            wire.WORKER_SERVICE, 'test', '-d', str(full_mount), check=False
        ).returncode
    ):
        refuse(
            'the targets row needs the full target mounted (a 200 MB loop file): "full_mount" in the targets file'
        )
    wrong, _ = run_refused(ctx, bad['wrong_password'], 'wrong_password')
    missing, _ = run_refused(ctx, bad['target_missing'], 'target_missing')
    created = 0
    if bad['target_missing'] in ctx.targets:
        repo = ctx.targets[bad['target_missing']].repository
        created = int(
            ctx.stack.exec(
                wire.WORKER_SERVICE, 'test', '-e', f'{repo}/config', check=False
            ).returncode
            == 0
        )
    tid = cx.target_id(ctx, bad['target_full'])
    points_before = len(
        ctx.api.get(cx.path(wire.TARGET_POINTS, target_id=tid), limit=500)[wire.POINTS_LIST]
    )
    full, points_after = run_refused(ctx, bad['target_full'], 'target_full')
    return [
        score(bars, 'targets_wrong_password_refused', int(wrong), 1),
        score(bars, 'targets_target_missing_refused', int(missing), 1),
        score(bars, 'targets_target_full_refused', int(full), 1),
        score(bars, 'targets_repository_created_on_missing', created, 1),
        score(bars, 'targets_restore_points_added_on_full', max(points_after - points_before, 0), 1),
    ]  # fmt: skip


# --- bracket ---------------------------------------------------------------------------------------------------


BYTEA_HEX = re.compile(r'^\\{1,2}x([0-9a-fA-F]*)$')


def copy_value(raw: str) -> str:
    """One field of a COPY text line; a ``bytea`` becomes the plain lower-case hex the uploads are keyed by.

    ``bytea`` output is the hex format ``\\x<hex>`` (PostgreSQL docs, "Binary Data Types") and the COPY text format
    writes a backslash as two (docs, COPY "Text Format"), so the line holds ``\\\\x<hex>``.
    """
    found = BYTEA_HEX.match(raw)
    return found.group(1).lower() if found else raw


def parse_copy_column(dump_text: str, table: str, column: str) -> set[str]:
    """The values of ``column`` in the ``COPY public.<table>`` block of ``pg_restore --data-only`` text output."""
    values: set[str] = set()
    index: int | None = None
    for line in dump_text.splitlines():
        if index is None:
            if line.startswith(f'COPY public.{table} ('):
                columns = [
                    c.strip() for c in line[line.index('(') + 1 : line.index(')')].split(',')
                ]
                index = columns.index(column)
        elif line == '\\.':
            break
        else:
            values.add(copy_value(line.split('\t')[index]))
    return values


def originals_in_listing(lines: str) -> set[str]:
    """File names under ``/originals/`` in ``restic ls --json`` output (one JSON object per line)."""
    found: set[str] = set()
    for line in lines.splitlines():
        entry = json.loads(line) if line.strip() else {}
        path = str(entry.get('path', ''))
        if '/originals/' in path and entry.get('type') == 'file':
            found.add(path.rsplit('/', 1)[-1])
    return found


SEED_SPAN = 10_000  # uploads one run may make: a run's seeds are ``run_stamp * SEED_SPAN + n``


def upload_seed(ctx: Ctx, n: int) -> int:
    """The seed of the run's ``n``-th upload: no earlier run on the same library used it (the stamp is a new second)."""
    return ctx.run_stamp * SEED_SPAN + n


def tiny_jpeg(path: Path, seed: int) -> str:
    """A distinct 32x32 JPEG written to ``path``; the SHA-256 of its bytes (the stored original's key).

    The seed's 64 bits are the black and white pixels of the first two rows, so two seeds never give one image.
    """
    image = Image.new('RGB', (32, 32), (seed % 251, (seed * 7) % 251, (seed * 13) % 251))
    for bit in range(64):
        image.putpixel((bit % 32, bit // 32), (255, 255, 255) if seed >> bit & 1 else (0, 0, 0))
    image.save(path, 'JPEG', quality=95)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upload_one(ctx: Ctx, folder: Path, seed: int, erase: bool) -> tuple[str, bool] | None:
    """Upload photo ``seed``; the SHA-256 of its bytes and whether it was erased (trashed, trash emptied).

    ``None`` when the library refused it (no image id). The erase needs the count the person saw: read it first
    (a dry run), then confirm it.
    """
    file = folder / f'b{seed:05d}.jpg'
    sha = tiny_jpeg(file, seed)
    image_id, _ = ingest_files(ctx.papi, [(file.name, file)], BRACKET_SOURCE)[file.name]
    if not image_id:
        return None
    if not erase:
        return sha, False
    ctx.papi.post(wire.TRASH, {'selection': {'image_ids': [image_id]}})
    dry = ctx.papi.post(wire.TRASH_EMPTY, {'dry_run': True})
    count = int(dry['n_photos']) + int(dry.get('n_videos', 0)) + int(dry.get('n_tracks', 0))
    ctx.papi.post(wire.TRASH_EMPTY, {'confirm_count': count})
    return sha, True


def dump_is_done(ctx: Ctx, job_id: str) -> bool:
    """The job is over, or its served progress says the dump step is done (``progress.stage``)."""
    job = ctx.api.get(cx.path(wire.JOB, job_id=job_id))
    return job['status'] in TERMINAL or (job.get('progress') or {}).get('stage') == DUMP_DONE_STAGE


def write_during_backup(
    ctx: Ctx, start_run: Callable[[], dict[str, Any]]
) -> tuple[set[str], set[str], dict[str, Any]]:
    """Upload every second from before the backup is asked for until the job's dump step is done.

    The first ``BRACKET_LEAD`` uploads come before ``start_run`` (a backup that ends at once still has writes to be
    judged on); every ``ERASE_EVERY``-th upload after that is erased inside the run. Returns the uploaded and the
    erased keys and the job the backup answered with.
    """
    folder = ctx.work / 'bracket'
    folder.mkdir(parents=True, exist_ok=True)
    uploaded: set[str] = set()
    erased: set[str] = set()
    clock = ctx.stack.clock
    n = 0
    for _ in range(BRACKET_LEAD):
        n += 1
        made = upload_one(ctx, folder, upload_seed(ctx, n), erase=False)
        if made:
            uploaded.add(made[0])
        clock.sleep(UPLOAD_PACE_SECONDS)
    ref = start_run()
    job_id = str(ref[wire.JOB_ID])
    deadline = clock.monotonic() + ctx.options.job_seconds
    while not dump_is_done(ctx, job_id):
        if clock.monotonic() >= deadline:
            raise StackError('the backup job outlived its bound while uploads went on')
        n += 1
        made = upload_one(ctx, folder, upload_seed(ctx, n), erase=n % ERASE_EVERY == 0)
        if made:
            uploaded.add(made[0])
            if made[1]:
                erased.add(made[0])
        clock.sleep(UPLOAD_PACE_SECONDS)
    return uploaded, erased, ref


def row_bracket(ctx: Ctx) -> list[dict[str, Any]]:
    """Uploads every second during a backup: each key of the dump is in file pass A or B; erased keys are named."""
    if not ctx.selected:
        refuse('the bracket row needs --target')
    bars = bars_for('bracket')
    name = ctx.selected[0]
    spec = ctx.target(name)
    tid = cx.target_id(ctx, name)
    uploaded, erased, ref = write_during_backup(
        ctx, lambda: ctx.api.post(cx.path(wire.TARGET_RUN, target_id=tid), {})
    )
    cx.finish_job(ctx, ref)
    run = cx.newest_run(ctx, tid)
    db_snapshot, files_snapshots = cx.run_snapshots(ctx.stack, str(run[wire.RUN_ID]))
    dump = ctx.stack.restic_shell(
        spec,
        f'restic dump {db_snapshot} {SNAPSHOT_FILE} | pg_restore --data-only -t photos -f -',
        timeout=ctx.options.restore_seconds,
    )
    in_dump = parse_copy_column(dump.stdout, 'photos', 'content_sha256')
    in_files: set[str] = set()
    for snap in files_snapshots:
        listing = ctx.stack.restic(spec, 'ls', '--json', snap, timeout=ctx.options.restore_seconds)
        in_files |= originals_in_listing(listing.stdout)
    ours = uploaded & in_dump
    missing = ours - in_files
    text = json.dumps(run)
    unnamed = [k for k in (erased & in_dump) - in_files if k not in text]
    return [
        score(bars, 'bracket_dump_keys_missing_from_files', len(missing - erased), max(len(ours), 0), uploads=len(uploaded)),
        score(bars, 'bracket_erased_keys_not_named', len(unnamed), max(len(erased), 1)),
    ]  # fmt: skip


# --- bucket ----------------------------------------------------------------------------------------------------


def source_of_a_stored_original(work: Path, keys: Sequence[str]) -> tuple[str, Path]:
    """The first stored key whose original is a file under ``work`` named by its SHA-256 (the key ends with it).

    The bytes are checked against the name: putting the wrong bytes back would hide the loss it is meant to undo.
    """
    files = {p.stem: p for p in sorted(work.rglob('*')) if p.is_file()}
    for key in keys:
        sha = key.rsplit('/', 1)[-1]
        path = files.get(sha)
        if path is not None:
            with path.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() == sha:
                    return key, path
    return refuse(
        f'the bucket row needs the original of one stored key as a file under --work, named by its SHA-256 '
        f'(to put the deleted object back); none of the {len(keys)} stored keys has one'
    )


def row_bucket(ctx: Ctx) -> list[dict[str, Any]]:
    """With the s3local store: versioning reported, the verify passes; after a key is deleted by hand it fails and
    names it; with the object put back it passes again."""
    if not ctx.selected:
        refuse('the bucket row needs --target')
    if not ctx.options.bucket_rm_cmd:
        refuse(
            'the bucket row needs --bucket-rm-cmd (a command with {key} that deletes one object from the bucket)'
        )
    if not ctx.options.bucket_put_cmd:
        refuse(
            'the bucket row needs --bucket-put-cmd (a command with {key} and {file} that puts the object back)'
        )
    bars = bars_for('bucket')
    name = ctx.selected[0]
    tid = cx.target_id(ctx, name)
    target = next(t for t in cx.overview(ctx)[wire.TARGETS] if t[wire.TARGET_ID] == tid)
    key, source = source_of_a_stored_original(
        ctx.work, [row[0] for row in ctx.stack.psql(snapshot.NAMED_ORIGINALS_SQL)]
    )
    cx.back_up(ctx, name)
    status = cx.finish_job(ctx, ctx.api.post(cx.path(wire.TARGET_VERIFY, target_id=tid), {}))
    passed = status == cx.DONE and cx.verify_passed(cx.newest_run(ctx, tid))
    ctx.stack.run(bucket_argv(ctx.options.bucket_rm_cmd, key, source), 120.0)
    try:
        cx.finish_job(ctx, ctx.api.post(cx.path(wire.TARGET_VERIFY, target_id=tid), {}))
        after = cx.newest_run(ctx, tid)
    finally:
        ctx.stack.run(bucket_argv(ctx.options.bucket_put_cmd, key, source), 120.0)
    named = not cx.verify_passed(after) and key in json.dumps(after)
    cx.finish_job(ctx, ctx.api.post(cx.path(wire.TARGET_VERIFY, target_id=tid), {}))
    restored = cx.verify_passed(cx.newest_run(ctx, tid))
    return [
        score(bars, 'bucket_versioning_reported', int(target.get(wire.BUCKET_VERSIONING) is not None), 1),
        score(bars, 'bucket_manifest_keys_missing', int(not passed), 1),
        score(bars, 'bucket_deleted_key_not_named', int(not named), 1),
        score(bars, 'bucket_key_restored', int(restored), 1),
    ]  # fmt: skip


def bucket_argv(template: str, key: str, source: Path) -> list[str]:
    return [a.replace('{key}', key).replace('{file}', str(source)) for a in shlex.split(template)]
