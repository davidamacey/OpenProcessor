"""Rows ``upload`` and ``trigger_cost`` of the chapter 16 gate (lane EK16).

``upload``: the plan's files go over tus 1.0 and each IETF interop version, each cut at random offsets and resumed;
the server's own ``verify`` route is the witness that what it stored is byte for byte the source. ``trigger_cost``:
the same 5,000-photo ingest on two scratch libraries, the mark triggers on, then off (chapter file section 5).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess  # nosec B404  the operator's own commands and the repo's loader, argv lists, no shell
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import imohash

from scripts.bench import _eval_sets_ch9 as sets, _phone_live as live
from scripts.bench._phone_kit import (
    Kit,
    SetupError,
    new_phone,
    not_measured,
    psql,
    recorded,
    score,
    score_value,
    timed,
)
from scripts.bench._phone_upload import (
    INTEROP_VERSIONS,
    TIMEOUT_SECONDS,
    Outcome,
    creation_logged,
    creation_refused,
    ietf_upload,
    tus_upload,
)
from src.services.near_duplicates.content_key import content_image_id
from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Bar
    from scripts.bench._phone_api import PhoneHttp

BATCH_CHECK = 1_000  # BackupCheckRequest items at most (INTERFACE section 8 item 1)
BATCH_VERIFY = 500  # VerifyRequest items at most (section 8 item 4)
FILES = 200
CUTS = 10
TOLERATED_RESULTS = ('accepted', 'duplicate', 'member')
REFUSED_TOO_LARGE = 413
PHOTO_TOO_LARGE = 'photo_too_large'
KEPT = 'kept'
PROCESSING = 'processing'
VERIFY_WAIT_SECONDS = 600  # the longest the row waits for the server to finish its photos
ANSWER_MAX_BYTES = (
    20_000_000  # the answer bar judges files up to this size (a larger file's last piece is bytes)
)
DEFAULT_RECHECK_SECONDS = 10
ABSENT = 'absent'
RESULT_KEYS = ('status', 'state', 'result')
LOADER = Path('scripts/validation/ch4_load_library.py')
LOADER_TIMEOUT_SECONDS = 4 * 3600
SAFE_LIKE = re.compile(r'^[a-z0-9_%]+$')
PHOTOS_PER_RECORD = 100_000


def file_facts(path: Path) -> dict[str, Any]:
    """Size, SHA-256 and the image id a phone derives (INTERFACE section 3 fact 1) of a file the kit made."""
    key = imohash.hashfile(str(path), hexdigest=True)
    return {
        'size': path.stat().st_size,
        'sha256': sha256_file(path),
        'image_id': content_image_id(key),
    }


def item_state(item: Mapping[str, Any]) -> str:
    """The state word of one answer item of ``backup/check`` or ``backup/verify`` (the key is read in one place)."""
    for key in RESULT_KEYS:
        if key in item:
            return str(item[key])
    raise KeyError(f'an answer item with none of {RESULT_KEYS}: {sorted(item)}')


def batched(items: Sequence[Mapping[str, Any]], size: int) -> list[Sequence[Mapping[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def asked(
    http: PhoneHttp, route: str, device: str, items: Sequence[Mapping[str, Any]], size: int
) -> dict[str, str]:
    """Ask a phone route about ``items`` in batches; the state of each ``ref``."""
    states: dict[str, str] = {}
    for batch in batched(items, size):
        answer = http.send('POST', route, json={'device_id': device, 'items': list(batch)})
        answer.raise_for_status()
        states |= {i['ref']: item_state(i) for i in answer.json()['items']}
    return states


def pause(seconds: float) -> None:
    time.sleep(seconds)


def verified(
    http: PhoneHttp, device: str, items: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, str], float]:
    """Ask ``backup/verify`` until no item is ``processing`` or ``VERIFY_WAIT_SECONDS`` of pauses have passed; each
    pause is the ``recheck_after_s`` the server named. The state of every ref, and the seconds waited."""
    states: dict[str, str] = {}
    pending: Sequence[Mapping[str, Any]] = items
    waited = 0.0
    while True:
        recheck = 0
        for batch in batched(pending, BATCH_VERIFY):
            answer = http.send(
                'POST', '/phone/backup/verify', json={'device_id': device, 'items': list(batch)}
            )
            answer.raise_for_status()
            body = answer.json()
            states |= {i['ref']: item_state(i) for i in body['items']}
            recheck = max(recheck, body.get('recheck_after_s') or 0)
        pending = [i for i in pending if states[i['ref']] == PROCESSING]
        wait = recheck or DEFAULT_RECHECK_SECONDS
        if not pending or waited + wait > VERIFY_WAIT_SECONDS:
            return states, waited
        pause(wait)
        waited += wait


def upload_base(kit: Kit) -> str:
    """The upload service's creation URL: ``--upload-url``, else ``upload_base_url`` of ``GET {L}/phone/config`` (the
    name ``PhoneConfig`` has)."""
    given = kit.option('upload_url')
    if given:
        return str(given)
    url = kit.http.get('/phone/config').get('upload_base_url')
    if not url:
        raise SetupError('no --upload-url and GET /phone/config serves no upload_base_url')
    return str(url)


def served_limit(kit: Kit) -> int | None:
    given = kit.option('limit_bytes')
    if given:
        return int(given)
    limit = kit.http.get('/phone/config').get('upload_max_bytes')
    return int(limit) if limit else None


def request_headers(
    kit: Kit, device: str, facts: Mapping[str, Any], index: int, *, key: str | None
) -> dict[str, str]:
    """The headers of INTERFACE section 7 item 2; ``OP-Local-Ref`` is a hash, never a local identifier."""
    headers = {
        'OP-Library': kit.project,
        'OP-Device': device,
        'OP-Role': 'original',
        'OP-Sha256': facts['sha256'],
        'OP-Local-Ref': hashlib.sha256(f'{device}/{index}'.encode()).hexdigest(),
    }
    if key:
        headers['Authorization'] = f'Bearer {key}'
    return headers


def plan_sizes(files: int, seed: int) -> list[int]:
    """The sizes of a plan of ``files`` files: one seeded draw, so ``--prepare upload`` and the row make the same plan."""
    return live.size_plan(files, random.Random(seed))


def plan_files(kit: Kit, files: int) -> list[Path]:
    """The upload plan of ``files`` files under ``<work>/upload/files``, smallest first. A plan already made with
    the same sizes is reused (a second run sends the same bytes); one of another size (``--files`` changed) is
    made again."""
    from scripts.bench.library_eval_completeness import Inputs

    tree = sets.WorkTree(kit.work.root)
    sizes = plan_sizes(files, kit.seed)
    manifest = tree.under('upload', sets.MANIFEST_NAME)
    made = json.loads(manifest.read_text())['truth']['sizes'] if manifest.is_file() else None
    if made != sizes:
        data_root = kit.option('data_root')
        if not data_root:
            raise SetupError(
                f'no upload plan of {files} files is made: pass --data-root (the folder of the public sets)'
            )
        pool = Inputs(Path(data_root)).val_pool()
        live.make_upload_plan(tree, pool, sizes, kit.seed)
    return [tree.under('upload', 'files', f'{live.PAD_NAME}_{i:03d}.jpg') for i in range(files)]


def require_within_limit(paths: Sequence[Path], limit: int | None) -> None:
    """Refuse a plan the install cannot take: a file over the served limit is refused by design (413
    ``upload_too_large``), so it would count as a failed upload, not as a resume that went wrong. The gate's
    plan reaches 400 MiB; the install under test must serve at least that (``OP_PHONE_UPLOAD_MAX_BYTES``)."""
    if limit is None or not paths:
        return
    largest = max(p.stat().st_size for p in paths)
    if largest > limit:
        over = sum(1 for p in paths if p.stat().st_size > limit)
        raise SetupError(
            f'{over} of {len(paths)} plan files are over the served upload_max_bytes {limit} (largest {largest}):'
            f' run the install with OP_PHONE_UPLOAD_MAX_BYTES of at least {largest}'
        )


def refused_as_designed(paths: Sequence[Path], outcomes: Sequence[Outcome]) -> set[int]:
    """Plan files the service refused with 413 ``photo_too_large``: a photo above the engine's file limit, which the
    limit it learns from the refusals (no kept file is larger than a refused one) makes a designed refusal, not a
    failure. Any other refusal, and a ``photo_too_large`` for a file smaller than a kept one, stays a failure."""
    sizes = [p.stat().st_size for p in paths]
    refused = {
        i
        for i, o in enumerate(outcomes)
        if o.status == REFUSED_TOO_LARGE and PHOTO_TOO_LARGE in o.body
    }
    kept = [sizes[i] for i, o in enumerate(outcomes) if i not in refused and o.ok]
    largest_kept = max(kept, default=0)
    return {i for i in refused if sizes[i] > largest_kept}


def run_one(
    kit: Kit, path: Path, protocol: str, headers: Mapping[str, str], base: str, client: httpx.Client
) -> Outcome:
    cuts = live.cut_offsets(path.stat().st_size, kit.option('cuts') or CUTS, kit.rng)
    if protocol == 'tus':
        return tus_upload(base, path, headers, cuts)
    return ietf_upload(client, base, path, int(protocol.removeprefix('ietf-')), headers, cuts)


def row_upload(
    kit: Kit, bars: Mapping[str, Bar], transport: httpx.BaseTransport | None = None
) -> list[dict[str, Any]]:
    """Every plan file over its protocol with cuts; verify, duplicates, a second run, and the four refusals."""
    http = kit.http
    try:
        base = upload_base(kit)
        limit = served_limit(kit)
        paths = plan_files(kit, kit.option('files') or FILES)
        require_within_limit(paths, limit)
    except SetupError as exc:
        return [not_measured(bars, 'upload_files_failed', str(exc))]
    versions = tuple(int(v) for v in (kit.option('interop') or INTEROP_VERSIONS))
    protocols = ['tus', *(f'ietf-{v}' for v in versions)]
    key = kit.option('key')
    _, device = new_phone(http)
    before = timeline_total(http)
    facts = [file_facts(p) for p in paths]
    outcomes: list[Outcome] = []
    with httpx.Client(timeout=TIMEOUT_SECONDS, transport=transport) as client:
        _, seconds = timed(
            lambda: outcomes.extend(
                run_one(
                    kit,
                    p,
                    protocols[i % len(protocols)],
                    request_headers(kit, device, facts[i], i, key=key),
                    base,
                    client,
                )
                for i, p in enumerate(paths)
            )
        )
        refusals = refusal_rows(kit, bars, client, base, device, key, limit)
    refused = refused_as_designed(paths, outcomes)
    failed = [
        i
        for i, o in enumerate(outcomes)
        if i not in refused and not (o.ok and o.result in TOLERATED_RESULTS)
    ]
    expected = [i for i in range(len(paths)) if i not in refused]
    items = [
        {'ref': str(i), 'image_id': facts[i]['image_id'], 'sha256': facts[i]['sha256']}
        for i in expected
    ]
    kept, _ = verified(http, device, items)
    left = sum(1 for state in kept.values() if state == PROCESSING)
    answers = sorted(
        o.answer_seconds
        for i, o in enumerate(outcomes)
        if i not in refused
        and o.answer_seconds is not None
        and facts[i]['size'] <= ANSWER_MAX_BYTES
    )
    mismatched = sum(1 for i in expected if kept.get(str(i)) != KEPT)
    stored = timeline_total(http) - before
    again = asked(
        http,
        '/phone/backup/check',
        device,
        [{'ref': i['ref'], 'image_id': i['image_id']} for i in items],
        BATCH_CHECK,
    )
    resent = sum(1 for state in again.values() if state == ABSENT)
    cuts = sum(o.cuts for o in outcomes)
    by_protocol = {p: sum(o.cuts for o in outcomes if o.protocol == p) for p in protocols}
    out = [
        score(
            bars,
            'upload_files_failed',
            len(failed),
            len(expected),
            refused_as_designed=len(refused),
            cuts_made=cuts,
            cuts_by_protocol=by_protocol,
            failed_files=failed[:20],
        ),
        score_value(bars, 'upload_answer_p95_seconds', percentile95(answers), len(answers)),
        score(bars, 'upload_processing_left_after_wait', left, len(expected)),
        score(bars, 'upload_sha256_not_kept', mismatched, len(expected)),
        score(bars, 'upload_duplicates_stored', max(stored - len(expected), 0), len(expected)),
        score(bars, 'upload_second_run_files_sent', resent, len(expected)),
        *refusals,
        creation_log_row(kit, bars, outcomes),
    ]
    if kit.timing:
        total = sum(facts[i]['size'] for i in expected)
        out.append(
            recorded(
                'upload_timing',
                megabytes=total / 1e6,
                seconds=seconds,
                megabytes_per_second=total / 1e6 / max(seconds, 1e-9),
                files=len(expected),
            )
        )
    return out


def percentile95(sorted_values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of an ascending list (0 for an empty one)."""
    if not sorted_values:
        return 0.0
    return sorted_values[max(math.ceil(0.95 * len(sorted_values)) - 1, 0)]


def timeline_total(http: PhoneHttp) -> int:
    """Photos the timeline lists (``TimelineBuckets.total`` is exact)."""
    return int(http.get('/timeline/buckets')['total'])


def creation_log_row(
    kit: Kit, bars: Mapping[str, Bar], outcomes: Sequence[Outcome]
) -> dict[str, Any]:
    """Each IETF creation appears in tusd's log (the 104 stand-in); needs ``--tusd-log`` (saved compose logs)."""
    log_path = kit.option('tusd_log')
    draft = [o for o in outcomes if o.protocol != 'tus' and o.url]
    if not log_path:
        return not_measured(
            bars,
            'upload_draft_creations_logged',
            'needs --tusd-log (docker compose logs phone-upload, saved after the run)',
        )
    text = Path(log_path).read_text()
    missing = sum(1 for o in draft if not creation_logged(text, str(o.url)))
    return score(bars, 'upload_draft_creations_logged', missing, len(draft))


def refusal_rows(
    kit: Kit,
    bars: Mapping[str, Bar],
    client: httpx.Client,
    base: str,
    device: str,
    key: str | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    """A wrong declared digest, a file over the served limit, and a request with no credential."""
    out = [wrong_digest(kit, bars, base, device, key)]
    headers = request_headers(kit, device, {'sha256': '0' * 64}, 0, key=key)
    if limit is None:
        out.append(
            not_measured(
                bars,
                'upload_over_limit_accepted',
                'needs --limit-bytes (or a served limits.upload_max_bytes)',
            )
        )
    else:
        accepted = creation_refused(client, base, headers, limit + 1).is_success
        out.append(score(bars, 'upload_over_limit_accepted', int(accepted), 1))
    if key is None:
        out.append(
            not_measured(
                bars, 'upload_no_credential_accepted', 'needs --key-file (an install with sign-in)'
            )
        )
    else:
        anonymous = {k: v for k, v in headers.items() if k != 'Authorization'}
        out.append(
            score(
                bars,
                'upload_no_credential_accepted',
                int(creation_refused(client, base, anonymous, 1).is_success),
                1,
            )
        )
    return out


def wrong_digest(
    kit: Kit, bars: Mapping[str, Bar], base: str, device: str, key: str | None
) -> dict[str, Any]:
    """A small file whose declared SHA-256 is another file's: refused with ``digest_mismatch``, nothing kept."""
    from scripts.bench.library_eval_completeness import Inputs

    data_root = kit.option('data_root')
    if not data_root:
        return not_measured(bars, 'upload_wrong_digest_accepted', 'needs --data-root')
    tree = sets.WorkTree(kit.work.root)
    photo = Inputs(Path(data_root)).val_pool()[-1]
    path = tree.write(
        live.pad_jpeg(
            live.encode_base(photo, live.MIN_FILE_BYTES), live.MIN_FILE_BYTES, kit.seed + 1
        ),
        'upload',
        'wrong_digest.jpg',
    )
    facts = file_facts(path)
    headers = request_headers(
        kit, device, {'sha256': hashlib.sha256(b'another file').hexdigest()}, 0, key=key
    )
    outcome = tus_upload(base, path, headers, [])
    refused = (not outcome.ok) and 'digest_mismatch' in outcome.body
    left = kit.http.get(f'/photos/by_content/{facts["image_id"]}')['present']
    return score(bars, 'upload_wrong_digest_accepted', int(not refused or bool(left)), 1)


# ------------------------------------------------------------------ trigger_cost


def run_loader(project: str, folder: str, api: str) -> dict[str, Any]:
    """Load a folder into a scratch library with the repo's loader and read its JSON (``elapsed_s``)."""
    argv = [
        sys.executable, str(LOADER), '--api', api, 'run', '--project', project, '--folder', folder, '--create', 'library',
    ]  # fmt: skip
    done = subprocess.run(
        argv, capture_output=True, text=True, timeout=LOADER_TIMEOUT_SECONDS, check=False
    )  # nosec B603  the repo's loader, fixed argv
    if done.returncode != 0:
        raise SetupError(
            f'the loader failed for {project}: {done.stdout[-300:]} {done.stderr[-300:]}'
        )
    return dict(json.loads(done.stdout))


def mark_triggers(command: str, like: str) -> list[tuple[str, str]]:
    """``(table, trigger)`` of every trigger whose function name matches ``like`` (letters, digits, ``_`` and ``%``)."""
    if not SAFE_LIKE.fullmatch(like):
        raise SetupError(f'--trigger-fn-like {like!r} may hold only a-z, 0-9, _ and %')
    rows = psql(
        command,
        "SELECT format('%I.%I', n.nspname, c.relname), t.tgname FROM pg_trigger t "
        'JOIN pg_class c ON c.oid = t.tgrelid JOIN pg_namespace n ON n.oid = c.relnamespace '
        f"JOIN pg_proc p ON p.oid = t.tgfoid WHERE NOT t.tgisinternal AND p.proname LIKE '{like}'",  # nosec B608  checked against SAFE_LIKE
    )
    return [(r[0], r[1]) for r in rows]


def set_triggers(command: str, triggers: Sequence[tuple[str, str]], *, enabled: bool) -> None:
    verb = 'ENABLE' if enabled else 'DISABLE'
    for table, name in triggers:
        psql(
            command, f'ALTER TABLE {table} {verb} TRIGGER "{name}"'
        )  # names come from pg_catalog, quoted


def marks_size(command: str) -> tuple[int, int]:
    """``(total relation bytes, rows)`` of ``phone_sync_marks``."""
    row = psql(
        command,
        "SELECT pg_total_relation_size('phone_sync_marks'), (SELECT count(*) FROM phone_sync_marks)",
    )[0]
    return int(row[0]), int(row[1])


def row_trigger_cost(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The same folder ingested into two scratch libraries, triggers on (first, the colder run) then off."""
    needed = {
        'psql_cmd': '--psql-cmd',
        'trigger_fn_like': '--trigger-fn-like',
        'ingest_folder': '--ingest-folder',
    }
    projects = kit.option('scratch_project') or []
    missing = [flag for name, flag in needed.items() if not kit.option(name)]
    if len(projects) != 2 or missing:
        why = f'needs two --scratch-project and {", ".join(missing) or "nothing else"}'
        return [not_measured(bars, 'trigger_cost_overhead_fraction', why)]
    command, like, folder, api = (
        kit.option('psql_cmd'),
        kit.option('trigger_fn_like'),
        kit.option('ingest_folder'),
        kit.option('api'),
    )
    triggers = mark_triggers(command, like)
    if not triggers:
        return [
            not_measured(
                bars, 'trigger_cost_overhead_fraction', f'no trigger uses a function like {like!r}'
            )
        ]
    size_before, rows_before = marks_size(command)
    with_triggers = run_loader(projects[0], folder, api)
    size_after, rows_after = marks_size(command)
    set_triggers(command, triggers, enabled=False)
    try:
        without = run_loader(projects[1], folder, api)
    finally:
        set_triggers(command, triggers, enabled=True)
    on, off = float(with_triggers['elapsed_s']), float(without['elapsed_s'])
    photos = int(kit.option('photos') or 5_000)
    overhead = (on - off) / off if off > 0 else float('inf')
    per_100k = (size_after - size_before) / max(rows_after - rows_before, 1) * PHOTOS_PER_RECORD
    return [
        score_value(bars, 'trigger_cost_overhead_fraction', overhead, photos),
        recorded(
            'trigger_cost_marks',
            seconds_with=on,
            seconds_without=off,
            marks_added=rows_after - rows_before,
            bytes_per_100k_marks=per_100k,
            triggers=len(triggers),
        ),
    ]
