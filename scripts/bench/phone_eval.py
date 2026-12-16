#!/usr/bin/env python3
"""Chapter 16 and 17 evaluation kit: a scripted phone against a live install (lanes EK16 and EK17).

    # the rows of the gate (chapter file section 5), one library per run
    .venv/bin/python scripts/bench/phone_eval.py --project <slug> --work <dir> \\
        --row feed|exclusion|upload|trigger_cost|compare|restore|connect|hdr|hints|shared|all [--timing] \\
        [--key-file <file>]

    # once: the public files the simulator's backup and the upload row use (each with a manifest)
    .venv/bin/python scripts/bench/phone_eval.py --prepare live|upload --work <dir> --data-root <public sets>

    # once: the public HDR samples (pinned by SHA-256, fetched into <work>/hdr_set, never committed)
    .venv/bin/python scripts/bench/phone_eval.py --prepare hdr --work <dir>

    # every registered bar, then stop
    .venv/bin/python scripts/bench/phone_eval.py --bars

The scripted phone registers a device, reads the feed into its own SQLite store (acks after each stored page), uploads
files over tus 1.0 (``tuspy``) and over the IETF resumable-upload draft's interop versions 3 to 6 (``httpx``), cuts
streams and uploads at random points, and compares what it holds with the server's own list routes. Every bar is in
``ROW_BARS`` below, written before anything is scored; a row with none raises. Public data only (the chapter 9 kit's
COCO photos, ``--data-root``). Every write is inside ``--work``.

Rows that need something the run cannot make are ``not_measured`` with the one thing they wait for (exit code 8):
``feed`` the floor case needs ``--prune-cmd`` and ``--psql-cmd`` (see ``--help``); ``upload`` needs ``--data-root``, the served upload URL (or
``--upload-url``), a served ``upload_max_bytes`` no smaller than the plan's largest file (400 MiB for the full plan:
``OP_PHONE_UPLOAD_MAX_BYTES``) and, for the draft's creations, ``--tusd-log``; ``trigger_cost`` needs two ``--scratch-project``,
``--psql-cmd``, ``--trigger-fn-like`` and ``--ingest-folder``; ``compare`` needs ``--assets`` (the list
the simulator's or, with ``--platform android``, the Android app's backup script exports) and ``--device``; ``restore`` needs chapter 11's kit (``--compose-project``,
``--restore-target``); ``connect`` and ``shared`` need ``--email``, ``--origin`` and the password in the environment variable named
by ``--password-env`` (never on the command line; for ``shared`` the owner, an admin, of an install with chapters 13 and 15); ``hdr`` needs ``--prepare hdr`` first, ``--data-root`` (the 200
SDR photos) and the served upload URL; ``hints`` needs a library with photos that have server text and labels and the memories
of chapter 8 (``--drafts`` says what the install runs).

Exit codes: 0 all pass, 1 a bar missed, 3 too few to judge, 8 a precondition that waits for something.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_hdr_set as hdr_set,
    _phone_rows_android as android_rows,
    _phone_rows_device as device_rows,
    _phone_rows_hdr as hdr_rows,
    _phone_rows_hints as hints_rows,
    _phone_rows_shared as shared_rows,
    _phone_rows_sync as sync_rows,
    _phone_rows_upload as upload_rows,
)
from scripts.bench._eval_api import EXIT_PRECONDITION, Bar, exit_code, refuse
from scripts.bench._phone_api import PhoneHttp
from scripts.bench._phone_kit import BarTable, Kit, SetupError


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

ROWS = (
    'feed',
    'exclusion',
    'upload',
    'trigger_cost',
    'compare',
    'restore',
    'connect',
    'hdr',
    'hints',
    'shared',
)
PUBLIC_SET_STORED_MIN: Final = 1_950
"""Photos the store comparison needs: the public set has 2,000 files and a library stores a few fewer (one file of
the w20 gate library did not become a photo), so a bar of 2,000 read too_few on a clean pass."""

# Bars of the gate rows (chapter file section 5). "0" bars are counts that must be zero (rate 0, any bound);
# "1 of 1" bars are single events (a refusal, a reset) that must happen.
ROW_BARS: dict[str, tuple[Bar, ...]] = {
    # the store equals the server's phone view; 25 random cuts lose and repeat nothing; a double ack changes
    # nothing; an ahead and a pruned checkpoint reset once; an unknown type version is refused
    'feed': (
        Bar('feed_store_differences', 0.0, 1.0, 'upper', PUBLIC_SET_STORED_MIN),
        Bar('feed_cut_runs_losing_rows', 0.0, 1.0, 'upper', 25),
        Bar('feed_cut_runs_repeating_after_ack', 0.0, 1.0, 'upper', 25),
        Bar('feed_double_ack_changes', 0.0, 1.0, 'upper', 3),
        Bar('feed_ahead_checkpoint_reset_once', 1.0, 0.0, 'lower', 1),
        Bar('feed_pruned_checkpoint_reset_once', 1.0, 0.0, 'lower', 1),
        Bar('feed_unknown_type_refused', 1.0, 0.0, 'lower', 1),
    ),
    # after a person hide rule, 5 more photos of the person, 10 hidden and 10 trashed: every one arrives as a
    # delete line, the phone holds none, every media route answers 410 photo_withheld; deleting the rule brings
    # back what only the rule held and changes no other photo
    'exclusion': (
        Bar('exclusion_held_after_rule', 0.0, 1.0, 'upper', 25),
        Bar('exclusion_delete_lines_missing', 0.0, 1.0, 'upper', 25),
        Bar('exclusion_view_differences', 0.0, 1.0, 'upper', 1),
        Bar('exclusion_media_not_withheld', 0.0, 1.0, 'upper', 75),
        Bar('exclusion_not_returned', 0.0, 1.0, 'upper', 5),
        Bar('exclusion_others_changed', 0.0, 1.0, 'upper', 100),
        Bar('exclusion_stayed_out', 0.0, 1.0, 'upper', 20),
    ),
    # 200 files (10 KB to 400 MB), each cut at 10 random offsets and resumed, over tus 1.0 and each interop
    # version: every stored original equals its source, none stored twice, a second plan sends nothing; a wrong
    # digest, a file over the limit and a request with no credential are refused and store nothing
    'upload': (
        Bar('upload_files_failed', 0.0, 1.0, 'upper', 200),
        # the answer of the last request, p95 over files up to 20 MB, in seconds; files still `processing` when
        # the wait for `kept` ended
        Bar('upload_answer_p95_seconds', 1.0, 1.0, 'upper', 50),
        Bar('upload_processing_left_after_wait', 0.0, 1.0, 'upper', 200),
        Bar('upload_sha256_not_kept', 0.0, 1.0, 'upper', 200),
        Bar('upload_duplicates_stored', 0.0, 1.0, 'upper', 200),
        Bar('upload_second_run_files_sent', 0.0, 1.0, 'upper', 200),
        Bar('upload_wrong_digest_accepted', 0.0, 1.0, 'upper', 1),
        Bar('upload_over_limit_accepted', 0.0, 1.0, 'upper', 1),
        Bar('upload_no_credential_accepted', 0.0, 1.0, 'upper', 1),
        Bar('upload_draft_creations_logged', 0.0, 1.0, 'upper', 1),
    ),
    # a 5,000-photo ingest takes under 5 percent more time with the mark triggers (the value is a fraction)
    'trigger_cost': (Bar('trigger_cost_overhead_fraction', 0.05, 0.05, 'upper', 5_000),),
    # the server holds every exported original once, members are their role's bytes, favourites and albums equal
    'compare': (
        Bar('compare_originals_not_kept', 0.0, 1.0, 'upper', 2_000),
        Bar('compare_extra_photos_held', 0.0, 1.0, 'upper', 2_000),
        Bar('compare_members_wrong', 0.0, 1.0, 'upper', 40),
        Bar('compare_favourites_differ', 0.0, 1.0, 'upper', 2_000),
        Bar('compare_album_memberships_differ', 0.0, 1.0, 'upper', 1),
        # --platform android (the list gate_backup.sh of the Android app exports): motion photos read as motion,
        # edits stacked with their originals, the periodic work and the user-initiated job each ran, the run was
        # killed 3 times with the upload service paused 60 s, and a second run uploaded 0 bytes
        Bar('compare_android_motion_not_live', 0.0, 1.0, 'upper', 20),
        Bar('compare_android_edits_not_stacked', 0.0, 1.0, 'upper', 20),
        Bar('compare_android_jobs_not_run', 0.0, 1.0, 'upper', 2),
        Bar('compare_android_run_too_gentle', 0.0, 1.0, 'upper', 2),
        Bar('compare_android_second_run_bytes', 0.0, 1.0, 'upper', 1),
    ),
    # a restore (same cluster, then fresh cluster) resets every phone once; the re-sync equals the restored view;
    # the next stream is not a reset
    'restore': (
        Bar('restore_reset_once', 1.0, 0.0, 'lower', 1),
        Bar('restore_resync_differences', 0.0, 1.0, 'upper', 1),
        Bar('restore_next_stream_not_reset', 1.0, 0.0, 'lower', 1),
    ),
    # the scripted phone makes one key through the browser flow; a wrong verifier, a used code and an expired code
    # each get the same one 401; a revoked key is refused by the feed, a media route and the upload hook
    'connect': (
        Bar('connect_key_made_once', 1.0, 0.0, 'lower', 1),
        Bar('connect_key_works', 1.0, 0.0, 'lower', 1),
        Bar('connect_refusals_not_one_401', 0.0, 1.0, 'upper', 2),
        Bar('connect_revoked_key_accepted', 0.0, 1.0, 'upper', 3),
    ),
    # chapter 17: every public HDR sample reads as its expected kind and none of the 203 SDR files reads as HDR; the
    # info and the feed agree; the served word is the same for every file of a kind
    'hdr': (
        Bar('hdr_misses', 0.0, 1.0, 'upper', hdr_set.HDR_COUNT),
        Bar('hdr_false', 0.0, 1.0, 'upper', hdr_rows.SDR_PHOTOS + hdr_set.CONTROL_COUNT),
        Bar('hdr_unread', 0.0, 1.0, 'upper', hdr_rows.SDR_PHOTOS + len(hdr_set.SAMPLES)),
        Bar('hdr_feed_differs', 0.0, 1.0, 'upper', hdr_rows.SDR_PHOTOS + len(hdr_set.SAMPLES)),
        Bar('hdr_label_missing', 0.0, 1.0, 'upper', hdr_rows.SDR_PHOTOS + len(hdr_set.SAMPLES)),
    ),
    # chapter 17: 100 photos with server text and labels receive phone hints of the four kinds: every server value is
    # unchanged, the hints are served beside them, a hint of a photo outside the view is dropped and counted, and a
    # search never finds a photo by a hint; a draft stays a suggestion until "Use this title", a stale one is refused,
    # undo brings the template title back, dismiss changes nothing; with drafts off nothing is stored
    'hints': (
        Bar('hints_server_values_changed', 0.0, 1.0, 'upper', hints_rows.HINT_PHOTOS),
        Bar('hints_not_served_beside', 0.0, 1.0, 'upper', hints_rows.HINT_PHOTOS),
        Bar('hints_not_stored', 0.0, 1.0, 'upper', hints_rows.HINT_PHOTOS * len(hints_rows.KINDS)),
        Bar('hints_outside_view_not_dropped', 0.0, 1.0, 'upper', hints_rows.OUTSIDE_PHOTOS),
        Bar('hints_found_by_search', 0.0, 1.0, 'upper', hints_rows.HINT_PHOTOS),
        Bar('drafts_title_changed_before_use', 0.0, 1.0, 'upper', 1),
        Bar('drafts_stale_stored', 0.0, 1.0, 'upper', 1),
        Bar('drafts_use_not_applied', 0.0, 1.0, 'upper', 1),
        Bar('drafts_undo_not_restoring', 0.0, 1.0, 'upper', 1),
        Bar('drafts_dismiss_changed_title', 0.0, 1.0, 'upper', 1),
        Bar('drafts_off_stored', 0.0, 1.0, 'upper', 1),
    ),
    # chapter 17: an album shared with a second person (details strip, no download) reaches that person's phone
    # read-only with the choice's fields only; nothing the owner hides, blocks, archives or trashes is held; the
    # download is refused and, when allowed, stripped; each of the five withdrawals removes the share at the next sync;
    # a key limited to one library is refused
    'shared': (
        Bar('shared_album_wrong', 0.0, 1.0, 'upper', 1),
        Bar(
            'shared_withheld_served',
            0.0,
            1.0,
            'upper',
            shared_rows.EACH_WITHHELD * len(shared_rows.WITHHELD_KINDS),
        ),
        Bar('shared_visible_missing', 0.0, 1.0, 'upper', shared_rows.PLAIN),
        Bar('shared_strip_fields_served', 0.0, 1.0, 'upper', shared_rows.PLAIN),
        Bar('shared_download_not_stripped', 0.0, 1.0, 'upper', 1),
        Bar('shared_download_not_refused', 0.0, 1.0, 'upper', shared_rows.PLAIN),
        Bar('shared_pictures_unavailable', 0.0, 1.0, 'upper', shared_rows.PLAIN),
        Bar('shared_limited_key_accepted', 0.0, 1.0, 'upper', 1),
        Bar('shared_withdrawal_missed', 0.0, 1.0, 'upper', len(shared_rows.WITHDRAWALS)),
    ),
}


def compare_row(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """``compare`` for the simulator (default) or, with ``--platform android``, for the Android backup."""
    if kit.option('platform') == 'android':
        return android_rows.row_compare_android(kit, bars)
    return device_rows.row_compare(kit, bars)


ROW_FUNCS: dict[str, Callable[[Kit, Mapping[str, Bar]], list[dict[str, Any]]]] = {
    'feed': sync_rows.row_feed,
    'exclusion': sync_rows.row_exclusion,
    'upload': upload_rows.row_upload,
    'trigger_cost': upload_rows.row_trigger_cost,
    'compare': compare_row,
    'restore': device_rows.row_restore,
    'connect': device_rows.row_connect,
    'hdr': hdr_rows.row_hdr,
    'hints': hints_rows.row_hints,
    'shared': shared_rows.row_shared,
}
DEFAULT_API = 'http://localhost:4603'
DEFAULT_TIMEOUT = 600.0
DEFAULT_REPORT = Path('artifacts_local/reports/ch16_gate')
ROW_ERRORS = (httpx.HTTPError, SetupError, KeyError, ValueError, RuntimeError)


BARS = BarTable(ROW_BARS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='The bars, written before anything is scored:\n' + '\n'.join(BARS.lines()),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        '--prepare',
        choices=['live', 'upload', 'hdr'],
        help='make (or, for hdr, fetch) the public files in --work and stop',
    )
    parser.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    parser.add_argument('--project', help='the library slug')
    parser.add_argument(
        '--work', type=Path, help='the run folder: the plan files, never anything outside'
    )
    parser.add_argument('--row', action='append', choices=[*ROWS, 'all'], default=None)
    parser.add_argument('--api', default=DEFAULT_API)
    parser.add_argument(
        '--key-file', type=Path, help='a file holding the device key (an install with sign-in)'
    )
    parser.add_argument('--seed', type=int, default=sets.DEFAULT_SEED)
    parser.add_argument(
        '--timing', action='store_true', help='also record the throughput measurements'
    )
    parser.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument('--report-dir', type=Path, help=f'default {DEFAULT_REPORT}/<date>')
    feed = parser.add_argument_group('feed')
    feed.add_argument(
        '--page-lines', type=int, help='lines the phone stores before it posts an ack (default 500)'
    )
    feed.add_argument(
        '--prune-cmd',
        help='runs the daily prune (op.periodic.phone_sync_prune) for the floor case; with --psql-cmd the'
        " kit first ages its own phones' checkpoints past the retention, which the prune needs to move the floor",
    )
    upload = parser.add_argument_group('upload')
    upload.add_argument('--data-root', type=Path, help='the folder that holds the public sets')
    upload.add_argument(
        '--upload-url', help='the upload service creation URL (default: GET {L}/phone/config)'
    )
    upload.add_argument(
        '--limit-bytes', type=int, help='the served upload limit (default: GET {L}/phone/config)'
    )
    upload.add_argument(
        '--files',
        type=int,
        help='files in the upload plan, and SDR photos of the hdr row (default 200; fewer is a quick run)',
    )
    upload.add_argument('--cuts', type=int, help='cut offsets per file (default 10)')
    upload.add_argument(
        '--interop',
        type=int,
        action='append',
        choices=[3, 4, 5, 6],
        help='draft interop versions (default all)',
    )
    upload.add_argument('--tusd-log', type=Path, help="tusd's saved log, for the draft creations")
    cost = parser.add_argument_group('trigger_cost')
    cost.add_argument('--scratch-project', action='append', help='two scratch libraries (repeat)')
    cost.add_argument(
        '--psql-cmd', help='a psql command line that reaches the database, without -c'
    )
    cost.add_argument(
        '--trigger-fn-like',
        help='SQL LIKE of the mark trigger functions (letters, digits, _ and %%)',
    )
    cost.add_argument('--ingest-folder', help='a folder of public photos as the API sees it')
    cost.add_argument('--photos', type=int, help='photos in that folder (default 5,000)')
    compare = parser.add_argument_group('compare')
    compare.add_argument(
        '--assets', type=Path, help="the asset list the simulator's backup script exports"
    )
    compare.add_argument('--device', help='the simulator or emulator device id')
    compare.add_argument(
        '--platform',
        choices=('ios', 'android'),
        default='ios',
        help='whose backup the asset list is (android: no member roles; motion, edits, jobs and the run facts)',
    )
    compare.add_argument(
        '--baseline-photos', type=int, help='photos in the library before the backup'
    )
    restore = parser.add_argument_group("restore (chapter 11's kit)")
    restore.add_argument('--compose-project')
    restore.add_argument('--restore-target', dest='restore_targets', action='append', default=[])
    restore.add_argument('--targets-file', type=Path)
    restore.add_argument('--claim', action='store_true')
    connect = parser.add_argument_group('connect')
    connect.add_argument('--email')
    connect.add_argument('--origin', help='an allowed origin of the install (chapter 13 CSRF rule)')
    connect.add_argument('--password-env', default=device_rows.LOGIN_ENV_DEFAULT)
    connect.add_argument(
        '--skip-expiry',
        action='store_true',
        help='leave out the five-minute wait of the expired code',
    )
    hints = parser.add_argument_group('hints')
    hints.add_argument(
        '--drafts',
        choices=hints_rows.DRAFT_MODES,
        default='on',
        help="the install's server setting Phones, title drafts: on (judge the draft flow), off (nothing may be stored), skip",
    )
    hdr = parser.add_argument_group('hdr')
    hdr.add_argument(
        '--hdr-dir', type=Path, help='the folder of the pinned HDR samples (default <work>/hdr_set)'
    )
    return parser


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Make the 20 Live and 20 edited photos (``live``) or the upload plan (``upload``) from the public pool."""
    from scripts.bench import _phone_live as live
    from scripts.bench.library_eval_completeness import Inputs, cut_clip

    tree = sets.WorkTree(args.work)
    if args.prepare == 'hdr':
        folder = args.hdr_dir or tree.under('hdr_set')
        fetched = hdr_set.fetch_samples(folder)
        return {'set': 'hdr', 'files': len(hdr_set.SAMPLES), 'fetched': len(fetched)}
    inputs = Inputs(args.data_root)
    pool = inputs.val_pool()
    if args.prepare == 'upload':
        manifest = live.make_upload_plan(
            tree,
            pool,
            upload_rows.plan_sizes(args.files or upload_rows.FILES, args.seed),
            args.seed,
        )
    else:
        with sets.ExifToolSession() as exif:
            manifest = live.make_live_and_edited(
                tree, pool, cut_clip(inputs, tree), exif, args.seed
            )
    return {'set': manifest['set'], 'files': len(manifest['files'])}


def read_key(path: Path | None) -> str | None:
    return path.read_text().strip() if path else None


def run_rows(kit: Kit, chosen: Sequence[str]) -> list[dict[str, Any]]:
    """Each row in order; a row that raises a run error is one failed ``<row>_ran`` verdict, not a crash."""
    verdicts: list[dict[str, Any]] = []
    for name in chosen:
        try:
            verdicts += [{**v, 'row': name} for v in ROW_FUNCS[name](kit, BARS.named(name))]
        except ROW_ERRORS as exc:
            verdicts.append(
                {
                    'row': name,
                    'bar': f'{name}_ran',
                    'verdict': 'fail',
                    'reason': f'{type(exc).__name__}: {exc}',
                }
            )
    return verdicts


def table_line(v: dict[str, Any]) -> str:
    if v['verdict'] in ('recorded', 'not_measured') or 'rate' not in v:
        detail = v.get('reason') or json.dumps(
            v.get('measured') or {k: v[k] for k in ('value', 'limit', 'n') if k in v},
            sort_keys=True,
        )
        return f'{v["row"]:<12} {v["bar"]}: {v["verdict"]} {detail}'
    rate = 'n/a' if v['rate'] is None else f'{v["rate"]:.4f}'
    return f'{v["row"]:<12} {v["bar"]}: {v["verdict"]} (k {v["k"]}, n {v["n"]}, rate {rate})'


def write_report(directory: Path, verdicts: list[dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'rows.jsonl').write_text(
        ''.join(json.dumps(v, sort_keys=True, default=str) + '\n' for v in verdicts)
    )
    (directory / 'table.txt').write_text('\n'.join(table_line(v) for v in verdicts) + '\n')


def verdict_code(verdicts: list[dict[str, Any]]) -> int:
    code = exit_code(verdicts)
    if code == 0 and any(v['verdict'] == 'not_measured' for v in verdicts):
        return EXIT_PRECONDITION
    return code


def main(argv: Sequence[str] | None = None, http: PhoneHttp | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bars:
        print(json.dumps(BARS.as_json()))
        return 0
    if args.prepare:
        if not (args.work and (args.data_root or args.prepare == 'hdr')):
            parser.error('--prepare needs --work, and --data-root except for hdr')
        print(json.dumps(prepare(args)))
        return 0
    if not (args.project and args.work and args.row):
        parser.error('scoring needs --project, --work and --row')
    chosen = [r for r in ROWS if 'all' in args.row or r in args.row]
    key = read_key(args.key_file)
    options = {**vars(args), 'key': key}
    phone = http or PhoneHttp(args.api, args.project, key)
    if args.work.exists() and not args.work.is_dir():
        refuse(f'--work {args.work} is not a folder')
    args.work.mkdir(parents=True, exist_ok=True)
    kit = Kit(
        phone, args.project, sets.WorkTree(args.work), args.seed, options, args.timeout, args.timing
    )
    print(json.dumps(BARS.as_json()))
    verdicts = run_rows(kit, chosen)
    stamp = datetime.now(UTC).strftime('%Y-%m-%d')
    write_report(args.report_dir or DEFAULT_REPORT / stamp, verdicts)
    for v in verdicts:
        print(table_line(v))
    return verdict_code(verdicts)


if __name__ == '__main__':
    raise SystemExit(main())
