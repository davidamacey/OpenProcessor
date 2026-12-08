"""Every bar of the chapter 11 gate rows, written before anything is scored (lane EK11).

A bar is the kit's ``Bar``: ``upper`` bars count differences (bar 0), ``lower`` bars count successes (bar all of
them). ``min_photos`` is the fewest things a verdict may rest on, so a row that looked at nothing is "too few" and
never a pass. Each row also owns a ``<row>_ran`` bar: a row that could not run is a missed bar, not a silent gap.
Section 5 of ``chapters/11_backup.md`` is the source of every number.
"""

from __future__ import annotations

from typing import Any

from scripts.bench._eval_api import Bar
from scripts.bench._eval_run_ch9 import UnregisteredBarError, score


ROWS = (
    'roundtrip', 'rollback', 'undo', 'crash', 'xid', 'corruption', 'targets', 'bracket', 'bucket', 'apple'
)  # fmt: skip
BAR_ZERO = 1.0  # the bound of a "0 differences" bar: only a rate of exactly 0 passes
MIN_TABLES = 10
MIN_PERSON_GROUPS = 6  # claims, albums, people, exclusions, config documents, training runs
MIN_SUMMARIES = 11  # the folded ``_now`` views: seven of ``sum_compact.SPECS``, four cluster
RESTORE_TRASHED = 20
SWAP_STEP_COUNT = 11
MIN_STEPS_REACHED = 6  # the fewest steps a kill must have landed at for the two step bars to judge
BRACKET_UPLOADS = 20
APPLE_PHOTOS = 300
APPLE_SCORE = 0.99


def zero(name: str, minimum: int) -> Bar:
    """A count of differences that must be 0 over at least ``minimum`` things."""
    return Bar(name, 0.0, BAR_ZERO, 'upper', minimum)


def all_of(name: str, minimum: int) -> Bar:
    """A count of successes that must be every one of at least ``minimum`` things."""
    return Bar(name, 1.0, 0.0, 'lower', minimum)


def ran(row: str) -> Bar:
    return zero(f'{row}_ran', 1)


ROW_BARS: dict[str, tuple[Bar, ...]] = {
    # exact counts of every table equal the manifest (the runtime and compacted tables aside; the two tables the
    # account restore writes are held to what it documents: no sign-in flow left, one audit row added), the folded summary
    # totals equal, the person's tables equal by content hash, every uploaded original equal by SHA-256, the
    # label-and-train walk green, the readable tree equal to the originals
    'roundtrip': (
        zero('roundtrip_table_count_differences', MIN_TABLES),
        zero('roundtrip_account_restore_writes', 1),
        zero('roundtrip_folded_summary_differences', MIN_SUMMARIES),
        zero('roundtrip_person_table_hash_differences', MIN_PERSON_GROUPS),
        zero('roundtrip_original_hash_differences', 1),
        zero('roundtrip_walk_failures', 1),
        zero('roundtrip_readable_tree_differences', 1),
        ran('roundtrip'),
    ),
    # during read_only 0 writes accepted, during offline 0 requests served but the allowed ones; afterwards the
    # counts and folded summary totals equal the restore point, the 20 photos untrashed, the album gone, the
    # training run interrupted
    'rollback': (
        zero('rollback_read_only_writes_accepted', 10),
        zero('rollback_offline_requests_served', 1),
        all_of('rollback_levels_seen', 2),
        zero('rollback_count_differences', MIN_TABLES),
        zero('rollback_folded_summary_differences', MIN_SUMMARIES),
        zero('rollback_photos_still_trashed', RESTORE_TRASHED),
        zero('rollback_album_still_present', 1),
        zero('rollback_training_runs_not_interrupted', 1),
        ran('rollback'),
    ),
    # undo returns to the counts and folded summary totals before the restore exactly; discard leaves no openprocessor_before_* database
    'undo': (
        zero('undo_count_differences', MIN_TABLES),
        zero('undo_folded_summary_differences', MIN_SUMMARIES),
        zero('undo_kept_databases_left_after_discard', 1),
        ran('undo'),
    ),
    # the worker killed once at each of the eleven journal steps; never two databases of the live name, none only
    # between the two renames; maintenance on until the journal closes; exactly one when it has closed. The kill
    # and finish bars are judged on the steps the poll landed at (at least MIN_STEPS_REACHED); the rest are listed
    # with the product test that covers them
    'crash': (
        zero('crash_database_state_violations', SWAP_STEP_COUNT),
        all_of('crash_steps_killed_at_their_step', MIN_STEPS_REACHED),
        all_of('crash_steps_finished', MIN_STEPS_REACHED),
        zero('crash_maintenance_off_with_open_journal', SWAP_STEP_COUNT),
        ran('crash'),
    ),
    # a rule triggered by ingested photos acts on the restored photos within one tick
    'xid': (all_of('xid_rule_acted_within_tick', 1), ran('xid')),
    # a flipped byte in a pack file fails check --read-data; the product's check reads one rotating share per run, so
    # within one rotation a run is "not verified" with verify_mismatch, on a share restic itself finds damaged, and
    # every run before it read a share restic finds clean and passed
    'corruption': (
        all_of('corruption_check_read_data_failed', 1),
        zero('corruption_run_verified_after_flip', 1),
        all_of('corruption_failed_run_code_is_verify_mismatch', 1),
        all_of('corruption_failed_share_is_damaged', 1),
        all_of('corruption_earlier_runs_read_clean_shares', 1),
        zero('corruption_check_failed_after_repair', 1),
        ran('corruption'),
    ),
    # a wrong password, an unmounted target and a full target each refuse with their code; no repository is made
    # on the unmounted one and no snapshot is left on the full one
    'targets': (
        all_of('targets_wrong_password_refused', 1),
        all_of('targets_target_missing_refused', 1),
        all_of('targets_target_full_refused', 1),
        zero('targets_repository_created_on_missing', 1),
        zero('targets_restore_points_added_on_full', 1),
        ran('targets'),
    ),
    # every key of the dump is in file pass A or B; a key erased inside the run is named by the run
    'bracket': (
        zero('bracket_dump_keys_missing_from_files', BRACKET_UPLOADS),
        zero('bracket_erased_keys_not_named', 1),
        ran('bracket'),
    ),
    # with the s3local store: versioning reported, every manifest key found, a key deleted by hand named, and the
    # object put back so the verify passes again (the next run starts from a whole bucket)
    'bucket': (
        all_of('bucket_versioning_reported', 1),
        zero('bucket_manifest_keys_missing', 1),
        zero('bucket_deleted_key_not_named', 1),
        all_of('bucket_key_restored', 1),
        ran('bucket'),
    ),
    # times, albums, favourites and descriptions match the source for at least 0.99; a second run writes nothing
    'apple': (
        Bar('apple_capture_times_match', APPLE_SCORE, 0.97, 'lower', APPLE_PHOTOS),
        Bar('apple_albums_match', APPLE_SCORE, 0.97, 'lower', APPLE_PHOTOS),
        Bar('apple_favourites_match', APPLE_SCORE, 0.97, 'lower', APPLE_PHOTOS),
        Bar('apple_descriptions_match', APPLE_SCORE, 0.97, 'lower', APPLE_PHOTOS),
        Bar('apple_second_run_writes', 0.0, BAR_ZERO, 'upper', APPLE_PHOTOS),
        ran('apple'),
    ),
}


def bars_for(row: str) -> dict[str, Bar]:
    """The registered bars of ``row`` by name; a row with none raises (nothing is scored without a bar)."""
    bars = ROW_BARS.get(row)
    if not bars:
        raise UnregisteredBarError(f'row {row!r} has no registered bar')
    return {b.name: b for b in bars}


def failed_to_run(row: str, reason: str) -> list[dict[str, Any]]:
    """The one verdict of a row that raised: its ``_ran`` bar missed, with the reason."""
    return [score(bars_for(row), f'{row}_ran', 1, 1, reason=reason)]


def row_ran(row: str) -> dict[str, Any]:
    return score(bars_for(row), f'{row}_ran', 0, 1)
