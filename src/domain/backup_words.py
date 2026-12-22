"""The words of the backup page: what every refusal, target state and run says, and the colour each gets.

Chapter 11, ``INTERFACE.md`` sections 6 ("Refusals") and 8. Every sentence a person reads is built here and served;
the frontend names no state to pick a word or a colour. This lane writes the words of the codes it raises
(``target_missing``, ``target_full``, ``wrong_password``, ``repository_locked``, ``dump_failed``,
``source_unreadable``); the lanes that raise the other codes append theirs. Pure: no database, no clock (``now`` is
an argument).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.retention import TRASH_RETENTION_DAYS
from src.domain.backup_policy import QUIESCE_S
from src.domain.export_words import photos_words, size_words
from src.domain.library_day import zone


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

INTERRUPTED: Final = 'This backup did not finish. Nothing was kept from it.'
INTERRUPTED_CODE: Final = 'backup_interrupted'
"""The code of a run that ended with no reason of its own (a restic call failed, the job was cancelled, the worker
stopped): every failed run row carries a code, so none is left to read as "no reason given"."""

ERROR_WORDS: Final[Mapping[str, str]] = {
    INTERRUPTED_CODE: INTERRUPTED,
    'target_missing': (
        'This backup place was not found. If it is a disk, check that it is plugged in and mounted. '
        'Nothing was copied, and no new backup place was made on another disk.'
    ),
    'target_full': (
        'This backup place has too little free space for another backup. Free some space or choose '
        'another place. Nothing was copied.'
    ),
    'wrong_password': (  # nosec B105  a sentence, not a password
        "This backup place did not accept its password. Check the place's password file on the server. "
        'Nothing was copied.'
    ),
    'repository_locked': (
        'Another backup job is using this place right now. It tries again at the next scheduled time.'
    ),
    'dump_failed': (
        'Your library database could not be copied, so this backup was not kept. '
        'Your library and your earlier backups are untouched.'
    ),
    'source_unreadable': (
        'Some of your files could not be read, so this backup was not kept as complete. '
        'Your library and your earlier backups are untouched.'
    ),
    'verify_mismatch': (
        'This copy did not match what was recorded when it was made, so it cannot be trusted. '
        'Back up again.'
    ),
    'not_enough_space': (
        'There is too little free space on this server to restore the copy for checking. '
        'Nothing was changed; free some space and check again.'
    ),
    'jobs_still_running': (
        f'Some work on the server did not stop within {QUIESCE_S // 60} minutes, so the restore was not '
        'done. Your library is as it was. Try again when that work has finished, or pause it first.'
    ),
    'schema_too_new': (
        'This backup was made by a newer version of OpenProcessor, so this version cannot restore it. '
        'Update OpenProcessor first. Nothing was changed.'
    ),
    'restore_running': (
        'A restore is already under way. Wait until it has finished. Nothing was changed.'
    ),
    'kept_database_exists': (
        'Your library from before the last restore is still kept. Undo that restore or free the space it '
        'uses first, then restore again. Nothing was changed.'
    ),
    'backup_queue_paused': (
        'Backups are paused on this server, so a restore cannot start. Resume the backup queue first. '
        'Nothing was changed.'
    ),
    'pooler_in_path': (
        'This server reaches its database through a connection pooler, which would keep using the old '
        'library during the switch. Restore from the command line with the stack stopped. Nothing was changed.'
    ),
}
PRUNE_FAILED: Final = (
    'Old copies could not be cleaned up this time. Your newest backups are untouched; it tries again '
    'after the next backup.'
)
RESTORE_FAILED: Final = 'The restore could not be prepared, so your library was not changed. The copy being made beside it was removed.'
RESTORE_NO_ROOM: Final = (
    'The database disk has too little free space to hold the restored copy beside your library. Free some '
    'space and try again. Nothing was changed.'
)
RESTORE_CONFIRM_WORD: Final = 'restore'
"""The one short word a person types to confirm a restore: the copy is named by the dialog's title, the word only
proves the person meant it, and it is easy to type on a phone."""
RESTORE_CONFIRM_MISMATCH: Final = (
    'The word typed does not match. Type it exactly as shown to confirm.'
)
RESTORE_NO_MANIFEST: Final = (
    'This backup has no record of what it holds, so it cannot be restored safely. Choose another restore '
    'point. Nothing was changed.'
)
RESTORE_FRESH_NOT_EMPTY: Final = (
    'This server already holds a library with photos, so it is not a new install. Restore without --fresh, '
    'which keeps the library of today so the restore can be undone. Nothing was changed.'
)
NOTHING_KEPT: Final = 'No library is kept from before a restore, so there is nothing to undo or free. Nothing was changed.'

TARGET_STATE_TONES: Final[Mapping[str, str]] = {
    'ok': 'ok',
    'never_run': 'neutral',
    'overdue': 'warn',
    'failing': 'bad',
    'target_missing': 'bad',
    'target_full': 'bad',
    'wrong_password': 'bad',  # nosec B105  a colour, not a password
    'not_verified': 'warn',
}
RUN_STATUS_TONES: Final[Mapping[str, str]] = {
    'running': 'neutral',
    'succeeded': 'ok',
    'partial': 'warn',
    'failed': 'bad',
}
RUN_KIND_LABELS: Final[Mapping[str, str]] = {
    'backup': 'Backup',
    'verify': 'Check',
    'prune': 'Clean-up of old copies',
    'restore': 'Restore',
    'restore_undo': 'Undo of a restore',
    'restore_discard': 'Freeing the previous library',
}
PLACE_WORDS: Final[Mapping[str, str]] = {
    'local': 'A folder on this server',
    's3': 'A bucket',
    'rest': 'A backup server',
}
"""Where a target keeps its copies, by its kind: the card says this, the repository string is its tooltip."""
DEFAULT_LOCAL_NAME: Final = 'local'
THIS_SERVER: Final = 'This server'


def target_title(name: str, kind: str) -> str:
    """What a target is called on screen: the default folder on this server reads "This server", a named one keeps its name."""
    return THIS_SERVER if kind == 'local' and name == DEFAULT_LOCAL_NAME else name


STATUS_WORDS: Final[Mapping[str, str]] = {
    'running': 'is running',
    'succeeded': 'finished',
    'partial': 'finished with a note',
    'failed': 'did not finish',
}

BUCKET_ORIGINALS_REFUSAL: Final = (
    'Your photos are kept in a bucket, and a backup place does not copy them out of it. Turn on the '
    "bucket's own versioning and replication to protect them; the Backup page checks that every photo "
    'is still there.'
)
NEVER_RAN: Final = 'Nothing has been backed up to this place yet.'
BACKED_UP: Final = 'Backed up {when}.'
BACKED_UP_CHECKED: Final = 'Backed up {when}. A restore test last passed {checked}.'
FAILING: Final = 'The last backup did not finish. {reason}'
FAILING_NEXT: Final = ' Open the recent backups to see what went wrong, then back up again.'
SEE_RUNS: Final = 'See the recent backups'
"""The label of the button beside a state that went wrong: it opens the list of runs, where each says why it ended."""
COPIES_UNAVAILABLE: Final[Mapping[str, str]] = {
    'never_run': 'Nothing has been backed up here yet, so there is nothing to check or restore.',
    'target_missing': (
        'This backup place was not found, so its copies cannot be checked or restored until it is back.'
    ),
    'wrong_password': (  # nosec B105  a sentence, not a password
        'This backup place did not accept its password, so its copies cannot be checked or restored '
        'until the password file is right.'
    ),
}
"""Why the copies of a place cannot be checked or restored, by the state that says so; any other state has none."""
OVERDUE: Final = 'The last backup was {when}, and the next one is overdue.'
NOT_VERIFIED: Final = (
    'Backed up {when}, but no copy has been checked by restoring it in the last {days} days.'
)
SUCCEEDED: Final = 'Backed up {photos} and what you decided about them.'
SUCCEEDED_BARE: Final = 'Backed up what you decided about your library.'
PARTIAL_NAMED: Final = 'Backed up. {count} removed while the backup ran {is_are} not in this copy ({names}); everything else is.'
NAMED_AT_MOST: Final = 5
PARTIAL: Final = (
    'Backed up. Photos that were removed while the backup ran are not in this copy; the rest is.'
)
PARTIAL_UNCHECKED: Final = (
    'This backup was stopped before it could check for files it could not read. It can be restored, '
    'but a file may be missing from it.'
)

_LEFT_OUT_THUMBS = 'Thumbnails, crops and previews are made again when you look at a photo.'
_LEFT_OUT_SECRETS = (
    'The keys and passwords of this server (database, bucket, calendar and backup) are never copied. '
    'Keep your own copy.'
)
_LEFT_OUT_ACTIVITY = 'The activity log is not copied; it is emptied on every restore.'
_LEFT_OUT_MONITORING = 'The charts and logs of how the server ran are not copied.'
_LEFT_OUT_ORIGINALS = (
    'Your uploaded photos are not copied by this place. Turn on "Photos you uploaded" in its '
    'settings to copy them, or keep another copy of them.'
)
_LEFT_OUT_BUCKET = (
    "Your photos are in a bucket and are not copied out of it. Rely on the bucket's own "
    'versioning and replication; the Backup page checks that every photo is there.'
)
_LEFT_OUT_STATE = (
    'Training runs, dataset copies and workspace uploads are not copied by this place.'
)
_LEFT_OUT_MODELS = 'Your trained models are not copied by this place.'
_LEFT_OUT_INSTALL = "The server's own settings and set-up files are not copied."
_LEFT_OUT_FOLDERS = (
    'Photo folders you read in place are your own files and are not copied unless you name them.'
)


def not_included(
    *,
    originals: bool,
    bucket: bool,
    state_files: bool,
    promoted_models: bool,
    install_files: bool,
    sources: int,
) -> list[str]:
    """The sentences of what a target leaves out and why (served; the run keeps the same list in its manifest)."""
    left = [_LEFT_OUT_THUMBS, _LEFT_OUT_ACTIVITY, _LEFT_OUT_MONITORING, _LEFT_OUT_SECRETS]
    if bucket:
        left.append(_LEFT_OUT_BUCKET)
    elif not originals:
        left.append(_LEFT_OUT_ORIGINALS)
    if not state_files:
        left.append(_LEFT_OUT_STATE)
    if not promoted_models:
        left.append(_LEFT_OUT_MODELS)
    if not install_files:
        left.append(_LEFT_OUT_INSTALL)
    if not sources:
        left.append(_LEFT_OUT_FOLDERS)
    return left


def originals_warning(*, originals: bool, bucket: bool) -> str | None:
    """The sentence a target card shows as a warning: this place does not copy the uploaded photos.

    A bucket store has its own sentence in ``not_included`` (its photos are protected by the bucket), so it
    warns of nothing here.
    """
    return None if originals or bucket else _LEFT_OUT_ORIGINALS


def bucket_versioning_message(state: str, reason: str | None = None) -> str | None:
    """The sentence under a bucket store's versioning state (``enabled`` needs none)."""
    if state == 'off':
        return (
            'This bucket does not keep old versions of your photos, so a photo that is deleted or overwritten '
            'cannot be recovered from the bucket.'
        )
    if state == 'suspended':
        return (
            'Versioning is paused on this bucket: a photo that is deleted or overwritten from now on '
            'cannot be recovered from the bucket.'
        )
    if state == 'unknown':
        return f'The bucket would not say whether it keeps old versions of your photos ({reason or "no answer"}).'
    return None


def ago_words(seconds: float) -> str:
    """``9 minutes ago``, ``1 hour ago``, ``2 days ago`` (``just now`` below a minute)."""
    whole = max(int(seconds), 0)
    for unit, length in (('day', 86400), ('hour', 3600), ('minute', 60)):
        if whole >= length:
            n = whole // length
            return f'{n} {unit} ago' if n == 1 else f'{n} {unit}s ago'
    return 'just now'


_WEEKDAYS: Final = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
_MONTHS: Final = (
    'January',
    'February',
    'March',
    'April',
    'May',
    'June',
    'July',
    'August',
    'September',
    'October',
    'November',
    'December',
)


def moment_words(moment: dt.datetime, zone_name: str | None) -> str:
    """``Monday 30 November 2026, 03:09`` in ``zone_name``: the words a person types to confirm a restore.

    Tables, not ``strftime``: the names must not change with the server's locale.
    """
    local = moment.astimezone(zone(zone_name))
    return (
        f'{_WEEKDAYS[local.weekday()]} {local.day} {_MONTHS[local.month - 1]} {local.year}, '
        f'{local:%H:%M}'
    )


def about(n: int) -> int:
    """``n`` to two significant figures: 123 is 120, 52,310 is 52,000, 99 stays 99."""
    if n < 100:
        return n
    return round(n, 2 - len(str(n)))


def _counted(n: int, one: str, many: str) -> str:
    return f'{n:,} {one if n == 1 else many}'


def lost_sentence(photos: int, decisions: int, *, since: str) -> str:
    """What going back loses, from the signed growth of two counts: only what the library gained since ``since``
    can be lost; fewer photos or decisions than then are not a loss."""
    parts = [
        _counted(about(delta), one, many)
        for delta, one, many in ((photos, 'photo', 'photos'), (decisions, 'decision', 'decisions'))
        if delta > 0
    ]
    if not parts:
        return f'Nothing you added since {since}.'
    return f'About {" and ".join(parts)} you added since {since}.'


RESTORE_WHILE_RUNNING: Final = (
    'Your library can be looked at but not changed while the copy is put back, and for a short time '
    'it is not available at all. Photos you erased since this copy was made come back.'
)


def originals_not_put_back(detail: Mapping[str, object] | None) -> str | None:
    """What a restore could not bring back, from its row's detail (``originals_not_in_copy`` and the storage keys of
    at most the first thousand), or ``None`` when every original is there."""
    count = (detail or {}).get('originals_not_in_copy')
    if not isinstance(count, int) or count <= 0:
        return None
    keys = (detail or {}).get('originals_not_in_copy_keys')
    names = (
        [str(k).rsplit('/', 1)[-1] for k in keys[:NAMED_AT_MOST]] if isinstance(keys, list) else []
    )
    listed = ', '.join(names)
    if names and count > len(names):
        listed += f' and {count - len(names):,} more'
    files = 'original file' if count == 1 else 'original files'
    return (
        f'{count:,} {files} could not be put back, because this copy does not hold '
        f'{"it" if count == 1 else "them"}{f" ({listed})" if listed else ""}. '
        'The library health report lists what is missing.'
    )


def features_not_carried(detail: Mapping[str, object] | None) -> str | None:
    """What a restore of a copy from before the upgrade could not set, from its row's detail
    (``settings.features_not_carried``), or ``None``."""
    settings = (detail or {}).get('settings')
    count = settings.get('features_not_carried') if isinstance(settings, dict) else None
    if not isinstance(count, int) or count <= 0:
        return None
    projects = 'project' if count == 1 else 'projects'
    return (
        f'The features of {count:,} {projects} were not carried over from before the restore: '
        "check them in each project's settings."
    )


def photos_kept_in_trash(detail: Mapping[str, object] | None) -> str | None:
    """What a restore says of the photos erased since its copy (``accounts.photos_in_trash``), or ``None``."""
    accounts = (detail or {}).get('accounts')
    count = accounts.get('photos_in_trash') if isinstance(accounts, dict) else None
    if not isinstance(count, int) or count <= 0:
        return None
    photos = 'photo' if count == 1 else 'photos'
    return (
        f'{count:,} {photos} that had been erased came back, in the Trash, hidden and archived. To keep one, '
        'restore it from the Trash, then unhide and unarchive it. The Trash erases a photo '
        f'{TRASH_RETENTION_DAYS} days after it went in.'
    )


def restore_left_out(detail: Mapping[str, object] | None) -> str | None:
    """Everything a restore's row says did not come over, or ``None``."""
    parts = (originals_not_put_back, features_not_carried, photos_kept_in_trash)
    said = [s for s in (part(detail) for part in parts) if s]
    return ' '.join(said) or None


def point_summary(photos: int | None, models: int) -> str:
    """What a restore point holds, from its manifest."""
    parts = []
    if photos is not None:
        parts.append(photos_words(photos))
    if models:
        parts.append(f'{models} trained model{"" if models == 1 else "s"}')
    return f'{" and ".join(parts)}.' if parts else ''


def state_sentence(
    state: str,
    *,
    last_success_ago: str | None,
    verified_ago: str | None,
    error_code: str | None,
    verify_every_days: int,
) -> str:
    """The served sentence of a target state."""
    when = last_success_ago or ''
    if state == 'never_run':
        return NEVER_RAN
    if state == 'ok':
        if verified_ago:
            return BACKED_UP_CHECKED.format(when=when, checked=verified_ago)
        return BACKED_UP.format(when=when)
    if state in ('target_missing', 'target_full', 'wrong_password'):
        return ERROR_WORDS[state]
    if state == 'failing':
        reason = ERROR_WORDS.get(error_code or '', INTERRUPTED)
        return FAILING.format(reason=reason) + FAILING_NEXT
    if state == 'overdue':
        return OVERDUE.format(when=when)
    return NOT_VERIFIED.format(when=when, days=verify_every_days)


def copies_unavailable(state: str) -> str | None:
    """Why the copies of a place in ``state`` cannot be checked or restored, or ``None`` when they can."""
    return COPIES_UNAVAILABLE.get(state)


def primary_act(state: str) -> str:
    """The act a state asks for first: checking a copy when none was checked lately, the recent backups
    when the last one failed (the served sentence sends the person there), else backing up."""
    if state == 'not_verified':
        return 'check'
    return 'runs' if state == 'failing' else 'run'


def see_runs_label(tone: str) -> str | None:
    """The label of the button that opens the runs beside a state coloured ``bad``; no other state has one."""
    return SEE_RUNS if tone == 'bad' else None


def partial_message(left_out: Sequence[str], error_code: str | None = None) -> str:
    """The sentence of a partial run: the files erased while it ran, by name (at most ``NAMED_AT_MOST``), or that a
    stopped run never checked for them."""
    if error_code == INTERRUPTED_CODE:
        return PARTIAL_UNCHECKED
    if not left_out:
        return PARTIAL
    shown = list(left_out[:NAMED_AT_MOST])
    names = ', '.join(shown)
    if len(left_out) > len(shown):
        names += f' and {len(left_out) - len(shown)} more'
    count = f'{len(left_out)} file' if len(left_out) == 1 else f'{len(left_out)} files'
    return PARTIAL_NAMED.format(
        count=count, is_are='is' if len(left_out) == 1 else 'are', names=names
    )


def run_message(
    kind: str,
    status: str,
    error_code: str | None,
    *,
    photos: int | None = None,
    left_out: Sequence[str] = (),
    not_put_back: str | None = None,
) -> str:
    """The served sentence of a run: its result, or why it failed. ``not_put_back`` is a restore's
    :func:`restore_left_out`."""
    if kind == 'backup':
        if status == 'succeeded':
            return (
                SUCCEEDED_BARE if photos is None else SUCCEEDED.format(photos=photos_words(photos))
            )
        if status == 'partial':
            return partial_message(left_out, error_code)
        if status == 'running':
            return 'Backing up now.'
        return ERROR_WORDS.get(error_code or '', INTERRUPTED)
    label = RUN_KIND_LABELS.get(kind, kind)
    if status == 'failed' and error_code is not None and error_code in ERROR_WORDS:
        return ERROR_WORDS[error_code]
    said = f'{label} {STATUS_WORDS.get(status, status)}.'
    return said if not_put_back is None else f'{said} {not_put_back}'


def kept_sentences(size_bytes: int) -> tuple[str, str, str]:
    """The sentence of the library kept before a restore, and the confirm sentences of undo and free."""
    size = size_words(size_bytes)
    return (
        f'Your library from before the restore is kept, using {size}.',
        'This puts your library back as it was before the restore.',
        f'This frees {size} for good; you cannot undo the restore afterwards.',
    )


# --- the check of a copy (verify) -----------------------------------------------------------------------

NO_RESTORE_POINT: Final = 'There is no backup of this place to check yet.'
CHECK_DAMAGED: Final = (
    'Part of the stored backup is damaged, so it cannot be trusted. Back up again, '
    'and check the disk or place it is kept on.'
)
NO_MANIFEST: Final = (
    'This copy has no record of what it should hold, so it cannot be checked. Back up again.'
)
_ORIGINALS_NOT_COPIED: Final = (
    ' Your photos are not copied by this place, so they were not read back.'
)


def check_passed(subset: str) -> str:
    """The sentence of a repository check that found nothing: ``subset`` is the share read, ``n/t``."""
    return f'Part {subset} of the stored backup was read back and nothing was damaged.'


NOT_RESTORABLE: Final = (
    'This copy could not be restored on a scratch server, so it cannot be trusted. Back up again.'
)
TOO_NEW: Final = 'This copy was made by a newer version of OpenProcessor than this one, so it cannot be checked here.'


def _named(items: Sequence[str]) -> str:
    shown = ', '.join(items[:NAMED_AT_MOST])
    more = len(items) - NAMED_AT_MOST
    return shown if more <= 0 else f'{shown} and {more} more'


def counts_differ(rows: Sequence[tuple[str, int | None, int]]) -> str:
    """The sentence of tables whose restored count is not the recorded one (``(table, found, recorded)``)."""
    parts = [
        f'{table} is missing ({recorded:,} recorded)'
        if found is None
        else f'{table} has {found:,}, {recorded:,} recorded'
        for table, found, recorded in rows[:NAMED_AT_MOST]
    ]
    more = len(rows) - NAMED_AT_MOST
    text = '; '.join(parts) + (f'; and {more} more' if more > 0 else '')
    return (
        'The copy was restored on a scratch server, but its counts are not what was recorded when '
        f'it was made: {text}. Back up again.'
    )


def originals_differ(changed: Sequence[str], missing: Sequence[str]) -> str:
    """The sentence of sampled photos that are damaged or not in the copy, by storage key."""
    parts = []
    if changed:
        parts.append(f'read back differently than they were stored: {_named(changed)}')
    if missing:
        parts.append(f'not in the copy: {_named(missing)}')
    return f'Some of the photos checked are {"; ".join(parts)}. Back up again.'


def verify_passed(
    *, tables: int, sampled: int, matched: int, present_only: bool, copied: bool
) -> str:
    """The sentence of a copy that restored and counted equal; ``present_only`` is a bucket store whose photos
    were found, not read; ``copied`` is whether this place copies photos at all."""
    text = f'This copy was restored on a scratch server and every count matched ({tables} tables).'
    if present_only:
        return f'{text} Every photo in your bucket was found ({matched:,}).'
    if sampled:
        return f'{text} {matched:,} of {sampled:,} photos were read back and matched.'
    return text if copied else text + _ORIGINALS_NOT_COPIED
