"""Accounts across a restore (chapter 13, lane L-BR; ``INTERFACE.md`` sections 4 and 14).

Restoring yesterday's library must not bring back yesterday's passwords, keys or shares. Three moments:

- **Prepare** (:func:`copy_live_security_state`, called by ``LiveDeps.seed`` in the restore database's own
  transaction, after the targets copy): the live database's security state is written over the restored copy.
  The restore database is already migrated to head (``dump_restore.restore_into``), so a dump from before
  chapter 13 holds the migration's owner row and its memberships by now, and the live state lands on that row.
- **Undo** (the same function, called by ``finish``'s seed): the library that is current is written over the one
  kept from before the restore.
- **After the swap** (:func:`end_sessions`, called by ``post_restore.settle``): every session ends (reason
  ``restore``), every job key is revoked, and one ``session_revoked`` audit row says how many.

What the live database wins, and how people are matched:

- A person is matched by public ``id``. The install owner is also matched to the backup's owner when the two ids
  differ (the migration made each owner row on its own machine). A matched person keeps the backup's ``user_key``
  (their memberships and everything the library names), and takes the live password, PIN, provider subject, state,
  role, quota, sign-in email, ``require_passkey`` and the dates of disabling and deleting.
- A fresh install (finding B5): a live owner that was never used (the migration's seed: ``pending``, no credential
  of any kind) is replaced by the backup's owner, who signs in with the restored password and passkeys. The people
  the backup holds are then kept as they are. Otherwise a person only the backup holds is disabled.
- A person only the live database holds is added, with no membership (a new key from the identity; the keys of every
  table are first raised past the highest key, so no new row reuses one a claim or a membership names).
- Passkeys: the live set of a person replaces the backup's. Person and service keys: a key revoked live is revoked;
  a key made since is added (when its library exists after the restore: a library-limited key is never widened);
  a service key the live database lacks is revoked. Job keys are not carried. Sign-in flows and phone
  connect codes are emptied.
- Audit rows: a live row whose ``id`` the backup lacks is appended with a new ``event_key`` and its own ``at``.

Sharing, source folders, model shares and calendar secrets follow the same rule (``restore_shares``), and the live
sign-in rules of the server settings replace the copy's. Neither happens on a fresh install, which has decided
nothing yet.

A person's key the live database does not hold is revoked, and what a share that stays live shows is narrowed to
what it shows now (``restore_visibility``). Of a person's library rows only those are read or written.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import backup_accounts as repo, server_settings as settings_repo
from src.services.backup import restore_shares, restore_visibility


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.orm import Session

LIVE_WINS: Final = (
    'email',
    'role',
    'state',
    'password_hash',
    'password_changed_at',
    'pin_hash',
    'oidc_issuer',
    'oidc_subject',
    'quota_bytes',
    'require_passkey',
    'last_sign_in_at',
    'disabled_at',
    'delete_after',
    'deleted_at',
)
"""The columns of ``users`` the live row writes onto the backup's (the card's list, with the sign-in email, which a
tombstone must clear, and ``require_passkey``, which goes with the passkeys)."""
AUDIT_MARGIN: Final = dt.timedelta(days=1)
"""Live audit rows are read from this long before the backup's newest row: an event's ``at`` is its transaction's
start, so one that committed after the dump can be older than the newest row the dump holds."""
FROM_BACKUP_WORDS: Final = 'accounts taken from the backup'
KEPT_LIVE_WORDS: Final = 'accounts kept as they are now: passwords, keys, passkeys, people, sharing, sign-in rules and audit rows'


@dataclass(frozen=True)
class PeoplePlan:
    """What to do about people (:func:`plan_people`)."""

    key_map: dict[int, int]
    """Live ``user_key`` to the backup's, for every person the backup holds."""
    updates: list[dict[str, Any]]
    inserts: list[dict[str, Any]]
    """Rows of people only the live database holds (no ``user_key``)."""
    insert_live_keys: dict[uuid.UUID, int]
    """Public id to live key, for the rows in ``inserts``."""
    wins: list[int]
    """Live keys of the people whose live passkeys replace the backup's (the updated ones and the added ones)."""
    disable: list[int]
    """Backup keys of people only the backup holds."""
    from_backup: bool


@dataclass(frozen=True)
class KeysPlan:
    inserts: list[dict[str, Any]] = field(default_factory=list)
    revocations: list[dict[str, Any]] = field(default_factory=list)
    dropped: int = 0


@dataclass
class AccountsCarried:
    """What the step did, kept in the restore's own row (``detail.accounts``)."""

    from_backup: bool = False
    people_kept_live: int = 0
    people_added: int = 0
    people_disabled: int = 0
    passkeys: int = 0
    keys_added: int = 0
    keys_revoked: int = 0
    keys_dropped: int = 0
    service_keys_revoked: int = 0
    audit_rows: int = 0
    photos_in_trash: int = 0
    """The photos erased since the copy was taken, which came back into the trash."""
    shares: restore_shares.SharesCarried = field(default_factory=restore_shares.SharesCarried)

    def as_detail(self) -> dict[str, Any]:
        return {
            'summary': FROM_BACKUP_WORDS if self.from_backup else KEPT_LIVE_WORDS,
            'from_backup': self.from_backup,
            'people_kept_live': self.people_kept_live,
            'people_added': self.people_added,
            'people_disabled': self.people_disabled,
            'passkeys': self.passkeys,
            'keys_added': self.keys_added,
            'keys_revoked': self.keys_revoked,
            'keys_dropped': self.keys_dropped,
            'service_keys_revoked': self.service_keys_revoked,
            'audit_rows': self.audit_rows,
            'shares_ended': self.shares.ended,
            'members_removed': self.shares.members_removed,
            'photos_in_trash': self.photos_in_trash,
            'shares_since_the_dump': self.shares.since_the_dump,
        }


# --- the rules, with no database ----------------------------------------------------------------------------


def plan_people(
    live: Sequence[Mapping[str, Any]],
    restored: Sequence[Mapping[str, Any]],
    *,
    owner_used: bool,
) -> PeoplePlan:
    """Match the live people to the backup's and say what each side's row becomes."""
    by_id = {r['id']: r for r in restored}
    backup_owner = next((r for r in restored if r['is_owner']), None)
    from_backup = not owner_used and any(p['is_owner'] for p in live)
    key_map: dict[int, int] = {}
    updates: list[dict[str, Any]] = []
    inserts: list[dict[str, Any]] = []
    insert_live_keys: dict[uuid.UUID, int] = {}
    wins: list[int] = []
    for person in live:
        match = by_id.get(person['id'])
        if match is None and person['is_owner']:
            match = backup_owner
        if match is None:
            inserts.append(
                {k: v for k, v in person.items() if k not in ('user_key', 'created_by_user_key')}
            )
            insert_live_keys[person['id']] = person['user_key']
            wins.append(person['user_key'])
            continue
        key_map[person['user_key']] = match['user_key']
        if person['is_owner'] and not owner_used:
            continue
        updates.append(
            {'b_key': match['user_key'], 'id': person['id'], **{c: person[c] for c in LIVE_WINS}}
        )
        wins.append(person['user_key'])
    matched = set(key_map.values())
    disable = (
        []
        if from_backup
        else [r['user_key'] for r in restored if r['user_key'] not in matched and not r['is_owner']]
    )
    return PeoplePlan(key_map, updates, inserts, insert_live_keys, wins, disable, from_backup)


def plan_keys(
    live: Sequence[Mapping[str, Any]],
    known: Mapping[uuid.UUID, dt.datetime | None],
    key_map: Mapping[int, int],
    projects: set[uuid.UUID],
) -> KeysPlan:
    """Revoke what live revoked; add what live made, unless it cannot exist after the restore.

    A key limited to a library the backup lacks is not added: with no limit it would reach every library of its
    person. A key of a person who is not in ``key_map`` is not added either.
    """
    inserts: list[dict[str, Any]] = []
    revocations: list[dict[str, Any]] = []
    dropped = 0
    for key in live:
        if key['id'] in known:
            if key['revoked_at'] is not None and known[key['id']] is None:
                revocations.append({'b_id': key['id'], 'at': key['revoked_at']})
            continue
        owner = key['user_key']
        if (owner is not None and owner not in key_map) or (
            key['project_id'] is not None and key['project_id'] not in projects
        ):
            dropped += 1
            continue
        row = {c: v for c, v in key.items() if c != 'key_key'}
        row['user_key'] = None if owner is None else key_map[owner]
        inserts.append(row)
    return KeysPlan(inserts, revocations, dropped)


def audit_rows_to_append(
    page: Sequence[Mapping[str, Any]], present: set[uuid.UUID], key_map: Mapping[int, int]
) -> list[dict[str, Any]]:
    """The live audit rows the backup lacks, their people named by the backup's keys."""
    rows = []
    for event in page:
        if event['id'] in present:
            continue
        row = {c: v for c, v in event.items() if c != 'event_key'}
        for column in ('actor_user_key', 'subject_user_key'):
            row[column] = key_map.get(event[column]) if event[column] is not None else None
        rows.append(row)
    return rows


# --- prepare ------------------------------------------------------------------------------------------------


def _carry_keys(
    live: Session, restored: Session, key_map: Mapping[int, int], out: AccountsCarried
) -> None:
    service_ids: list[uuid.UUID] = []
    for page in repo.keys_made_for_people_and_services(live):
        service_ids += [k['id'] for k in page if k['kind'] == 'service']
        known = repo.keys_present(restored, [k['id'] for k in page])
        wanted = [k['project_id'] for k in page if k['project_id'] is not None]
        plan = plan_keys(page, known, key_map, repo.projects_present(restored, wanted))
        repo.insert_keys(restored, plan.inserts)
        repo.revoke_keys(restored, plan.revocations)
        out.keys_added += len(plan.inserts)
        out.keys_revoked += len(plan.revocations)
        out.keys_dropped += plan.dropped
    out.service_keys_revoked = repo.revoke_services_not_in(restored, service_ids)


def _revoke_keys_live_lacks(live: Session, restored: Session) -> int:
    """A person's key the database being replaced does not hold was deleted there, or never carried into it: it
    ends, so no restore and no undo brings it back."""
    ended = 0
    now = dt.datetime.now(dt.UTC)
    for page in repo.keys_made_for_people_and_services(restored):
        ids = [k['id'] for k in page if k['kind'] == 'person' and k['revoked_at'] is None]
        held = repo.keys_present(live, ids)
        gone = [{'b_id': key, 'at': now} for key in ids if key not in held]
        repo.revoke_keys(restored, gone)
        ended += len(gone)
    return ended


def _carry_audit(live: Session, restored: Session, key_map: Mapping[int, int]) -> int:
    newest = repo.newest_audit_at(restored)
    lower = None if newest is None else newest - AUDIT_MARGIN
    after: tuple[dt.datetime, int] | None = None
    carried = 0
    while True:
        page = repo.audit_page(live, lower=lower, after=after)
        if not page:
            return carried
        present = repo.audit_ids_present(restored, [e['id'] for e in page])
        rows = audit_rows_to_append(page, present, key_map)
        repo.append_audit(restored, rows)
        carried += len(rows)
        after = (page[-1]['at'], page[-1]['event_key'])


def _carry_people(live: Session, restored: Session, out: AccountsCarried) -> dict[int, int]:
    people = repo.people(live)
    plan = plan_people(
        people, repo.restored_people(restored), owner_used=repo.live_owner_used(live)
    )
    repo.update_people(restored, plan.updates)
    made = repo.insert_people(restored, plan.inserts)
    key_map = dict(plan.key_map)
    key_map.update({live_key: made[pid] for pid, live_key in plan.insert_live_keys.items()})
    added = set(plan.insert_live_keys.values())
    repo.set_created_by(
        restored,
        [
            {'b_key': key_map[p['user_key']], 'by': key_map[p['created_by_user_key']]}
            for p in people
            if p['user_key'] in added and p['created_by_user_key'] in key_map
        ],
    )
    out.from_backup = plan.from_backup
    out.people_kept_live = len(plan.updates)
    out.people_added = len(made)
    out.people_disabled = repo.disable_people(restored, plan.disable)
    passkeys = repo.passkeys_of(live, plan.wins)
    repo.replace_passkeys(
        restored,
        [key_map[k] for k in plan.wins],
        [
            {
                **{c: v for c, v in p.items() if c != 'passkey_key'},
                'user_key': key_map[p['user_key']],
            }
            for p in passkeys
        ],
    )
    out.passkeys = len(passkeys)
    return key_map


def _carry_sign_in(live: Session, restored: Session) -> None:
    """The sign-in rules the library has now replace the copy's. The other sections are the copy's own, or the
    upgrade's imported ones (``restore_settings``)."""
    current = settings_repo.read_sync(live)
    held = settings_repo.read_sync(restored)
    value = {} if held is None else held.value
    # no row on a used install: it runs on the defaults
    sign_in = {} if current is None else current.value.get('sign_in', {})
    if value.get('sign_in', {}) == sign_in:
        return
    revision = settings_repo.NO_ROW if held is None else held.revision
    settings_repo.write_sync(
        restored, {**value, 'sign_in': sign_in}, expected_revision=revision, by='restore'
    )


def copy_live_security_state(
    live: Session,
    restored: Session,
    *,
    since_the_dump: Mapping[str, Sequence[Any]] | None = None,
) -> AccountsCarried:
    """Write the live database's security state over the restored copy (``live`` read only, ``restored`` in its
    own transaction, which the caller commits). ``since_the_dump``: an undo passes the record its restore made
    (``restore_shares``)."""
    out = AccountsCarried()
    repo.advance_sequences(restored)
    key_map = _carry_people(live, restored, out)
    _carry_keys(live, restored, key_map, out)
    if not out.from_backup:
        out.keys_revoked += _revoke_keys_live_lacks(live, restored)
        out.shares = restore_shares.carry_shares(live, restored, key_map, since_the_dump)
        shown = restore_visibility.carry_visibility(live, restored, key_map, since_the_dump)
        out.shares.since_the_dump.update(shown.record)
        out.photos_in_trash = shown.kept_in_trash
        _carry_sign_in(live, restored)
    repo.clear_auth_flows(restored)
    repo.clear_connect_codes(restored)
    out.audit_rows = _carry_audit(live, restored, key_map)
    return out


# --- after the swap -----------------------------------------------------------------------------------------


def end_sessions(session: Session, run_id: uuid.UUID) -> int:
    """Every session of the restored database ends (everyone signs in again), every job key is revoked, and one
    audit row records the count. A second run finds none left and writes nothing more."""
    count = repo.revoke_all_sessions(session)
    repo.revoke_job_keys(session)
    if count:
        repo.append_restore_audit(session, run_id, count)
    return count
