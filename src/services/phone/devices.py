"""The phones of a library: what each backed up, when, what failed (chapter 16 INTERFACE section 9).

A device row belongs to the credential that first reported it (``credential_ref``, the id of the person key
the phone connected with). Only that credential may update it; any other answers ``device_not_found`` and
nothing is written. A person's browser session, which holds no key, lists and forgets devices of the
library it may write to (a library has one owner, fact A4) but reports none.

Forgetting ends the phone's key first (so the next request of the phone is a 401), then deletes the rows, their
checkpoints and the uploads the server could not store (the ones it is still processing finish), then audits. A failure in the key service leaves the device in place for a retry; a
retry after a failed delete finds the key ended already and the port treats that as done. A phone that leaves a
library for another one asks to keep its key (``keep_key``): the same deletes and audit, no revoke. Only the
device's own key may ask.

Assumed until chapter 13 joins this line: ``DeviceCaller`` is read from its ``Principal`` (``user_key``,
``api_key_id``); :class:`CredentialPort` is implemented by its key service (``revoke_key``) and audit
(``device_forgotten``); both are wired in one place, ``src/routers/curation/phone.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_devices as repo, phone_uploads as uploads
from src.db.session import project_tx
from src.domain import phone_words as words
from src.domain.list_totals import TOTAL_CAP
from src.schemas.curation.config_common import ErrorCode, error_body
from src.schemas.curation.phone import (
    PASS_STALE_AFTER_S,
    PhoneDevice,
    PhoneDevices,
    PhoneScreenWords,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.phone import DeviceReport

NOT_SEEN_AFTER_DAYS: Final = 2
"""A phone that has not reported for this many whole days is "not seen"."""
FEED_HELD_AFTER_S: Final = 60
"""A transaction open this long makes the feed's sentence appear on the Phones list."""
_SORT_ID: Final = 'phone_devices'


@dataclass(frozen=True)
class DeviceCaller:
    """Who asks: the person, and the key the request carried (``None`` for a browser session)."""

    user_key: int
    api_key_id: uuid.UUID | None


class CredentialPort(Protocol):
    """What this lane needs of chapter 13: end a device's key and write the audit row."""

    async def revoke(self, caller: DeviceCaller, credential: uuid.UUID) -> None:
        """End the key; a key that is ended already is done, not an error."""

    async def audit_forgotten(
        self, caller: DeviceCaller, project: uuid.UUID, device_id: uuid.UUID
    ) -> None: ...


def refusal(status: int, code: ErrorCode) -> RequestRejectedError:
    return RequestRejectedError(status, error_body(code, words.REFUSAL_WORDS[code]))


def not_found() -> RequestRejectedError:
    return refusal(404, 'device_not_found')


def _live_pass(row: repo.DeviceRow, now: dt.datetime) -> tuple[str, int, int, dt.datetime | None]:
    """``(state, in flight, total, started)`` of the phone's pass as served: a ``running`` pass of a phone that
    has not reported for :data:`PASS_STALE_AFTER_S` seconds ended without saying so (the app was closed, the phone
    shut down), so it is served ``idle`` with no uploads in flight."""
    if (
        row.pass_state == 'running'  # nosec B105 - a pass state, not a password
        and (now - row.last_seen_at).total_seconds() > PASS_STALE_AFTER_S
    ):
        return 'idle', 0, 0, None
    return row.pass_state, row.in_flight, row.pass_total, row.pass_started_at


def as_wire(row: repo.DeviceRow, now: dt.datetime, accepted: uploads.DeviceUploads) -> PhoneDevice:
    """A device in served words: ``not seen`` beats ``failing`` beats ``waiting`` beats ``processing`` beats
    ``backed up``. ``accepted`` is what the server holds of the phone's uploads (counted by the server, so it lags the
    phone's own report by at most one batch of the job that finishes them)."""
    pass_state, in_flight, pass_total, pass_started = _live_pass(row, now)
    days = (now - row.last_seen_at).days
    if days >= NOT_SEEN_AFTER_DAYS:
        state: words.DeviceState = 'not_seen'
        label = words.not_seen_words(days)
    elif row.failed > 0 or row.last_error or accepted.not_stored > 0:
        state, label = 'failing', words.DEVICE_STATE_WORDS['failing']
    elif row.waiting > 0:
        state, label = 'waiting', words.DEVICE_STATE_WORDS['waiting']
    elif accepted.processing > 0:
        state, label = 'processing', words.DEVICE_STATE_WORDS['processing']
    else:
        state, label = 'backed_up', words.DEVICE_STATE_WORDS['backed_up']
    return PhoneDevice(
        device_id=str(row.device_id),
        name=row.name,
        platform=row.platform,
        os_version=row.os_version,
        app_version=row.app_version,
        created_at=row.created_at.isoformat(),
        last_seen_at=row.last_seen_at.isoformat(),
        last_backup_at=None if row.last_backup_at is None else row.last_backup_at.isoformat(),
        backed_up=row.backed_up,
        waiting=row.waiting,
        failed=row.failed,
        processing=accepted.processing,
        processing_note=accepted.processing_note,
        not_stored=accepted.not_stored,
        not_stored_note=accepted.not_stored_note,
        last_error=row.last_error,
        settings=dict(row.settings),
        state=state,
        state_label=label,
        pass_state=pass_state,
        in_flight=in_flight,
        pass_total=pass_total,
        pass_started_at=None if pass_started is None else pass_started.isoformat(),
    )


def _instant(value: str | None, field: str = 'last_backup_at') -> dt.datetime | None:
    if value is None:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value)
    except ValueError as exc:
        raise RequestRejectedError(422, f'{field} is not an ISO date-time') from exc
    if parsed.tzinfo is None:
        raise RequestRejectedError(422, f'{field} needs a time zone')
    return parsed


async def report_device(
    session: AsyncSession,
    project: uuid.UUID,
    device_id: str,
    caller: DeviceCaller,
    report: DeviceReport,
    *,
    now: dt.datetime,
) -> PhoneDevice:
    """Register the device or update the row of this credential's device.

    Raises:
        RequestRejectedError: 401 ``credential_refused`` for a caller with no key, 404
            ``device_not_found`` for a device another credential owns, 422 for a bad time.
    """
    if caller.api_key_id is None:
        raise refusal(401, 'credential_refused')
    last_backup = _instant(report.last_backup_at)
    pass_started = _instant(report.pass_started_at, 'pass_started_at')
    async with project_tx(session, project):
        row = await repo.upsert_device(
            session,
            project,
            uuid.UUID(device_id),
            caller.api_key_id,
            name=report.name,
            platform=report.platform,
            os_version=report.os_version,
            app_version=report.app_version,
            last_backup_at=last_backup,
            backed_up=report.backed_up,
            waiting=report.waiting,
            failed=report.failed,
            last_error=report.last_error,
            settings=report.settings,
            in_flight=report.in_flight,
            pass_total=report.pass_total,
            pass_state=report.pass_state,
            pass_started_at=pass_started,
        )
        accepted = (
            {}
            if row is None
            else await uploads.device_summaries(session, project, [row.device_key])
        )
    if row is None:
        raise not_found()
    return as_wire(row, now, accepted.get(row.device_key, uploads.DeviceUploads()))


async def forget_device(
    session: AsyncSession,
    project: uuid.UUID,
    device_id: str,
    caller: DeviceCaller,
    port: CredentialPort,
    *,
    keep_key: bool = False,
    now: dt.datetime,
) -> PhoneDevice:
    """End the device's key (unless ``keep_key``), delete its rows and checkpoints, audit; answers what was
    forgotten.

    A phone may forget itself with its own key; a browser session may forget any device of the library;
    another phone's key may not (404, nothing revoked). ``keep_key`` is the phone's own request: a browser
    session or another key asking for it gets the same 404 and nothing is deleted.
    """
    wanted = uuid.UUID(device_id)
    async with project_tx(session, project):
        row = await repo.device_by_id(session, project, wanted)
        accepted = (
            {}
            if row is None
            else await uploads.device_summaries(session, project, [row.device_key])
        )
    if row is None or caller.api_key_id not in (None, row.credential_ref):
        raise not_found()
    if keep_key and caller.api_key_id != row.credential_ref:
        raise not_found()
    if not keep_key:
        await port.revoke(caller, row.credential_ref)
    async with project_tx(session, project):
        await uploads.delete_failed_of_device(session, project, row.device_key)
        await repo.delete_device(session, project, wanted)
    await port.audit_forgotten(caller, project, wanted)
    return as_wire(row, now, accepted.get(row.device_key, uploads.DeviceUploads()))


def _after(cursor: str | None) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    try:
        seen, key = values
        return dt.datetime.fromisoformat(seen), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one the phones list served'
        raise CursorError(msg) from exc


async def list_devices(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    cursor: str | None,
    limit: int,
    now: dt.datetime,
) -> PhoneDevices:
    """The phones of the library, most recently seen first, with how long the feed has been held back.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    async with project_tx(session, project):
        rows = await repo.device_page(session, project, after=after, limit=limit + 1)
        counted = await repo.device_count(session, project, TOTAL_CAP + 1)
        lag = await repo.feed_lag_seconds(session)
        page = rows[:limit]
        accepted = await uploads.device_summaries(session, project, [r.device_key for r in page])
    return PhoneDevices(
        devices=[
            as_wire(r, now, accepted.get(r.device_key, uploads.DeviceUploads())) for r in page
        ],
        words=PhoneScreenWords(
            forget_body=words.FORGET_BODY,
            connect_help=words.CONNECT_HELP,
            connect_copy_help=words.CONNECT_COPY_HELP,
        ),
        feed_lag_s=lag,
        feed_sentence=words.feed_held_words(lag) if lag >= FEED_HELD_AFTER_S else None,
        next_cursor=(
            encode_cursor(
                _SORT_ID,
                [page[-1].last_seen_at.isoformat(timespec='microseconds'), page[-1].device_key],
            )
            if len(rows) > limit
            else None
        ),
        total=min(counted, TOTAL_CAP),
        total_capped=counted > TOTAL_CAP,
        total_unknown=False,
    )
