"""The feed's acks: the kinds served, an ack's text both ways, and the device's checkpoints.

An ack is ``"<kind>:<xid>:<key1>:<key2>"`` (chapter 16 INTERFACE section 5 item 3): the position after the
line that carries it, in the order the feed sends (``sync_xid``, ``key1``, ``key2``). The app stores the
rows, then posts the last ack of each kind; the server moves the checkpoint only forward, so a replay
changes nothing (``phone_sync.S5_UPSERT``). A kind the server does not serve is 422
``sync_type_unknown``; a device the library does not hold, or one another principal connected, is 404
``device_not_found``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from src.db.models.phone import (
    CHECKPOINT_SHARED_ALBUM,
    CHECKPOINT_SHARED_ALBUM_MEMBER,
    MARK_ALBUM,
    MARK_ALBUM_MEMBER,
    MARK_PHOTO,
)
from src.db.repos import phone_sync
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.phone import FeedKind, SyncAckRequest, SyncResetRequest

KINDS: Final[dict[str, int]] = {
    'photo.v2': MARK_PHOTO,
    'album.v1': MARK_ALBUM,
    'album_member.v1': MARK_ALBUM_MEMBER,
    'shared_album.v1': CHECKPOINT_SHARED_ALBUM,
    'shared_album_member.v1': CHECKPOINT_SHARED_ALBUM_MEMBER,
}
"""Every feed kind served, with its position in ``phone_sync_checkpoints.kind``: the first three are the
mark kinds they read (``phone_sync_marks.kind``); the shared kinds read marks 2 and 3 of other libraries."""
NAMES: Final[dict[int, str]] = {number: name for name, number in KINDS.items()}
_ACK = re.compile(r'^([a-z_]+\.v[0-9]+):([0-9]+):([0-9]+):([0-9]+)$')
_MAX_BIGINT: Final = 2**63 - 1
_MAX_XID8: Final = 2**64 - 1


@dataclass(frozen=True)
class Ack:
    kind: str
    position: tuple[int, int, int]


class AckError(ValueError):
    """An ack that is not ``<kind>:<xid>:<key1>:<key2>`` with numbers in range."""


def unknown_kind() -> Exception:
    return rejection(422, 'sync_type_unknown', phone_words.REFUSAL_WORDS['sync_type_unknown'])


def device_not_found() -> Exception:
    return rejection(404, 'device_not_found', phone_words.REFUSAL_WORDS['device_not_found'])


def kind_number(kind: str) -> int:
    """The mark kind of a served feed kind.

    Raises:
        RequestRejectedError: 422 ``sync_type_unknown`` for a kind or version not served."""
    found = KINDS.get(kind)
    if found is None:
        raise unknown_kind()
    return found


def format_ack(kind: str, position: tuple[int, int, int]) -> str:
    return f'{kind}:{position[0]}:{position[1]}:{position[2]}'


def parse_ack(value: str) -> Ack:
    """The kind and position of an ack as the feed wrote it.

    Raises:
        AckError: not the feed's shape, or a number out of the range of its column."""
    found = _ACK.match(value)
    if found is None:
        msg = f'ack {value!r} is not <kind>:<xid>:<key1>:<key2>'
        raise AckError(msg)
    xid, key1, key2 = (int(found.group(i)) for i in (2, 3, 4))
    if xid > _MAX_XID8 or key1 > _MAX_BIGINT or key2 > _MAX_BIGINT:
        msg = f'ack {value!r} names a position out of range'
        raise AckError(msg)
    return Ack(found.group(1), (xid, key1, key2))


def latest(acks: Iterable[Ack]) -> dict[str, tuple[int, int, int]]:
    """The furthest position of each kind among ``acks``."""
    out: dict[str, tuple[int, int, int]] = {}
    for ack in acks:
        if ack.kind not in out or ack.position > out[ack.kind]:
            out[ack.kind] = ack.position
    return out


async def device_key(
    session: AsyncSession, project: uuid.UUID, device_id: str, credential: uuid.UUID | None
) -> int:
    """The key of the library's device ``device_id``. ``credential`` is the ``api_keys.id`` of the
    request's principal (``Principal.api_key_id``, chapter 13); a device another credential connected is
    answered as unknown, so a phone never learns of another's.

    Raises:
        RequestRejectedError: 404 ``device_not_found``."""
    found = await phone_sync.device(session, project, device_id)
    if found is None or (credential is not None and found.credential_ref != credential):
        raise device_not_found()
    return found.device_key


async def post_acks(
    project: uuid.UUID, request: SyncAckRequest, credential: uuid.UUID | None
) -> None:
    """``POST {L}/phone/sync/ack``: move each kind's checkpoint forward to its last ack.

    Raises:
        RequestRejectedError: 422 ``sync_type_unknown`` (nothing stored), 404 ``device_not_found``."""
    parsed = []
    for value in request.acks:
        try:
            parsed.append(parse_ack(value))
        except AckError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
    wanted = {kind: (kind_number(kind), position) for kind, position in latest(parsed).items()}
    async with async_session_factory()() as session, project_tx(session, project):
        key = await device_key(session, project, request.device_id, credential)
        for kind, position in sorted(wanted.values()):
            await phone_sync.store_ack(session, project, key, kind, position)


async def drop_acks(
    project: uuid.UUID, request: SyncResetRequest, credential: uuid.UUID | None
) -> None:
    """``DELETE {L}/phone/sync/ack``: the app's own reset of the kinds it names.

    Raises:
        RequestRejectedError: 404 ``device_not_found``."""
    kinds = [kind_number(k) for k in request.kinds]
    async with async_session_factory()() as session, project_tx(session, project):
        key = await device_key(session, project, request.device_id, credential)
        await phone_sync.drop_checkpoints(session, key, kinds)


def kind_names(kinds: Sequence[str]) -> list[FeedKind]:
    """The requested kinds in the order asked, each once.

    Raises:
        RequestRejectedError: 422 ``sync_type_unknown`` for a kind or version not served."""
    for kind in kinds:
        kind_number(kind)
    return cast('list[FeedKind]', list(dict.fromkeys(kinds)))


__all__ = [
    'KINDS',
    'NAMES',
    'Ack',
    'AckError',
    'device_key',
    'device_not_found',
    'drop_acks',
    'format_ack',
    'kind_names',
    'kind_number',
    'latest',
    'parse_ack',
    'post_acks',
    'unknown_kind',
]
