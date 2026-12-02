"""A person's uploaded bytes against their quota (chapter 13 section 11, statement A16).

Usage is the sum of the ``uploaded_originals`` counter over the projects the person owns: the originals
the store holds. A folder read in place costs no space and is never counted or refused. ``quota_bytes``
``None`` is no limit.

Three questions, one rule each:

* what is used and what is left, for the account screen, the upload dialog and the administrator
  (:func:`usage`);
* what the front may read of one body (:func:`project_bytes_left`, the answer of ``upload_check``);
* whether a batch may be kept: :func:`precheck_project` refuses the whole batch early (413, nothing kept) and
  :func:`admit`, called in the transaction that inserts the photo rows, is the guarantee: it locks the person's
  quota and admits photo by photo, so twenty uploads at once never pass the quota.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.db.repos import account_usage, project_members
from src.domain.export_words import size_words
from src.services.accounts import AccountRefusalError
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


def left_of(quota_bytes: int | None, used_bytes: int) -> int | None:
    """Bytes still free; ``None`` without a limit; never negative (a quota lowered below the usage leaves 0)."""
    return None if quota_bytes is None else max(quota_bytes - used_bytes, 0)


def fits(quota_bytes: int | None, used_bytes: int, incoming_bytes: int) -> bool:
    """Whether ``incoming_bytes`` more stay within the quota: exactly at the quota passes, one byte over does not."""
    return quota_bytes is None or used_bytes + incoming_bytes <= quota_bytes


def usage_sentence(used_bytes: int, quota_bytes: int | None) -> str:
    """``4.2 GB of 50 GB used``; ``4.2 GB used, no limit`` without a quota."""
    if quota_bytes is None:
        return f'{size_words(used_bytes)} used, no limit'
    return f'{size_words(used_bytes)} of {size_words(quota_bytes)} used'


@dataclass(frozen=True, slots=True)
class Usage:
    """What a person has used and what they may use."""

    used_bytes: int
    quota_bytes: int | None

    @property
    def bytes_left(self) -> int | None:
        return left_of(self.quota_bytes, self.used_bytes)

    @property
    def fraction(self) -> float | None:
        """Used over the quota; a zero quota is full (1.0) and no quota is ``None``."""
        if self.quota_bytes is None:
            return None
        return 1.0 if self.quota_bytes == 0 else self.used_bytes / self.quota_bytes

    @property
    def sentence(self) -> str:
        return usage_sentence(self.used_bytes, self.quota_bytes)


async def _used(session: AsyncSession, user_key: int) -> int:
    """A16: the counter of every project the person owns (A4 by ``ix_project_members_user``, then the
    counter's primary key)."""
    owned = await project_members.owned_project_ids(session, user_key)
    if not owned:
        return 0
    return sum((await account_usage.uploaded_bytes(session, list(owned))).values())


async def _usage_in(session: AsyncSession, user_key: int) -> Usage:
    limit = await account_usage.limit_of(session, user_key)
    if limit is None:
        raise AccountRefusalError(403, 'user_not_active')
    return Usage(await _used(session, user_key), limit.quota_bytes)


async def usage(user_key: int) -> Usage:
    """The person's usage and quota. ``user_key`` comes from the principal, never from a request."""
    async with credential_tx('quota usage') as session:
        return await _usage_in(session, user_key)


async def project_bytes_left(project_id: uuid.UUID) -> int | None:
    """What the front may still read for an upload to the project: its owner's bytes left (the quota
    belongs to the owner, A16). A project nobody owns takes nothing."""
    async with credential_tx('quota upload check') as session:
        owner = await project_members.owner_key_of(session, project_id)
        if owner is None:
            return 0
        return (await _usage_in(session, owner)).bytes_left


async def precheck_project(project_id: uuid.UUID, incoming_bytes: int) -> None:
    """The fast path before a batch is kept: 413 ``quota_exceeded`` when the owner's usage plus the batch passes
    the quota, with nothing locked. It spares the keep and the engine a batch that cannot stay; it is not the
    guarantee, :func:`admit` is (the usage moves after this transaction ends)."""
    async with credential_tx('quota precheck') as session:
        owner = await project_members.owner_key_of(session, project_id)
        if owner is None:
            raise AccountRefusalError(413, 'quota_exceeded')
        limit = await account_usage.limit_of(session, owner)
        if limit is None or limit.quota_bytes is None:
            return
        if not fits(limit.quota_bytes, await _used(session, owner), incoming_bytes):
            raise AccountRefusalError(413, 'quota_exceeded')


async def _limit_of(session: AsyncSession, owner: int) -> int | Literal['gone'] | None:
    """The owner's quota. Inside a project transaction the row policy of ``users`` shows a person only to
    themselves, so a service key or another system actor reads nothing there: then the owner is read in a short
    deployment session of the system, the way the early check reads. A person nobody can read is ``'gone'``."""
    seen = await account_usage.limit_of(session, owner)
    if seen is None:
        async with credential_tx('quota limit') as other:
            seen = await account_usage.limit_of(other, owner)
    return 'gone' if seen is None else seen.quota_bytes


async def admit(session: AsyncSession, project_id: uuid.UUID, sizes: Sequence[int]) -> list[bool]:
    """Inside the transaction that inserts the photo rows of a project (its counter moves in the same
    transaction): which of ``sizes`` stay within the owner's quota, each judged on the usage plus what the
    admitted ones before it add.

    A person with a quota is locked by an advisory lock of the transaction (``ACCOUNT_QUOTA``) before the usage is
    read, so two transactions of one owner never both pass the same bytes, whoever acts: the lock needs no row
    the actor cannot see. A person with no limit is not locked. In a project transaction only this project's
    counter is visible, so the owner's other projects are read in a short second session; an owner of one
    project opens none. A project nobody owns, or an owner nobody can read, admits nothing."""
    owner = await project_members.owner_key_of(session, project_id)
    if owner is None:
        return [False] * len(sizes)
    limit = await _limit_of(session, owner)
    if limit == 'gone':
        return [False] * len(sizes)
    if limit is None:
        return [True] * len(sizes)
    await account_usage.lock_quota(session, owner)
    here = (await account_usage.uploaded_bytes(session, [project_id])).get(project_id, 0)
    elsewhere = (await project_members.owned_project_ids(session, owner)) - {project_id}
    used = here
    if elsewhere:
        async with credential_tx('quota other projects') as other:
            used += sum((await account_usage.uploaded_bytes(other, list(elsewhere))).values())
    admitted: list[bool] = []
    for size in sizes:
        fit = fits(limit, used, size)
        admitted.append(fit)
        used += size if fit else 0
    return admitted
