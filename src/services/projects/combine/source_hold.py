"""A copy holds the source photos it copies until it commits.

A page is read in one transaction and written in another. A permanent erase in between finds the
copies of a photo only through committed provenance, so the copy would stay. The write transaction
therefore locks the source rows (the erasure waits, and then finds the provenance) and asks the
send's ``keep`` again. A photo that is gone, or that the rules no longer let leave, is not written;
what was already placed for it is removed first, in a transaction that holds only the original's
hash lock, so no upload of the same bytes can lose its file.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from src.clients.photo_path import get_photo_path_client
from src.db.repos.erasure import count_rows_naming_original
from src.db.repos.library_files import stored_at_keys
from src.db.repos.photos import lock_original_hashes
from src.db.session import async_session_factory, project_tx
from src.services.projects.combine import runs
from src.services.projects.combine.storage import original_key, target_key


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.services.projects.combine.page_plan import PagePlan
    from src.services.projects.combine.selection import KeepPhotos
    from src.services.projects.combine.source import SourcePhoto
    from src.services.projects.combine.storage import KeyPlan


async def hold_sources(
    session: AsyncSession, source: ProjectRecord, plan: PagePlan, *, keep: KeepPhotos | None
) -> tuple[PagePlan, tuple[SourcePhoto, ...], int]:
    """``plan`` without the photos the source no longer has or lets leave, the new photos left out,
    and how many photos (new and merged) were left out."""
    assert source.id is not None
    keys = [p.photo_key for p in plan.new] + [m.photo.photo_key for m in plan.duplicate]
    if not keys:
        return plan, (), 0
    present = await runs.hold_source_photos(session, source.id, keys, keep)
    gone = tuple(p for p in plan.new if p.photo_key not in present)
    kept = replace(
        plan,
        new=tuple(p for p in plan.new if p.photo_key in present),
        duplicate=tuple(m for m in plan.duplicate if m.photo.photo_key in present),
    )
    return kept, gone, len(keys) - len(kept.new) - len(kept.duplicate)


def _unlink(paths: Sequence[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


async def _forget_unnamed(
    session: AsyncSession, target: ProjectRecord, originals: Mapping[str, str]
) -> None:
    """Remove the kept originals (key to SHA-256) that no row of the target names. The lock order of
    the erasure's own removal of originals: hash lock, count, remove."""
    if not originals:
        return
    assert target.id is not None
    assert target.lock_key is not None
    hexes = sorted(originals.values())
    await lock_original_hashes(session, target.lock_key, hexes)
    named = await count_rows_naming_original(session, target.id, hexes)
    if unnamed := [key for key, sha in originals.items() if not named.get(sha)]:
        await get_photo_path_client().forget_originals(target.lock_key, unnamed)


async def unplace(
    session: AsyncSession,
    target: ProjectRecord,
    shas: Mapping[str, str],
    plans: Sequence[KeyPlan],
    placed: Mapping[str, str],
) -> None:
    """In the target's transaction, which must hold no other lock of the target: remove the files
    placed for the source keys of ``shas`` (key to SHA-256) that no row of the target names (a
    shared key was never the target's)."""
    assert target.id is not None
    ours = [p for p in plans if p.source_key in shas]
    await _forget_unnamed(
        session,
        target,
        {placed[p.source_key]: shas[p.source_key] for p in ours if p.kind == 'kept'},
    )
    copied = {
        p.target_key: p.dest
        for p in ours
        if p.kind == 'copied' and p.target_key is not None and p.dest is not None
    }
    if copied:
        held = await stored_at_keys(session, target.id, sorted(copied))
        await asyncio.to_thread(_unlink, [d for key, d in copied.items() if key not in held])


async def settle_placed(
    target: ProjectRecord, source_slug: str, photos: Sequence[Sequence[str]]
) -> None:
    """Remove what a job placed for ``photos`` (``[source key, SHA-256]``, as its checkpoint named
    them) and no row of the target names. A job that copies them again places them again."""
    assert target.id is not None
    shas = {named[0]: named[1] for named in photos}
    plans = [target_key(key, source_slug=source_slug, target=target) for key in shas]
    placed = {
        p.source_key: original_key(target, shas[p.source_key]) for p in plans if p.kind == 'kept'
    }
    async with async_session_factory()() as session, project_tx(session, target.id):
        await unplace(session, target, shas, plans, placed)


async def settle_stills(target: ProjectRecord, shas: Sequence[str]) -> None:
    """Remove the originals the ingest of landed stills kept in the target and wrote no row for."""
    assert target.id is not None
    originals = {original_key(target, sha): sha for sha in shas}
    async with async_session_factory()() as session, project_tx(session, target.id):
        await _forget_unnamed(session, target, originals)


__all__ = ['hold_sources', 'settle_placed', 'settle_stills', 'unplace']
