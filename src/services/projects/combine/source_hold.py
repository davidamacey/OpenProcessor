"""A copy holds the source photos it copies until it commits.

A page is read in one transaction and written in another. A permanent erase in between finds the
copies of a photo only through committed provenance, so the copy would stay. The write transaction
therefore locks the source rows (the erasure waits, and then finds the provenance) and leaves out a
photo that is already gone, with the file placed for it.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from src.clients.photo_path import get_photo_path_client
from src.services.projects.combine import runs


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.services.projects.combine.page_plan import PagePlan
    from src.services.projects.combine.source import SourcePhoto
    from src.services.projects.combine.storage import KeyPlan


async def hold_sources(
    session: AsyncSession, source: ProjectRecord, plan: PagePlan
) -> tuple[PagePlan, tuple[SourcePhoto, ...]]:
    """``plan`` without the photos the source no longer has, and the new photos left out."""
    assert source.id is not None
    keys = [p.photo_key for p in plan.new] + [m.photo.photo_key for m in plan.duplicate]
    if not keys:
        return plan, ()
    present = await runs.hold_source_photos(session, source.id, keys)
    gone = tuple(p for p in plan.new if p.photo_key not in present)
    kept = replace(
        plan,
        new=tuple(p for p in plan.new if p.photo_key in present),
        duplicate=tuple(m for m in plan.duplicate if m.photo.photo_key in present),
    )
    return kept, gone


def _unlink(paths: Sequence[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


async def unplace(
    target: ProjectRecord,
    gone: Sequence[SourcePhoto],
    plans: Sequence[KeyPlan],
    placed: Mapping[str, str],
) -> None:
    """Remove the target's files of the photos of ``gone`` (a shared key was never the target's)."""
    keys = {p.storage_key for p in gone}
    ours = [p for p in plans if p.source_key in keys]
    if copied := [p.dest for p in ours if p.kind == 'copied' and p.dest is not None]:
        await asyncio.to_thread(_unlink, copied)
    if originals := [placed[p.source_key] for p in ours if p.kind == 'kept']:
        assert target.lock_key is not None
        await get_photo_path_client().forget_originals(target.lock_key, originals)


__all__ = ['hold_sources', 'unplace']
