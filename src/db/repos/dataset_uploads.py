"""The status writes of ``dataset_uploads`` rows (the dataset archive upload and its extraction job).

Functions take the caller's session inside the caller's project transaction and never commit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text, update

from src.db.models.datasets import DatasetUpload


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def set_status(
    session: AsyncSession, upload_id: uuid.UUID, status: str, **values: Any
) -> None:
    await session.execute(
        update(DatasetUpload).where(DatasetUpload.id == upload_id).values(status=status, **values)
    )


async def mark_received(
    session: AsyncSession, upload_id: uuid.UUID, *, size: int, digest: str, job_id: uuid.UUID
) -> None:
    await session.execute(
        update(DatasetUpload)
        .where(DatasetUpload.id == upload_id)
        .values(size_bytes=size, sha256=digest, status='received', extract_job_id=job_id)
    )


_REFERENCED = text(
    "SELECT left(scan ->> 'source_sha', 16) FROM dataset_imports WHERE scan ? 'source_sha' "
    'UNION '
    'SELECT left(sha256, 16) FROM dataset_uploads WHERE sha256 IS NOT NULL AND ('
    'expires_at > now() OR id IN (SELECT upload_id FROM dataset_imports WHERE upload_id IS NOT NULL))'
)


async def referenced_digests(session: AsyncSession) -> set[str]:
    """The first 16 hex digits of every upload digest an import or an unexpired upload still names."""
    return {row[0] for row in await session.execute(_REFERENCED) if row[0]}
