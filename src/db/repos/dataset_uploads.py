"""The status writes of ``dataset_uploads`` rows (the dataset archive upload and its extraction job).

Functions take the caller's session inside the caller's project transaction and never commit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import update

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
