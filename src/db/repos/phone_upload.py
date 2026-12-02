"""What the upload hooks read of the phone tables (chapter 16, lane L-UP): one device by its wire id."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.phone import PhoneDevice


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class UploadDevice:
    """A connected phone as an upload needs it: its key (named in the upload id) and the credential
    (the ``api_keys.id``) it was connected with."""

    device_key: int
    credential_ref: uuid.UUID


async def device_of(
    session: AsyncSession, project_id: uuid.UUID, device_id: uuid.UUID
) -> UploadDevice | None:
    """The device of the library with this wire id, through ``uq_phone_devices_device_id``."""
    row = (
        await session.execute(
            select(PhoneDevice.device_key, PhoneDevice.credential_ref).where(
                PhoneDevice.project_id == project_id, PhoneDevice.device_id == device_id
            )
        )
    ).one_or_none()
    return None if row is None else UploadDevice(row.device_key, row.credential_ref)
