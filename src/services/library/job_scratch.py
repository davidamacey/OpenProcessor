"""The scratch folder a media or render job owns while its store is a bucket.

A bucket has no paths, so a tool (ffmpeg) that reads an original or a crop reads a copy that
``RootedStore.fetch`` downloaded into the scratch root (``OP_STORAGE_SCRATCH_ROOT``,
``src/clients/storage/scratch.py``). The folder is made for one job and removed when the job ends,
whether it finished, failed or was cancelled.
"""

from __future__ import annotations

import asyncio
import errno
import shutil
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import ObjectStoreError
from src.clients.storage.scratch import remove_inside
from src.config.storage import scratch_root, store_is_bucket
from src.domain.storage_keys import STORE_ROOT, parse_key


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

#: A fetched original needs this many times its size free: the copy and ffmpeg's working files.
ROOM_FACTOR: Final = 1.2
#: What a bucket store raises when it cannot be reached or refuses a transfer: the classified object
#: errors, botocore's client and connection errors, and boto3's failed managed upload. A job that meets
#: one ends with the closed reason ``store_unavailable``.
STORE_ERRORS: Final = (ObjectStoreError, ClientError, BotoCoreError, Boto3Error)


def in_bucket(key: str) -> bool:
    """Whether ``key`` is an object of a bucket store, which has no file path: a ``store/...`` key while
    ``OP_STORAGE_URL`` is ``s3://...``. A ``source/...`` file is always a folder's.

    Raises:
        ValueError: ``key`` is not a storage key.
    """
    return store_is_bucket() and parse_key(key).root == STORE_ROOT


@asynccontextmanager
async def scratch_folder(kind: str) -> AsyncIterator[Path]:
    """A new empty folder ``<scratch root>/<kind>/<random>``, removed on exit (success, failure, cancel).

    Raises:
        EnvError: ``OP_STORAGE_SCRATCH_ROOT`` is not set (a bucket store needs it).
    """
    folder = scratch_root() / kind / uuid.uuid4().hex
    await asyncio.to_thread(folder.mkdir, parents=True)
    try:
        yield folder
    finally:
        await asyncio.to_thread(remove_inside, folder)


def require_room(folder: Path, size_bytes: int) -> None:
    """Refuse a fetch the volume of ``folder`` cannot hold.

    Raises:
        OSError: ``ENOSPC``, with fewer than :data:`ROOM_FACTOR` times ``size_bytes`` free; a media job
            stores it as ``out_of_space``.
    """
    free = shutil.disk_usage(folder).free
    if free < size_bytes * ROOM_FACTOR:
        msg = f'{free} bytes free in the scratch folder, {int(size_bytes * ROOM_FACTOR)} needed'
        raise OSError(errno.ENOSPC, msg)
