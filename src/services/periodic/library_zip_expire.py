"""``op.periodic.library_zip_expire``: remove the zips of each library that are older than their 72 hours.

The body walks the project's zip folder and its work folder below the store's ``exports`` kind (one list, one
``stat`` per file) and deletes what is older than :data:`~src.domain.export_words.ZIP_KEEP_HOURS` hours. A
zip's status already answers ``expired`` past that time whether or not this tick has run; the tick only frees
the space. Deleting a file twice is harmless.
"""

from __future__ import annotations

import asyncio
import time

from src.config.advisory_locks import LIBRARY_ZIP_EXPIRE
from src.services.library import zip_export
from src.services.periodic.runner import TickProject, TickReport, for_each_project


TASK = 'op.periodic.library_zip_expire'


async def expire_one(project: TickProject) -> None:
    if project.record.kind != 'library':
        return
    await asyncio.to_thread(zip_export.expire_files, project.lock_key, time.time())


async def tick() -> TickReport:
    return await for_each_project(LIBRARY_ZIP_EXPIRE, expire_one, task=TASK)
