"""The library registry and the config store a share test stands in for (the guard binds a library by the
registry's record of its slug; the test's libraries are in the database, not in a running registry)."""

from __future__ import annotations

from typing import Any


class Registry:
    stale = False

    async def lookup(self, slug: str) -> Any:
        from src.services.projects.records import record_from_row
        from src.services.projects.store import find_row

        row = await find_row(slug)
        return None if row is None else record_from_row(row)


class ConfigStore:
    async def ensure_fresh(self) -> None:
        return None
