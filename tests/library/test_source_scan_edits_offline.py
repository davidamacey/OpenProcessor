"""The source scan hands the files of each root it read to the edit check, after its own work is written.

Offline: the root's reading and the writes are fakes; what is pinned is which keys go to the check (the present
photos whose file the walk listed, in key order), that an unreachable root is not checked, and that the counts reach
the job's result.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, cast

import pytest

from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.library import source_edits, source_scan
from src.services.library.source_scan import Reading, Root


PREFIX = 'source/photos/'


class _Ctx:
    def cancelled(self) -> bool:
        return False

    async def progress(self, *_: Any, **__: Any) -> None:
        return None


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    asked: list[tuple[str, list[str]]] = []

    def root_of(source: IngestSource) -> Root:
        return Root(source.name, Path('/x'), PREFIX, frozenset())

    async def read_root(*args: Any) -> Reading | None:
        root = args[3]
        if root.name == 'offline':
            return None
        reading = Reading(frozenset({PREFIX + 'b.jpg', PREFIX + 'a.jpg', PREFIX + 'new.jpg'}))
        reading.present_keys = {PREFIX + 'b.jpg', PREFIX + 'a.jpg', PREFIX + 'gone.jpg'}
        return reading

    async def nothing(*_: Any, **__: Any) -> Any:
        return 0

    async def repoint(*_: Any, **__: Any) -> set[str]:
        return set()

    async def queue(ctx: Any, project: Any, source: IngestSource, keys: list[str]) -> Any:
        asked.append((source.name, keys))
        return source_edits.EditTally(edited=2, queued=1, run_started=True)

    monkeypatch.setattr(source_scan, 'root_of', root_of)
    monkeypatch.setattr(source_scan, '_read_root', read_root)
    monkeypatch.setattr(source_scan, '_set_states', nothing)
    monkeypatch.setattr(source_scan, '_repoint', repoint)
    monkeypatch.setattr(source_scan, 'record_scan_findings', nothing)
    monkeypatch.setattr(source_scan, 'queue_edited_files', queue)
    return asked


@pytest.mark.asyncio
async def test_each_root_read_sends_its_listed_present_photos_to_the_edit_check_in_key_order(
    seen: list[tuple[str, list[str]]],
) -> None:
    sources = [
        IngestSource(name=n, backend='folder', source_id=str(uuid.uuid4()), path=f'/{n}')
        for n in ('photos', 'offline')
    ]

    result = await source_scan.scan_sources(
        cast('Any', _Ctx()), cast('Any', None), uuid.UUID(int=1), sources
    )

    assert seen == [('photos', [PREFIX + 'a.jpg', PREFIX + 'b.jpg'])], (
        'a key with no file (gone) and a file with no photo (new) are not edits; an unreachable root is not read'
    )
    assert result.result is not None
    assert result.result['edited'] == 2
    assert result.result['edits_queued'] == 1
    assert result.result['edit_runs'] == 1
