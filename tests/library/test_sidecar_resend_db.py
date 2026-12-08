"""A resent photo whose sidecar import never ran, against a real PostgreSQL (pending the wave run).

The group transaction marked the photo (``sidecar_import`` ledger row, ``pending``) and the process died
before the import; the resend finds the mark through ``open_ledger_of_images``, reads the sidecar again
and imports it once.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from _metadata_world import Shot, state, world
from test_sidecar_import_db import (
    FROM_ANOTHER_LIBRARY,
    _edits,
    _import_claims,
    _mark,
    _mark_state,
    _rows,
)

from src.domain.capture_metadata import CaptureMetadata
from src.services.library.metadata import sidecar_import


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def test_a_resend_finishes_a_photo_whose_import_never_ran_and_a_second_resend_does_nothing(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Front:
        asked = 0

        async def capture(self, keys: list[str]) -> list[Any]:
            self.asked += 1
            return [
                CaptureMetadata(exif_status='ok', exported_edits=_edits(FROM_ANOTHER_LIBRARY))
                for _ in keys
            ]

    front = Front()
    monkeypatch.setattr(sidecar_import.photo_path, 'get_photo_path_client', lambda: front)

    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-resend', [Shot()])
        await _mark(
            w, {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        )  # the commit happened, the import did not
        image_id = _rows(pg, 'SELECT image_id FROM photos WHERE photo_key = %s', w.keys[0])[0][0]
        first = await sidecar_import.finish_pending(w.project, [image_id.hex])
        second = await sidecar_import.finish_pending(w.project, [image_id.hex])
        return w, first, second

    w, first, second = asyncio.run(scenario())
    assert (first.imported, second.imported, front.asked) == (1, 0, 1)
    assert _mark_state(pg, w.keys[0]) == [('done',)]
    assert state(pg, w.keys[0])['title'] == 'Sunset'
    assert _import_claims(pg, w.keys[0]) == 2
