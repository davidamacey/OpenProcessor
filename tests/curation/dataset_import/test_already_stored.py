"""The preview's "already here" count reads the record by content, not by path."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _content_fake import serve_photos_from

from src.services.curation.dataset_import.already_stored import count_already_stored


if TYPE_CHECKING:
    from _record_fake import Record


@pytest.mark.asyncio
async def test_only_files_whose_bytes_a_photo_holds_are_counted(
    record_rows: Record, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    front = serve_photos_from(monkeypatch, tmp_path)
    known = Path(front.put('known.jpg', b'bytes of a stored photo'))
    copy = Path(front.put('elsewhere/copy.jpg', b'bytes of a stored photo'))
    other = Path(front.put('other.jpg', b'bytes nobody stored'))
    record_rows.hold(b'bytes of a stored photo')

    assert await count_already_stored([known]) == 1
    assert await count_already_stored([other]) == 0
    # the same bytes under another path are the same photo
    assert await count_already_stored([known, copy, other]) == 2
    assert await count_already_stored([]) == 0
