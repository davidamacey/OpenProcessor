"""A file whose ``imohash`` no row has is stored with the SHA-256 the front computed for it, so a
later file with the same ``imohash`` never makes the front hash a stored file under the lock."""

from __future__ import annotations

import pytest

from src.domain.content_ref import ContentRef
from src.services.near_duplicates import content_key


@pytest.mark.asyncio
async def test_a_new_content_carries_its_sha256_into_its_row() -> None:
    content = ContentRef.of_bytes(b'x' * 4096)
    # no row shares the imohash, so the verdict reads neither the session nor the front
    verdict = await content_key._verdict(None, [], content)  # type: ignore[arg-type]
    assert verdict == content_key.Verdict(None, content.imohash, content.sha256)


@pytest.mark.asyncio
async def test_a_legacy_row_whose_path_names_no_root_cannot_be_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real ``file_key`` refuses a path no configured root holds: the row is left empty and the
    front is not asked about it."""
    from src.clients import photo_path
    from src.db.repos import image_contents as repo

    def no_front() -> object:
        pytest.fail('the front was asked about a file with no key')

    monkeypatch.setattr(photo_path, 'get_photo_path_client', no_front)
    row = repo.ContentRow(1, 'a' * 32, '/nowhere/at/all.jpg', 10, None)
    await content_key._fill_sha256(None, [row])  # type: ignore[arg-type]
    assert row.content_sha256 is None
    assert content_key._file_keys([row]) == []
