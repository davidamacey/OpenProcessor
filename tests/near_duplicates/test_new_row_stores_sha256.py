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
