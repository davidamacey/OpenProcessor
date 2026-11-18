"""An import confirms a copy it stored earlier by the SHA-256 it recorded then: ``imohash`` only
picks the candidate, and no stored file is read to decide."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from src.domain.content_ref import ContentRef, imohash_hex, sha256_hex
from src.services.curation.dataset_import.chunk import _seen_copy


if TYPE_CHECKING:
    from src.services.curation.dataset_import.context import ImportContext


class _Ctx:
    def __init__(self, seen: dict[str, dict[str, Any]]) -> None:
        self.seen_images = seen


def _as_import(ctx: _Ctx) -> ImportContext:
    return cast('ImportContext', ctx)


def _content(data: bytes) -> ContentRef:
    return ContentRef.of_bytes(data)


def _ctx(data: bytes, *, sha256: str | None) -> _Ctx:
    entry = {'image_id': 'img-1', 'image_path': '/not/readable/a.jpg'}
    if sha256 is not None:
        entry['sha256'] = sha256
    return _Ctx({imohash_hex(data): entry})


def test_a_copy_with_the_recorded_sha256_is_the_seen_image() -> None:
    data = b'one photo' + b'\1' * 64
    ctx = _ctx(data, sha256=sha256_hex(data))
    assert _seen_copy(_as_import(ctx), _content(data)) == ctx.seen_images[imohash_hex(data)]


def test_a_file_that_only_shares_the_imohash_is_not_the_seen_image() -> None:
    data = b'one photo' + b'\1' * 64
    ctx = _ctx(data, sha256=sha256_hex(b'another file with the same imohash'))
    assert _seen_copy(_as_import(ctx), _content(data)) is None


def test_a_new_imohash_is_not_a_seen_image() -> None:
    assert _seen_copy(_as_import(_Ctx({})), _content(b'new' * 30)) is None
