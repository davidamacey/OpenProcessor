"""A photo that names an album the batch did not send is refused alone, and the refusal names the album.

The refusal stays (a photo cannot join an album the library does not hold, and the server will not invent one
from a title), but "an album that was not sent" gave a client developer nothing to look for. The batch is not
refused whole: ``_accept_photos`` decides item by item, so the other photos of the same batch still apply.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.domain import import_words as words
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_tidy import ImportItem
from src.services.library import imports
from tests._fake_args import fake_session


IMAGE_A = uuid.UUID(int=1)
IMAGE_B = uuid.UUID(int=2)


def _item(image: uuid.UUID, *albums: str) -> ImportItem:
    return ImportItem(
        source_ref=f'asset-{image.int}', image_id=to_wire(image), albums=list(albums) or None
    )


@pytest.fixture
def found(monkeypatch: pytest.MonkeyPatch) -> None:
    async def keys(_session: Any, _project: Any, ids: list[str]) -> dict[str, int]:
        return {i: n for n, i in enumerate(ids, start=10)}

    monkeypatch.setattr(imports, 'photo_keys_by_image_id', keys)


@pytest.mark.asyncio
async def test_the_refusal_names_the_album_and_the_other_photos_of_the_batch_still_apply(
    found: None,
) -> None:
    named = _item(IMAGE_A, 'Holiday 2026')
    plain = _item(IMAGE_B)
    unique = {('photo', named.source_ref): named, ('photo', plain.source_ref): plain}
    tally = imports._Tally()

    accepted = await imports._accept_photos(fake_session(), uuid.UUID(int=9), unique, {}, tally)

    assert list(accepted) == [('photo', plain.source_ref)]
    refusal = tally.refusals[('photo', named.source_ref)]
    assert 'Holiday 2026' in refusal
    assert refusal == words.unknown_album('Holiday 2026')
    assert ('photo', plain.source_ref) not in tally.refusals


def test_a_very_long_album_ref_is_cut_in_the_sentence() -> None:
    said = words.unknown_album('x' * 500)
    assert len(said) < 300
    assert said.count('x') <= words.ALBUM_NAME_SHOWN
