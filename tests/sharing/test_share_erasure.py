"""An erased photo leaves every share at once (chapter 15 INTERFACE section 6, lane L-SV; database tier).

The erasure of a photo deletes its rows; a share reads the photo through ``where_shared`` at every request, so
the page, the detail, the pictures and the download of the next request hold nothing of it, whatever a
browser still has cached under its own URL.
"""

from __future__ import annotations

from typing import Any

import pytest
from _share_world import BASE, Shared, album_scope, all_photos, make_share

from src.core.exceptions import RequestRejectedError
from src.routers.curation.sharing import _pictures
from src.services.sharing import views


pytestmark = pytest.mark.db


@pytest.mark.asyncio
async def test_after_an_erase_the_photo_is_gone_from_the_page_its_pictures_and_its_download(
    world: dict[str, Any],
    served_real: None,
    super_conn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s: Shared = make_share(world, super_conn)
    erased = s.ids([2])[0]
    sent: list[str] = []

    async def refuse(*_a: Any, **_k: Any) -> Any:
        sent.append('sent')
        raise AssertionError('a byte was sent')

    for name in ('send_derived', 'send_stored_original', '_original'):
        monkeypatch.setattr(_pictures, name, refuse)
    async with album_scope(s) as scope:
        before = [p.image_id for p in await all_photos(scope, 3)]
        assert erased in before
        super_conn.execute('DELETE FROM photos WHERE photo_key = %s', (s.key(2),))
        after = [p.image_id for p in await all_photos(scope, 3)]
        count = await views.shared_count(scope)
        for call in (
            views.photo_detail(scope, erased, base=BASE),
            _pictures.send_picture(scope, erased, 'preview'),
            _pictures.send_picture(scope, erased, 'thumbnail'),
            _pictures.send_download(scope, erased),
        ):
            with pytest.raises(RequestRejectedError) as caught:
                await call
            assert caught.value.status_code == 404
    assert after == [i for i in before if i != erased]
    assert count.n == len(after)
    assert sent == []
