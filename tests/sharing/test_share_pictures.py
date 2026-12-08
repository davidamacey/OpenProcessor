"""What a share sends of a picture (chapter 15 INTERFACE section 6, lane L-SV).

Offline: every failure of the one sender of stored pictures is answered without a server path. Database tier
(``-m db``, pending the wave run): a photo outside the share is the one 404 before any byte, a download is
refused when off and sends the original only under ``keep``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from _share_world import Shared, album_scope, make_share
from fastapi import HTTPException

from src.core.exceptions import RequestRejectedError
from src.routers.curation.sharing import _pictures


# --- offline: the sender's failures never carry a path ---------------------------------------------------------


def _failure(status: int, detail: Any, headers: dict[str, str] | None = None) -> HTTPException:
    return HTTPException(status_code=status, detail=detail, headers=headers)


@pytest.mark.parametrize(
    'failure',
    [
        _failure(
            404, {'error': 'source_missing', 'image_path': '/data/photos/a.jpg', 'alias': 'p'}
        ),
        _failure(409, {'error': 'source_changed', 'image_path': '/data/photos/a.jpg'}),
    ],
)
def test_a_missing_or_changed_source_is_the_one_404_with_no_path(failure: HTTPException) -> None:
    answer = _pictures._share_answer(failure)
    assert isinstance(answer, RequestRejectedError)
    assert answer.status_code == 404
    assert '/' not in str(answer.detail)
    assert 'image_path' not in str(answer.detail)


@pytest.mark.parametrize(
    'failure',
    [
        _failure(503, {'error': 'image_engine_busy', 'message': 'busy'}, {'Retry-After': '9'}),
        _failure(
            503, {'error': 'image_engine_unavailable', 'message': 'down'}, {'Retry-After': '2'}
        ),
        _failure(500, {'error': 'x', 'image_path': '/data/a.jpg'}),
        _failure(400, 'size: not allowed /srv/x'),
    ],
)
def test_an_engine_that_is_busy_down_or_failing_is_503_share_picture_busy_and_nothing_else(
    failure: HTTPException,
) -> None:
    answer = _pictures._share_answer(failure)
    assert isinstance(answer, HTTPException)
    assert answer.status_code == 503
    assert isinstance(answer.detail, dict)
    assert answer.detail['error'] == 'share_picture_busy'
    assert '/' not in str(answer.detail)
    assert answer.headers is not None
    assert answer.headers['Retry-After'] == (failure.headers or {}).get('Retry-After', '5')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_of_the_library_outside_the_share_is_the_one_404_for_its_detail_and_its_files(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = shared.ids([7])[0]  # of the library, in no album
    never = _fail_if_sent(monkeypatch)
    async with album_scope(shared) as scope:
        for call in (
            _pictures.send_picture(scope, outside, 'thumbnail'),
            _pictures.send_picture(scope, outside, 'full'),
            _pictures.send_download(scope, outside),
        ):
            with pytest.raises(RequestRejectedError) as caught:
                await call
            assert caught.value.status_code == 404
            assert caught.value.detail['error'] == 'share_not_found'
    assert never == []


def _fail_if_sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []

    async def refuse(*_a: Any, **_k: Any) -> Any:
        sent.append('sent')
        raise AssertionError('a byte was sent')

    for name in ('send_derived', 'send_stored_original', '_original'):
        monkeypatch.setattr(_pictures, name, refuse)
    return sent


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_download_is_refused_when_off_and_sends_the_original_only_under_keep(
    world: dict[str, Any], served_real: None, super_conn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[tuple[str, str]] = []

    async def original(_photo: Any, name: str) -> str:
        sent.append(('original', name))
        return 'original'

    async def derived(
        _key: Any, _path: str, headers: dict[str, str], _fail: str, *, locked: bool
    ) -> str:
        assert locked is False
        sent.append(('derived', headers['Content-Disposition']))
        return 'derived'

    monkeypatch.setattr(_pictures, '_original', original)
    monkeypatch.setattr(_pictures, 'send_derived', derived)
    monkeypatch.setattr(
        _pictures,
        'derived_photo',
        lambda _found: SimpleNamespace(image_path='source/x.jpg', locked=False),
    )
    monkeypatch.setattr(_pictures, 'whole_frame_store_key', lambda _p, _n: 'k')
    s = make_share(world, super_conn, 'keep')
    for details, expected in (('keep', 'original'), ('coarse', 'derived')):
        s.sql('UPDATE album_shares SET details = %s WHERE share_id = %s', details, s.share_id)
        async with album_scope(s) as scope:
            answer: Any = await _pictures.send_download(scope, s.ids([0])[0])
            assert answer == expected
    assert sent[0][0] == 'original'
    assert sent[1][0] == 'derived'
    assert sent[1][1].startswith('attachment')
    assert 'photo-' in sent[1][1]
    s.sql('UPDATE album_shares SET allow_download = false WHERE share_id = %s', s.share_id)
    async with album_scope(s) as scope:
        with pytest.raises(RequestRejectedError) as caught:
            await _pictures.send_download(scope, s.ids([0])[0])
    assert caught.value.status_code == 404
    assert len(sent) == 2
