"""What a share sends of a picture while a face or plate is to be covered (plan 15 section 4.10).

Offline: with the burned copy stood in for, every share picture route sends the copy's file, answers 409
``redaction_pending`` with ``Retry-After`` while the copy is not ready and never an original or unburned byte; the
``keep`` download sends the burned whole frame. A walk of the router sources proves that every share picture route,
the phone app's shared-album routes included, goes through the two senders. Database tier (``-m db``, pending the wave
run): the same through a real share, a change of the privacy row or of a box giving a new copy.
"""

from __future__ import annotations

import ast
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from src.core.exceptions import RequestRejectedError
from src.db.repos.photo_reads import PhotoSource
from src.domain import redaction
from src.routers.curation.sharing import _pictures
from src.services.privacy import outbound


ROOT = Path(__file__).resolve().parents[2]
ROUTERS = (
    'src/routers/curation/sharing/link.py',
    'src/routers/curation/sharing/recipient.py',
    'src/routers/curation/phone.py',
)
PICTURE_ROUTE_ENDINGS = ('/thumbnail', '/preview', '/full', '/download')
PHOTO = PhotoSource(7, 'b' * 32, 'store/x', 10, 'ab' * 8, 'cd' * 32, 640, 480)
COPY = uuid.UUID(int=99)
SCOPE: Any = SimpleNamespace(
    project_id=uuid.uuid4(), allow_download=True, details='keep', include_plate_text=False
)


class Sent:
    """What the unburned senders were asked for: nothing may be, while a redaction applies."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.unburned: list[str] = []
        self.sends: list[str] = []
        self.copy: outbound.Copy = outbound.UNREDACTED
        self.source = SimpleNamespace(photo=PHOTO, file_name='IMG_1.jpg')

        async def shared_source(_scope: Any, _image_id: str) -> Any:
            return self.source

        async def resolve(_project: Any, _photo: Any, sends: str) -> outbound.Copy:
            self.sends.append(sends)
            return self.copy

        async def unburned(*_a: Any, **_k: Any) -> Any:
            self.unburned.append('sent')
            return 'unburned'

        async def policy(_scope: Any) -> str:
            return 'store'

        monkeypatch.setattr(_pictures.files, 'shared_source', shared_source)
        monkeypatch.setattr(_pictures.outbound, 'resolve', resolve)
        monkeypatch.setattr(_pictures, 'current_project_key', lambda: 5)
        monkeypatch.setattr(
            _pictures, 'derived_photo', lambda _p: SimpleNamespace(image_path='x', locked=False)
        )
        monkeypatch.setattr(_pictures.views, 'location_policy', policy)

        def key(*_a: Any, **_k: Any) -> str:
            return 'k'

        for name in ('send_derived', 'send_stored_original', '_original'):
            monkeypatch.setattr(_pictures, name, unburned)
        for name in ('rendition_store_key', 'whole_frame_store_key'):
            monkeypatch.setattr(_pictures, name, key)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Sent:
    return Sent(monkeypatch)


def _detail(error: HTTPException) -> dict[str, str]:
    assert isinstance(error.detail, dict)
    return error.detail


def _key_of(answer: Any) -> str:
    return answer.headers['x-op-store-key']


FOLDER = f'projects/5/derived/exports/outbound/{PHOTO.image_id}/{COPY.hex}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'size', 'file'),
    [
        ('thumbnail', 256, 'grid_360.jpg'),
        ('thumbnail', 512, 'mid_720.jpg'),
        ('preview', 256, 'preview_1600.jpg'),
        ('full', 256, 'full.jpg'),
    ],
)
async def test_a_ready_copy_is_what_every_picture_kind_sends(
    sent: Sent, kind: Any, size: int, file: str
) -> None:
    sent.copy = outbound.Ready(COPY)
    answer = await _pictures.send_picture(SCOPE, PHOTO.image_id, kind, size=size)
    assert _key_of(answer) == f'{FOLDER}/{file}'
    assert sent.sends == ['share']
    assert sent.unburned == []


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['thumbnail', 'preview', 'full'])
async def test_a_copy_that_is_not_ready_is_a_409_with_retry_after_and_no_picture(
    sent: Sent, kind: Any
) -> None:
    sent.copy = outbound.Pending(redaction.PENDING_RENDER)
    with pytest.raises(HTTPException) as caught:
        await _pictures.send_picture(SCOPE, PHOTO.image_id, kind)
    assert caught.value.status_code == 409
    assert _detail(caught.value)['error'] == 'redaction_pending'
    assert caught.value.headers == {'Retry-After': '5'}
    assert sent.unburned == []


@pytest.mark.asyncio
async def test_an_analysis_that_has_not_settled_is_the_same_409(sent: Sent) -> None:
    sent.copy = outbound.Pending(redaction.PENDING_ANALYSIS)
    with pytest.raises(HTTPException) as caught:
        await _pictures.send_picture(SCOPE, PHOTO.image_id, 'preview')
    assert _detail(caught.value)['error'] == 'redaction_pending'
    assert 'checked' in _detail(caught.value)['message']


@pytest.mark.asyncio
async def test_a_copy_that_failed_is_a_409_redaction_failed_and_never_the_original(
    sent: Sent,
) -> None:
    sent.copy = outbound.Failed(redaction.FAILURE_RENDER)
    for call in (
        _pictures.send_picture(SCOPE, PHOTO.image_id, 'full'),
        _pictures.send_download(SCOPE, PHOTO.image_id),
    ):
        with pytest.raises(HTTPException) as caught:
            await call
        assert caught.value.status_code == 409
        assert _detail(caught.value)['error'] == 'redaction_failed'
    assert sent.unburned == []


@pytest.mark.asyncio
async def test_the_keep_download_sends_the_burned_whole_frame_under_a_numbered_name(
    sent: Sent,
) -> None:
    sent.copy = outbound.Ready(COPY)
    answer = await _pictures.send_download(SCOPE, PHOTO.image_id)
    assert _key_of(answer) == f'{FOLDER}/full.jpg'
    assert answer.headers['content-disposition'].endswith(f'photo-{PHOTO.image_id[:8]}.jpg"')
    assert 'IMG_1' not in answer.headers['content-disposition']
    assert sent.sends == ['share_file']
    assert sent.unburned == []


@pytest.mark.asyncio
async def test_a_download_that_is_refused_is_refused_before_any_copy_is_asked_for(
    sent: Sent,
) -> None:
    sent.copy = outbound.Ready(COPY)
    refused: Any = SimpleNamespace(**{**vars(SCOPE), 'allow_download': False})
    with pytest.raises(RequestRejectedError):
        await _pictures.send_download(refused, PHOTO.image_id)
    assert sent.sends == []


@pytest.mark.asyncio
async def test_with_no_redaction_the_picture_is_sent_as_before(sent: Sent) -> None:
    sent.copy = outbound.UNREDACTED
    picture: Any = await _pictures.send_picture(SCOPE, PHOTO.image_id, 'preview')
    download: Any = await _pictures.send_download(SCOPE, PHOTO.image_id)
    assert (picture, download) == ('unburned', 'unburned')
    assert sent.unburned == ['sent', 'sent']


def _picture_routes(path: str) -> dict[str, str]:
    """``{route path: the senders its handler calls}`` of every share picture route in one router module."""
    found: dict[str, str] = {}
    for node in ast.walk(ast.parse((ROOT / path).read_text(encoding='utf-8'))):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        for decorator in node.decorator_list:
            if not (isinstance(decorator, ast.Call) and decorator.args):
                continue
            route = ast.literal_eval(decorator.args[0])
            if (
                isinstance(route, str)
                and route.endswith(PICTURE_ROUTE_ENDINGS)
                and 'photos/{image_id}' in route
                and (
                    '/phone/' not in route or '/phone/shared/' in route
                )  # the phone's own photos are not a share
            ):
                body = ast.unparse(node)
                found[route] = ' '.join(
                    s for s in ('send_picture', 'send_download') if f'{s}(' in body
                )
    return found


def test_every_share_picture_route_goes_through_the_two_senders() -> None:
    walked = {path: _picture_routes(path) for path in ROUTERS}
    routes = [
        (path, route, senders) for path, found in walked.items() for route, senders in found.items()
    ]
    assert len(routes) == 15, 'the walk did not find the share picture routes'
    assert [r for r in routes if not r[2]] == []
    for path, route, senders in routes:
        expected = 'send_download' if route.endswith('/download') else 'send_picture'
        assert senders == expected, (path, route)


def test_no_other_share_code_sends_a_picture() -> None:
    for path in (*ROUTERS, *map(str, (ROOT / 'src/services/sharing').rglob('*.py'))):
        text = (
            (ROOT / path).read_text(encoding='utf-8')
            if not Path(path).is_absolute()
            else Path(path).read_text(encoding='utf-8')
        )
        for sender in (
            'send_derived(',
            'send_stored_original(',
            'whole_frame_store_key(',
            'rendition_store_key(',
        ):
            assert sender not in text, (path, sender)
