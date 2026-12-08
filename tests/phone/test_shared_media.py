"""The media routes of shared albums on the phone with no database (chapter 17 INTERFACE section 8): the gate every
picture passes and the class and least role of each route. The same on a real PostgreSQL is pending the wave run."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain.share_roles import ROUTE_ROLES, least_role
from src.routers._access import route_class
from src.services.phone import media


PHOTO_WIRE = uuid.UUID(int=5)
PHONE_PHOTO = '/curation/projects/{project}/library/phone/shared/{share_id}/photos/{image_id}'


def test_a_malformed_image_id_is_the_one_404_and_a_withheld_photo_is_a_410(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope: Any = object()
    with pytest.raises(RequestRejectedError) as malformed:
        asyncio.run(media.require_shared(scope, 'not-an-id'))
    assert malformed.value.status_code == 404

    async def refuse(_scope: Any, _image: str) -> int:
        raise RequestRejectedError(404, {'error': 'share_not_found'})

    monkeypatch.setattr(media.share_views, 'photo_key_of', refuse)
    with pytest.raises(RequestRejectedError) as withheld:
        asyncio.run(media.require_shared(scope, PHOTO_WIRE.hex))
    assert withheld.value.status_code == 410


def test_the_phone_shared_routes_are_of_class_shared_and_need_a_viewer() -> None:
    for tail in ('thumbnail', 'preview', 'download'):
        template = f'{PHONE_PHOTO}/{tail}'
        assert route_class('GET', template) == 'shared'
        assert least_role('GET', template) == 'viewer'
        assert ('GET', template) in ROUTE_ROLES
