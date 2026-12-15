"""The per-share switch "include plate text" (owner decision of 6 Dec; plate reading plan, lane L18-B1).

Plate text is ordinary photo data for the library's own people. A share carries none unless its owner turned the
switch on, and then a photo's detail serves its readings (``SharedPhotoDetail.plate_text``) the way the library
serves them. Offline: the wire (defaults, edits, the read models). Database tier (``-m db``, pending the wave run):
an album share and a partner share read through the guard serve no reading with the switch off and exactly the
photo's own non-rejected readings with it on; a share of another photo serves none of it; and with the library
at ``off`` (its policy row or the deployment ceiling) a share whose switch is on serves none of the readings
stored before.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _accounts_rows import person
from _share_world import BASE, album_scope, make_share
from pydantic import ValidationError

from src.schemas.curation.sharing import (
    AlbumShare,
    AlbumShareSettings,
    LinkCreate,
    LinkEdit,
    PartnerCreate,
    PartnerEdit,
    PartnerShare,
    ShareLink,
)
from src.schemas.curation.sharing_reads import SharedPhotoDetail
from src.services.sharing import guard, views
from tests._fake_args import fake_as, fake_session


READING = 'AB 12 CD'
REJECTED = 'NOT A PLATE'


# --- offline: the wire ----------------------------------------------------------------------------------------


def test_a_share_is_made_without_plate_text_unless_the_body_says_so() -> None:
    assert (
        AlbumShareSettings(
            details='keep', allow_download=True, comments_enabled=True
        ).include_plate_text
        is False
    )
    assert PartnerCreate(user_id=str(uuid.uuid4()), details='keep').include_plate_text is False
    link = LinkCreate(target='photos', image_ids=['a' * 32], details='keep')
    assert link.include_plate_text is False
    on = LinkCreate(target='photos', image_ids=['a' * 32], details='keep', include_plate_text=True)
    assert on.include_plate_text is True


def test_an_edit_that_sends_only_the_switch_is_a_change_and_one_that_sends_nothing_is_not() -> None:
    assert LinkEdit(include_plate_text=True).include_plate_text is True
    assert PartnerEdit(include_plate_text=False).model_fields_set == {'include_plate_text'}
    with pytest.raises(ValidationError):
        LinkEdit()
    with pytest.raises(ValidationError):
        PartnerEdit()


@pytest.mark.parametrize('model', [ShareLink, PartnerShare])
def test_what_the_owner_reads_back_always_says_whether_plate_text_is_on(model: Any) -> None:
    assert model.model_fields['include_plate_text'].is_required()


def test_the_album_share_answer_carries_the_switch_inside_its_settings() -> None:
    assert 'include_plate_text' in AlbumShareSettings.model_fields
    assert (
        'include_plate_text'
        in AlbumShare.model_json_schema()['$defs']['AlbumShareSettings']['properties']
    )


def test_a_photo_detail_holds_no_plate_text_unless_it_is_filled() -> None:
    assert SharedPhotoDetail.model_fields['plate_text'].default_factory is list


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('switch', 'mode', 'served'),
    [(True, 'raw', [READING]), (True, 'off', []), (False, 'raw', [])],
)
async def test_a_share_serves_plate_text_only_with_its_switch_on_and_the_library_not_off(
    monkeypatch: pytest.MonkeyPatch, switch: bool, mode: str, served: list[str]
) -> None:
    """A library at ``off`` (its row or the deployment ceiling) shows no reading anywhere, so a share
    whose switch is on serves none either, also while readings stored before are not yet purged."""

    async def mode_of(*_a: Any) -> str:
        return mode

    async def texts(*_a: Any) -> list[str]:
        return [READING]

    async def no_row(*_a: Any) -> None:
        return None

    monkeypatch.setattr(views, 'project_mode', mode_of)
    monkeypatch.setattr(views.share_reads, 'plate_texts', texts)
    monkeypatch.setattr(views.privacy_policies, 'read_policy', no_row)
    scope = SimpleNamespace(include_plate_text=switch, project_id=uuid.UUID(int=3))
    assert (
        await views.shared_plate_text(fake_session(), fake_as(guard.ShareScope, scope), 7) == served
    )


# --- the database world ---------------------------------------------------------------------------------------


def _plant(conn: Any, project: uuid.UUID, photo_key: int) -> None:
    """Two boxes on one item of the photo: a reading, and a box a person rejected."""
    item = conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid()) '
        'RETURNING item_key',
        (project, photo_key),
    ).fetchone()[0]
    for ordinal, (box_id, state, text) in enumerate(
        (('b0', 'accepted', READING), ('b1', 'rejected', REJECTED))
    ):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, text, '
            "text_fold, ordinal) VALUES (%s, %s, %s, '{0.1,0.1,0.2,0.2}'::real[], %s, 'det', %s, %s, %s)",
            (project, item, box_id, state, text, text.replace(' ', ''), ordinal),
        )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('switch', [False, True])
async def test_an_album_share_serves_the_photos_readings_only_with_the_switch_on(
    world: dict[str, Any], served_real: None, super_conn: Any, switch: bool
) -> None:
    s = make_share(world, super_conn)
    _plant(super_conn, world['project'], s.key(0))
    s.sql(
        'UPDATE album_shares SET include_plate_text = %s WHERE share_key = %s', switch, s.lib.share
    )
    async with album_scope(s) as scope:
        assert scope.include_plate_text is switch
        first = await views.photo_detail(scope, s.ids([0])[0], base=BASE)
        other = await views.photo_detail(scope, s.ids([1])[0], base=BASE)
    assert first.plate_text == ([READING] if switch else [])
    assert other.plate_text == []
    assert REJECTED not in first.model_dump_json()


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('switch', [False, True])
async def test_a_partner_share_serves_the_photos_readings_only_with_the_switch_on(
    world: dict[str, Any], served_real: None, super_conn: Any, switch: bool
) -> None:
    s = make_share(world, super_conn)
    _plant(super_conn, world['project'], s.key(0))
    friend = person(super_conn)
    partner_id = super_conn.execute(
        'INSERT INTO partner_shares (project_id, owner_user_key, partner_user_key, details, '
        "allow_download, include_plate_text) VALUES (%s, %s, %s, 'keep', true, %s) RETURNING partner_id",
        (world['project'], s.lib.owner, friend, switch),
    ).fetchone()[0]
    async with guard.partner_binding(str(partner_id), user_key=friend, method='GET') as scope:
        assert scope.include_plate_text is switch
        detail = await views.photo_detail(scope, s.ids([0])[0], base=BASE)
    assert detail.plate_text == ([READING] if switch else [])


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('off_by', ['row', 'ceiling'])
async def test_a_share_with_the_switch_on_serves_no_reading_while_the_library_is_off(
    world: dict[str, Any],
    served_real: None,
    super_conn: Any,
    monkeypatch: pytest.MonkeyPatch,
    off_by: str,
) -> None:
    s = make_share(world, super_conn)
    _plant(super_conn, world['project'], s.key(0))
    s.sql('UPDATE album_shares SET include_plate_text = true WHERE share_key = %s', s.lib.share)
    if off_by == 'row':
        super_conn.execute(
            "INSERT INTO privacy_policies (project_id, plate_mode, updated_by) VALUES (%s, 'off', 'test')",
            (world['project'],),
        )
    else:
        monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    async with album_scope(s) as scope:
        detail = await views.photo_detail(scope, s.ids([0])[0], base=BASE)
    assert detail.plate_text == []
    assert READING not in detail.model_dump_json()
