"""What a share says in words follows the display action of the share surface (plan 15 sections 4.2, 4.9).

``text_served`` is the one gate: plate text and a linked person's name are served only under ``show`` and, for plate
text, only when the share's own switch is on. A project with no privacy row reads as all ``show``, so a share that
served text before still serves it. A row that does not parse refuses the read: no reader guesses ``show``.
A share's pictures are burned copies and its wire models have no ``redact`` list and no motion clip.

Offline: the gates with the reads stubbed. Database tier (``-m db``, pending the wave run): one album share with the
photo's reading under each action.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _share_world import BASE, album_scope, make_share

from src.db.repos.privacy_policies import PolicyRow
from src.domain.privacy_display import Action, PrivacyRowError, PrivacyValues
from src.schemas.curation import sharing_reads
from src.services.sharing import views
from src.services.sharing.guard import ShareScope
from tests._fake_args import fake_as, fake_session


READING = 'AB 12 CD'
PROJECT = uuid.UUID(int=3)


def _stub(
    monkeypatch: pytest.MonkeyPatch, row: PolicyRow | Exception | None, mode: str = 'raw'
) -> None:
    async def mode_of(*_a: Any) -> str:
        return mode

    async def texts(*_a: Any) -> list[str]:
        return [READING]

    async def policy(*_a: Any) -> PolicyRow | None:
        if isinstance(row, Exception):
            raise row
        return row

    monkeypatch.setattr(views, 'project_mode', mode_of)
    monkeypatch.setattr(views.share_reads, 'plate_texts', texts)
    monkeypatch.setattr(views.privacy_policies, 'read_policy', policy)


def _row(**actions: Action) -> PolicyRow:
    return PolicyRow('raw', None, 1, PrivacyValues(**actions))


def _scope(*, switch: bool) -> Any:
    return SimpleNamespace(include_plate_text=switch, project_id=PROJECT)


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [None, _row()])
async def test_a_share_with_the_switch_on_and_the_default_row_still_serves_the_text(
    monkeypatch: pytest.MonkeyPatch, row: PolicyRow | None
) -> None:
    _stub(monkeypatch, row)
    assert await views.shared_plate_text(fake_session(), _scope(switch=True), 7) == [READING]


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['blur', 'hide'])
async def test_a_share_whose_plate_action_covers_serves_no_text_whatever_its_switch(
    monkeypatch: pytest.MonkeyPatch, outbound_covers_on: None, action: Action
) -> None:
    _stub(monkeypatch, _row(plate_shares=action))
    assert await views.shared_plate_text(fake_session(), _scope(switch=True), 7) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['blur', 'hide'])
async def test_a_stored_plate_action_that_covers_holds_back_no_text_while_the_switch_is_off(
    monkeypatch: pytest.MonkeyPatch, action: Action
) -> None:
    _stub(monkeypatch, _row(plate_shares=action))
    assert await views.shared_plate_text(fake_session(), _scope(switch=True), 7) == [READING]


@pytest.mark.asyncio
async def test_the_shares_own_plate_text_switch_still_holds_the_text_back_while_the_outbound_switch_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, _row(plate_shares='hide'))
    assert await views.shared_plate_text(fake_session(), _scope(switch=False), 7) == []


@pytest.mark.asyncio
async def test_the_plate_action_of_the_other_surfaces_does_not_hold_back_the_text_of_a_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, _row(plate_in_app='hide', plate_exports='hide', face_shares='hide'))
    assert await views.shared_plate_text(fake_session(), _scope(switch=True), 7) == [READING]


@pytest.mark.asyncio
async def test_a_privacy_row_that_does_not_parse_refuses_the_read_instead_of_serving_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, PrivacyRowError('plate_shares: bad'))
    with pytest.raises(PrivacyRowError):
        await views.shared_plate_text(fake_session(), _scope(switch=True), 7)


@pytest.mark.asyncio
@pytest.mark.parametrize(('action', 'named'), [('show', ['Ann']), ('blur', []), ('hide', [])])
async def test_a_linked_person_is_named_only_while_faces_are_shown_on_shares(
    monkeypatch: pytest.MonkeyPatch, outbound_covers_on: None, action: Action, named: list[str]
) -> None:
    await _linked(monkeypatch, action, named)


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['show', 'blur', 'hide'])
async def test_a_stored_face_action_that_covers_does_not_stop_the_names_while_the_switch_is_off(
    monkeypatch: pytest.MonkeyPatch, action: Action
) -> None:
    await _linked(monkeypatch, action, ['Ann'])


async def _linked(monkeypatch: pytest.MonkeyPatch, action: Action, named: list[str]) -> None:
    _stub(monkeypatch, _row(face_shares=action))
    faces_read: list[int] = []

    async def faces(_s: Any, _p: Any, key: int) -> list[dict[str, Any]]:
        faces_read.append(key)
        return [{'person_entity_key': 5, 'person_state': 'confirmed'}]

    async def ends(*_a: Any) -> dict[int, tuple[str, str]]:
        return {5: ('wire', 'Ann')}

    async def keys(*_a: Any) -> dict[str, int]:
        return {'wire': 9}

    async def names(*_a: Any) -> list[str]:
        return ['Ann']

    monkeypatch.setattr(views.reads, 'photo_faces', faces)
    monkeypatch.setattr(views.reads, 'merged_person_ends', ends)
    monkeypatch.setattr(views.person_links, 'person_keys', keys)
    monkeypatch.setattr(views, '_names_of', names)
    scope = SimpleNamespace(
        principal_kind='user', recipient_project_id=uuid.UUID(int=4), project_id=PROJECT
    )
    got = await views._linked_people(fake_session(), fake_as(ShareScope, scope), 7)
    assert [p.name for p in got] == named
    assert faces_read == ([7] if named else [])


def test_the_wire_of_a_shared_photo_has_no_redact_list_and_no_motion_clip() -> None:
    for model in (sharing_reads.SharedPhoto, sharing_reads.SharedPhotoDetail):
        assert not {'redact', 'redact_pending', 'motion_url'} & set(model.model_fields)


# --- the database world (pending the wave run) --------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(('action', 'served'), [('show', [READING]), ('blur', []), ('hide', [])])
async def test_an_album_share_serves_the_reading_only_under_show(
    world: dict[str, Any],
    served_real: None,
    super_conn: Any,
    outbound_covers_on: None,
    action: Action,
    served: list[str],
) -> None:
    from test_plate_text_switch import _plant

    s = make_share(world, super_conn)
    _plant(super_conn, world['project'], s.key(0))
    s.sql('UPDATE album_shares SET include_plate_text = true WHERE share_key = %s', s.lib.share)
    super_conn.execute(
        "INSERT INTO privacy_policies (project_id, plate_mode, plate_shares, updated_by) VALUES (%s, 'raw', %s, %s)",
        (world['project'], action, 'test'),
    )
    async with album_scope(s) as scope:
        detail = await views.photo_detail(scope, s.ids([0])[0], base=BASE)
    assert detail.plate_text == served
