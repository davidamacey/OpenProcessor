"""Chapter 15 wire models of sharing: examples, refusals, bounds, and what a share never serves."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import sharing, sharing_account, sharing_reads
from src.schemas.curation.config_common import ErrorCode
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, LibraryWire, sample


WIRE_MODELS = (
    *sharing.WIRE_MODELS,
    *sharing_account.WIRE_MODELS,
    *sharing_reads.WIRE_MODELS,
)
# every model by name, with the shared vocabulary and bounds, as one namespace
wire = SimpleNamespace(
    **{m.__name__: m for m in WIRE_MODELS},
    **{
        n: getattr(sharing, n)
        for n in ('ShareRole', 'ShareDetails', 'LinkTarget', 'PersonLinkState', 'SLUG_PATTERN')
    },
)
MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
REQUESTS = [m for m in WIRE_MODELS if not issubclass(m, LibraryResponse)]
ANSWERS = [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)]
# The interface's names (sections 10 and 11) plus the helper rows they hold.
INTERFACE_MODELS = {
    'DetailsChoice', 'ExpiryChoice', 'ShareChoices', 'AlbumShareSettings', 'Grant', 'GrantCreate',
    'GrantEdit', 'NotShared', 'AlbumShare', 'LinkCreate', 'LinkEdit', 'ShareLink', 'ShareLinks',
    'ShareLinkCreated', 'LinkGate', 'LinkOpen', 'LinkPassword', 'GuestName', 'LinkView', 'ShareZip',
    'LinkUploads', 'PartnerCreate', 'PartnerEdit', 'PartnerShare', 'PartnerShares', 'PartnerLibrary',
    'PersonLink', 'PersonLinks', 'ShareOptout', 'UserGroup', 'UserGroups', 'GroupCreate', 'GroupEdit',
    'GroupMembers', 'UserPick', 'UserPicks', 'NotificationPref', 'NotificationPrefs',
    'UnsubscribeView', 'SharedWithMe', 'SharedPartners', 'SharedAlbum', 'SharedAlbumEdit',
    'SharedOrder', 'SharedRemove', 'SharedCopy', 'SharedPhoto', 'SharedPhotos', 'SharedPhotoDetail',
    'SharedPerson', 'AddedBy', 'CommentCreate', 'LikeCreate', 'ShareActivityItem', 'ShareActivity',
    'RemoteAccessCheck', 'RemoteAccess',
}  # fmt: skip
ADDED = {
    'RoleChoice', 'ShareLimits', 'NotSharedReason', 'UploadGuest', 'PartnerMonth',
    'NotificationChange', 'NotificationPrefsPut', 'SharedCopyResult', 'SharedCopyStatus',
}  # fmt: skip


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(_example(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize('model', ANSWERS, ids=lambda m: m.__name__)
def test_an_answer_example_names_every_field_and_round_trips(model: type[BaseModel]) -> None:
    body = _example(model)
    assert set(body) == {f.alias or n for n, f in model.model_fields.items()}
    assert model.model_validate(body).model_dump(mode='json', exclude_unset=True) == body


def test_the_models_are_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == INTERFACE_MODELS | ADDED


def test_the_requests_are_wire_requests_that_forbid_extra_fields() -> None:
    assert REQUESTS
    for model in REQUESTS:
        assert issubclass(model, LibraryWire), model.__name__
        assert model.model_config.get('extra') == 'forbid', model.__name__


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


FORBIDDEN_PARTS = ('text', 'box', 'favourite', 'favorite', 'pick', 'note', 'rating', 'score')

# Owner decision 6 Dec 2026: the plate text read on a photo is the owner's own data; a share carries it only when the share's
# owner turns ``include_plate_text`` on (default off). The served text is empty unless the switch is on
# (tests/sharing/test_plate_text_switch.py proves the gate), so these are the only text fields a share may name.
OWNER_SWITCHED = frozenset({(wire.SharedPhotoDetail, 'plate_text')})
SHARE_TEXT_SWITCHES = frozenset(
    (model, 'include_plate_text')
    for model in WIRE_MODELS
    if 'include_plate_text' in model.model_fields
)


def _shared_read_models() -> list[type[BaseModel]]:
    return [wire.SharedPhoto, wire.SharedPhotoDetail, wire.SharedPerson, wire.PersonLink]


@pytest.mark.parametrize('model', _shared_read_models(), ids=lambda m: m.__name__)
def test_a_shared_read_has_no_text_box_favourite_pick_note_rating_or_score(
    model: type[BaseModel],
) -> None:
    bad = [
        n
        for n in model.model_fields
        if any(part in n for part in FORBIDDEN_PARTS) and (model, n) not in OWNER_SWITCHED
    ]
    assert not bad, (model.__name__, bad)


def test_no_model_has_a_field_named_for_text_a_box_a_favourite_a_note_or_a_key() -> None:
    parts = ('text', 'box', 'favourite', 'note', 'key')
    for model in WIRE_MODELS:
        for name in model.model_fields:
            if any(part in name for part in parts):
                # the one request that carries a key in its body, so no path or query holds it, and the
                # owner's plate-text switch with the text it lets through
                allowed = {(wire.LinkOpen, 'key'), *OWNER_SWITCHED, *SHARE_TEXT_SWITCHES}
                assert (model, name) in allowed, (model.__name__, name)


def test_only_link_created_answers_a_link_address_and_no_answer_has_a_key_field() -> None:
    assert 'url' in wire.ShareLinkCreated.model_fields
    for model in ANSWERS:
        if model is not wire.ShareLinkCreated:
            assert 'url' not in model.model_fields, model.__name__
        assert not [n for n in model.model_fields if 'key' in n], model.__name__


def test_a_shared_item_says_what_it_is_and_the_link_view_and_partner_library_do_not() -> None:
    for model in (wire.SharedPhoto, wire.SharedPhotoDetail):
        for name in ('media_kind', 'duration_s', 'playback_url', 'picture_pending'):
            assert model.model_fields[name].is_required(), (model.__name__, name)
    for model in (wire.LinkView, wire.PartnerLibrary):
        assert 'media_kind' not in model.model_fields, model.__name__


def test_the_detail_fields_are_all_optional() -> None:
    optional = ('place', 'position', 'camera', 'lens', 'exposure', 'file_name')
    for name in optional:
        assert not wire.SharedPhotoDetail.model_fields[name].is_required(), name
    bare = {
        k: v
        for k, v in _example(wire.SharedPhotoDetail).items()
        if k not in optional and k != 'people'
    }
    detail = wire.SharedPhotoDetail.model_validate(bare)
    assert (detail.place, detail.position, detail.file_name, detail.people) == (
        None,
        None,
        None,
        [],
    )


def test_the_paged_lists_are_counted_pages() -> None:
    assert issubclass(wire.SharedPhotos, CountedPage)
    assert not issubclass(wire.ShareLinks, CountedPage)  # a keyset list


def test_the_choices_are_the_interface_lists() -> None:
    assert set(get_args(wire.ShareRole)) == {'viewer', 'contributor', 'editor'}
    assert set(get_args(wire.ShareDetails)) == {'keep', 'coarse', 'drop', 'strip'}
    assert set(get_args(wire.LinkTarget)) == {'album', 'photos'}
    assert set(get_args(wire.PersonLinkState)) == {'proposed', 'accepted', 'refused'}


def test_a_grant_names_a_person_or_a_group_never_neither_or_both() -> None:
    assert wire.GrantCreate.model_validate({'user_id': 'u', 'role': 'viewer'}).group_id is None
    assert wire.GrantCreate.model_validate({'group_id': 'g'}).role == 'viewer'
    for bad in ({}, {'user_id': 'u', 'group_id': 'g'}, {'user_id': 'u', 'role': 'owner'}):
        with pytest.raises(ValidationError):
            wire.GrantCreate.model_validate(bad)


def _link(**over: Any) -> dict[str, Any]:
    return {**_example(wire.LinkCreate), **over}


def test_a_link_create_fits_its_target() -> None:
    wire.LinkCreate.model_validate(_link())
    photos = _link(target='photos', album_id=None, image_ids=['a'], allow_upload=False)
    wire.LinkCreate.model_validate(photos)
    for bad in (
        _link(album_id=None),
        _link(image_ids=['a']),
        {**photos, 'album_id': 'x'},
        {**photos, 'image_ids': None},
        {**photos, 'allow_upload': True},
    ):
        with pytest.raises(ValidationError):
            wire.LinkCreate.model_validate(bad)


@pytest.mark.parametrize(
    ('slug', 'ok'),
    [
        ('grandma-2019', True),
        ('a' * 64, True),
        ('a' * 65, False),
        ('short-1', False),
        ('-leading-hyphen', False),
        ('trailing-hyphen-', False),
        ('Upper-Case-Slug', False),
        ('under_score_slug', False),
    ],
)
def test_a_slug_is_eight_to_sixty_four_of_lower_case_letters_digits_and_hyphens(
    slug: str, ok: bool
) -> None:
    if ok:
        assert wire.LinkCreate.model_validate(_link(slug=slug)).slug == slug
    else:
        with pytest.raises(ValidationError):
            wire.LinkCreate.model_validate(_link(slug=slug))
    assert (re.fullmatch(wire.SLUG_PATTERN, slug) is not None) is ok


@pytest.mark.parametrize(
    ('field', 'limit'),
    [('expires_in_days', 365), ('upload_max_files', 2_000), ('upload_max_bytes', 20 * 1024**3)],
)
def test_a_link_limit_is_bounded(field: str, limit: int) -> None:
    wire.LinkCreate.model_validate(_link(allow_upload=True, **{field: limit}))
    for bad in (0, limit + 1):
        with pytest.raises(ValidationError):
            wire.LinkCreate.model_validate(_link(allow_upload=True, **{field: bad}))


def test_a_photos_link_holds_at_most_2000_photos() -> None:
    base = _link(target='photos', album_id=None, allow_upload=False)
    wire.LinkCreate.model_validate({**base, 'image_ids': ['a'] * 2_000})
    for bad in ([], ['a'] * 2_001):
        with pytest.raises(ValidationError):
            wire.LinkCreate.model_validate({**base, 'image_ids': bad})


def test_a_link_edit_changes_something_and_sets_or_removes_a_password_not_both() -> None:
    wire.LinkEdit.model_validate({'expires_in_days': 3})
    wire.LinkEdit.model_validate({'remove_password': True})
    for bad in ({}, {'password': 'x', 'remove_password': True}):
        with pytest.raises(ValidationError):
            wire.LinkEdit.model_validate(bad)


def test_opening_a_link_sends_a_key_or_a_slug_never_both() -> None:
    assert wire.LinkOpen.model_validate({'slug': 'grandma-2019'}).key is None
    for bad in ({}, {'key': 'k', 'slug': 'grandma-2019'}):
        with pytest.raises(ValidationError):
            wire.LinkOpen.model_validate(bad)


@pytest.mark.parametrize(
    ('model', 'field', 'limit'),
    [
        (wire.GuestName, 'name', 40),
        (wire.GroupEdit, 'name', 80),
        (wire.GroupCreate, 'name', 80),
    ],
    ids=lambda v: getattr(v, '__name__', str(v)),
)
def test_a_text_input_is_bounded(model: type[BaseModel], field: str, limit: int) -> None:
    base = _example(model)
    model.model_validate({**base, field: 'x' * limit})
    for bad in ('', 'x' * (limit + 1)):
        with pytest.raises(ValidationError):
            model.model_validate({**base, field: bad})


def test_a_comment_body_is_bounded_only_against_abuse_the_service_owns_the_length() -> None:
    base = _example(wire.CommentCreate)
    for fine in ('', 'x', 'x' * 2_001, 'x' * sharing.MAX_COMMENT_INPUT):
        wire.CommentCreate.model_validate({**base, 'body': fine})
    with pytest.raises(ValidationError):
        wire.CommentCreate.model_validate({**base, 'body': 'x' * (sharing.MAX_COMMENT_INPUT + 1)})
    assert sharing.MAX_COMMENT_INPUT == 4 * sharing.MAX_COMMENT


@pytest.mark.parametrize(
    ('model', 'field', 'limit'),
    [(wire.GroupMembers, 'user_ids', 200), (wire.GroupCreate, 'user_ids', 200)],
    ids=lambda v: getattr(v, '__name__', str(v)),
)
def test_the_members_of_a_group_are_at_most_200(
    model: type[BaseModel], field: str, limit: int
) -> None:
    model.model_validate({**_example(model), field: ['u'] * limit})
    with pytest.raises(ValidationError):
        model.model_validate({**_example(model), field: ['u'] * (limit + 1)})


def test_the_grants_of_an_album_are_at_most_500() -> None:
    base = _example(wire.AlbumShare)
    wire.AlbumShare.model_validate({**base, 'grants': [sample(wire.Grant)] * 500})
    with pytest.raises(ValidationError):
        wire.AlbumShare.model_validate({**base, 'grants': [sample(wire.Grant)] * 501})


def test_a_people_pick_list_is_at_most_20() -> None:
    wire.UserPicks.model_validate({'picks': [sample(wire.UserPick)] * 20})
    with pytest.raises(ValidationError):
        wire.UserPicks.model_validate({'picks': [sample(wire.UserPick)] * 21})


def test_a_copy_is_at_most_2000_photos_and_a_removal_names_one() -> None:
    wire.SharedCopy.model_validate({'from_project': 'p', 'image_ids': ['a'] * 2_000})
    with pytest.raises(ValidationError):
        wire.SharedCopy.model_validate({'from_project': 'p', 'image_ids': ['a'] * 2_001})
    with pytest.raises(ValidationError):
        wire.SharedRemove.model_validate({'image_ids': []})


def test_the_chapter_error_codes_are_in_the_error_code_list() -> None:
    codes = set(get_args(ErrorCode))
    assert {
        'share_not_found', 'share_expired', 'share_password_locked', 'share_public_url_missing',
        'share_needs_https', 'share_this_device_only', 'share_slug_taken',
        'share_slug_needs_password', 'share_details_refused', 'share_self', 'share_unknown_user',
        'share_zip_stale', 'share_zip_too_big', 'share_zip_limit', 'share_picture_busy',
        'share_upload_limit', 'share_comment_refused', 'share_role_missing', 'share_password_wrong',
    } <= codes  # fmt: skip
    assert 'share_lan_only' not in codes


def test_the_models_are_exported_to_the_library_contract() -> None:
    schemas = json_models()
    for model in WIRE_MODELS:
        assert model.__name__ in schemas, model.__name__


def json_models() -> dict[str, Any]:
    import json

    return json.loads(export.render_library_models_json())['components']['schemas']


# --- the words and the empty routers ----------------------------------------------------


def test_the_words_cover_every_details_choice_and_role_once() -> None:
    from src.domain import share_words as words

    assert [w.value for w in words.DETAILS_WORDS] == list(get_args(wire.ShareDetails))
    assert [w.value for w in words.ROLE_WORDS] == list(get_args(wire.ShareRole))
    for w in (*words.DETAILS_WORDS, *words.ROLE_WORDS):
        assert w.label
        assert w.help
    assert words.DEFAULT_EXPIRY_DAYS in words.EXPIRY_DAYS
    assert [words.expiry_label(d) for d in (1, 30, 365)] == ['1 day', '30 days', '1 year']


def test_every_example_details_word_is_a_served_choice_example() -> None:
    from src.domain import share_words as words

    coarse = next(w for w in words.DETAILS_WORDS if w.value == 'coarse')
    assert sample(wire.DetailsChoice)['label'] == coarse.label
    assert sample(wire.RoleChoice)['label'] == next(
        w.label for w in words.ROLE_WORDS if w.value == 'contributor'
    )


def test_the_sharing_routers_mount_under_their_prefixes_and_every_route_is_classified() -> None:
    from fastapi import FastAPI

    from src.routers._access import route_class
    from src.routers.curation._mounting import (
        curation_scoped_routers,
        mount_all_curation_routers,
        mount_sharing,
    )
    from src.routers.curation.sharing import account, link, owner, recipient

    assert owner.router in curation_scoped_routers()
    assert owner.router.prefix == '/library'
    assert [
        r.prefix
        for r in (
            recipient.router,
            link.router,
            account.router,
            account.notifications_router,
            account.server_router,
        )
    ] == ['/shared', '/s', '/account', '/notifications', '/server']
    app = FastAPI()
    mount_sharing(app, '/curation')
    assert not [r for r in app.routes if getattr(r, 'path', '').startswith('/curation')]

    full = FastAPI()
    mount_all_curation_routers(full)
    held = [
        (method.upper(), path)
        for path, item in full.openapi()['paths'].items()
        for method, op in item.items()
        if any(tag.startswith('Sharing') for tag in op.get('tags', []))
    ]
    assert held
    homes = ('/curation/projects/{project}/library/', '/curation/shared/', '/curation/s/')
    assert not [
        r
        for r in held
        if r[1] != '/curation/shared'
        and not r[1].startswith(
            (*homes, '/curation/account/', '/curation/notifications/', '/curation/server/')
        )
    ]
    assert not [r for r in held if route_class(*r) is None]
