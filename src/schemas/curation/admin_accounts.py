"""Wire models of the admin's people and source-folder routes (chapter 13, INTERFACE section 8).

Routes: ``/curation/admin/users...`` and ``/curation/admin/source_roots``. The rules of
``accounts.py`` hold here too: wire ids only, served labels, answers with every field required.
A patch leaves out what it does not change; ``quota_bytes`` set to null removes the limit.
"""

from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from src.domain.access import Role, UserState
from src.domain.account_words import SETUP_LINK_SHOWN_ONCE
from src.schemas.curation.accounts import (
    USER_ID,
    AccountPageQuery,
    LabelledChoice,
    email_shape,
    name_shape,
)
from src.schemas.curation.library_organise import (
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)


SETUP_LINK = 'https://photos.example.test:5184/setup/' + 'x' * 43
SETUP_EXPIRES = '2026-12-04T09:30:00Z'
ROOT_NAME = r'^[a-z0-9_-]{1,64}$'
MAX_ROOTS = 200


class AdminUsersQuery(AccountPageQuery):
    """``GET /admin/users``."""

    model_config = example(state='active', q='anna', limit=50)

    state: UserState | None = None
    q: str | None = Field(default=None, max_length=200, description='Part of a name or an email.')


class AdminUserView(LibraryResponse):
    """One person as an admin sees them. `owner_protected` tells the screen which acts to leave out."""

    model_config = example(
        user_id=USER_ID,
        email='ben@example.test',
        display_name='Ben',
        role='user',
        role_label='Member',
        state='active',
        state_label='Active',
        is_owner=False,
        owner_protected=False,
        setup_link_allowed=True,
        require_passkey=False,
        has_password=True,
        passkey_count=0,
        oidc_linked=False,
        quota_bytes=200_000_000_000,
        used_bytes=48_000_000_000,
        library_count=2,
        photo_count=12_400,
        source_roots=['family'],
        created_at='2026-11-20T10:00:00Z',
        last_sign_in_at='2026-12-01T08:00:00Z',
        disabled_at=None,
        delete_after=None,
        delete_cancellable=False,
        blocked_reason=None,
    )

    user_id: str
    email: str | None
    display_name: str
    role: Role
    role_label: str
    state: UserState
    state_label: str
    is_owner: bool
    owner_protected: bool = Field(
        description='The install owner: no role, state, deletion or setup-link change is offered.'
    )
    setup_link_allowed: bool
    require_passkey: bool
    has_password: bool
    passkey_count: int
    oidc_linked: bool
    quota_bytes: int | None = Field(description='Null: no limit.')
    used_bytes: int
    library_count: int = Field(description='Libraries and workspaces the person owns.')
    photo_count: int
    source_roots: list[str] = Field(description='Source folders this person may ingest from.')
    created_at: str
    last_sign_in_at: str | None
    disabled_at: str | None
    delete_after: str | None = Field(
        description='When state is `deleting`: the day it is carried out.'
    )
    delete_cancellable: bool = Field(
        description='State is `deleting` and the grace is not over: the deletion can still be '
        'cancelled.'
    )
    blocked_reason: str | None = Field(
        description='A sentence naming the libraries a delete is waiting on, once the day has passed and '
        'a library is still there (a model it shares with a library that is not theirs, or a running job); '
        'null otherwise.'
    )


class AdminUserPage(LibraryResponse):
    model_config = example(
        users=[sample(AdminUserView)],
        role_options=[
            {'value': 'user', 'label': 'Member'},
            {'value': 'admin', 'label': 'Administrator'},
        ],
        state_options=[
            {'value': 'active', 'label': 'Active'},
            {'value': 'disabled', 'label': 'Disabled'},
        ],
        next_cursor=None,
    )

    users: list[AdminUserView]
    role_options: list[LabelledChoice] = Field(
        default_factory=list, description='The roles a person can be given, with words.'
    )
    state_options: list[LabelledChoice] = Field(
        default_factory=list,
        description='The states an administrator can set (`active`, `disabled`), with words.',
    )
    next_cursor: str | None


class AdminUserCreate(LibraryWire):
    """``POST /admin/users`` (step-up): the person is `pending` until they use the setup link."""

    model_config = example(
        email='ben@example.test',
        display_name='Ben',
        role='user',
        quota_bytes=200_000_000_000,
        require_passkey=False,
    )

    email: str = Field(min_length=3, max_length=320)
    display_name: str = Field(min_length=1, max_length=200)
    role: Role = 'user'
    quota_bytes: int | None = Field(default=None, ge=0, description='Null: no limit.')
    require_passkey: bool = False

    @field_validator('email')
    @classmethod
    def _email_shape(cls, value: str) -> str:
        return email_shape(value)

    @field_validator('display_name')
    @classmethod
    def _display_name(cls, value: str) -> str:
        return name_shape(value)


class AdminUserCreated(LibraryResponse):
    """The one answer that carries a setup link; it is never served again."""

    model_config = example(
        user=sample(AdminUserView),
        setup_link=SETUP_LINK,
        setup_expires_at=SETUP_EXPIRES,
        warning=SETUP_LINK_SHOWN_ONCE,
    )

    user: AdminUserView
    setup_link: str
    setup_expires_at: str
    warning: str = Field(
        default=SETUP_LINK_SHOWN_ONCE, description='The words that say the link is shown once.'
    )


class AdminUserPatch(LibraryWire):
    """``PATCH /admin/users/{user_id}`` (step-up). A field left out is unchanged; `quota_bytes`
    set to null removes the limit. The owner's role and state are refused (409 `owner_protected`)."""

    model_config = example(quota_bytes=500_000_000_000, require_passkey=True)

    role: Role | None = None
    quota_bytes: int | None = Field(default=None, ge=0)
    state: Literal['active', 'disabled'] | None = None
    display_name: str | None = Field(default=None, max_length=200)
    require_passkey: bool | None = None

    @field_validator('display_name')
    @classmethod
    def _display_name(cls, value: str | None) -> str | None:
        return None if value is None else name_shape(value)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set:
            raise ValueError('give at least one field to change')
        return self


class SetupLinkAnswer(LibraryResponse):
    """``POST /admin/users/{user_id}/setup_link``: an earlier unused link stops working."""

    model_config = example(
        setup_link=SETUP_LINK,
        setup_expires_at=SETUP_EXPIRES,
        queued=False,
        warning=SETUP_LINK_SHOWN_ONCE,
    )

    setup_link: str | None = Field(
        default=None,
        description='The link, shown once; null when it was sent by email (``queued``).',
    )
    setup_expires_at: str
    queued: bool = Field(
        default=False,
        description='True when the link went into the email outbox: the answer never holds it.',
    )
    warning: str | None = Field(
        default=SETUP_LINK_SHOWN_ONCE,
        description='The words that say the link is shown once; null when it was sent by email.',
    )


class SourceRootOption(LibraryResponse):
    """A source folder the server offers, by the name the install gave it."""

    model_config = example(root_name='family', label='family', granted_count=2)

    root_name: str
    label: str
    granted_count: int = Field(description='People who may ingest from it.')


class SourceRootOptions(LibraryResponse):
    """``GET /admin/source_roots``."""

    model_config = example(roots=[sample(SourceRootOption)])

    roots: list[SourceRootOption]


class SourceRootGrant(LibraryWire):
    """``PUT /admin/users/{user_id}/source_roots`` (step-up): the full list this person may use."""

    model_config = example(root_names=['family'])

    root_names: list[str] = Field(max_length=MAX_ROOTS)

    @field_validator('root_names')
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        for name in value:
            if not re.fullmatch(ROOT_NAME, name):
                raise ValueError(f'{name!r} is not a source folder name')
        if len(set(value)) != len(value):
            raise ValueError('a source folder is named once')
        return value


WIRE_MODELS = collect_wire_models(__name__, globals())
