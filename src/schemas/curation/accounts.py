"""Wire models of the sign-in, the account and the audit log (chapter 13, INTERFACE section 8).

Routes: ``/curation/auth/...`` and ``/curation/account/...``. Rules the models keep:

- ids are wire ids (the ``id`` uuid as a string, or an opaque flow id), never an integer key, and no
  answer holds a secret except ``ApiKeyCreated.secret`` (shown once) and what a passkey ceremony
  needs;
- every label, sentence and option list is served here, so the screens write none of them
  (``src.domain.account_words``);
- requests refuse an unknown field; answers mark every field required in the exported schema;
- a list is keyset-paged: ``next_cursor`` is null at the end and ``limit`` is at most 200.

Each model carries one example; the frontend stubs use them. ``WIRE_MODELS`` lists the models for
the exporter (``contracts/openapi/library_models.json``).
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from src.domain.access import (
    MAX_PAGE,
    AuditKind,
    AuditOutcome,
    AuthMethod,
    Role,
    Scope,
    SessionState,
    SignInMethod,
)
from src.domain.account_words import (
    API_KEY_SHOWN_ONCE,
    LOGIN_MESSAGES,
    PASSWORD_HINT,
    SESSION_KIND_LABELS,
)
from src.domain.ui_preferences import MAX_SIDEBAR_GROUPS, SIDEBAR_GROUP_PATTERN, TILE_RUNGS
from src.schemas.curation.library_organise import (
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.wire_base import examples


USER_ID = '0192f3a8-6b1c-7d2e-9a40-5c1e8b7f2d31'
SESSION_ID = '0192f3a9-0c4e-7a15-8b62-3d9f1a6e4c50'
PASSKEY_ID = '0192f3a9-5e21-7f08-a3c7-9b04d2e8f165'
API_KEY_ID = '0192f3aa-1d77-7b39-8e5a-6f20c4a9d3b2'
PROJECT_ID = '0192f3a7-9a02-7c64-b1d8-2e5f7a3c9d04'
AUDIT_ID = '0192f3ab-4f10-7e83-9c26-1a7d5b0e8f49'
FLOW_ID = '0192f3ac-2b95-7d41-a6f3-8c1e4d9a7b60'
EXAMPLE_PHRASE = 'an example phrase, not a real one'
EXAMPLE_NEW_PHRASE = 'a much longer example phrase than before'
EXAMPLE_KEY = 'op_k3Jd9fQa_' + 'x' * 43
NOW = '2026-12-01T09:30:00Z'
LATER = '2026-12-01T09:40:00Z'

MAX_NAME_BYTES = 100
MAX_PASSWORD_CHARS = 1_024
"""A submitted password is cut here; the service answers ``password_too_long`` above 256 characters."""
_EMAIL = re.compile(r'^[^@\s]+@[^@\s]+$')

_REASON = 'The served words for a method that is not offered; null when it is.'


def name_shape(value: str) -> str:
    value = value.strip()
    if not value or len(value.encode()) > MAX_NAME_BYTES:
        raise ValueError(f'a name is 1 to {MAX_NAME_BYTES} bytes')
    return value


def email_shape(value: str) -> str:
    value = value.strip()
    if len(value) > 320 or not _EMAIL.match(value):
        raise ValueError('not an email address')
    return value


class LabelledChoice(LibraryResponse):
    """One option of a served list: the value the API takes and the words the screen shows."""

    model_config = example(value='library.read', label='Read your libraries')

    value: str
    label: str


class ScopeOption(LibraryResponse):
    """One scope a key may hold, with words."""

    model_config = example(
        scope='library.read',
        label='Read libraries',
        help='List and open photos, albums and people.',
    )

    scope: Scope
    label: str
    help: str


class AccountPageQuery(LibraryWire):
    """The paging query of the account and admin lists."""

    model_config = example(cursor=None, limit=50)

    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=50, ge=1, le=MAX_PAGE)


class AuditQuery(AccountPageQuery):
    """``GET /admin/audit``: filters by kind, person and time."""

    model_config = ConfigDict(
        **example(kind='sign_in_failed', user_id=USER_ID, cursor=None, limit=50),
        populate_by_name=True,
    )

    kind: AuditKind | None = None
    user_id: str | None = Field(default=None, description='Rows about this person.')
    from_: str | None = Field(
        default=None, alias='from', description='ISO date-time, UTC: rows at or after it.'
    )
    to: str | None = Field(default=None, description='ISO date-time, UTC: rows before it.')


# --- sign-in -------------------------------------------------------------------------------


class AuthMethodOffer(LibraryResponse):
    """One way to sign in and whether this server offers it now."""

    model_config = example(
        method='passkey',
        label='Sign in with a passkey',
        offered=False,
        reason_code='passkey_unavailable',
        reason='Passkeys need the address set in OP_PUBLIC_URL over HTTPS, or http://localhost.',
        button_text=None,
        failure_message='The passkey was not accepted. Try again, or use another way to sign in.',
    )

    method: SignInMethod
    label: str
    offered: bool
    reason_code: str | None = Field(default=None, description='The refusal code behind `reason`.')
    reason: str | None = Field(default=None, description=_REASON)
    button_text: str | None = Field(
        default=None, description='The provider button text of single sign-on; else null.'
    )
    failure_message: str | None = Field(
        default=None,
        description=(
            'The words to show when the browser step of this method ends without an answer '
            '(a passkey prompt dismissed, a provider page closed); null for a password.'
        ),
    )


class AuthStatus(LibraryResponse):
    """``GET /auth/status``: what the sign-in page needs before anyone is known."""

    model_config = example(
        setup_required=False,
        setup_message=None,
        methods=[
            {
                'method': 'password',
                'label': 'Sign in',
                'offered': True,
                'reason_code': None,
                'reason': None,
                'button_text': None,
                'failure_message': None,
            },
            {
                'method': 'passkey',
                'label': 'Sign in with a passkey',
                'offered': True,
                'reason_code': None,
                'reason': None,
                'button_text': None,
                'failure_message': None,
            },
        ],
        account_help='No account yet? Ask the person who runs this server to invite you.',
        password_min_length=8,
        password_max_length=256,
        secure_context=True,
        messages={
            'oidc_failed': 'Single sign-on did not complete. Try again, or use another way to sign in.'
        },
    )

    setup_required: bool = Field(description='The install owner has not been set up yet.')
    setup_message: str | None = Field(
        description='When `setup_required`: the sentence naming the command to run on the server.'
    )
    methods: list[AuthMethodOffer]
    account_help: str = Field(description='One line for a person with no account: who to ask.')
    password_min_length: int
    password_max_length: int
    secure_context: bool = Field(
        description='False when this request did not arrive over HTTPS or on localhost.'
    )
    messages: dict[str, str] = Field(
        default_factory=lambda: dict(LOGIN_MESSAGES),
        description=(
            'The sentence of each code that `/login?error=<code>` can carry back from a '
            'provider round trip, keyed by the code.'
        ),
    )


class LoginRequest(LibraryWire):
    """``POST /auth/login``."""

    model_config = examples({'email': 'anna@example.test', 'password': EXAMPLE_PHRASE})

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)

    @field_validator('email')
    @classmethod
    def _email_shape(cls, value: str) -> str:
        return email_shape(value)


class UserSelf(LibraryResponse):
    """The signed-in person, as the screens need them."""

    model_config = example(
        user_id=USER_ID,
        email='anna@example.test',
        display_name='Anna',
        role='admin',
        role_label='Administrator',
        is_owner=True,
        has_password=True,
        has_pin=False,
        passkey_count=1,
        require_passkey=False,
    )

    user_id: str
    email: str | None
    display_name: str
    role: Role
    role_label: str
    is_owner: bool
    has_password: bool
    has_pin: bool
    passkey_count: int
    require_passkey: bool


SessionKind = Literal['session', 'key']
"""What the caller signed in with: a cookie session, or an API key (a person's, a job's or a service's)."""


class SessionInfo(LibraryResponse):
    """``GET /auth/session`` and the answer of every sign-in: the person and this session.

    A key calls ``GET /auth/session`` too (``kind`` is ``key``): it has no session, so the session part
    (``session_id``, ``auth_method``, the expiries) is null and ``scopes`` are the key's own. ``user`` is
    the person the key acts for; a service key acts for no person and is refused (403).
    """

    model_config = example(
        kind='session',
        kind_label='Signed in on this device',
        user=sample(UserSelf),
        session_id=SESSION_ID,
        auth_method='password',
        auth_method_label='Password',
        scopes=['library.read', 'library.write', 'upload', 'curation.read', 'admin'],
        expires_at='2027-03-01T09:30:00Z',
        idle_expires_at='2026-12-15T09:30:00Z',
        reauth_until=None,
        elevated_until=None,
        reauth_methods=[
            {
                'method': 'password',
                'label': 'Password',
                'offered': True,
                'reason_code': None,
                'reason': None,
                'button_text': None,
                'failure_message': None,
            }
        ],
    )

    kind: SessionKind = Field(
        default='session', description='`session` for a cookie session, `key` for an API key.'
    )
    kind_label: str = Field(
        default=SESSION_KIND_LABELS['session'],
        description='`kind` in words, for a screen or a script.',
    )
    user: UserSelf
    session_id: str | None = Field(description='The session; null for a key.')
    auth_method: AuthMethod | None = Field(description='How the session was made; null for a key.')
    auth_method_label: str | None
    scopes: list[Scope]
    expires_at: str | None = Field(description='The session ends then regardless; null for a key.')
    idle_expires_at: str | None = Field(description='Null for a key.')
    reauth_until: str | None = Field(
        description='Step-up is fresh until then; null when it is not, and for a key.'
    )
    elevated_until: str | None = Field(
        description='The locked folder is open until then; null when it is not.'
    )
    reauth_methods: list[AuthMethodOffer] = Field(
        default_factory=list,
        description='The ways this person can confirm who they are again, for the step-up dialog.',
    )


class SessionView(LibraryResponse):
    """One session in the list of a person's sessions."""

    model_config = example(
        session_id=SESSION_ID,
        current=True,
        state='current',
        state_label='This device',
        auth_method='password',
        auth_method_label='Password',
        device='Firefox on Linux',
        address='192.168.1.20',
        created_at=NOW,
        last_seen_at=NOW,
        expires_at='2027-03-01T09:30:00Z',
        revoked_at=None,
        revoked_label=None,
    )

    session_id: str
    current: bool
    state: SessionState
    state_label: str
    auth_method: AuthMethod
    auth_method_label: str
    device: str = Field(
        description='A served label made from the browser and system, not the raw agent.'
    )
    address: str | None
    created_at: str
    last_seen_at: str
    expires_at: str
    revoked_at: str | None
    revoked_label: str | None = Field(description='Why it ended, in words; null while it lasts.')


class SessionPage(LibraryResponse):
    model_config = example(sessions=[sample(SessionView)], next_cursor=None)

    sessions: list[SessionView]
    next_cursor: str | None


class ReauthRequest(LibraryWire):
    """``POST /auth/reauth`` (a password step-up)."""

    model_config = examples({'password': EXAMPLE_PHRASE})

    password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)


class LogoutAnswer(LibraryResponse):
    """``POST /auth/logout``: the cookie is cleared; a provider session may need its own end."""

    model_config = example(end_session_url=None)

    end_session_url: str | None = Field(
        description="The provider's end-session address to send the browser to; null when none."
    )


# --- setup link and passkeys ---------------------------------------------------------------


class SetupInfo(LibraryResponse):
    """``GET /auth/setup/{token}``: what a person sees before choosing a way to sign in."""

    model_config = example(
        display_name='Ben',
        email='ben@example.test',
        email_editable=False,
        methods=[sample(AuthMethodOffer)],
        expires_at='2026-12-04T09:30:00Z',
        password_min_length=8,
        password_max_length=256,
        require_passkey=False,
        password_hint=PASSWORD_HINT,
    )

    display_name: str
    email: str | None
    email_editable: bool = Field(description='False when the admin who made the account set it.')
    methods: list[AuthMethodOffer]
    expires_at: str
    password_min_length: int
    password_max_length: int
    require_passkey: bool = Field(description='This person must set up a passkey, not a password.')
    password_hint: str = Field(
        default=PASSWORD_HINT, description='One line of help under the new-password field.'
    )


class SetupProfile(LibraryWire):
    """The profile a person types on the setup page, shared by the password and passkey ways."""

    display_name: str | None = Field(default=None, max_length=200)
    email: str | None = Field(default=None, description='Only when `SetupInfo.email_editable`.')

    @field_validator('display_name')
    @classmethod
    def _display_name(cls, value: str | None) -> str | None:
        return None if value is None else name_shape(value)

    @field_validator('email')
    @classmethod
    def _email_shape(cls, value: str | None) -> str | None:
        return None if value is None else email_shape(value)


class SetupPasswordRequest(SetupProfile):
    """``POST /auth/setup/{token}/password``."""

    model_config = examples({'password': EXAMPLE_PHRASE, 'display_name': 'Ben'})

    password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)


class PasskeyOptions(LibraryResponse):
    """The options of a WebAuthn ceremony (registration, sign-in or step-up).

    ``options`` is the object the browser gives to ``navigator.credentials`` (parsed by
    ``@simplewebauthn/browser``); ``flow_id`` comes back with the answer.
    """

    model_config = example(
        flow_id=FLOW_ID,
        options={'challenge': 'Zm9v', 'rpId': 'photos.example.test', 'timeout': 300000},
    )

    flow_id: str
    options: dict[str, Any]


class PasskeyVerifyRequest(LibraryWire):
    """The browser's answer to a ceremony, with the flow it belongs to."""

    model_config = example(flow_id=FLOW_ID, credential={'id': 'AQID', 'type': 'public-key'})

    flow_id: str = Field(min_length=1, max_length=64)
    credential: dict[str, Any]


class SetupPasskeyVerifyRequest(PasskeyVerifyRequest, SetupProfile):
    """``POST /auth/setup/{token}/passkey/verify``: the ceremony answer and the profile typed on the setup page."""

    model_config = example(
        flow_id=FLOW_ID,
        credential={'id': 'AQID', 'type': 'public-key'},
        display_name='Ben',
        email='ben@example.test',
    )


class PasskeyView(LibraryResponse):
    model_config = example(
        passkey_id=PASSKEY_ID,
        name='Anna phone',
        created_at=NOW,
        last_used_at=None,
        transports=['internal', 'hybrid'],
        backed_up=True,
        synced_label='Synced across your devices',
    )

    passkey_id: str
    name: str
    created_at: str
    last_used_at: str | None
    transports: list[str]
    backed_up: bool
    synced_label: str | None = Field(description='In words, when the passkey is synced; else null.')


class PasskeyPage(LibraryResponse):
    model_config = example(
        passkeys=[sample(PasskeyView)],
        next_cursor=None,
        sync_help='A passkey that is synced is kept by your phone or browser account, so it also works '
        'on your other devices.',
    )

    passkeys: list[PasskeyView]
    next_cursor: str | None
    sync_help: str = Field(
        description='What a synced passkey is and why a second one is worth adding.'
    )


class PasskeyPatch(LibraryWire):
    """``PATCH /account/passkeys/{passkey_id}``: rename."""

    model_config = example(name='Anna laptop')

    name: str = Field(min_length=1, max_length=MAX_NAME_BYTES)

    @field_validator('name')
    @classmethod
    def _name_bytes(cls, value: str) -> str:
        return name_shape(value)


# --- account -------------------------------------------------------------------------------


class AccountView(LibraryResponse):
    """``GET /account``."""

    model_config = example(
        user=sample(UserSelf),
        email_editable=True,
        sign_in_methods=[{'value': 'password', 'label': 'Email and password'}],
        created_at=NOW,
        last_sign_in_at=NOW,
        password_changed_at=None,
        password_hint=PASSWORD_HINT,
    )

    user: UserSelf
    email_editable: bool = Field(
        description='A person who signs in through a provider cannot change it.'
    )
    sign_in_methods: list[LabelledChoice] = Field(
        description='The ways this person can sign in now.'
    )
    created_at: str
    last_sign_in_at: str | None
    password_changed_at: str | None
    password_hint: str = Field(
        default=PASSWORD_HINT, description='One line of help under the new-password field.'
    )


class AccountPatch(LibraryWire):
    """``PATCH /account``: the name, and the email of a password account (step-up)."""

    model_config = example(display_name='Anna M')

    display_name: str | None = Field(default=None, max_length=200)
    email: str | None = None

    @field_validator('display_name')
    @classmethod
    def _display_name(cls, value: str | None) -> str | None:
        return None if value is None else name_shape(value)

    @field_validator('email')
    @classmethod
    def _email_shape(cls, value: str | None) -> str | None:
        return None if value is None else email_shape(value)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set:
            raise ValueError('give a name or an email to change')
        return self


class PasswordChange(LibraryWire):
    """``POST /account/password``: every other session ends."""

    model_config = examples(
        {
            'current_password': EXAMPLE_PHRASE,
            'new_password': EXAMPLE_NEW_PHRASE,
        }
    )

    current_password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)
    new_password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)


# --- API keys ------------------------------------------------------------------------------


class ApiKeyCreate(LibraryWire):
    """``POST /account/api_keys`` (step-up)."""

    model_config = example(
        name='Backup script',
        scopes=['library.read', 'upload'],
        project_id=PROJECT_ID,
        expires_at='2027-12-01T00:00:00Z',
    )

    name: str = Field(min_length=1, max_length=MAX_NAME_BYTES)
    scopes: list[Scope] = Field(min_length=1, max_length=8)
    project_id: str | None = Field(
        default=None, description='Limit the key to one library of yours; null is all of them.'
    )
    expires_at: str | None = Field(
        default=None, description='ISO date-time, UTC; null never expires.'
    )

    @field_validator('name')
    @classmethod
    def _name_bytes(cls, value: str) -> str:
        return name_shape(value)

    @field_validator('scopes')
    @classmethod
    def _no_repeats(cls, value: list[Scope]) -> list[Scope]:
        if len(set(value)) != len(value):
            raise ValueError('a scope is named once')
        return value


class ApiKeyView(LibraryResponse):
    """A key as listed: the prefix identifies it, the secret is never served again."""

    model_config = example(
        key_id=API_KEY_ID,
        name='Backup script',
        prefix='k3Jd9fQa',
        scopes=['library.read', 'upload'],
        project_id=PROJECT_ID,
        project_name='Holiday',
        state='active',
        state_label='In use',
        created_at=NOW,
        last_used_at=None,
        expires_at='2027-12-01T00:00:00Z',
        revoked_at=None,
    )

    key_id: str
    name: str
    prefix: str = Field(min_length=8, max_length=8)
    scopes: list[Scope]
    project_id: str | None
    project_name: str | None
    state: str = Field(description='`active`, `expired` or `revoked`.')
    state_label: str
    created_at: str
    last_used_at: str | None
    expires_at: str | None
    revoked_at: str | None


class ApiKeyCreated(LibraryResponse):
    """The one answer that carries the secret of a key; it is never served again."""

    model_config = examples(
        {'key': sample(ApiKeyView), 'secret': EXAMPLE_KEY, 'warning': API_KEY_SHOWN_ONCE}
    )

    key: ApiKeyView
    secret: str = Field(description='`op_<prefix>_<secret>`; shown once.')
    warning: str = Field(
        default=API_KEY_SHOWN_ONCE, description='The words that say the secret is shown once.'
    )


class ApiKeyPage(LibraryResponse):
    model_config = example(
        keys=[sample(ApiKeyView)],
        scope_options=[sample(ScopeOption)],
        library_options=[{'value': PROJECT_ID, 'label': 'Holiday'}],
        next_cursor=None,
    )

    keys: list[ApiKeyView]
    scope_options: list[ScopeOption] = Field(
        description='The scopes this person may give a key (an admin scope only for an admin).'
    )
    library_options: list[LabelledChoice] = Field(
        default_factory=list,
        description='The libraries this person owns (`value` is the wire id), for the optional limit.',
    )
    next_cursor: str | None


# --- the locked folder's PIN ---------------------------------------------------------------


class PinSet(LibraryWire):
    """``PUT /account/pin`` (step-up): set or reset; locked photos stay locked."""

    model_config = example(pin='482913')

    pin: str = Field(pattern=r'^[0-9]{6}$', description='Six digits.')


class PinUnlock(LibraryWire):
    """``POST /account/locked/unlock``."""

    model_config = example(pin='482913')

    pin: str = Field(pattern=r'^[0-9]{6}$', description='Six digits.')


class ElevationView(LibraryResponse):
    """The locked folder's state after an unlock or a lock; `elevated_until` is the only clock."""

    model_config = example(elevated=True, elevated_until=LATER, seconds_left=600, sentence=None)

    elevated: bool
    elevated_until: str | None
    seconds_left: int = Field(ge=0)
    sentence: str | None = Field(description='In words, when the folder is shut; else null.')


# --- usage and activity --------------------------------------------------------------------


class UsageView(LibraryResponse):
    """``GET /account/usage``."""

    model_config = example(
        used_bytes=48_000_000_000,
        quota_bytes=200_000_000_000,
        bytes_left=152_000_000_000,
        fraction=0.24,
        sentence='48 GB of 200 GB used',
    )

    used_bytes: int = Field(ge=0)
    quota_bytes: int | None = Field(description='Null: no limit.')
    bytes_left: int | None
    fraction: float | None = Field(description='Used over the quota; null without a limit.')
    sentence: str


# --- interface preferences -----------------------------------------------------------------


TileRung = Annotated[int, Field(ge=0, lt=TILE_RUNGS)]
"""A rung of the tile-size ladder: 0 the smallest tiles, 4 the largest."""
SidebarGroup = Annotated[str, Field(pattern=SIDEBAR_GROUP_PATTERN)]


class TileSizeRungs(LibraryResponse):
    """The rung each family of grids draws its tiles at."""

    model_config = example(timeline=2, search=3, collections=1, people=2, duplicates=2, workspace=4)

    timeline: TileRung = Field(
        description='The photo timeline and the photo lists of a person or album.'
    )
    search: TileRung = Field(description='Search results and the other flat photo lists.')
    collections: TileRung = Field(description='Albums, events, memories and the other cover grids.')
    people: TileRung = Field(description='People and their faces.')
    duplicates: TileRung = Field(description='Groups of duplicates.')
    workspace: TileRung = Field(description='The workspace grids: images, clusters and detections.')


class TileSizeRungsPatch(LibraryWire):
    """The families to change; a family left out keeps its rung."""

    model_config = example(search=3)

    timeline: TileRung | None = None
    search: TileRung | None = None
    collections: TileRung | None = None
    people: TileRung | None = None
    duplicates: TileRung | None = None
    workspace: TileRung | None = None


class SidebarPreferences(LibraryResponse):
    """What the library sidebar remembers."""

    model_config = example(collapsed_groups=['utilities'])

    collapsed_groups: list[SidebarGroup] = Field(
        max_length=MAX_SIDEBAR_GROUPS, description='The ids of the groups the person folded.'
    )


class SidebarPreferencesPatch(LibraryWire):
    """The sidebar keys to change."""

    model_config = example(collapsed_groups=['utilities', 'server'])

    collapsed_groups: list[SidebarGroup] | None = Field(default=None, max_length=MAX_SIDEBAR_GROUPS)

    @field_validator('collapsed_groups')
    @classmethod
    def _each_once(cls, groups: list[str] | None) -> list[str] | None:
        if groups is not None and len(set(groups)) != len(groups):
            raise ValueError('name each group once')
        return groups


class UiPreferences(LibraryResponse):
    """``GET /account/ui_preferences``: how the screens look to this person, on every device. A choice never
    made is the default (the middle tile rung, no sidebar group folded)."""

    model_config = example(
        tile_size=sample(TileSizeRungs),
        sidebar=sample(SidebarPreferences),
    )

    tile_size: TileSizeRungs
    sidebar: SidebarPreferences


class UiPreferencesPatch(LibraryWire):
    """``PATCH /account/ui_preferences``: the keys named change and every other keeps its value. A key outside
    the list, or a value of the wrong shape, is a 422."""

    model_config = example(tile_size=sample(TileSizeRungsPatch))

    tile_size: TileSizeRungsPatch | None = None
    sidebar: SidebarPreferencesPatch | None = None

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        named = {
            name
            for area in (self.tile_size, self.sidebar)
            if area is not None
            for name in area.model_fields_set
            if getattr(area, name) is not None
        }
        if not named:
            raise ValueError('give at least one preference to change')
        return self


class AuditEventView(LibraryResponse):
    """One row of the audit log; names are resolved when read, never stored."""

    model_config = example(
        event_id=AUDIT_ID,
        at=NOW,
        kind='sign_in',
        kind_label='Signed in',
        outcome='ok',
        outcome_label='Done',
        actor_user_id=USER_ID,
        actor_name='Anna',
        subject_user_id=None,
        subject_name=None,
        project_id=None,
        address='192.168.1.20',
        device='Firefox on Linux',
        summary='Anna signed in with a password.',
        detail={'method': 'password'},
    )

    event_id: str
    at: str
    kind: AuditKind
    kind_label: str
    outcome: AuditOutcome
    outcome_label: str
    actor_user_id: str | None
    actor_name: str | None
    subject_user_id: str | None
    subject_name: str | None
    project_id: str | None
    address: str | None
    device: str
    summary: str
    detail: dict[str, Any] = Field(description='Codes, counts and public ids only.')


class AuditPage(LibraryResponse):
    model_config = example(
        events=[sample(AuditEventView)],
        kind_options=[{'value': 'sign_in', 'label': 'Signed in'}],
        next_cursor=None,
        total=1,
        total_capped=False,
    )

    events: list[AuditEventView]
    kind_options: list[LabelledChoice] = Field(
        default_factory=list,
        description='Every kind a row can have, with words, for the kind filter of the log.',
    )
    next_cursor: str | None
    total: int | None = Field(
        default=None,
        description="The first page of the administrator's log: how many rows the filters match, counted "
        "up to a cap; null on later pages and in a person's own activity.",
    )
    total_capped: bool = Field(
        default=False,
        description='True when the log has at least `total` rows: shown as "10,000+".',
    )


# `SetupProfile` is the fields the two setup bodies share, never a body of its own.
WIRE_MODELS = collect_wire_models(__name__, globals(), bases=frozenset({SetupProfile}))
