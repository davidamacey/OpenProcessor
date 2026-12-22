"""Wire models of ``GET`` and ``PATCH /curation/admin/settings``: the server settings (plan 25 card E2).

The section models are the one definition of every setting, its default and its bounds: the answer carries
them, the ``PATCH`` takes them, and the service stores them
(:mod:`src.services.server_settings`). A ``PATCH`` merges each section it names field by field: a field the
request leaves out keeps its stored value (the default while nothing is stored), a field sent as ``null`` is cleared,
and the merged section is validated whole.

The values are the ones the environment reader held before (``src/config/accounts.py``, ``smtp.py``, ``phone.py``,
``media.py``, ``curation.py``), with the same defaults and bounds. Secrets are never here: the mail password and the
provider's client secret stay files.
"""

from __future__ import annotations

from typing import Annotated, Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config.accounts import (
    DEFAULT_OIDC_ADMIN_GROUP,
    DEFAULT_OIDC_BUTTON_TEXT,
    DEFAULT_OIDC_SCOPES,
)
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
from src.config.smtp import is_address, is_plain_host, literal_host_is_private
from src.domain.access import (
    PASSWORD_MIN_LENGTH_CEILING,
    PASSWORD_MIN_LENGTH_DEFAULT,
    PASSWORD_MIN_LENGTH_FLOOR,
)
from src.schemas.curation.accounts import LabelledChoice


SECTIONS: Final = ('sign_in', 'email', 'phones', 'videos', 'exports', 'models')
"""The sections, in the order the screen shows them."""
DEFAULT_EXPORT_KEEP_LAST: Final = 5
MAX_TEXT: Final = 256
"""The longest free text of a setting (an address, a claim name, a button's words)."""
MAX_TURNED_OFF: Final = 200
"""The most models that can be turned off (the most the model catalog lists)."""

Security = Literal['starttls', 'tls', 'none']
Transcode = Literal['nvenc', 'off']
Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT)]


def _blank_to_none(value: object) -> object:
    """A blank text is an unset one (the environment reader's rule)."""
    if isinstance(value, str):
        return value.strip() or None
    return value


class _Section(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)


class SignInSettings(_Section):
    """How people sign in: the password, and a single sign-on provider."""

    password_sign_in: bool = Field(True, description='Whether people may sign in with a password.')
    password_min_length: int = Field(
        PASSWORD_MIN_LENGTH_DEFAULT,
        ge=PASSWORD_MIN_LENGTH_FLOOR,
        le=PASSWORD_MIN_LENGTH_CEILING,
        description='The shortest password a person may set, in characters.',
    )
    oidc_issuer: Text | None = Field(None, description='The provider address; empty is off.')
    oidc_client_id: Text | None = Field(None, description='The client id the provider gave.')
    oidc_scopes: tuple[Text, ...] = Field(
        DEFAULT_OIDC_SCOPES, min_length=1, description='What the server asks the provider for.'
    )
    oidc_role_claim: Text | None = Field(None, description='The claim that sets a role.')
    oidc_quota_claim: Text | None = Field(None, description='The claim that sets a space quota.')
    oidc_admin_group: Text = Field(
        DEFAULT_OIDC_ADMIN_GROUP, description='The group whose members become administrators.'
    )
    oidc_allow_http: bool = Field(
        False, description='Allow a provider on plain http (a provider on this network).'
    )
    oidc_auto_create: bool = Field(
        True, description='Create an account for a person the provider signs in the first time.'
    )
    oidc_button_text: Text = Field(
        DEFAULT_OIDC_BUTTON_TEXT, description='The words on the provider button.'
    )

    @property
    def oidc_enabled(self) -> bool:
        """Single sign-on is on when both the issuer and the client id are set."""
        return bool(self.oidc_issuer and self.oidc_client_id)

    @field_validator(
        'oidc_issuer', 'oidc_client_id', 'oidc_role_claim', 'oidc_quota_claim', mode='before'
    )
    @classmethod
    def _unset_when_blank(cls, value: object) -> object:
        return _blank_to_none(value)

    @field_validator('oidc_scopes')
    @classmethod
    def _asks_for_openid(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if 'openid' not in value:
            raise ValueError('must include openid')
        return value


class _EmailFields(_Section):
    """The mail account's fields and the rules of each field alone."""

    host: Text | None = Field(None, description='The mail server; empty turns email off.')
    port: int | None = Field(
        None,
        ge=1,
        le=65535,
        description='The mail server port; empty is the usual one for the security.',
    )
    security: Security = Field('starttls', description='How the connection is protected.')
    username: Text | None = Field(
        None, description='The account name; empty for a relay that needs none.'
    )
    sender: Text | None = Field(None, description='The address the emails come from.')

    @field_validator('host', 'port', 'username', 'sender', mode='before')
    @classmethod
    def _unset_when_blank(cls, value: object) -> object:
        return _blank_to_none(value)

    @field_validator('host')
    @classmethod
    def _is_a_host(cls, value: str | None) -> str | None:
        if value is not None and not is_plain_host(value):
            raise ValueError('must be a host name or address, nothing else')
        return value

    @field_validator('sender')
    @classmethod
    def _is_an_address(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not is_address(value):
            raise ValueError('must be the sender address, such as photos@example.test')
        return value


class EmailSettings(_EmailFields):
    """The mail account that sends share emails. Empty host: no email is written or sent."""

    @model_validator(mode='after')
    def _account_is_whole(self) -> Self:
        """A half-set account is refused, as the start check was: a host needs a sender, and the rest need a
        host. ``none`` security is only for a server on this network."""
        if self.host is None:
            stray = next(
                (n for n in ('port', 'username', 'sender') if getattr(self, n) is not None), None
            )
            if stray is not None:
                raise ValueError(
                    f'host: must be set, or {stray} cleared: a mail account needs a host'
                )
            return self
        if self.sender is None:
            raise ValueError('sender: must be set when a host is')
        if self.security == 'none' and literal_host_is_private(self.host) is False:
            raise ValueError(
                'security: none is only for a mail server on this network; the host is a public address'
            )
        return self


class EmailChange(_EmailFields):
    """The fields of the mail account a ``PATCH`` sets. The account's rules across fields (a host needs a sender)
    apply to the merged account, not to the fields alone."""


class PhoneSettings(_Section):
    """What the server takes from phones."""

    hints: bool = Field(True, description='Keep what a phone read in its photos.')
    title_drafts: bool = Field(True, description='Take title drafts from phones.')


class VideoSettings(_Section):
    """How videos are prepared for playing."""

    transcode: Transcode = Field(
        'nvenc', description='Whether the graphics card prepares video versions.'
    )


class ExportSettings(_Section):
    """How many finished exports a project keeps."""

    keep_last: int = Field(
        DEFAULT_EXPORT_KEEP_LAST,
        ge=0,
        description='How many finished exports a project keeps; 0 keeps every one.',
    )


class ModelSettings(_Section):
    """Which models are turned off (``GET /models/catalog`` names them)."""

    turned_off: tuple[Text, ...] = Field(
        (PLATE_DETECTOR_MODEL, PLATE_READER_MODEL),
        max_length=MAX_TURNED_OFF,
        description='The models that are off. Work that needs one is not offered.',
    )

    @field_validator('turned_off')
    @classmethod
    def _once(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(names))


class IntBounds(BaseModel):
    """What a number setting accepts and what it is when left out."""

    minimum: int | None
    maximum: int | None
    default: int | None


class SettingWords(BaseModel):
    """The words the screen shows for one field."""

    field: str = Field(description='`section.field`.')
    label: str
    help: str


class SectionWords(BaseModel):
    key: str
    title: str
    help: str


class ServerSettingsOptions(BaseModel):
    """The option lists and limits the screen draws, so it holds none of its own."""

    smtp_security: list[LabelledChoice]
    media_transcode: list[LabelledChoice]
    smtp_default_ports: dict[str, int] = Field(
        description='The port each security uses when `port` is empty.'
    )
    password_min_length: IntBounds
    smtp_port: IntBounds
    export_keep_last: IntBounds
    oidc_default_scopes: list[str]


class ServerSettingsAnswer(BaseModel):
    """``GET`` and the answer of a ``PATCH``: every section with its values, the revision to send back, and the
    words and options the screen shows."""

    revision: int = Field(
        description='`0` while nothing is stored (every default); send it back as `expected_revision`.'
    )
    sign_in: SignInSettings
    email: EmailSettings
    phones: PhoneSettings
    videos: VideoSettings
    exports: ExportSettings
    models: ModelSettings
    sections: list[SectionWords]
    settings: list[SettingWords]
    options: ServerSettingsOptions


class ServerSettingsPatch(BaseModel):
    """Change the fields sent of the sections named; a field left out keeps its stored value, a field sent as
    `null` is cleared. 409 `revision_conflict` when `expected_revision` is not the stored one."""

    model_config = ConfigDict(extra='forbid')

    expected_revision: int = Field(
        ge=0, description='The `revision` of the answer this change is based on.'
    )
    sign_in: SignInSettings | None = None
    email: EmailChange | None = None
    phones: PhoneSettings | None = None
    videos: VideoSettings | None = None
    exports: ExportSettings | None = None
    models: ModelSettings | None = None

    @model_validator(mode='after')
    def _names_a_section(self) -> Self:
        if not self.changes():
            raise ValueError('name at least one section: ' + ', '.join(SECTIONS))
        return self

    def changes(self) -> dict[str, dict[str, Any]]:
        """The fields this request sets, by section; a section named with no field is an empty change."""
        return {
            n: v.model_dump(exclude_unset=True)
            for n in SECTIONS
            if (v := getattr(self, n)) is not None
        }


__all__ = [
    'DEFAULT_EXPORT_KEEP_LAST',
    'SECTIONS',
    'EmailChange',
    'EmailSettings',
    'ExportSettings',
    'IntBounds',
    'ModelSettings',
    'PhoneSettings',
    'SectionWords',
    'ServerSettingsAnswer',
    'ServerSettingsOptions',
    'ServerSettingsPatch',
    'SettingWords',
    'SignInSettings',
    'VideoSettings',
]
