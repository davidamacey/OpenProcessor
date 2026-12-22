"""Which names the import knows and where each one lands.

A moved setting (``RETIRED_MOVED_ENV`` of ``scripts/lib/retired_env.sh``) gets one entry here in the card that moves
it. A server setting's entry names the section and the field of the server settings the value lands in;
the value is checked by the field's own model (:mod:`src.schemas.curation.admin_settings`), the one definition of its
type and bounds, so a value the environment reader would have refused is refused here too. A name that needs more
than the string (a list the environment wrote with spaces) gives ``parse``.

A fact the installer found on an upgrade, which no ``.env`` held, gets its entry in :func:`installer_facts`.

A project's setting (plan 25 cards E8, E9b) is a :class:`ProjectField`: it lands in every project that has none; E9a's
are :class:`ProfileDocument`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

from src.config.env import parse_bool, parse_int


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel


@dataclass(frozen=True)
class ServerField:
    """A name whose value lands in one field of one section of the server settings."""

    section: str
    field: str
    parse: Callable[[str], Any] | None = None
    """``None``: the string is read by the field's type, as the start read it (:func:`read_value`); a handler
    gives ``parse`` for a name that needs more than that (a list the environment wrote with spaces)."""
    floor: int | None = None
    """A number the 0.7.0 reader raised to this value instead of refusing it (``OP_EXPORT_KEEP_LAST`` below ``0``
    kept every export, which ``0`` means now)."""


@dataclass(frozen=True)
class ProjectField:
    """A name whose value lands in one field of the features of every project that has none yet (plan 25 card E8).

    The value is read as the start read it (a boolean by :func:`~src.config.env.parse_bool`, the probe floor by
    :func:`~src.config.env.parse_float`, the term lists as the comma list the environment held); the field's own model
    then checks it. ``OP_SCORES_ENABLED`` and ``OP_SCORES_SHADOW`` together make the one ``scores`` choice."""

    field: str


@dataclass(frozen=True)
class ProfileDocument:
    """A name whose value becomes a config-store document of every project that has none (plan 25 card E9a): the
    region profile (``OP_REGION_PROFILE*``, ``OP_REGION_DETECTION_<FIELD>``,
    ``OP_ITEM_TEXT_*``) or the prompt packs (``OP_PROMPT_PACK_PATH*``). The fields of the profile are the names that
    start with :data:`~src.services.settings_import.profile_documents.REGION_PREFIX`; those need no line here."""

    kind: Literal['region_profile', 'prompt_pack']


type Handler = ServerField | ProjectField | ProfileDocument


def read_value(name: str, handler: ServerField, model: type[BaseModel], raw: str) -> Any:
    """``raw`` as the start read it: a boolean field by :func:`~src.config.env.parse_bool`, a number field by
    :func:`~src.config.env.parse_int` (raised to ``handler.floor``), anything else as the text it is; ``handler.parse``
    replaces all of it. The field's own model then checks the value. :class:`~src.config.env.EnvError` when the
    reader would have refused it."""
    if handler.parse is not None:
        return handler.parse(raw)
    kinds = {t for t in _types(model.model_fields[handler.field].annotation) if t in (bool, int)}
    text = raw.strip()
    if bool in kinds:
        return parse_bool(name, text)
    if int in kinds:
        number = parse_int(name, text)
        return number if handler.floor is None else max(number, handler.floor)
    return raw


def _types(annotation: Any) -> tuple[Any, ...]:
    """The types an annotation allows (``int | None`` is ``int`` and ``NoneType``)."""
    return get_args(annotation) or (annotation,)


def _choice(raw: str) -> str:
    """A choice written in any case (the environment reader compared them without case)."""
    return raw.strip().lower()


def _no_model(_raw: str) -> list[str]:
    return []


def installer_facts() -> dict[str, Handler]:
    """Names the installer writes to the import file itself. An upgrade from 0.7.0 that holds a supplied
    plate detector turns no model off (``settings_import_keep_plate_models``, scripts/lib/settings_import.sh);
    without it the plate models are off, as on a fresh install."""
    return {'OP_UPGRADE_PLATE_DETECTOR_SUPPLIED': ServerField('models', 'turned_off', _no_model)}


def registered() -> dict[str, Handler]:
    """Every name the import takes."""
    return {**handlers(), **installer_facts()}


def handlers() -> dict[str, Handler]:
    """Every moved name, built fresh on each call (a card adds its lines to the literal, no module holds a
    mutable table)."""
    return {
        'OP_PASSWORD_SIGN_IN': ServerField('sign_in', 'password_sign_in'),
        'OP_PASSWORD_MIN_LENGTH': ServerField('sign_in', 'password_min_length'),
        'OP_OIDC_ISSUER': ServerField('sign_in', 'oidc_issuer'),
        'OP_OIDC_CLIENT_ID': ServerField('sign_in', 'oidc_client_id'),
        'OP_OIDC_SCOPES': ServerField('sign_in', 'oidc_scopes', str.split),
        'OP_OIDC_ROLE_CLAIM': ServerField('sign_in', 'oidc_role_claim'),
        'OP_OIDC_QUOTA_CLAIM': ServerField('sign_in', 'oidc_quota_claim'),
        'OP_OIDC_ADMIN_GROUP': ServerField('sign_in', 'oidc_admin_group'),
        'OP_OIDC_ALLOW_HTTP': ServerField('sign_in', 'oidc_allow_http'),
        'OP_OIDC_AUTO_CREATE': ServerField('sign_in', 'oidc_auto_create'),
        'OP_OIDC_BUTTON_TEXT': ServerField('sign_in', 'oidc_button_text'),
        'OP_SCORES_ENABLED': ProjectField('scores'),
        'OP_SCORES_SHADOW': ProjectField('scores'),
        'OP_SEMANTIC_SEARCH_ENABLED': ProjectField('semantic_search'),
        'OP_VIZ_PROJECTION_ENABLED': ProjectField('viz_projection'),
        'OP_SELECT_DIVERSE_ENABLED': ProjectField('select_diverse'),
        'OP_NEW_CLASS_GENERIC_TERMS': ProjectField('generic_terms'),
        'OP_NEW_CLASS_NON_OBJECT_TERMS': ProjectField('non_object_terms'),
        'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE': ProjectField('probe_actionable_min_confidence'),
        'OP_SMTP_HOST': ServerField('email', 'host'),
        'OP_SMTP_PORT': ServerField('email', 'port'),
        'OP_SMTP_SECURITY': ServerField('email', 'security', _choice),
        'OP_SMTP_USERNAME': ServerField('email', 'username'),
        'OP_SMTP_FROM': ServerField('email', 'sender'),
        'OP_PHONE_HINTS': ServerField('phones', 'hints'),
        'OP_PHONE_TITLE_DRAFTS': ServerField('phones', 'title_drafts'),
        'OP_MEDIA_TRANSCODE': ServerField('videos', 'transcode', _choice),
        'OP_EXPORT_KEEP_LAST': ServerField('exports', 'keep_last', floor=0),
        'OP_REGION_PROFILE': ProfileDocument('region_profile'),
        'OP_REGION_PROFILE_PATH': ProfileDocument('region_profile'),
        'OP_ITEM_TEXT_ENABLED': ProfileDocument('region_profile'),
        'OP_ITEM_TEXT_MIN_CONFIDENCE': ProfileDocument('region_profile'),
        'OP_PROMPT_PACK_PATH': ProfileDocument('prompt_pack'),
        'OP_PROMPT_PACK_PATHS': ProfileDocument('prompt_pack'),
    }
