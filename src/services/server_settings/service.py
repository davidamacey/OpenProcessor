"""Saving the server settings and the answer the settings routes serve."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from src.config.accounts import DEFAULT_OIDC_SCOPES
from src.db.repos import server_settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.domain.server_settings_words import (
    FIELD_WORDS,
    SECTION_WORDS,
    SECURITY_LABELS,
    TRANSCODE_LABELS,
)
from src.schemas.curation.accounts import LabelledChoice
from src.schemas.curation.admin_settings import (
    SECTIONS,
    IntBounds,
    ModelSettings,
    SectionWords,
    ServerSettingsAnswer,
    ServerSettingsOptions,
    SettingWords,
)
from src.services.accounts import audit
from src.services.accounts.credentials import credential_tx
from src.services.server_settings.model import (
    ServerSettings,
    UnreadableServerSettingsError,
    merged_document,
)
from src.services.server_settings.store import Loaded


if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from pydantic import BaseModel

AUDIT_KIND: Final = 'server_settings_changed'
__all__ = ['AUDIT_KIND', 'RevisionConflictError', 'answer', 'save', 'save_repair']


def stored_turned_off(stored: repo.Stored | None) -> tuple[str, ...]:
    """The models the stored document turns off (the defaults while the section is not stored); none when the
    section does not validate, so every name of the change that repairs it is checked."""
    section = None if stored is None else stored.value.get('models')
    try:
        return ModelSettings.model_validate(section or {}).turned_off
    except ValidationError:
        return ()


async def _write(
    changes: Mapping[str, Mapping[str, Any]],
    *,
    expected_revision: int,
    context: audit.AuditContext,
    whole: bool,
) -> tuple[dict[str, Any], int]:
    async with credential_tx('admin server settings') as session:
        if 'models' in changes:
            await repo.lock_model_choice(session)
        stored = await repo.read(session)
        try:
            document = merged_document(
                None if stored is None else stored.value, changes, whole=whole
            )
        except UnreadableServerSettingsError as exc:
            exc.revision = None if stored is None else stored.revision
            raise
        if 'models' in changes:
            from src.services.models import (
                model_switch,
            )  # the catalog behind it is not a command line import

            await model_switch.check_turn_off(
                document['models']['turned_off'], stored=stored_turned_off(stored)
            )
        revision = await repo.write(session, document, expected_revision=expected_revision)
        await audit.record_in(
            session, AUDIT_KIND, 'ok', context, detail={'sections': sorted(changes)}
        )
    return document, revision


async def save(
    changes: Mapping[str, Mapping[str, Any]], *, expected_revision: int, context: audit.AuditContext
) -> Loaded:
    """Change the fields sent of the named sections over the revision the caller read, and audit it (the section
    names, never a value), in one transaction. A change of the models that are off is checked in it under the lock the
    activation of a profile takes too (:mod:`src.services.models.model_switch`), which raises ``UnknownModelError`` or
    ``ModelKeptOnError``. :class:`~src.db.repos.config_base.RevisionConflictError` when the
    revision moved; :class:`~src.services.server_settings.model.InvalidSectionError` when a merged section is not valid;
    :class:`~src.services.server_settings.model.UnreadableServerSettingsError` when the whole document would not read."""
    document, revision = await _write(
        changes, expected_revision=expected_revision, context=context, whole=True
    )
    return Loaded(ServerSettings.from_document(document), revision)


async def save_repair(
    changes: Mapping[str, Mapping[str, Any]], *, expected_revision: int, context: audit.AuditContext
) -> int:
    """The same save, checking only the sections ``changes`` names, so a section it does not touch that no longer
    validates cannot stop it (the terminal's way back into sign-in). The new revision."""
    return (
        await _write(changes, expected_revision=expected_revision, context=context, whole=False)
    )[1]


def answer(loaded: Loaded) -> ServerSettingsAnswer:
    settings = loaded.settings
    return ServerSettingsAnswer(
        revision=loaded.revision,
        sign_in=settings.sign_in,
        email=settings.email,
        phones=settings.phones,
        videos=settings.videos,
        exports=settings.exports,
        models=settings.models,
        sections=[
            SectionWords(key=key, title=SECTION_WORDS[key][0], help=SECTION_WORDS[key][1])
            for key in SECTIONS
            if key != 'models'  # switched on the Models screen, not on this one
        ],
        settings=[SettingWords(field=f, label=w[0], help=w[1]) for f, w in FIELD_WORDS.items()],
        options=_options(),
    )


def _bounds(model: type[BaseModel], field: str) -> IntBounds:
    info = model.model_fields[field]
    limits = {type(m).__name__: m for m in info.metadata}
    return IntBounds(
        minimum=getattr(limits.get('Ge'), 'ge', None),
        maximum=getattr(limits.get('Le'), 'le', None),
        default=info.default,
    )


def _options() -> ServerSettingsOptions:
    from src.config.smtp import DEFAULT_PORTS
    from src.schemas.curation.admin_settings import EmailSettings, ExportSettings, SignInSettings

    return ServerSettingsOptions(
        smtp_security=[LabelledChoice(value=v, label=t) for v, t in SECURITY_LABELS.items()],
        media_transcode=[LabelledChoice(value=v, label=t) for v, t in TRANSCODE_LABELS.items()],
        smtp_default_ports=dict(DEFAULT_PORTS),
        password_min_length=_bounds(SignInSettings, 'password_min_length'),
        smtp_port=_bounds(EmailSettings, 'port'),
        export_keep_last=_bounds(ExportSettings, 'keep_last'),
        oidc_default_scopes=list(DEFAULT_OIDC_SCOPES),
    )
