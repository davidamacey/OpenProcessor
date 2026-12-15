"""The server settings document: the five sections, each with the defaults and bounds of the environment reader it
replaces. Stored sparse (a section is in the document once an administrator saved it or the upgrade imported it) and
read over the defaults, so a section nobody set is every default."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.schemas.curation.admin_settings import (
    SECTIONS,
    EmailSettings,
    ExportSettings,
    PhoneSettings,
    SignInSettings,
    VideoSettings,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


class UnreadableServerSettingsError(RuntimeError):
    """The stored document does not validate. Never read as defaults: a half-trusted sign-in setting is worse than
    a refusal (fail closed)."""


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    sign_in: SignInSettings = Field(default_factory=SignInSettings)
    email: EmailSettings = Field(default_factory=EmailSettings)
    phones: PhoneSettings = Field(default_factory=PhoneSettings)
    videos: VideoSettings = Field(default_factory=VideoSettings)
    exports: ExportSettings = Field(default_factory=ExportSettings)

    @classmethod
    def from_document(cls, document: Mapping[str, Any] | None) -> ServerSettings:
        """The settings over the defaults; ``None`` is a row nobody wrote."""
        try:
            return cls.model_validate({} if document is None else dict(document))
        except ValidationError as exc:
            where = sorted({'.'.join(str(p) for p in e['loc']) for e in exc.errors()})
            msg = f'the stored server settings do not validate ({", ".join(where)})'
            raise UnreadableServerSettingsError(msg) from None


def merged_document(
    stored: Mapping[str, Any] | None, sections: Mapping[str, BaseModel]
) -> dict[str, Any]:
    """The document to store: what is stored, with each named section replaced whole. A section nobody saved stays
    out, so "no value yet" stays true for the importer."""
    unknown = sorted(set(sections) - set(SECTIONS))
    if unknown:
        msg = f'not a section: {", ".join(unknown)}'
        raise ValueError(msg)
    ServerSettings.from_document(stored)
    return {**(stored or {}), **{n: s.model_dump(mode='json') for n, s in sections.items()}}
