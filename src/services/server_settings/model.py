"""The server settings document: the five sections, each with the defaults and bounds of the environment reader it
replaces. Stored sparse (a section is in the document once an administrator saved it or the upgrade imported it) and
read over the defaults, so a section nobody set is every default."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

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


_SECTION_MODELS: Final[dict[str, type[BaseModel]]] = {
    'sign_in': SignInSettings,
    'email': EmailSettings,
    'phones': PhoneSettings,
    'videos': VideoSettings,
    'exports': ExportSettings,
}


class InvalidSectionError(ValueError):
    """A section does not validate once its change is merged over what is stored. ``errors`` are the request-shaped
    errors (``loc`` starts at ``body``, then the section, then the field; no value in them)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        super().__init__('; '.join(str(e['msg']) for e in errors))


def merged_document(
    stored: Mapping[str, Any] | None, changes: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The document to store: what is stored, with each named section's fields changed over its stored fields (the
    defaults while it is not stored) and the merged section validated whole. A section nobody saved stays out, so
    "no value yet" stays true for the importer."""
    unknown = sorted(set(changes) - set(SECTIONS))
    if unknown:
        msg = f'not a section: {", ".join(unknown)}'
        raise ValueError(msg)
    ServerSettings.from_document(stored)
    document = dict(stored or {})
    errors: list[dict[str, Any]] = []
    for name, change in changes.items():
        try:
            merged = _SECTION_MODELS[name].model_validate({**(document.get(name) or {}), **change})
        except ValidationError as exc:
            errors.extend(
                {**e, 'loc': ('body', name, *e['loc'])}
                for e in exc.errors(include_url=False, include_context=False, include_input=False)
            )
        else:
            document[name] = merged.model_dump(mode='json')
    if errors:
        raise InvalidSectionError(errors)
    return document
