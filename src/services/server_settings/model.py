"""The server settings document: the sections, each with the defaults and bounds of the environment reader it
replaces. Stored sparse (a section is in the document once an administrator saved it or the upgrade imported it) and
read over the defaults, so a section nobody set is every default."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.schemas.curation.admin_settings import (
    SECTIONS,
    EmailSettings,
    ExportSettings,
    ModelSettings,
    PhoneSettings,
    SignInSettings,
    VideoSettings,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


class UnreadableServerSettingsError(RuntimeError):
    """The stored document does not validate. Never read as defaults: a half-trusted sign-in setting is worse than
    a refusal (fail closed). ``revision`` is the stored row's, once a reader that knows it has attached it, so a
    caller can send a repair against it."""

    revision: int | None = None


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    sign_in: SignInSettings = Field(default_factory=SignInSettings)
    email: EmailSettings = Field(default_factory=EmailSettings)
    phones: PhoneSettings = Field(default_factory=PhoneSettings)
    videos: VideoSettings = Field(default_factory=VideoSettings)
    exports: ExportSettings = Field(default_factory=ExportSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)

    @classmethod
    def from_document(cls, document: Mapping[str, Any] | None) -> ServerSettings:
        """The settings over the defaults; ``None`` is a row nobody wrote."""
        try:
            return cls.model_validate({} if document is None else dict(document))
        except ValidationError as exc:
            raise _unreadable(exc) from None

    @staticmethod
    def sign_in_from_document(document: Mapping[str, Any] | None) -> SignInSettings:
        """Only the ``sign_in`` section over its defaults: a stored section that is not this one is never read, so
        a broken email or phone section cannot stop anyone signing in (the same fail-closed refusal applies to
        the sign-in section itself)."""
        try:
            return SignInSettings.model_validate((document or {}).get('sign_in') or {})
        except ValidationError as exc:
            raise _unreadable(exc, prefix='sign_in') from None


def _unreadable(
    exc: ValidationError, *, prefix: str | None = None
) -> UnreadableServerSettingsError:
    where = sorted(
        {'.'.join(str(p) for p in ((prefix,) if prefix else ()) + e['loc']) for e in exc.errors()}
    )
    return UnreadableServerSettingsError(
        f'the stored server settings do not validate ({", ".join(where)})'
    )


_SECTION_MODELS: Final[dict[str, type[BaseModel]]] = {
    'sign_in': SignInSettings,
    'email': EmailSettings,
    'phones': PhoneSettings,
    'videos': VideoSettings,
    'exports': ExportSettings,
    'models': ModelSettings,
}


class InvalidSectionError(ValueError):
    """A section does not validate once its change is merged over what is stored. ``errors`` are the request-shaped
    errors (``loc`` starts at ``body``, then the section, then the field; no value in them)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        super().__init__('; '.join(str(e['msg']) for e in errors))


def merged_document(
    stored: Mapping[str, Any] | None,
    changes: Mapping[str, Mapping[str, Any]],
    *,
    whole: bool = True,
) -> dict[str, Any]:
    """The document to store: what is stored, with each named section's fields changed over its stored fields (the
    defaults while it is not stored or does not validate) and the merged section validated whole. A stored section
    the change does not touch is not checked until the whole document is: the result must read, so a document that
    cannot is never written. A section nobody saved stays out, so "no value yet" stays true for the importer.
    ``whole=False`` checks only the sections ``changes`` names, for the one save that must work while a section it
    does not touch is broken (the terminal's repair of ``sign_in``)."""
    unknown = sorted(set(changes) - set(SECTIONS))
    if unknown:
        msg = f'not a section: {", ".join(unknown)}'
        raise ValueError(msg)
    document = dict(stored or {})
    errors: list[dict[str, Any]] = []
    for name, change in changes.items():
        try:
            merged = _SECTION_MODELS[name].model_validate({**_readable(name, document), **change})
        except ValidationError as exc:
            errors.extend(
                {**e, 'loc': ('body', name, *e['loc'])}
                for e in exc.errors(include_url=False, include_context=False, include_input=False)
            )
        else:
            document[name] = merged.model_dump(mode='json')
    if errors:
        raise InvalidSectionError(errors)
    if whole:
        ServerSettings.from_document(document)
    return document


def _readable(name: str, document: Mapping[str, Any]) -> Mapping[str, Any]:
    """The stored section to change, or the defaults while it does not validate on its own: a change to a broken
    section is how an administrator repairs it, so the broken fields are not carried over."""
    stored = document.get(name) or {}
    try:
        _SECTION_MODELS[name].model_validate(stored)
    except ValidationError:
        return {}
    return stored
