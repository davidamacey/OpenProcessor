"""The class registry's two models: one class entry, and the registry as the export snapshot
(``class_registry.json``) holds it.

They are wire models too (the class routes answer with them), so their OpenAPI schema names follow the
defining module; the generated contracts name them from here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class RegistryClassEntry(BaseModel):
    """Single class entry of the registry.

    ``id`` / ``name`` are accepted as aliases (the export snapshot's
    older label-file schema). Internally we expose
    ``class_id`` / ``class_name`` to avoid shadowing Python builtins.
    Pydantic ``AliasChoices`` handles the bridge in both directions.

    Named ``RegistryClassEntry`` (not ``ClassEntry``) to avoid
    colliding with the distinct HTTP-response ``ClassEntry`` model in
    ``src.routers.curation._common``.
    """

    model_config = ConfigDict(populate_by_name=True)

    class_id: int = Field(validation_alias=AliasChoices('class_id', 'id'))
    class_name: str = Field(validation_alias=AliasChoices('class_name', 'name'))
    group: str = 'unknown'
    added_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        validation_alias=AliasChoices('added_at', 'added'),
    )
    deprecated: bool = False
    notes: str = ''
    merged_into: int | None = None  # populated when this class is merged into another
    # Optional single-character keyboard shortcut for fast assignment in the
    # labeler. Persisted with the class across sessions and devices.
    hotkey_letter: str | None = None


class ClassRegistryFile(BaseModel):
    """The registry as the export snapshot (``class_registry.json``) holds it."""

    version: int = 1
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    classes: list[RegistryClassEntry] = Field(default_factory=list)

    def get(self, class_id: int) -> RegistryClassEntry | None:
        return next((c for c in self.classes if c.class_id == class_id), None)

    def validate_id(self, class_id: int) -> bool:
        """True iff a non-deprecated class with this id exists."""
        return any(c.class_id == class_id and not c.deprecated for c in self.classes)
