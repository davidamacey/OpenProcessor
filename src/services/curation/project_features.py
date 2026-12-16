"""A project's curation features: read through a per-process cache, and changed with an expected revision.

The features live in ``project_settings.features`` (plan 25 card E8): item scores, search by meaning, the vector map,
diverse selection, the two term lists of the new-class proposals and the probe's confidence floor. They replace the
environment variables ``OP_SCORES_ENABLED`` and its siblings; NULL reads as the defaults, which are the old defaults.

A read is kept per process under the project's settings revision (``deployment_counters``,
``project_settings:<id>``): every write of a ``project_settings`` column bumps it in its own transaction and the process
reads the counters at most once a second, so another process's change shows within about a second (the way
:func:`src.services.library.settings.read_values` reads the library settings). A revision that cannot be read serves
nothing from the cache. A stored document that no longer validates is an error naming its fields, never the defaults
(fail closed).

How code reads a feature: a route or a service that has a project transaction calls :func:`read`; any other async
code of a bound project calls :func:`current`, which opens its own transaction only when the cache cannot answer. A
helper that decides by a feature takes the :class:`ProjectFeatures` as an argument.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, NamedTuple

from cachetools import TTLCache
from pydantic import ValidationError

from src.config.project_context import current_project_id
from src.db.repos import settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.db.repos.deployment_counters import settings_counter
from src.db.session import async_session_factory, project_tx
from src.domain.project_features_words import FIELD_WORDS, SCORES_LABELS
from src.schemas.curation.accounts import LabelledChoice
from src.schemas.curation.admin_settings import SettingWords
from src.schemas.curation.project_features import (
    DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE,
    MAX_TERM_LENGTH,
    MAX_TERMS,
    FloatBounds,
    ProjectFeatures,
    ProjectFeaturesAnswer,
    ProjectFeaturesOptions,
    ProjectFeaturesPatch,
)
from src.services.projects.counter_watch import get_counter_watch
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


class UnreadableProjectFeaturesError(Exception):
    """The stored document no longer validates: ``fields`` names what is wrong (never a value)."""

    def __init__(self, fields: list[str], revision: int) -> None:
        self.fields = fields
        self.revision = revision
        super().__init__(f'the stored features do not validate: {", ".join(fields) or "document"}')


class Loaded(NamedTuple):
    features: ProjectFeatures
    revision: int
    """``0`` while the project has no settings row."""
    stored: bool
    """Whether the project saved its features; false reads every default."""


CACHE_TTL_S = 300.0
"""The longest a read stays in the process cache; the settings revision decides in practice."""
_CACHE: TTLCache[tuple[uuid.UUID, int], Loaded] = TTLCache(maxsize=512, ttl=CACHE_TTL_S)


def defaults() -> ProjectFeatures:
    """What a project that never saved its features reads: the defaults the environment variables had."""
    return ProjectFeatures()


def of_document(document: dict[str, Any] | None, revision: int) -> Loaded:
    """The features of a stored document (``None``: nothing stored, the defaults)."""
    if document is None:
        return Loaded(defaults(), revision, stored=False)
    try:
        return Loaded(ProjectFeatures.model_validate(document), revision, stored=True)
    except ValidationError as exc:
        fields = sorted({str(e['loc'][0]) if e['loc'] else 'document' for e in exc.errors()})
        raise UnreadableProjectFeaturesError(fields, revision) from None


async def read_loaded(session: AsyncSession, project_id: uuid.UUID) -> Loaded:
    """The features and their revision, on a session inside the project's transaction."""
    revision = await get_counter_watch().revision(settings_counter(project_id))
    if revision is not None and (kept := _CACHE.get((project_id, revision))) is not None:
        return kept
    row = await repo.get_settings(session, project_id)
    loaded = (
        Loaded(defaults(), 0, stored=False)
        if row is None
        else of_document(row.features, row.revision)
    )
    if revision is not None:
        _CACHE[(project_id, revision)] = loaded
    return loaded


async def read(session: AsyncSession, project_id: uuid.UUID) -> ProjectFeatures:
    return (await read_loaded(session, project_id)).features


async def current_loaded() -> Loaded:
    """The bound project's features, on a transaction of their own that is opened only when the cache cannot answer."""
    project_id = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await read_loaded(session, project_id)


async def current() -> ProjectFeatures:
    return (await current_loaded()).features


async def probe_floor() -> float:
    """The bound project's probe confidence floor: what a serializer of items needs, as a plain number."""
    return (await current()).probe_actionable_min_confidence


async def save(session: AsyncSession, project_id: uuid.UUID, body: ProjectFeaturesPatch) -> Loaded:
    """Change the fields sent and keep the others; 409 ``revision_conflict`` when ``expected_revision`` is not the
    revision stored. The merged document is validated whole before it is written."""
    async with project_tx(session, project_id):
        row = await repo.get_settings(session, project_id, for_update=True)
        stored = defaults() if row is None else of_document(row.features, row.revision).features
        merged = ProjectFeatures.model_validate({**stored.model_dump(), **body.changes()})
        try:
            saved = await repo.put_settings(
                session,
                project_id,
                expected_revision=body.expected_revision,
                changes={'features': merged.model_dump(mode='json')},
            )
        except RevisionConflictError as exc:
            raise rejection(
                409,
                'revision_conflict',
                'the project features changed since you loaded them',
                current_revision=exc.current_revision,
            ) from exc
    return Loaded(merged, saved.revision, stored=True)


def answer(loaded: Loaded) -> ProjectFeaturesAnswer:
    return ProjectFeaturesAnswer(
        **loaded.features.model_dump(),
        revision=loaded.revision,
        stored=loaded.stored,
        settings=[SettingWords(field=f, label=w[0], help=w[1]) for f, w in FIELD_WORDS.items()],
        options=ProjectFeaturesOptions(
            scores=[LabelledChoice(value=v, label=t) for v, t in SCORES_LABELS.items()],
            probe_actionable_min_confidence=FloatBounds(
                minimum=0.0, maximum=1.0, default=DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE
            ),
            max_terms=MAX_TERMS,
            max_term_length=MAX_TERM_LENGTH,
        ),
    )
