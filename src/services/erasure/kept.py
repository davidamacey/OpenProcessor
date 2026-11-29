"""Copies kept for models: which copies of an erased photo stay, and the answer that says so.

A trained model is never deleted, and neither are the photos it was trained on (owner decision, 17
November): a copy of an erased photo that a trained model of its own project saw stays whole, with its
files and labels, and only loses the link that names the erased photo. The answer lists how many stay
and in which projects; the sentence is written here, in the order a person reads it.

``plan_kept_copies`` is the run's decision (``copies.py``); ``kept_preview``, the read-only dry run of the
empty-trash dialog, answers the same question with one set-based statement
(``erasure_kept.kept_counts_of_trash``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import erasure as repo, erasure_kept as kept_repo
from src.db.repos.projects import get_by_id
from src.db.repos.training_protection import models_protecting
from src.db.session import async_session_factory, deployment_tx
from src.schemas.curation.library_trash import KeptForModels, KeptProject
from src.services.curation.training_protection import MAX_PROTECTION_IDS


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.erasure.copies import Copy
    from src.services.erasure.runner import PhotoKeys, TrashedBefore

_NAMED = 3
_REASON = 'kept_preview reads the copies of a library subject in every project'


@dataclass(frozen=True)
class KeptPlan:
    """The decision for a set of copies: the answer, and per project the photo keys that stay."""

    answer: KeptForModels
    stay: Mapping[uuid.UUID, frozenset[int]]


def _listed(slugs: Sequence[str]) -> str:
    shown = list(slugs[:_NAMED])
    more = len(slugs) - len(shown)
    if more > 0:
        return f'{", ".join(shown)} and {more} more project{"s" if more > 1 else ""}'
    if len(shown) == 1:
        return shown[0]
    return f'{", ".join(shown[:-1])} and {shown[-1]}'


def kept_sentence(projects: Sequence[KeptProject]) -> str:
    """The served sentence: empty when nothing stays; at most three project slugs are named."""
    total = sum(p.n_photos for p in projects)
    if total == 0:
        return ''
    verb = 'photo stays' if total == 1 else 'photos stay'
    slugs = [p.project for p in projects]
    return f'{total} {verb} as training data of the models of {_listed(slugs)}.'


def kept_answer(kept_by_slug: Mapping[str, int]) -> KeptForModels:
    """The answer for the number of kept copies per project slug (projects with none are left out)."""
    projects = [
        KeptProject(project=slug, n_photos=n) for slug, n in sorted(kept_by_slug.items()) if n > 0
    ]
    return KeptForModels(
        n_photos=sum(p.n_photos for p in projects),
        projects=projects,
        sentence=kept_sentence(projects),
    )


async def protected_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> set[int]:
    """The photos among ``keys`` that a trained model of the project saw: one ``models_protecting``
    call per ``MAX_PROTECTION_IDS`` keys."""
    protected: set[int] = set()
    for start in range(0, len(keys), MAX_PROTECTION_IDS):
        protected |= set(
            await models_protecting(session, project_id, keys[start : start + MAX_PROTECTION_IDS])
        )
    return protected


async def plan_kept_copies(session: AsyncSession, copies: Iterable[Copy]) -> KeptPlan:
    """Which of the copies a combine run made stay: those a trained model of their own project saw.

    One ``models_protecting`` call per project and per ``MAX_PROTECTION_IDS`` photo keys. A photo the
    project ingested on its own (``made_by_combine`` false) is never a copy: it is neither counted nor
    returned here."""
    by_project: dict[uuid.UUID, dict[int, str]] = {}
    for c in copies:
        if c.made_by_combine:
            by_project.setdefault(c.project_id, {})[c.photo_key] = c.slug
    stay: dict[uuid.UUID, frozenset[int]] = {}
    kept_by_slug: dict[str, int] = {}
    for project_id, slugs in by_project.items():
        protected = await protected_keys(session, project_id, sorted(slugs))
        if protected:
            stay[project_id] = frozenset(protected)
            slug = slugs[next(iter(protected))]
            kept_by_slug[slug] = kept_by_slug.get(slug, 0) + len(protected)
    return KeptPlan(kept_answer(kept_by_slug), stay)


async def kept_of_rows(session: AsyncSession, rows: Iterable[repo.JobRow]) -> KeptForModels:
    """The answer of a run, from the ``kept`` number each project's job row holds."""
    kept_by_slug: dict[str, int] = {}
    for row in rows:
        n = int(row.counts.get('kept', 0))
        if n > 0:
            project = await get_by_id(session, row.project_id)
            if project is None:
                msg = f'project {row.project_id} of an erasure job row does not exist'
                raise LookupError(msg)
            kept_by_slug[project.slug] = kept_by_slug.get(project.slug, 0) + n
    return kept_answer(kept_by_slug)


async def kept_elsewhere(project_id: uuid.UUID, keys: Sequence[int]) -> set[int]:
    """The photos among ``keys`` whose copy in another project a trained model saw: the same walk as
    :func:`kept_preview`, one set-based read in its own deployment-wide read transaction."""
    if not keys:
        return set()
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await kept_repo.kept_roots_of_keys(session, project_id, keys)


async def kept_preview(project_id: uuid.UUID, subject: TrashedBefore | PhotoKeys) -> KeptForModels:
    """What the run would keep, without writing: one set-based read in a deployment-wide read
    transaction (the subject may be 500,000 photos), so the request never walks the trash."""
    from src.services.erasure.runner import PhotoKeys  # runner imports this module

    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        if isinstance(subject, PhotoKeys):
            kept_by_slug = await kept_repo.kept_counts_of_keys(session, project_id, subject.keys)
        else:
            kept_by_slug = await kept_repo.kept_counts_of_trash(
                session, project_id, subject.watermark
            )
    return kept_answer(kept_by_slug)
