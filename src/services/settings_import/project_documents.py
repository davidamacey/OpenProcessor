"""Which project takes which imported document, and the write (plan 25 card E9a).

The import reads every project first (:func:`plan_projects`, no write) so that a refusal, and ``--strict``, stop it
before anything is written; :func:`write_plans` then writes each project in a transaction of its own through the
config repository (revisioned saves, compare-and-set activations, the epoch bumped). A rerun finds the documents
and activations in place and writes nothing. The rules, per project:

* Region profile. Never activated: the imported profile becomes a document and is activated (an existing document of
  that name with the same body is activated as it is). Active and stored: the imported ``item_text_*`` values are
  added to a new revision of it when its body has none (a body that has the keys is never changed), and it is
  activated again. Active under the name of the environment's own profile with no revision (0.7.0 activated an
  environment profile by name and ran its live body): the imported body replaces it. Explicitly off: left alone.
* Prompt pack. Each pack file becomes a pack document where none of that name exists; the ``OP_PROMPT_PACK_PATH``
  pack is activated where no pack is active (0.7.0 read "never activated" and "off" alike).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.detection_profile import DetectionProfile
from src.db.engine import run_with_engine
from src.db.repos import config as config_repo, config_activations
from src.db.session import async_session_factory, project_tx
from src.services.settings_import.profile_documents import (
    IMPORTED_BY,
    PACK_AXIS,
    PROFILE_AXIS,
    Documents,
    PackDocument,
    Problems,
)


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.config_base import ActiveRef, ConfigDoc

PROFILE_KIND = 'region_profile'
PACK_KIND = 'prompt_pack'


@dataclass(frozen=True)
class ProjectView:
    """What a project holds that the import decides on."""

    profile_ref: ActiveRef | None
    active_profile: ConfigDoc | None
    """The activated revision of the active profile document."""
    profile_docs: dict[str, ConfigDoc]
    """The current documents under the names the imported profile may take."""
    pack_ref: ActiveRef | None
    pack_docs: dict[str, ConfigDoc]


@dataclass(frozen=True)
class ProfileStep:
    name: str
    body: dict[str, Any] | None
    """The body of the new revision; ``None``: activate the existing document as it is."""
    doc: ConfigDoc | None
    """The document to revise or activate; ``None``: create it."""
    expected_active: dict[str, Any] | None


@dataclass(frozen=True)
class PackStep:
    pack: PackDocument
    create: bool
    activate: bool


@dataclass(frozen=True)
class Plan:
    profile: ProfileStep | None
    packs: tuple[PackStep, ...]
    holds_profile: bool
    """The project has an active profile document: item text values can reach it."""

    @property
    def writes(self) -> bool:
        return self.profile is not None or any(s.create or s.activate for s in self.packs)


def _profile_step(view: ProjectView, documents: Documents) -> tuple[ProfileStep | None, Problems]:
    ref = view.profile_ref
    if ref is not None and ref.state != 'active':
        return None, []
    if ref is None:
        if documents.profile is None:
            return None, []
        for name in documents.document_names:
            doc = view.profile_docs.get(name)
            if doc is None:
                return ProfileStep(name, documents.profile, None, None), []
            if doc.body == documents.profile:
                return ProfileStep(name, None, doc, None), []
        taken = 'a profile document of the name the import would use already holds other values'
        return None, [(documents.profile_names, taken)]
    doc = view.active_profile
    if doc is None:
        return None, []
    if (
        documents.profile is not None
        and ref.name == documents.profile_name
        and ref.revision is None
    ):
        body = documents.profile
    else:
        missing = {k: v for k, v in documents.item_text.items() if k not in doc.body}
        if not missing:
            return None, []
        body = {**doc.body, **missing}
    return ProfileStep(doc.name, body, doc, ref.as_expected()), []


def _pack_steps(view: ProjectView, documents: Documents) -> tuple[tuple[PackStep, ...], Problems]:
    ref = view.pack_ref
    free = ref is None or ref.state != 'active'
    steps: list[PackStep] = []
    problems: Problems = []
    for pack in documents.packs:
        existing = view.pack_docs.get(pack.name)
        activate = pack.default and free
        if activate and existing is not None and existing.body != pack.body:
            taken = 'a pack document of the name of this pack already holds other contents'
            problems.append(((pack.variable,), taken))
            continue
        steps.append(PackStep(pack, create=existing is None, activate=activate))
    return tuple(steps), problems


def decide(view: ProjectView, documents: Documents) -> tuple[Plan, Problems]:
    """The writes one project takes, or the refusals; no I/O."""
    profile, profile_problems = _profile_step(view, documents)
    packs, pack_problems = _pack_steps(view, documents)
    holds = view.profile_ref is not None and view.profile_ref.state == 'active'
    return Plan(profile, packs, holds), [*profile_problems, *pack_problems]


def unreachable_item_text(plans: list[tuple[uuid.UUID, Plan]], documents: Documents) -> Problems:
    """Item text values set while no region profile is, and no project has a profile document to hold them: a value
    that differs from the default is refused (the projects would store item text against the person's setting), and
    one that equals the default is not worth refusing."""
    if documents.profile is not None or not documents.item_text or not plans:
        return []
    if any(plan.holds_profile for _, plan in plans):
        return []
    defaults = DetectionProfile(name='default')
    if all(getattr(defaults, k) == v for k, v in documents.item_text.items()):
        return []
    why = 'no project has a region profile to hold it: set it on the profile after the upgrade, then remove it here'
    return [(documents.item_text_names, why)]


async def _view(session: AsyncSession, project: uuid.UUID, documents: Documents) -> ProjectView:
    refs = await config_activations.get_activations(session, project)
    profile_ref = refs.get(PROFILE_AXIS)
    active = None
    if profile_ref is not None and profile_ref.state == 'active' and profile_ref.config_id:
        active = await config_repo.get_config_by_id(
            session, profile_ref.config_id, profile_ref.revision
        )
    profile_docs: dict[str, ConfigDoc] = {}
    for name in documents.document_names if documents.profile is not None else ():
        doc = await config_repo.get_config(
            session, project_id=project, kind=PROFILE_KIND, name=name
        )
        if doc is not None:
            profile_docs[name] = doc
    pack_docs: dict[str, ConfigDoc] = {}
    for pack in documents.packs:
        doc = await config_repo.get_config(
            session, project_id=project, kind=PACK_KIND, name=pack.name
        )
        if doc is not None:
            pack_docs[pack.name] = doc
    return ProjectView(profile_ref, active, profile_docs, refs.get(PACK_AXIS), pack_docs)


async def _plan_all(
    projects: list[uuid.UUID], documents: Documents
) -> tuple[list[tuple[uuid.UUID, Plan]], Problems]:
    plans: list[tuple[uuid.UUID, Plan]] = []
    problems: Problems = []
    for project in projects:
        async with async_session_factory()() as session, project_tx(session, project):
            view = await _view(session, project, documents)
        plan, refused = decide(view, documents)
        plans.append((project, plan))
        problems.extend(refused)
    problems.extend(unreachable_item_text(plans, documents))
    return plans, problems


async def _write_profile(session: AsyncSession, project: uuid.UUID, step: ProfileStep) -> None:
    if step.doc is None:
        doc = await config_repo.save_config(
            session, project_id=project, kind=PROFILE_KIND, name=step.name,
            body=step.body or {}, expected_revision=None, by=IMPORTED_BY,
        )  # fmt: skip
    elif step.body is not None:
        doc = await config_repo.save_config(
            session, project_id=project, kind=PROFILE_KIND, name=step.name,
            body=step.body, expected_revision=step.doc.current_revision, by=IMPORTED_BY,
        )  # fmt: skip
    else:
        doc = step.doc
    await config_repo.activate(
        session, project_id=project, axis=PROFILE_AXIS, config_id=doc.id,
        revision=doc.revision, expected_active=step.expected_active, by=IMPORTED_BY,
    )  # fmt: skip


async def _write_packs(
    session: AsyncSession, project: uuid.UUID, steps: tuple[PackStep, ...]
) -> None:
    for step in steps:
        stored = await config_repo.get_config(
            session, project_id=project, kind=PACK_KIND, name=step.pack.name
        )
        if step.create:
            stored = await config_repo.save_config(
                session, project_id=project, kind=PACK_KIND, name=step.pack.name,
                body=step.pack.body, expected_revision=None, by=IMPORTED_BY,
            )  # fmt: skip
        if step.activate and stored is not None:
            await config_repo.activate(
                session, project_id=project, axis=PACK_AXIS, config_id=stored.id,
                revision=stored.revision, expected_active=None, by=IMPORTED_BY,
            )  # fmt: skip


async def _write_all(plans: list[tuple[uuid.UUID, Plan]]) -> bool:
    wrote = False
    for project, plan in plans:
        if not plan.writes:
            continue
        async with async_session_factory()() as session, project_tx(session, project):
            if plan.profile is not None:
                await _write_profile(session, project, plan.profile)
            await _write_packs(session, project, plan.packs)
        wrote = True
    return wrote


def plan_projects(
    projects: list[uuid.UUID], documents: Documents
) -> tuple[list[tuple[uuid.UUID, Plan]], Problems]:
    """Read every project and decide what each takes; nothing is written. Runs its own event loop and engine: the
    import is a one-shot process."""
    return asyncio.run(
        run_with_engine(_plan_all(projects, documents), 'op-settings-import', one_shot=True)
    )


def write_plans(plans: list[tuple[uuid.UUID, Plan]]) -> bool:
    """Write each project's plan in a transaction of its own; ``True`` when at least one project took something."""
    return asyncio.run(run_with_engine(_write_all(plans), 'op-settings-import', one_shot=True))
