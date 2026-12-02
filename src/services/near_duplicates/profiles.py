"""The project's near-duplicate profile: seeded from the code defaults, read fail-closed.

A project is created with revision 1 of the profile ``default`` active, its image cut chosen by
the frame encoder (:func:`default_profile_body`), until the owner edits them. A re-embed to another
encoder reseeds a ``default`` the owner never edited (:func:`reseed_unedited_default`), so the cut
follows the encoder the library now answers with. Reading never falls back to a code default: a
project with no active profile refuses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import config as repo
from src.domain import near_dup as rules
from src.schemas.curation.near_duplicates import NearDupImageProfile, NearDupProfileBody


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

KIND = 'near_dup_profile'
AXIS = 'near_dup'
DEFAULT_NAME = 'default'
SEED_DESCRIPTION = 'The code defaults: the image cut of the frame encoder, 0.98 on the crop.'
#: The writer of every seeded revision. An owner's edit goes through the route with another actor,
#: so a document last written by this one is still the code default.
SEED_ACTOR = 'system:encoder-default'


class NoActiveProfileError(LookupError):
    """The project has no active near-duplicate profile; nothing groups until one is activated."""


@dataclass(frozen=True)
class ActiveProfile:
    config_id: uuid.UUID
    revision: int
    body: NearDupProfileBody


async def has_active_profile(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the project has a usable active profile (a job that needs one is not started without)."""
    try:
        await active_profile(session, project_id)
    except NoActiveProfileError:
        return False
    return True


def default_profile_body(frame_model_key: str) -> NearDupProfileBody:
    """The code-default profile, with the image cut of the project's frame encoder."""
    cut = rules.image_dedup_cosine(frame_model_key)
    return NearDupProfileBody(image=NearDupImageProfile(dedup_cosine=cut, leak_cosine=cut))


async def seed_default_profile(
    session: AsyncSession, project_id: uuid.UUID, frame_model_key: str
) -> None:
    """Create revision 1 of ``default`` for the frame encoder ``frame_model_key`` and activate it."""
    doc = await repo.save_config(
        session,
        project_id=project_id,
        kind=KIND,
        name=DEFAULT_NAME,
        body=default_profile_body(frame_model_key).model_dump(mode='json'),
        expected_revision=None,
        description=SEED_DESCRIPTION,
        by=SEED_ACTOR,
    )
    await repo.activate(
        session,
        project_id=project_id,
        axis=AXIS,
        config_id=doc.id,
        revision=doc.revision,
        expected_active=None,
        by=SEED_ACTOR,
    )


async def reseed_unedited_default(
    session: AsyncSession, project_id: uuid.UUID, frame_model_key: str
) -> bool:
    """Save and activate the code default of ``frame_model_key`` over a ``default`` nobody edited.

    The cut of a library is seeded from its encoder at creation; after a re-embed to another
    encoder the old cut would stay (PE 0.98 on a MobileCLIP library). The document is unedited when
    it is at revision 1 (the creation seed) or its last writer is :data:`SEED_ACTOR`, and it is the
    active one at its current revision. An edited or deactivated profile, or one that already holds
    the wanted body, is left alone. A save or activation that loses to a concurrent one changes
    nothing (its savepoint is rolled back). Returns whether a new revision was saved.

    The session is inside the caller's ``project_tx``: the reseed commits or rolls back with the
    caller's other writes (the encoder flip it belongs to).
    """
    try:
        async with session.begin_nested():
            return await _reseed(session, project_id, frame_model_key)
    except (repo.RevisionConflictError, repo.ActiveConflictError):
        return False


async def _reseed(session: AsyncSession, project_id: uuid.UUID, frame_model_key: str) -> bool:
    doc = await repo.get_config(session, project_id=project_id, kind=KIND, name=DEFAULT_NAME)
    ref = await repo.get_activation(session, project_id, AXIS)
    if doc is None or ref is None or ref.state != 'active':
        return False
    if ref.config_id != doc.id or ref.revision != doc.current_revision:
        return False
    if doc.current_revision != 1 and doc.updated_by != SEED_ACTOR:
        return False
    wanted = default_profile_body(frame_model_key).model_dump(mode='json')
    if doc.body == wanted:
        return False
    saved = await repo.save_config(
        session,
        project_id=project_id,
        kind=KIND,
        name=DEFAULT_NAME,
        body=wanted,
        expected_revision=doc.current_revision,
        description=SEED_DESCRIPTION,
        by=SEED_ACTOR,
    )
    await repo.activate(
        session,
        project_id=project_id,
        axis=AXIS,
        config_id=saved.id,
        revision=saved.revision,
        expected_active=ref.as_expected(),
        by=SEED_ACTOR,
    )
    return True


async def active_profile(session: AsyncSession, project_id: uuid.UUID) -> ActiveProfile:
    ref = await repo.get_activation(session, project_id, AXIS)
    if ref is None or ref.state != 'active' or ref.config_id is None or ref.revision is None:
        msg = 'no near-duplicate profile is active for this project'
        raise NoActiveProfileError(msg)
    doc = await repo.get_config_by_id(session, ref.config_id, ref.revision)
    if doc is None:
        msg = f'the active near-duplicate profile {ref.name!r} revision {ref.revision} is gone'
        raise NoActiveProfileError(msg)
    return ActiveProfile(doc.id, doc.revision, NearDupProfileBody.model_validate(doc.body))
