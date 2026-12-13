"""A project created as a library has the face space beside item, box and frame; a workspace has three."""

from __future__ import annotations

import asyncio

import pytest

from src.config.faces import FACE_SPACE_ENCODER
from src.db.repos.embedding_spaces import list_spaces
from src.domain.embedding_spaces import Role, Status, Target, space_key
from src.services.projects.lifecycle import building_row_for
from src.services.projects.store import run_repo


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('projects_state_env', 'pg_registry')]


async def _create(slug: str, kind: str):
    row = await run_repo('create a project', building_row_for(slug, display_name=slug, kind=kind))
    spaces = await run_repo('read its spaces', lambda session: list_spaces(session, row.id))
    return row, spaces


def test_a_library_is_created_with_five_primary_spaces_the_face_one_512_wide() -> None:
    row, spaces = asyncio.run(_create('memories', 'library'))
    assert row.kind == 'library'
    assert {s.target for s in spaces} == {
        Target.ITEM,
        Target.BOX,
        Target.FRAME,
        Target.FACE,
        Target.VIDEO_FRAME,
        Target.VIDEO_TRACK,
    }
    assert {(s.role, s.status) for s in spaces} == {(Role.PRIMARY, Status.READY)}
    face = next(s for s in spaces if s.target is Target.FACE)
    name = space_key(*FACE_SPACE_ENCODER)
    assert (face.dim, face.space_key) == (512, name)
    assert face.vector_table == f'vec.v{row.lock_key}_x_{name}'


def test_a_workspace_is_created_with_three_spaces() -> None:
    row, spaces = asyncio.run(_create('cats', 'workspace'))
    assert row.kind == 'workspace'
    assert {s.target for s in spaces} == {Target.ITEM, Target.BOX, Target.FRAME}
