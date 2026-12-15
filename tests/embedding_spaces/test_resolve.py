"""The reader lookup: default field names, cache refresh on the config epoch, fail closed."""

from __future__ import annotations

import re
from typing import Any, cast

import pytest

from src.config.project_context import ProjectNotBoundError, bind_project
from src.config.projects import ProjectRecord
from src.db.repos import embedding_spaces as repo
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.services.embedding_spaces import resolve, spaces
from tests._fake_args import fake_as
from tests.embedding_spaces._seed import make_project, promote, shipped_engines


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


class _Record:
    def __init__(self, slug: str) -> None:
        self.slug = slug


def _project(slug: str) -> ProjectRecord:
    return fake_as(ProjectRecord, _Record(slug))


async def _noop(_space: object) -> None:
    return None


@pytest.fixture(autouse=True)
def _fresh_cache():
    resolve.clear_cache()
    yield
    resolve.clear_cache()


async def _seed_defaults(project) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        version = await session.run_sync(lambda s: repo.get_model_version(s, 'pe_core_l14_336', 1))
        await repo.add_spaces(
            session,
            spaces.default_space_rows(
                project, frame=cast('Any', version), crop=cast('Any', version), created_by='test'
            ),
        )


async def test_a_fresh_project_resolves_the_default_field_names(pg_env, catalog) -> None:
    project, slug = make_project(pg_env.conninfo('super'))
    await _seed_defaults(project)
    with bind_project(_project(slug)):
        item = await resolve.embedding_space(Target.ITEM)
        box = await resolve.embedding_space(Target.BOX)
        frame = await resolve.embedding_space(Target.FRAME)
    assert item.space_key == 'pe_core_l14_336_v1'
    assert re.fullmatch(r'vec\.v\d+_i_pe_core_l14_336_v1', item.vector_table)
    assert re.fullmatch(r'vec\.v\d+_b_pe_core_l14_336_v1', box.vector_table)
    assert re.fullmatch(r'vec\.v\d+_f_pe_core_l14_336_v1', frame.vector_table)
    assert item.dim == 1024
    assert item.triton_text_model == 'pe_text_encoder'


async def test_a_flip_is_seen_after_one_epoch_poll(pg_env, catalog) -> None:
    project, slug = make_project(pg_env.conninfo('super'))
    await _seed_defaults(project)
    with bind_project(_project(slug)):
        assert (await resolve.embedding_space(Target.ITEM)).space_key == 'pe_core_l14_336_v1'
        async with async_session_factory()() as session:
            row = await spaces.register_space(
                session,
                project,
                model_key='mobileclip2_s2',
                version=2,
                target=Target.ITEM,
                created_by='test',
                ready_engines=shipped_engines(),
            )
            await spaces.begin_build(
                session, project, target=Target.ITEM, key=row.space_key, prepare=_noop
            )
            await spaces.mark_ready(session, project, target=Target.ITEM, key=row.space_key)
            flipped = await promote(
                session, project, target=Target.ITEM, key=row.space_key, force=True
            )
        # the poll reports the old epoch: the cache is still valid
        resolve.note_config_epoch(slug, flipped.config_epoch - 1)
        assert (await resolve.embedding_space(Target.ITEM)).space_key == 'pe_core_l14_336_v1'
        resolve.note_config_epoch(slug, flipped.config_epoch)
        now = await resolve.embedding_space(Target.ITEM)
        named = await resolve.embedding_space(Target.ITEM, 'pe_core_l14_336_v1')
    assert now.space_key == 'mobileclip2_s2_v2'
    assert named.space_key == 'pe_core_l14_336_v1'


async def test_without_a_poll_the_epoch_is_read_each_call(pg_env, catalog) -> None:
    project, slug = make_project(pg_env.conninfo('super'))
    await _seed_defaults(project)
    with bind_project(_project(slug)):
        await resolve.embedding_space(Target.ITEM)
        async with async_session_factory()() as session:
            row = await spaces.register_space(
                session,
                project,
                model_key='mobileclip2_s2',
                version=2,
                target=Target.ITEM,
                created_by='test',
                ready_engines=shipped_engines(),
            )
            await spaces.begin_build(
                session, project, target=Target.ITEM, key=row.space_key, prepare=_noop
            )
            await spaces.mark_ready(session, project, target=Target.ITEM, key=row.space_key)
            await promote(session, project, target=Target.ITEM, key=row.space_key, force=True)
        assert (await resolve.embedding_space(Target.ITEM)).space_key == 'mobileclip2_s2_v2'


@pytest.mark.unbound
async def test_an_unbound_call_raises(pg_env, catalog) -> None:
    with pytest.raises(ProjectNotBoundError):
        await resolve.embedding_space(Target.ITEM)


async def test_an_unknown_space_is_a_404(pg_env, catalog) -> None:
    project, slug = make_project(pg_env.conninfo('super'))
    await _seed_defaults(project)
    with bind_project(_project(slug)):
        with pytest.raises(EmbeddingSpaceError) as err:
            await resolve.embedding_space(Target.ITEM, 'nope_v9')
        with pytest.raises(EmbeddingSpaceError):
            await resolve.embedding_space(Target.ITEM_TEXT)
    assert err.value.status == 404
