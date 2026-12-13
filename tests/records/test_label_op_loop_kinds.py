"""The assist loop's propagation and review are label operations: record and undo state."""

from __future__ import annotations

import pytest
from _seed import make_project

from src.db.repos.records import (
    LABEL_OPERATION_KINDS,
    create_label_operation,
    get_label_operation,
    save_label_operation,
)
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['assist_loop_propagate', 'assist_loop_review'])
async def test_an_op_of_each_loop_kind_records_and_undoes(pg_env, kind) -> None:
    project = make_project(pg_env, f'kinds-{kind.rsplit("_", 1)[1]}')
    async with async_session_factory()() as session, project_tx(session, project):
        op = await create_label_operation(
            session, project, kind=kind, created_by='loop', params={'node': 7}
        )
        await save_label_operation(session, project, op.id, status='written', params=op.params)
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await get_label_operation(session, project, op.id)
        assert stored is not None
        assert (stored.kind, stored.status) == (kind, 'written')
        await save_label_operation(session, project, op.id, status='undoing', params=op.params)
        await save_label_operation(session, project, op.id, status='undone', params=op.params)
        undone = await get_label_operation(session, project, op.id)
    assert undone is not None
    assert undone.status == 'undone'


@pytest.mark.asyncio
async def test_the_existing_kinds_still_work_and_an_unknown_kind_is_refused(pg_env) -> None:
    project = make_project(pg_env, 'kinds-existing')
    async with async_session_factory()() as session, project_tx(session, project):
        for kind in ('label', 'move'):
            op = await create_label_operation(
                session, project, kind=kind, created_by='a', params={}
            )
            assert op.kind == kind
        with pytest.raises(ValueError, match='unknown label operation kind'):
            await create_label_operation(session, project, kind='bogus', created_by='a', params={})
    assert set(LABEL_OPERATION_KINDS) == {
        'label', 'batch_label', 'move', 'resolve', 'accept_machine', 'adopt_detector', 'unlabel',
        'discard', 'exclude', 'unexclude', 'dismiss', 'review_undismiss', 'vlm_dismiss',
        'probe_dismiss', 'flag_new_class', 'geometry', 'draw', 'audit_start', 'region_edit',
        'region_verdict', 'holdout_freeze',
        'assist_loop_propagate', 'assist_loop_review', 'import', 'combine', 'undo',
        'capture_edit', 'location_edit', 'text_edit', 'keyword_edit', 'keyword_tag', 'gpx_geotag',
        'annotate', 'trash', 'restore', 'album_edit', 'album_add', 'album_remove', 'person_edit',
        'person_merge', 'person_split', 'face_confirm', 'media_trash', 'media_restore',
        'exclusion_rule_delete', 'exclusion_decide', 'locked_move', 'memory_timeline_edit', 'stack_edit',
        'memory_edit', 'memory_photos_remove', 'memory_photos_add', 'entity_note', 'sidecar_import',
        'smart_album_take_out', 'face_draw', 'library_import', 'automation_run', 'cleanup_merge',
        'quarantine_restore', 'video_trim', 'camera_clock',
    }  # fmt: skip
