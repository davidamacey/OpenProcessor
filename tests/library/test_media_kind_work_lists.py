"""The work lists of the photo engine leave videos out (chapter 14, INTERFACE fact 17; lane L-VI1c).

A video is a ``photos`` row. A list that hands a photo's file to the photo engine must not hand it a
video's: the engine would record a failure for ever. Each statement is read as the text the database
receives; the database runs of the same statements are in ``tests/db/test_video_plans.py`` (V17).
"""

from __future__ import annotations

import uuid

import pytest

from src.db import vector_ddl
from src.db.repos import analysers, face_regions, ingest_sources, reindex_reads, rerun_reads
from src.domain.embedding_spaces import Target


STILLS = "media_kind = 'photo'"


@pytest.mark.parametrize(
    'statement',
    [
        analysers._WORK_LIST.text,
        analysers._OPEN_OF_IMAGES.text,
        analysers._RUN_WITHOUT_LEDGER.text,
        analysers.newest_waiting_sql(vector_ddl.qualified(12, 'frame', 'pe_core_l14_336_v1')),
        face_regions.PHOTOS_PAGE.text,
        ingest_sources._STORED_BY_RUN,
    ],
    ids=[
        'work_list',
        'open_of_images',
        'run_without_ledger',
        'newest_waiting',
        'face_regions',
        'stored_by_run',
    ],
)
def test_a_work_list_of_the_photo_analysers_keeps_stills_only(statement: str) -> None:
    assert STILLS in statement


@pytest.mark.parametrize('missing_only', [True, False])
def test_the_frame_space_reindex_pages_and_samples_stills_only(missing_only: bool) -> None:
    table = vector_ddl.qualified(12, 'frame', 'pe_core_l14_336_v1')
    assert f'p.{STILLS}' in reindex_reads.page_sql(Target.FRAME, table, missing_only=missing_only)
    assert f'p.{STILLS}' in reindex_reads.by_keys_sql(Target.FRAME)


def test_the_item_and_box_reindex_statements_are_unchanged() -> None:
    table = vector_ddl.qualified(12, 'item', 'pe_core_l14_336_v1')
    for target in (Target.ITEM, Target.BOX):
        assert STILLS not in reindex_reads.page_sql(target, table, missing_only=True)
        assert STILLS not in reindex_reads.by_keys_sql(target)


class _Sink:
    """A session that keeps the statement it is asked to run and answers no rows."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    async def execute(self, statement, params=None):
        self.statements.append(str(statement))
        return []


@pytest.mark.parametrize(
    'call',
    [
        lambda s, p: rerun_reads.photos_page(s, p, after=0, limit=10),
        lambda s, p: rerun_reads.photos_in_ledger_states(
            s, p, 'face_detector', ['failed'], after=0, limit=10
        ),
        lambda s, p: rerun_reads.photos_by_image_ids(s, p, [str(uuid.uuid4().hex)]),
    ],
    ids=['photos_page', 'in_ledger_states', 'by_image_ids'],
)
@pytest.mark.asyncio
async def test_the_rerun_lists_keep_stills_only(call) -> None:
    sink = _Sink()
    await call(sink, uuid.uuid4())
    [statement] = sink.statements
    assert STILLS in statement


def test_the_frame_reindex_total_counts_only_what_the_page_visits() -> None:
    frame = reindex_reads.total_sql(Target.FRAME)
    assert 'sum_photos_now' in frame
    assert 'FROM library_videos v WHERE v.project_id = :project' in frame
    assert 'library_videos' not in reindex_reads.total_sql(Target.ITEM)
    assert 'library_videos' not in reindex_reads.total_sql(Target.BOX)
