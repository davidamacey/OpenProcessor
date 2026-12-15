"""Statements that read the still-picture path leave videos out (chapter 14, fact 15 and 17; lane L-VI1c).

The combine, the training export, a region evaluation, the near-duplicate candidates, the edited-copy
pairs and the blur cull work on pictures; a video is a ``photos`` row they must not pick up. The
statements are read as the text the database receives; the database runs are V17 of
``tests/db/test_video_plans.py``.
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sqlalchemy.dialects import postgresql

from src.db import vector_ddl
from src.db.repos import (
    combine_reads,
    export_reads,
    library_culling,
    library_edited_copies,
    near_dup,
    region_eval_reads,
    vector_stream,
)
from src.services.near_duplicates import vectors
from tests._fake_args import fake_session


STILLS = "media_kind = 'photo'"
PROJECT = uuid.uuid4()


def _sql(statement: Any) -> str:
    return str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )


@pytest.mark.parametrize(
    'statement',
    [
        combine_reads.source_photos_statement(PROJECT, 0, 10),
        combine_reads.source_photos_of_keys_statement(PROJECT, [1, 2]),
        region_eval_reads.frames_statement(PROJECT, [uuid.uuid4()], ['store/a.jpg']),
    ],
    ids=['combine_page', 'combine_keys', 'region_eval_frames'],
)
def test_the_orm_statements_over_photos_keep_stills_only(statement: Any) -> None:
    assert "photos.media_kind = 'photo'" in _sql(statement)


def test_a_negative_frame_of_a_training_export_is_a_still() -> None:
    assert f'p.{STILLS}' in export_reads._NEGATIVE_FRAMES.text


def test_the_edited_copy_pairs_and_the_blur_cull_keep_stills_only() -> None:
    assert f's.{STILLS}' in library_edited_copies.EDIT_KEYS_SQL.text
    # the candidate and the neighbour it is paired with
    assert library_edited_copies.CANDIDATES_SQL.text.count(STILLS) == 2


@pytest.mark.asyncio
async def test_the_blur_cull_page_keeps_stills_only() -> None:
    seen: list[str] = []

    class Session:
        async def execute(self, statement: Any, params: Any = None) -> list[Any]:
            seen.append(str(statement))
            return []

    await library_culling.blurry_page(fake_session(Session()), PROJECT, 0.2, None, [], {}, 10)
    assert f's.{STILLS}' in seen[0]


def test_the_near_duplicate_pending_count_of_the_image_level_counts_stills_only() -> None:
    table = vector_ddl.qualified(12, 'frame', 'pe_core_l14_336_v1')
    assert f's.{STILLS}' in near_dup.without_vector_sql('image', table)
    assert STILLS not in near_dup.without_vector_sql(
        'item', vector_ddl.qualified(12, 'item', 'pe_core_l14_336_v1')
    )


def test_the_frame_stream_of_the_near_duplicates_skips_videos_and_the_meanings_stream_keeps_them() -> (
    None
):
    table = vector_ddl.qualified(12, 'frame', 'pe_core_l14_336_v1')
    stills = vector_stream.frame_stream_sql(table, stills_only=True)
    assert f'ph.{STILLS}' in stills
    assert 'ph.photo_key = v.subject_key' in stills
    assert STILLS not in vector_stream.frame_stream_sql(table)


@pytest.mark.asyncio
async def test_the_near_duplicate_run_walks_the_frame_space_of_stills_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[dict[str, Any]] = []

    async def stream(
        session: Any, project: Any, space_key: str, after: int, limit: int, **kw: Any
    ) -> Any:
        asked.append(kw)
        return SimpleNamespace(photo_keys=[], matrix=np.zeros((0, 4), np.float32))

    @contextlib.asynccontextmanager
    async def scope():
        yield object()

    monkeypatch.setattr(vectors, 'stream_frame_vectors', stream)
    env = SimpleNamespace(
        project_id=PROJECT,
        scope=scope,
        plan=SimpleNamespace(
            vector_table=vector_ddl.qualified(12, 'frame', 'x_y_z'), dim=4, space_key='x_y_z'
        ),
    )
    assert await vectors.all_frames(env) == {}  # type: ignore[arg-type]
    assert asked == [{'stills_only': True}]
