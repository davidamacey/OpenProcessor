"""The engine plan and the answer of a workspace that stored ``face_traits`` (card F7a, plan 17 section 3.6): faces and
the blink and smile scores, no vector, and the write keeps every face row free of a person, vector or ledger row."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from _switch_sets import faces_switch
from curation.engine_fakes import engine_service

from src.domain import frame_engine_wire as wire
from src.domain.processing_choice import resolve_choice
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_library import LibraryAnswer, LibraryPhoto, face_rows
from src.services.curation.ingest_workspace_faces import (
    WORKSPACE_FACE_BRANCHES,
    store_workspace_faces,
)
from src.services.engine_faces import FACE_CONFIDENCE, expression_spec, face_spec


STAGES = {'detect', 'embed_frame', 'embed_crops', 'face_traits'}
# the statements are replaced in these tests, so neither is ever used
NO_SESSION: Any = None
NO_PROJECT: Any = None


def _service(tmp_path: Any, *, faces: bool = True) -> Any:
    svc, *_ = engine_service(tmp_path)
    choice = resolve_choice('workspace', stages=STAGES, allowed=faces_switch(faces))
    svc.recipe = dataclasses.replace(svc.recipe, choice=choice)
    return svc


def test_a_workspace_with_face_traits_asks_for_faces_and_expressions_and_never_face_embed(
    tmp_path: Any,
) -> None:
    plan = ingest_gpu_decode.ingest_engine_plan(_service(tmp_path))
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops', 'faces', 'expressions')
    assert 'face_embed' not in plan.branches
    assert plan.faces == face_spec(FACE_CONFIDENCE)
    assert plan.expressions == expression_spec()
    assert plan.ocr is None


def test_a_recipe_built_with_faces_on_sends_no_face_branch_once_the_server_has_them_off(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = _service(tmp_path)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert not set(plan.branches) & {'faces', 'face_embed', 'expressions'}


def test_that_plan_survives_the_engine_wire(tmp_path: Any) -> None:
    plan = ingest_gpu_decode.ingest_engine_plan(_service(tmp_path))
    assert wire.parse_plan(plan.to_json().encode(), has_boxes=False, derived_work=False) == plan


def test_a_workspace_without_the_stage_asks_for_no_face_branch(tmp_path: Any) -> None:
    svc, *_ = engine_service(tmp_path)
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert not set(plan.branches) & {'faces', 'face_embed', 'expressions'}
    assert plan.faces is None
    assert plan.expressions is None


def test_a_library_plan_is_unchanged_by_the_workspace_stage(tmp_path: Any) -> None:
    svc, *_ = engine_service(tmp_path, kind='library')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert 'face_embed' in plan.branches


def test_the_tolerated_branches_of_a_workspace_are_only_the_two_face_branches() -> None:
    assert {'faces', 'expressions'} == WORKSPACE_FACE_BRANCHES


def _photo(*, faces: bool = True) -> LibraryPhoto:
    answer = LibraryAnswer(
        faces=(
            {
                'face_boxes': [[0.1, 0.1, 0.3, 0.4]],
                'face_landmarks': [[0.15, 0.2, 0.25, 0.2, 0.2, 0.28, 0.16, 0.35, 0.24, 0.35]],
                'face_scores': [0.97],
                'face_quality': [0.8],
                'face_sharpness': [55.0],
                'face_eyes_closed': [0.9],
                'face_smile': [0.1],
            }
            if faces
            else None
        ),
        text=None,
        faces_status='done' if faces else 'failed',
        expressions='done' if faces else 'absent',
    )
    return LibraryPhoto(7, 'a' * 32, 1000, 800, answer)


def test_the_face_rows_of_a_workspace_answer_carry_scores_and_no_vector_and_no_person() -> None:
    rows, vectors = face_rows(_photo(), 3)
    assert vectors == []
    (row,) = rows
    assert (row['eyes_closed'], row['smile'], row['sharpness']) == (0.9, 0.1, 55.0)
    assert row['person_item_key'] is None


@pytest.mark.asyncio
async def test_a_failed_face_branch_writes_no_row_and_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import ingest_workspace_faces as module

    async def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError('no statement may run for an unanswered photo')

    monkeypatch.setattr(module, 'upsert_results', boom)
    monkeypatch.setattr(module, 'delete_faces_of_photos', boom)
    await store_workspace_faces(
        NO_SESSION, NO_PROJECT, [_photo(faces=False)], refreshed=frozenset({7})
    )


@pytest.mark.asyncio
async def test_a_refreshed_photo_loses_its_old_faces_and_a_new_one_loses_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import ingest_workspace_faces as module

    calls: dict[str, Any] = {}

    async def analyser(*_args: Any) -> int:
        return 3

    async def delete(_session: Any, _project: Any, keys: list[int]) -> int:
        calls['deleted'] = keys
        return 0

    async def upsert(_session: Any, _project: Any, writes: list[Any]) -> None:
        calls['writes'] = [(w.table, len(w.rows)) for w in writes]

    monkeypatch.setattr(module, 'face_detector_analyser', analyser)
    monkeypatch.setattr(module, 'delete_faces_of_photos', delete)
    monkeypatch.setattr(module, 'upsert_results', upsert)
    await store_workspace_faces(NO_SESSION, NO_PROJECT, [_photo()], refreshed=frozenset({7}))
    assert calls['deleted'] == [7]
    assert calls['writes'] == [('faces', 0), ('faces', 1)]
    calls.clear()
    await store_workspace_faces(NO_SESSION, NO_PROJECT, [_photo()])
    assert calls['deleted'] == []
