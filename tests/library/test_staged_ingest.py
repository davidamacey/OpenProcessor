"""Staged ingest (``OP_STAGED_INGEST``, the ``tiny`` footprint's default): faces and text wait, the rest is as today.

On a staged install the library's engine plan holds the detector and the library vector (and the quality
signals); the faces and the whole-photo text are not read, and the photo's ``face_detector`` and ``text_reader``
ledger rows are written ``pending`` for the ``faces`` and ``ocr`` scopes of the reprocess. Off, every footprint plans
and writes what it did before. Offline: the plan and the rows are built, nothing is sent to an engine.
"""

from __future__ import annotations

import dataclasses

import pytest
from curation.engine_fakes import engine_service
from curation.ingest_fakes import bound_recipe

from src.config import footprint
from src.config.env import EnvError
from src.domain.staged_analysis import STAGED_REASON
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_library import (
    LibraryAnalysers,
    LibraryAnswer,
    LibraryPhoto,
    library_rows,
)
from src.services.curation.ingest_recipe import CoreFlags, core_recipe


FULL = ('detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr', 'signals')
STAGED = ('detect', 'embed_frame', 'embed_crops', 'signals')


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_STAGED_INGEST', raising=False)
    monkeypatch.delenv('OP_FOOTPRINT', raising=False)


@pytest.mark.parametrize(
    ('name', 'staged'), [('tiny', True), ('small', False), ('standard', False)]
)
def test_the_footprint_decides_whether_ingest_is_staged(
    monkeypatch: pytest.MonkeyPatch, name: str, staged: bool
) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', name)
    assert footprint.staged_ingest() is staged
    assert bound_recipe().staged is staged
    assert core_recipe(CoreFlags()).staged is staged


def test_an_install_with_no_footprint_is_not_staged() -> None:
    assert footprint.staged_ingest() is False
    assert bound_recipe().staged is False


def test_the_setting_wins_over_the_footprint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    monkeypatch.setenv('OP_STAGED_INGEST', 'false')
    assert footprint.staged_ingest() is False
    monkeypatch.setenv('OP_FOOTPRINT', 'standard')
    monkeypatch.setenv('OP_STAGED_INGEST', 'true')
    assert footprint.staged_ingest() is True


def test_a_value_that_is_not_a_boolean_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STAGED_INGEST', 'sometimes')
    with pytest.raises(EnvError, match='OP_STAGED_INGEST'):
        footprint.staged_ingest()


@pytest.mark.parametrize('name', ['small', 'standard'])
def test_a_library_plan_off_the_tiny_footprint_is_unchanged(
    tmp_path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', name)
    svc, *_ = engine_service(tmp_path)
    svc.recipe = bound_recipe()
    plan = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert plan.branches == FULL
    assert plan.faces is not None
    assert plan.ocr is not None


def test_a_staged_library_plan_leaves_the_faces_and_the_text_out(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    svc, *_ = engine_service(tmp_path)
    svc.recipe = bound_recipe()
    plan = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert plan.branches == STAGED
    assert plan.faces is None
    assert plan.ocr is None


def test_staged_changes_no_workspace_plan(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    svc, *_ = engine_service(tmp_path)
    svc.recipe = bound_recipe()
    assert ingest_gpu_decode.ingest_engine_plan(svc).branches == (
        'detect',
        'embed_frame',
        'embed_crops',
    )


def test_a_recipe_defers_only_what_the_install_would_have_read(monkeypatch) -> None:
    staged = dataclasses.replace(bound_recipe(), staged=True)
    assert staged.defers_faces()
    assert staged.defers_text()
    assert not staged.runs_faces()
    assert not staged.runs_text()
    plain = bound_recipe()
    assert not plain.defers_faces()
    assert not plain.defers_text()
    assert plain.runs_text()
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert (
        not staged.defers_faces()
    )  # faces off stays skipped, never queued for a scope that refuses it


def _photo(answer: LibraryAnswer) -> LibraryPhoto:
    return LibraryPhoto(7, 'img', 100, 100, answer)


ANALYSERS = LibraryAnalysers(face=1, text=2, grouping=3, signals=None)


def test_a_staged_photo_gets_pending_rows_with_the_staged_reason() -> None:
    answer = LibraryAnswer(None, None, 'pending', text_pending=True)
    rows = library_rows([_photo(answer)], ANALYSERS)
    got = {(e.kind, e.state, e.reason) for e in rows.ledger}
    assert got == {
        ('face_detector', 'pending', STAGED_REASON),
        ('face_grouping', 'pending', None),
        ('text_reader', 'pending', STAGED_REASON),
    }
    assert rows.faces == []
    assert rows.text == {}


def test_a_photo_that_is_not_staged_keeps_its_rows() -> None:
    off = LibraryAnswer(None, None, 'skipped')
    got = {(e.kind, e.state, e.reason) for e in library_rows([_photo(off)], ANALYSERS).ledger}
    assert got == {
        ('face_detector', 'skipped', 'faces_disabled'),
        ('face_grouping', 'pending', None),
        ('text_reader', 'skipped', 'text_disabled'),
    }
