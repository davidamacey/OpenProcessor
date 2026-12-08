"""The words a space row carries: its size with a unit and why it has no ready day."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.embedding_spaces import Role, Status, Target
from src.routers.curation.embedding_spaces import _view
from src.services.embedding_spaces.reindex_runs import LatestRun


def _found(status: Status, ready_at: dt.datetime | None) -> Any:
    space = SimpleNamespace(
        space_key='item_pe_crop',
        dim=1024,
        target=Target.ITEM.value,
        role=Role.PRIMARY,
        status=status,
        ready_at=ready_at,
    )
    model = SimpleNamespace(model_key='pe_core_l14_crop224', version=1)
    return SimpleNamespace(space=space, model=model)


def test_the_size_has_a_unit() -> None:
    assert _view(_found(Status.READY, dt.datetime.now(dt.UTC))).dim_label == '1,024 numbers'


@pytest.mark.parametrize(
    ('status', 'note'),
    [
        (Status.PENDING, 'Not ready yet'),
        (Status.READY, 'Day not recorded'),
    ],
)
def test_a_space_with_no_ready_day_says_why(status: Status, note: str) -> None:
    assert _view(_found(status, None)).ready_at_note == note


def test_a_space_with_a_ready_day_has_no_note() -> None:
    assert _view(_found(Status.READY, dt.datetime.now(dt.UTC))).ready_at_note is None


def test_a_count_of_vectors_has_its_unit() -> None:
    assert _view(_found(Status.READY, None), docs=0).docs_with_vector_label == '0 vectors'
    assert _view(_found(Status.READY, None), docs=1).docs_with_vector_label == '1 vector'
    assert _view(_found(Status.READY, None), docs=12345).docs_with_vector_label == '12,345 vectors'


def test_a_count_that_was_not_read_is_labelled_by_its_note() -> None:
    view = _view(_found(Status.PENDING, None))
    assert view.docs_with_vector_label == view.docs_with_vector_note == 'Not built yet'


@pytest.mark.parametrize(
    ('status', 'docs', 'words'),
    [
        (Status.PENDING, None, 'Not built yet. Choose Restart or backfill to build it.'),
        (
            Status.READY,
            0,
            'No build has run, so no photo has a vector here yet. Choose Restart or backfill to fill it.',
        ),
        (Status.FAILED, None, 'The last build failed. Choose Restart or backfill to try again.'),
    ],
)
def test_a_space_with_no_build_says_what_that_means_and_the_next_step(
    status: Status, docs: int | None, words: str
) -> None:
    assert _view(_found(status, None), docs=docs, runs_read=True).build_note == words


def test_a_space_with_vectors_and_no_recorded_build_does_not_claim_it_is_empty() -> None:
    note = _view(_found(Status.READY, None), docs=40, runs_read=True).build_note
    assert note is not None
    assert 'no photo' not in note.lower()


def test_a_run_means_no_note_and_a_route_that_read_no_runs_serves_none() -> None:
    run = LatestRun(run_id=uuid.uuid4(), mode='build', job_status='succeeded')
    assert _view(_found(Status.READY, None), docs=0, run=run, runs_read=True).build_note is None
    assert _view(_found(Status.READY, None), docs=0).build_note is None
