"""The words a space row carries: its size with a unit and why it has no ready day."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.embedding_spaces import Role, Status, Target
from src.routers.curation.embedding_spaces import _view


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
