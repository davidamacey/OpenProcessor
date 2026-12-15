"""A change of persons starts the graph build of scope ``people``: a grouping run that changed memberships, and a
merge, a split or a face decision. Without a database: the job start is recorded, not made.

A full events rebuild that finds the same events changes no edge, so it starts no graph build; before this rule a
regroup between it and the memories build left the people stages (presence, co-presence, groups) as they were.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.exc import OperationalError

from src.services.face_identity import grouping
from src.services.library.graph import stages, start as graph_start
from src.services.library.graph.job import JOB_KIND
from src.services.library.people import edits
from src.services.record import human
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from src.services.record.human import GalleryBuilderFor


PROJECT = uuid.UUID(int=11)
JOB = uuid.UUID(int=12)
OP = uuid.UUID(int=13)


def _recorder(monkeypatch: pytest.MonkeyPatch, *, busy: bool = False) -> list[dict[str, Any]]:
    started: list[dict[str, Any]] = []

    async def start(project: Any, kind: str, key: str, **kw: Any) -> bool:
        started.append({'project': project, 'kind': kind, 'key': key, **kw})
        return not busy

    monkeypatch.setattr(graph_start, 'start_job_or_busy', start)
    return started


def _grouping(monkeypatch: pytest.MonkeyPatch, rows_changed: int) -> None:
    async def run(*_a: Any, **_k: Any) -> dict[str, int | str]:
        return {'faces': 9, 'persons': 2, 'rows_changed': rows_changed}

    async def thumbs(*_a: Any, **_k: Any) -> bool:
        return True

    class Bound:
        async def __aenter__(self) -> uuid.UUID:
            return PROJECT

        async def __aexit__(self, *_a: object) -> None:
            return None

    monkeypatch.setattr(grouping, 'run_grouping', run)
    monkeypatch.setattr(grouping, 'current_project_key', lambda: 1)
    monkeypatch.setattr(grouping, 'bound_job_project', lambda _ctx: Bound())
    monkeypatch.setattr(grouping.face_thumbs, 'start_after_job', thumbs)


def test_a_grouping_run_that_changed_persons_starts_the_people_graph_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _recorder(monkeypatch)
    _grouping(monkeypatch, rows_changed=40)
    asyncio.run(grouping.run_group_job(fake_job_context(SimpleNamespace(job_id=JOB))))
    assert started == [
        {
            'project': PROJECT,
            'kind': JOB_KIND,
            'key': f'{JOB_KIND}:people:{JOB}',
            'params': {'scope': stages.PEOPLE},
            'requested_by': grouping.REQUESTER,
            'parent_job_id': JOB,
        }
    ]


def test_a_grouping_run_that_changed_nothing_starts_no_graph_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _recorder(monkeypatch)
    _grouping(monkeypatch, rows_changed=0)
    asyncio.run(grouping.run_group_job(fake_job_context(SimpleNamespace(job_id=JOB))))
    assert started == []


def _act(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    async def run(*_a: Any, **_k: Any) -> human.GalleryOneResult:
        return human.GalleryOneResult(OP if status == 'written' else None, status)

    monkeypatch.setattr(edits.human, 'run_gallery_one', run)


def _one(kind: str) -> Any:
    async def build_for(_op: str) -> list[Any]:
        return []

    return asyncio.run(
        edits._one(
            PROJECT,
            kind=kind,
            params={},
            subjects=edits._people_subjects([1]),
            build_for=cast('GalleryBuilderFor', build_for),
        )
    )


@pytest.mark.parametrize('kind', ['person_merge', 'person_split', 'face_confirm'])
def test_a_merge_a_split_or_a_face_decision_starts_the_people_graph_build(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    started = _recorder(monkeypatch)
    _act(monkeypatch, 'written')
    _one(kind)
    assert [(s['key'], s['params'], s['requested_by']) for s in started] == [
        (f'{JOB_KIND}:people:{OP}', {'scope': stages.PEOPLE}, edits.GRAPH_REQUESTER)
    ]


def test_a_name_or_an_act_that_wrote_nothing_starts_no_graph_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graph reads a person's name when it serves a fact, never at build time: a name, a hide, a cover or a
    pin changes no relation. An act that wrote nothing changed nothing."""
    started = _recorder(monkeypatch)
    _act(monkeypatch, 'written')
    _one('person_edit')
    _act(monkeypatch, 'skipped')
    _one('person_merge')
    assert started == []


def test_a_graph_start_that_fails_does_not_fail_the_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The change is committed before the start: a refused or failed start is logged, and the nightly build
    reads the persons as they are."""

    async def broken(*_a: Any, **_k: Any) -> bool:
        raise OperationalError('SELECT 1', {}, Exception('down'))

    monkeypatch.setattr(graph_start, 'start_job_or_busy', broken)
    assert asyncio.run(graph_start.start_people_build(PROJECT, 'k', requested_by='t')) is False
