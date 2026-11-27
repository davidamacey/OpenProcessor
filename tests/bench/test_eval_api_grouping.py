"""``group_people``: a full people-grouping run before any person is looked up, waited for, and a refusal that names the cause."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from scripts.bench import _eval_api
from scripts.bench._eval_api import EXIT_PRECONDITION, HttpApi, group_people, require_persons


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)


def _api(handler: Callable[[httpx.Request], httpx.Response]) -> HttpApi:
    return HttpApi('http://stack', 'p', transport=httpx.MockTransport(handler))


def test_a_full_grouping_run_is_started_and_waited_for() -> None:
    seen: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        if request.method == 'POST':
            return httpx.Response(202, json={'id': 'job1'})
        return httpx.Response(200, json={'status': 'completed'})

    group_people(_api(handler), 60.0)
    assert seen[0][:2] == ('POST', '/curation/projects/p/library/people/grouping/runs')
    assert json.loads(seen[0][2]) == {'mode': 'full'}
    assert seen[-1][:2] == ('GET', '/curation/projects/p/jobs/job1')


def test_a_busy_library_is_waited_for_then_the_run_is_started() -> None:
    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            posts.append(1)
            if len(posts) == 1:
                return httpx.Response(409, json={'error': 'job_busy'})
            return httpx.Response(202, json={'id': 'job2'})
        return httpx.Response(200, json={'status': 'completed'})

    group_people(_api(handler), 60.0)
    assert len(posts) == 2


def test_a_grouping_run_that_does_not_complete_refuses() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            return httpx.Response(202, json={'id': 'j'})
        return httpx.Response(200, json={'status': 'failed'})

    with pytest.raises(SystemExit) as stopped:
        group_people(_api(handler), 60.0)
    assert stopped.value.code == EXIT_PRECONDITION


def test_an_excluded_identity_without_a_person_refuses_with_its_own_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    require_persons(0)
    with pytest.raises(SystemExit) as stopped:
        require_persons(3)
    assert stopped.value.code == EXIT_PRECONDITION
    assert EXIT_PRECONDITION not in (0, 1, 2, 3, 4, 5, 6, 7)
    assert '3 excluded identities have no person' in capsys.readouterr().err


def test_a_job_route_that_answers_busy_is_retried_until_the_running_job_ends() -> None:
    answers = iter(
        [httpx.Response(409, json={'detail': 'job_busy'}), httpx.Response(202, json={'id': 'ev1'})]
    )
    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.url.path)
        return next(answers)

    ref = _eval_api.post_when_free(
        _api(handler), '/library/events/rebuild', {'scope': 'full'}, 60.0
    )
    assert ref == {'id': 'ev1'}
    assert posts == ['/curation/projects/p/library/events/rebuild'] * 2


def test_a_route_still_busy_at_the_deadline_raises() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={'detail': 'job_busy'})

    with pytest.raises(httpx.HTTPStatusError):
        _eval_api.post_when_free(_api(handler), '/library/events/rebuild', {'scope': 'full'}, 0.0)
