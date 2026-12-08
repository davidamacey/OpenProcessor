"""The live restore test waits for a job through the offline swap (chapter 11 gate, run 2).

While a restore swaps databases the front answers ``GET /curation/jobs/<id>`` with the documented ``503``
(error ``maintenance``); the wait must keep asking and read the job when the front is back.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.live.conftest import wait_job


class Answer:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status_code, self._body = status, body
        self.text = str(body)

    def json(self) -> dict[str, Any]:
        return self._body


class Api:
    def __init__(self, answers: list[Answer]) -> None:
        self.answers, self.asked = answers, 0

    def get(self, path: str) -> Answer:
        self.asked += 1
        return self.answers[min(self.asked, len(self.answers)) - 1]


OFFLINE = Answer(503, {'error': 'maintenance', 'level': 'offline'})
RUNNING = Answer(200, {'status': 'running'})
DONE = Answer(200, {'status': 'completed'})


def test_the_wait_goes_through_the_offline_answer_to_the_finished_job() -> None:
    api = Api([RUNNING, OFFLINE, OFFLINE, DONE])
    job = wait_job(api, 'j', timeout=30, prefix='/curation', through_maintenance=True)
    assert job['status'] == 'completed'
    assert api.asked == 4


def test_without_the_flag_a_503_is_still_a_failure() -> None:
    with pytest.raises(AssertionError):
        wait_job(Api([OFFLINE]), 'j', timeout=5, prefix='/curation')


def test_a_503_that_is_not_the_maintenance_one_is_still_a_failure() -> None:
    other = Answer(503, {'error': 'engine_busy'})
    with pytest.raises(AssertionError):
        wait_job(Api([other]), 'j', timeout=5, prefix='/curation', through_maintenance=True)
