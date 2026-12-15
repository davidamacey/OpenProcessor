"""Live: the detector catalogue (plan 22, card PD2) on the harness stack.

A workspace and a library are each offered the detector their ingest profile names, by the config vocabulary and, for
the library, by the video choice. A model the ``default`` project trained and promoted, and did not share, is offered to
no other project, whatever the repository holds. The tiny uploaded detector of the plan's live row needs the real
export worker: the harness worker is a stand-in that places no model, so that row waits for the GPU round.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from ._ingest_support import DETECTOR_MODEL, IngestProject, ingest_project
from .conftest import API_PREFIX, wait_for_state
from .test_live_models_promote import finished_run


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.live

TRAIN = f'{API_PREFIX}/projects/default/train'


@pytest.fixture(scope='module')
def workspace(api: Any) -> Iterator[IngestProject]:
    with ingest_project(api, 'catws') as handle:
        yield handle


@pytest.fixture(scope='module')
def library(api: Any) -> Iterator[IngestProject]:
    with ingest_project(api, 'catlib', kind='library') as handle:
        yield handle


@pytest.fixture(scope='module')
def unshared_promotion(api: Any) -> str:
    """A model the ``default`` project promoted and shared with nobody."""
    job_id = finished_run(api)
    name = f'catprom_{uuid.uuid4().hex[:6]}'
    promoted = api.post(
        f'{TRAIN}/promote/{job_id}', params={'force': True}, json={'triton_name': name}
    )
    assert promoted.status_code == 202, promoted.text
    final = wait_for_state(
        lambda: api.get(f'{TRAIN}/promote/{job_id}/jobs/{promoted.json()["promote_id"]}').json(),
        lambda s: s.get('status') in ('done', 'failed'),
        timeout=180,
    )
    assert final['status'] == 'done', final
    return name


def _vocabulary(
    api: Any, project: IngestProject, *, others: bool = False
) -> dict[str, dict[str, Any]]:
    resp = api.get(f'{project.prefix}/config/vocabulary', params={'include_other_projects': others})
    assert resp.status_code == 200, resp.text
    return {d['name']: d for d in resp.json()['detectors']}


def test_a_workspace_and_a_library_are_offered_the_detector_their_profile_names(
    api: Any, workspace: IngestProject, library: IngestProject
) -> None:
    for project in (workspace, library):
        offered = _vocabulary(api, project)
        assert DETECTOR_MODEL in offered, sorted(offered)
        assert offered[DETECTOR_MODEL]['source'] in ('shipped', 'uploaded')


def test_a_library_video_choice_offers_the_same_detector(api: Any, library: IngestProject) -> None:
    resp = api.get(f'{library.prefix}/processing/video')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert DETECTOR_MODEL in {d['model'] for d in body['detectors']}
    assert body['more_not_listed'] is False


def test_another_projects_unshared_promotion_is_offered_to_no_project(
    api: Any, workspace: IngestProject, library: IngestProject, unshared_promotion: str
) -> None:
    own = api.get(f'{API_PREFIX}/projects/default/config/vocabulary').json()['detectors']
    assert {d['name']: d['source'] for d in own}.get(unshared_promotion) == 'promoted'
    for project in (workspace, library):
        assert unshared_promotion not in _vocabulary(api, project)
        assert unshared_promotion not in _vocabulary(api, project, others=True)
    video = api.get(f'{library.prefix}/processing/video').json()
    assert unshared_promotion not in {d['model'] for d in video['detectors']}
