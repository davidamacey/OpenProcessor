"""Shared steps of the live tests that combine projects (``/projects/combine*``) and delete them."""

from __future__ import annotations

from typing import Any

from .conftest import API_PREFIX, JOB_TERMINAL, request_when_free, wait_for_state, wait_until


def wait_project_deleted(api: Any, slug: str) -> None:
    assert wait_until(
        lambda: api.get(f'{API_PREFIX}/projects/{slug}').status_code == 404, timeout=180
    )


def delete_project(api: Any, slug: str) -> None:
    """Delete ``slug`` (retrying while its workers drain) and wait until it is gone."""
    deleted = request_when_free(
        lambda: api.delete(f'{API_PREFIX}/projects/{slug}', params={'confirm': slug}),
        busy='project_busy',
        timeout=150.0,
    )
    assert deleted.status_code == 202, deleted.text
    wait_project_deleted(api, slug)


def combine(api: Any, sources: list[str], target: str, display_name: str) -> dict[str, Any]:
    """Preview, then run, a combine of ``sources`` into the new project ``target``; the finished job.

    The first preview of projects that carry detector classes asks for a class mapping and serves
    its name-based suggestion; the combine is previewed again with it, as a client would.
    """
    request: dict[str, Any] = {
        'target': {'slug': target, 'display_name': display_name},
        'sources': [{'project': slug} for slug in sources],
    }
    first = api.post(f'{API_PREFIX}/projects/combine/preview', json=request)
    assert first.status_code == 200, first.text
    request['class_mapping'] = first.json()['suggested_mapping']
    preview = api.post(f'{API_PREFIX}/projects/combine/preview', json=request)
    assert preview.status_code == 200, preview.text
    assert preview.json()['ok'], preview.text
    started = api.post(
        f'{API_PREFIX}/projects/combine',
        json={**request, 'expected_preview_sha': preview.json()['preview_sha']},
    )
    assert started.status_code == 202, started.text
    job_id = started.json()['job_id']

    def fetch() -> dict[str, Any]:
        resp = api.get(f'{API_PREFIX}/projects/combine/{job_id}')
        assert resp.status_code == 200, resp.text
        body: dict[str, Any] = resp.json()
        return body

    job: dict[str, Any] = wait_for_state(fetch, lambda j: j['status'] in JOB_TERMINAL, timeout=240)
    assert job['status'] == 'completed', job
    return job
