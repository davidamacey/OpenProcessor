"""Row ``dup_start``: a job start twice on a throwaway project: busy, idempotent, and served as running.

Job kind ``cluster_run`` (``POST .../clusters/runs``, exclusive group per embedding space; 409 ``job_busy``,
``Idempotency-Key`` on every job-start route since ``5ddcfcdb5``). On a project this row creates and deletes:

1. start with key A -> 202 and a job id;
2. start with key B -> 409 ``job_busy``;
3. start with key A again -> 202 and the same job id;
4. the served running state a reloaded page reads: the job in ``GET .../jobs?kind=cluster_run&status=queued&status=running``
   and ``GET .../jobs/{id}`` saying ``queued`` or ``running``.

There is no cancel route for this kind; deleting the project at the end cancels what is left. The Bake-off
page disables its button from ``runs[].state`` of ``GET .../bakeoff/runs`` (``liveRun`` in
``frontend/src/routes/p/[project]/bakeoff/+page.svelte``); a bake-off needs an export with a frozen test
split, which an empty throwaway project does not have, so the Bake-off page is a manual check.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Final

import httpx

from scripts.bench.live_checks import verdict as v
from scripts.bench.project_create_stages import one_create


if TYPE_CHECKING:
    from scripts.bench.live_checks.ctx import Ctx

KIND: Final = 'cluster_run'
START_BODY: Final = {'target': 'item', 'level': 'class'}
LIVE: Final = ('queued', 'running')


def run(ctx: Ctx) -> v.Row:
    bar = 'second start with another key is 409 job_busy; same key returns the same job; served state is running'
    slug = f'livecheck-{uuid.uuid4().hex[:8]}'
    base = f'{ctx.api.base_url}{ctx.api.prefix}'
    headers = ctx.api.headers()
    key_a, key_b = f'live-a-{uuid.uuid4().hex}', f'live-b-{uuid.uuid4().hex}'
    start = ctx.api.project_path(slug, '/clusters/runs')
    with httpx.Client(headers=headers) as http:
        try:
            one_create(http, base, slug)
            first = ctx.api.send('POST', start, json=START_BODY, headers={'Idempotency-Key': key_a})
            first_job = (first.json() or {}).get('job_id') if first.status == 202 else None
            other = ctx.api.send('POST', start, json=START_BODY, headers={'Idempotency-Key': key_b})
            same = ctx.api.send('POST', start, json=START_BODY, headers={'Idempotency-Key': key_a})
            state_view = (
                ctx.api.get(ctx.api.project_path(slug, f'/jobs/{first_job}')) if first_job else None
            )
            listing = ctx.api.get(
                ctx.api.project_path(slug, f'/jobs?kind={KIND}&status=queued&status=running')
            )
        finally:
            http.delete(f'{base}/projects/{slug}', params={'confirm': slug}, timeout=120)
    listed = [j.get('id') for j in ((listing.json() or {}).get('items') or [])]
    viewed = (state_view.json() or {}).get('status') if state_view is not None else None
    running = first_job in listed and viewed in LIVE if first_job else None
    finished_early = first_job is not None and viewed not in LIVE and other.status == 202
    verdict: v.Verdict
    if finished_early:
        verdict, summary = 'info', 'the job finished before the duplicate start; rerun'
    else:
        verdict, summary = v.dup_verdict(
            first_status=first.status,
            other_key_status=other.status,
            other_key_error=other.error,
            same_key_status=same.status,
            same_key_job=(same.json() or {}).get('job_id') if same.status == 202 else None,
            first_job=first_job,
            served_state_running=running,
        )
    return v.Row('dup_start', verdict, bar, summary, {
        'kind': KIND, 'first': first.status, 'other_key': other.status, 'other_error': other.error,
        'same_key': same.status, 'served_status': viewed, 'listed_running': first_job in listed,
    })  # fmt: skip
