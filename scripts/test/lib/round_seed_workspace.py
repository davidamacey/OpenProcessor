"""The workspace part of the round's seed (`round_seed.py documents --workspace SLUG`).

Three settings screens open a config document by name (`/settings/open-vocab/[name]`,
`/settings/ingest-profiles/[name]`, `/settings/region-profiles/[name]`) and the region screens of the
Workspace exist only while the project serves a region profile (`GET {W}/health` `region_profile`). The
seed makes each document through the config-store routes with the bodies of the browser tests' own seeds
(`frontend/e2e/fixtures/live_seeds.py`, one source of truth) and activates the region profile when the
workspace serves none.

The items and the map of the workspace come from the library photos the seed sends to it
(`send_to_project`). A send copies what a photo's file holds, not a place set in the library (the folder step
writes the seed's place into each file), and a photo already in the workspace is a duplicate and gets nothing
new (`src/services/projects/combine/record_copy.py`); the send step fails when the workspace has no map after
it.

A copied item never enters the region stage on its own (only ingest and dataset import queue items), so the
seed queues them as a person would (`POST .../reprocess`, items with no region status) and waits for the region
worker. The VLM judges each proposed box (combined stage, `scripts/curation/worker/combined_resolve.py`; all
boxes wrong while the region is visible is `verify_rejected`). The seed's profile asks for wheels on vehicles
with the general detector, whose boxes inside a vehicle are the vehicle or its neighbours, so the verifier
honestly finds them wrong. If it rejects none, the seed rejects one region as a person does
(`PATCH .../crops/{id}/region_meta`), which reads the same `verify_rejected`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Final
from urllib.parse import quote

from ch4_live_api import ApiError, LiveApi  # a sibling script, not a package

from src.config.region_state import RegionStatus


Step = tuple[str, Callable[[], None]]
WaitJob = Callable[[str | None], None]
REJECTED: Final = RegionStatus.VERIFY_REJECTED


def live_seed_post(api: LiveApi) -> Callable[[str, dict[str, Any]], tuple[int, str]]:
    """`live_seeds`' create call over `LiveApi`, which raises on an answer that is not 2xx: a create route
    answers 201 (the contract), so a 2xx is reported as 201 and a refusal as its own status and body."""

    def post(path: str, body: dict[str, Any]) -> tuple[int, str]:
        try:
            return 201, json.dumps(api.post(path, body))
        except ApiError as exc:
            return exc.status, exc.body

    return post


def activate_region_profile(api: LiveApi, prefix: str, name: str) -> None:
    """Activate `name` unless the workspace serves a region profile already (any served one does)."""
    held = api.get(f'{prefix}/region_profiles/active').get('active')
    if held and held.get('name'):
        return
    api.post(f'{prefix}/region_profiles/{quote(name, safe="")}/activate', {'expected_active': held})


def workspace_steps(api: LiveApi, prefix: str, seeds: Any) -> list[Step]:
    """The config documents of the workspace, by name and only when missing; then the served region
    profile. `seeds` is the `live_seeds` module."""

    def ensure(seed: Any) -> Callable[[], None]:
        def step() -> None:
            seeds.ensure_seed(seed, prefix, api.get, live_seed_post(api))

        return step

    def region() -> None:
        ensure(seeds.REGION_PROFILE)()
        activate_region_profile(api, prefix, seeds.REGION_PROFILE.name)

    return [
        ('open_vocab', ensure(seeds.OPEN_VOCAB)),
        ('ingest_profile', ensure(seeds.INGEST_PROFILE)),
        ('region_profile', region),
    ]


def send_step(
    api: LiveApi,
    library_prefix: str,
    workspace_prefix: str,
    workspace: str,
    ids: list[str],
    wait: WaitJob,
) -> Step:
    """The placed photos of the library sent to the workspace, after its region profile is served; the
    workspace must have a map after it."""

    def send() -> None:
        body = {'selection': {'image_ids': ids}, 'target': {'slug': workspace}}
        sent = api.post(f'{library_prefix}/library/send_to_project', body)
        wait(sent.get('job_id'))
        if api.get(f'{workspace_prefix}/map').get('available'):
            return
        left_out = sent['n_left_out_by_rules'] + sent['n_left_out_trashed']
        held = len(ids) - sent['n_photos'] - left_out
        raise RuntimeError(
            f'the workspace serves no map after the send: {held} of the {len(ids)} photos were not '
            f'copied because it holds them already or they are videos, {sent["n_photos"]} were copied '
            f'and {left_out} left out'
        )

    return ('send_to_workspace', send)


def has_rejected_region(api: LiveApi, prefix: str) -> bool:
    """A rejected item that carries a reason: the screen's reason label is what the data test reads."""
    page = api.get(f'{prefix}/review/regions?region_status={REJECTED}&limit=50')
    return any(row.get('region_rejection_reason') for row in page.get('items') or ())


def region_step(api: LiveApi, prefix: str, wait_region: Callable[[], None]) -> Step:
    """The region stage over the items the send brought, then one region that reads `verify_rejected`
    (`wait_region` returns when the region worker has nothing left)."""

    def rejected() -> bool:
        return has_rejected_region(api, prefix)

    def reject_one() -> None:
        for query in ('box_state=proposed&', ''):  # a box still open, else one the verifier kept
            rows = api.get(f'{prefix}/regions?{query}limit=50').get('items') or []
            boxed = next((row for row in rows if row.get('region_boxes')), None)
            if boxed is None and rows and not query:
                # no detector drew a box: a person draws one, for a reason is kept on a box only
                boxed = rows[0]
                box = {'boxes': [{'bbox_norm': [0.25, 0.25, 0.75, 0.75]}], 'frame': 'parent'}
                api.request('PUT', f'{prefix}/crops/{boxed["crop_id"]}/regions', box)
            if boxed is not None:
                body = {'region_status': REJECTED, 'region_rejection_reason': 'human'}
                api.request('PATCH', f'{prefix}/crops/{boxed["crop_id"]}/region_meta', body)
                return
        raise RuntimeError('the region stage left no item to reject on the sent items')

    def step() -> None:
        if rejected():
            return
        body = {'targets': {'filter': {'missing_status': True}}, 'scopes': ['region']}
        api.post(f'{prefix}/reprocess', {**body, 'dry_run': False})
        wait_region()
        if rejected():
            return
        reject_one()
        if not rejected():
            raise RuntimeError(f"a person's rejection does not read as {REJECTED}")

    return ('rejected_region', step)
