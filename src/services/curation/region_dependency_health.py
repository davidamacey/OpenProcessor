"""V-1 (fresh-start E2E findings 2026-09-25, coordinator visual review):
surface *why* the region-detection queue is stalled.

With a region profile configured but its served model(s) unreachable
(segmenter down, no `HF_TOKEN`, model never loaded, ...), items sit in
`pending_detection` forever -- by design, the detection worker never
writes a terminal status on an infra failure (see
`scripts/curation/worker/cascade.py`'s `_process_crop` docstring: doing
so would lock a crop out of the workflow once the underlying issue is
fixed). That's the right item-level behavior -- items stay retryable
with no code change needed here -- but the operator-facing surface
(`GET /ingest/region_drain`, `/stats/dataset`) had no way to tell
"stalled because nothing is running yet" apart from "stalled because a
dependency is down", both of which just read as a flat pending count
with no trend.

This checks the active profile's served model(s) directly from the API
process (which can always reach the frame engine over the network, unlike probing
the detection worker container, whose own heartbeat is written to a
container-local path the API can't see) and persists a per-model
"first seen unavailable" timestamp in the project's `region_dependency_health` marker
(`project_state`), so repeated polls report a stable `unavailable_since`, not "just now"
every time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.config.env import env_str
from src.config.project_context import current_project_id
from src.db.repos.records import get_project_state, modify_project_state
from src.db.session import project_tx
from src.services.detection.segmenter_state import SEGMENTER_WAITING
from src.services.models.model_readiness import installed_models
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile

_KEY = 'region_dependency_health'


async def _read_state(session: AsyncSession) -> dict[str, float]:
    project_id = current_project_id()
    async with project_tx(session, project_id):
        row = await get_project_state(session, project_id, _KEY)
    raw = {} if row is None else row.value
    return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}


async def _write_state(
    session: AsyncSession, read: dict[str, float], tracked: dict[str, float]
) -> None:
    """Persist only a change, merged into the stored row so a concurrent poll's entries survive."""
    if tracked == read:
        return
    recovered = set(read) - set(tracked)
    added = {m: v for m, v in tracked.items() if m not in read}

    def merge(current: dict[str, Any] | None) -> dict[str, Any]:
        stored = {k: v for k, v in (current or {}).items() if k not in recovered}
        return {**added, **stored}

    project_id = current_project_id()
    async with project_tx(session, project_id):
        await modify_project_state(session, project_id, _KEY, merge)


@dataclass(frozen=True)
class RegionDependencyStatus:
    """One served model the active region profile depends on."""

    role: str  # 'detector' | 'segmenter'
    model: str  # served model name
    ready: bool
    unavailable_since: str | None  # ISO8601, None when ready
    detail: str


def _model_state_map(repo_index: list[dict[str, Any]]) -> dict[str, str]:
    """``{model_name: state}`` from a model repository-index response.
    A model absent from the index entirely (never loaded) has no entry."""
    return {
        str(entry.get('name', '')): str(entry.get('state', ''))
        for entry in repo_index
        if entry.get('name')
    }


async def _default_check_segmenter_health() -> tuple[bool, str]:
    """``GET {OP_SEGMENTER_URL}/health`` -- delegates to the same probe
    ``GET /curation/models/status`` already uses for the segmenter roster
    entry (:func:`src.services.detection.segmenter_health._segmenter_health`),
    rather than re-implementing an HTTP health check here. That probe
    hits the segmenter's own HTTP service directly and reads whether its
    model is loaded or loads when needed -- unlike the model repository
    index, which SAM 3 (or whatever's configured) never appears in, since it
    isn't an engine-served model (V-1 follow-up)."""
    from src.services.detection.segmenter_health import _segmenter_health

    url = env_str('OP_SEGMENTER_URL')
    if not url:
        return False, 'No segmenter is set up. Ask whoever runs this installation to set one up.'
    # OP_SEGMENTER_URLS may load-balance across several hosts; one healthy
    # host is enough to characterize the dependency as reachable, same as
    # the /models/status roster probe.
    first_url = url.split(',')[0].strip().rstrip('/')
    status, last_error = await _segmenter_health(first_url)
    if status == 'ready':
        return True, f'{first_url}/health ready'
    if status == 'busy':
        return False, SEGMENTER_WAITING
    return False, last_error or f'{first_url}/health unavailable'


async def check_region_dependencies(
    session: AsyncSession,
    get_repository_index: Callable[[], Awaitable[list[dict[str, Any]]]],
    profile: DetectionProfile,
    *,
    now: datetime | None = None,
    check_segmenter_health: Callable[[], Awaitable[tuple[bool, str]]] | None = None,
) -> list[RegionDependencyStatus]:
    """Check the active profile's detector/segmenter dependencies.

    The detector is engine-served, so it's checked against the frame engine's
    repository index (``get_repository_index``). The segmenter (e.g.
    SAM 3) runs as its own HTTP service, not in the frame engine -- it's checked via
    ``check_segmenter_health`` (defaults to :func:`_default_check_segmenter_health`,
    a ``GET {OP_SEGMENTER_URL}/health`` with a short timeout; one that waits
    for card memory is not ready and not unavailable either). Looking the segmenter up in the model repository
    index (the original implementation) meant ``stall_reason`` never
    cleared even with a perfectly healthy segmenter, since it would never
    appear in that index.

    Returns one :class:`RegionDependencyStatus` per configured (non-empty)
    dependency, in ``(role, model)`` stable order -- detector first, then
    segmenter. Empty when the profile has neither a ``detector_model`` nor a
    segmenter prompt (no active profile -- nothing to check; the neutral/off
    case, not a stall). A segmenter-only profile is checked on the segmenter.
    """
    if not profile.detector_model and not profile.segmenter_text_prompt:
        return []

    ts = now or datetime.now(UTC)
    epoch = ts.timestamp()
    read = await _read_state(session)
    tracked = dict(read)
    results: list[RegionDependencyStatus] = []

    # ---- detector: model repository index ----
    if profile.detector_model:
        model = profile.detector_model
        try:
            repo_index = await get_repository_index()
        except UpstreamError as exc:
            # The engine itself unreachable from the API (the one failure
            # ``ModelControlService.get_repository_index`` documents) --
            # unknown-unavailable, not silently "ready".
            since = tracked.setdefault(model, epoch)
            results.append(
                RegionDependencyStatus(
                    role='detector',
                    model=model,
                    ready=False,
                    unavailable_since=datetime.fromtimestamp(since, tz=UTC).isoformat(),
                    detail=f'Model repository index unavailable: {exc}',
                )
            )
        else:
            states = _model_state_map(repo_index)
            frame_engine_state = states.get(model)
            # a model that is not loaded loads on the worker's next call: only one that cannot load stalls it
            ready = frame_engine_state == 'READY' or model in installed_models(repo_index)
            if ready:
                tracked.pop(model, None)
                results.append(
                    RegionDependencyStatus(
                        role='detector',
                        model=model,
                        ready=True,
                        unavailable_since=None,
                        detail='READY'
                        if frame_engine_state == 'READY'
                        else 'loads on its next use',
                    )
                )
            else:
                since = tracked.setdefault(model, epoch)
                detail = (
                    f'The frame engine reports state={frame_engine_state!r}'
                    if frame_engine_state is not None
                    else 'not in model repository index (never loaded)'
                )
                results.append(
                    RegionDependencyStatus(
                        role='detector',
                        model=model,
                        ready=False,
                        unavailable_since=datetime.fromtimestamp(since, tz=UTC).isoformat(),
                        detail=detail,
                    )
                )

    # ---- segmenter: its own HTTP service, never the frame engine ----
    if profile.segmenter_name:
        model = profile.segmenter_name
        checker = check_segmenter_health or _default_check_segmenter_health
        ready, detail = await checker()
        if detail == SEGMENTER_WAITING:
            tracked.pop(model, None)
            results.append(
                RegionDependencyStatus(
                    role='segmenter',
                    model=model,
                    ready=False,
                    unavailable_since=None,
                    detail=detail,
                )
            )
        elif ready:
            tracked.pop(model, None)
            results.append(
                RegionDependencyStatus(
                    role='segmenter',
                    model=model,
                    ready=True,
                    unavailable_since=None,
                    detail=detail,
                )
            )
        else:
            since = tracked.setdefault(model, epoch)
            results.append(
                RegionDependencyStatus(
                    role='segmenter',
                    model=model,
                    ready=False,
                    unavailable_since=datetime.fromtimestamp(since, tz=UTC).isoformat(),
                    detail=detail,
                )
            )

    await _write_state(session, read, tracked)
    return results


def stall_reason(
    dependencies: list[RegionDependencyStatus], *, pending_detection: int
) -> str | None:
    """A single human-readable reason string for the dashboard, or None
    when there's nothing to explain (nothing pending, or every
    dependency is ready)."""
    if pending_detection <= 0:
        return None
    unavailable = [d for d in dependencies if not d.ready]
    # The cascade falls through to the segmenter when the detector is missing
    # (segmenter-only deployments), so a down detector only stalls the queue
    # when no ready segmenter can take over. A down segmenter still stalls
    # the items the detector misses.
    if any(d.role == 'segmenter' and d.ready for d in dependencies):
        unavailable = [d for d in unavailable if d.role != 'detector']
    if not unavailable:
        return None
    parts = [
        f'{d.role} ({d.model}) unavailable since {d.unavailable_since}'
        if d.unavailable_since
        else f'{d.role} ({d.model}): {d.detail}'
        for d in unavailable
    ]
    return f'{pending_detection} item(s) awaiting region detection; ' + '; '.join(parts)


__all__ = [
    'RegionDependencyStatus',
    'check_region_dependencies',
    'stall_reason',
]
