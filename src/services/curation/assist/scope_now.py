"""A run's scope as it is now, against the members the run resolved."""

from __future__ import annotations

from src.services.curation.assist.models import AssistRunRequest, ClusterTarget, CropsTarget
from src.services.curation.assist.proposal_models import ScopeNow
from src.services.curation.assist.scope import filter_members, membership_overlap, proposal_scope


def _label(request: AssistRunRequest) -> str:
    target = request.target
    if isinstance(target, ClusterTarget):
        cluster_uid = target.cluster_uid
    elif isinstance(target, CropsTarget) and target.context is not None:
        cluster_uid = target.context.cluster_uid
    else:
        return 'the scope'
    return f'cluster {cluster_uid}'


async def current_members(request: AssistRunRequest) -> list[str] | None:
    """The visible member ids of the run's cluster scope now; ``None`` when the run has no
    cluster scope (a bare selection or a filter). A scope with no members now is an empty list."""
    flt = proposal_scope(request.target)
    if flt is None:
        return None
    from src.core.exceptions import RequestRejectedError

    try:
        members, _ = await filter_members(flt, label=_label(request))
    except RequestRejectedError as exc:
        if exc.status_code == 404:
            return []
        raise
    return members


async def scope_now(
    request: AssistRunRequest,
    *,
    before: list[str] | None,
    members: list[str] | None = None,
) -> ScopeNow | None:
    """How the scope changed since the run resolved it (``before``: the member ids the run
    kept, from :func:`~src.services.curation.assist.job.read_members`), or ``None`` when the
    run has no cluster scope or kept no member list. ``members`` is the caller's
    ``current_members`` when it already has them."""
    now = members if members is not None else await current_members(request)
    if now is None or before is None:
        return None
    return ScopeNow(**membership_overlap(before, now))


__all__ = ['current_members', 'scope_now']
