"""``detect`` over more images than run inline is a background job; region
and vlm would flip ahead of it, so that mix is refused rather than reordered."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.services.curation import reprocess
from src.services.curation.reprocess_models import ReprocessRequest, ReprocessTargets
from src.services.curation.reprocess_targets import ReprocessTargetsError


def _request(scopes: list[str], images: int) -> ReprocessRequest:
    return ReprocessRequest(
        targets=ReprocessTargets(image_ids=[f'{i:032x}' for i in range(images)]),
        scopes=scopes,
        dry_run=True,
    )


@pytest.fixture(autouse=True)
def seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """The photos the ids name, and the counts each scope's dry run reads from the record."""

    async def resolve_images(request: ReprocessRequest, kind: str, *, with_items: bool) -> Any:
        ids = request.targets.image_ids or []
        return [SimpleNamespace(image_id=i, photo_key=n) for n, i in enumerate(ids)], 0, None

    async def item_where(_request: Any, _kind: str) -> Any:
        return None, 0

    async def plan_vlm(_where: Any, *, not_found: int = 0) -> Any:
        return SimpleNamespace(scope='vlm')

    async def plan_region(_request: Any, _kind: str) -> Any:
        return SimpleNamespace(scope='region'), []

    monkeypatch.setattr(reprocess, 'resolve_images', resolve_images)
    monkeypatch.setattr(reprocess, '_item_where', item_where)
    monkeypatch.setattr(reprocess, 'plan_vlm', plan_vlm)
    monkeypatch.setattr(reprocess, '_plan_region', plan_region)


@pytest.mark.asyncio
@pytest.mark.parametrize('other', ['region', 'vlm'])
async def test_detect_with_region_or_vlm_above_the_sync_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    monkeypatch.setenv('OP_REPROCESS_SYNC_MAX', '2')
    with pytest.raises(ReprocessTargetsError, match='background job'):
        await reprocess.plan_reprocess(_request(['detect', other], 3))


@pytest.mark.asyncio
async def test_the_same_mix_within_the_sync_limit_runs_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_REPROCESS_SYNC_MAX', '2')
    plan = await reprocess.plan_reprocess(_request(['detect', 'region'], 2))
    assert [r.scope for r in plan.results] == ['detect', 'region']


@pytest.mark.asyncio
async def test_a_large_detect_alone_or_with_embed_is_still_one_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_REPROCESS_SYNC_MAX', '2')

    async def counts(_photos: Any, _spec: Any) -> dict[str, int]:
        return {}

    monkeypatch.setattr(reprocess, 'plan_embed_counts', counts)
    plan = await reprocess.plan_reprocess(_request(['detect', 'embed'], 3))
    assert [r.scope for r in plan.results] == ['detect', 'embed']
