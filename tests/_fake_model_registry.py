"""An in-memory stand-in for ``src.services.training.model_registry`` (the offline tier has no
database; the ``db`` tier runs the real module against PostgreSQL).

Seed it with ``promote(...)``. It keeps the same rules as the repository: one live promotion per
frame engine name, a share is a consumer slug, the sharing revision is ``1 + consumers``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from src.db.repos import models as repo
from src.services.training import model_registry


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import pytest

_NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


class FakeModelRegistry:
    def __init__(self) -> None:
        self.live: dict[str, repo.LiveModel] = {}
        self.shares: dict[str, set[str]] = {}
        self.retired: list[str] = []
        self.building: set[str] = set()

    def promote(
        self,
        served_name: str,
        *,
        owner: str = 'default',
        labels: Sequence[str] = (),
        shared_with: Collection[str] = (),
        run_job_id: str | None = None,
        version: int = 1,
    ) -> None:
        model = repo.ModelRow(
            id=uuid.uuid4(),
            project_id=uuid.uuid4(),
            name=served_name,
            version=version,
            origin='trained',
            training_run_id=None,
            family='yolo26',
            task='detect',
            labels=tuple(labels),
            artifact_storage_key=f'models/{served_name}/{version}/model.onnx',
            created_at=_NOW,
            created_by='test',
            sharing_revision=2 if shared_with else 1,
        )
        promotion = repo.PromotionRow(
            id=uuid.uuid4(),
            project_id=model.project_id or uuid.uuid4(),
            model_id=model.id,
            served_name=served_name,
            served_version=version,
            class_remap=None,
            job_id=None,
            promoted_at=_NOW,
            promoted_by='test',
            superseded_at=None,
        )
        self.live[served_name] = repo.LiveModel(promotion, model, owner, run_job_id)
        self.shares[served_name] = set(shared_with)

    async def live_model(self, served_name: str) -> repo.LiveModel | None:
        return self.live.get(served_name)

    async def owner_slug(self, served_name: str) -> str | None:
        found = self.live.get(served_name)
        return None if found is None else found.owner_slug

    async def owned_live(self, slug: str) -> list[repo.LiveModel]:
        return [m for _, m in sorted(self.live.items()) if m.owner_slug == slug]

    async def owned_names(self, slug: str) -> list[str]:
        return [m.promotion.served_name for m in await self.owned_live(slug)]

    async def all_live(self) -> list[repo.LiveModel]:
        return [m for _, m in sorted(self.live.items())]

    async def names_being_built(self) -> set[str]:
        return set(self.building)

    async def shared_with(self, slug: str) -> list[repo.LiveModel]:
        return [m for name, m in sorted(self.live.items()) if slug in self.shares.get(name, ())]

    async def consumers(self, served_name: str) -> list[str]:
        return sorted(self.shares.get(served_name, ()))

    async def retire(self, served_name: str) -> bool:
        self.retired.append(served_name)
        self.shares.pop(served_name, None)
        return self.live.pop(served_name, None) is not None

    async def set_sharing(
        self,
        _owner_project_id: uuid.UUID,
        served_name: str,
        *,
        shared: bool,
        expected_revision: int,
        consumers: Collection[uuid.UUID],
        requested_by: str,
    ) -> int:
        if served_name not in self.live:
            raise model_registry.ModelNotOwnedError(served_name)
        live = self.live[served_name]
        current = live.model.sharing_revision
        if expected_revision != current:
            raise model_registry.SharingRevisionConflictError(current)
        self.shares[served_name] = {str(c) for c in consumers} if shared else set()
        moved = replace(live.model, sharing_revision=current + 1)
        self.live[served_name] = replace(live, model=moved)
        return moved.sharing_revision


class _Installed:
    fake: FakeModelRegistry | None = None


_INSTALLED = _Installed()


def current() -> FakeModelRegistry | None:
    """The fake the last :func:`install` put in place, for the helpers of a test directory."""
    return _INSTALLED.fake


def install(monkeypatch: pytest.MonkeyPatch) -> FakeModelRegistry:
    """Replace the module's functions with the fake's; ``monkeypatch`` is pytest's fixture."""
    fake = _INSTALLED.fake = FakeModelRegistry()
    for name in (
        'live_model',
        'owner_slug',
        'owned_live',
        'owned_names',
        'all_live',
        'names_being_built',
        'shared_with',
        'consumers',
        'retire',
        'set_sharing',
    ):
        monkeypatch.setattr(model_registry, name, getattr(fake, name))
    return fake
