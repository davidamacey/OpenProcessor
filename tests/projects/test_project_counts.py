"""``GET /projects/{slug}`` serves the totals the summaries hold for that project (the list and the
single-project read share ``project_counts``)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.schemas.curation.projects import ProjectCounts
from tests._fake_args import fake_session


def _record(slug: str) -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    return ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(slug, base_curation_config()),
    )


class _Registry:
    def __init__(self, record: ProjectRecord) -> None:
        self._record = record

    async def lookup(self, slug: str) -> ProjectRecord | None:
        return self._record if slug == self._record.slug else None


@pytest.mark.asyncio
async def test_one_project_serves_the_counts_of_the_summaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import projects as router

    record = _record('alpha')
    seen: list[list[str]] = []

    async def counts(_session: object, records: list[ProjectRecord]) -> dict[str, ProjectCounts]:
        seen.append([r.slug for r in records])
        return {'alpha': ProjectCounts(images=60, items=234, validated=5)}

    monkeypatch.setattr(router, 'get_project_registry', lambda: _Registry(record))
    monkeypatch.setattr(router, 'project_counts', counts)

    response = await router.get_project('alpha', session=fake_session())

    assert seen == [['alpha']]
    assert (response.counts.images, response.counts.items, response.counts.validated) == (
        60,
        234,
        5,
    )
