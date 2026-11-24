"""A combine never takes a library as a source: "send to project" is the one way photos leave a library.

A combine copies every photo of its source, so a library source would carry the trashed and hidden
photos (and the ones a rule leaves out) into a workspace. The send builds its own request and runs
the combine's page step directly (``run_send_job``), never through ``resolve_sources``, so refusing a
library there does not touch it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.projects import busy
from src.services.projects.combine import plan
from src.services.projects.combine.models import CombineRequest, CombineSource, CombineTarget


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


class _Registry:
    def __init__(self, *records: ProjectRecord) -> None:
        self._by_slug = {r.slug: r for r in records}

    async def ensure_fresh(self) -> None:
        return None

    def get(self, slug: str) -> ProjectRecord | None:
        return self._by_slug.get(slug)


@pytest.fixture
def registry(
    monkeypatch: pytest.MonkeyPatch, library_record: ProjectRecord, workspace_record: ProjectRecord
) -> _Registry:
    fake = _Registry(
        replace(library_record, status='active'), replace(workspace_record, status='active')
    )
    monkeypatch.setattr('src.services.projects.registry.get_project_registry', lambda: fake)
    monkeypatch.setattr(busy, 'blocking_jobs', lambda _record: [])
    return fake


def _request(*slugs: str) -> CombineRequest:
    return CombineRequest(
        target=CombineTarget(slug='merged', display_name='Merged'),
        sources=[CombineSource(project=s) for s in slugs],
    )


@pytest.mark.asyncio
async def test_a_library_is_refused_as_a_combine_source(registry: Any) -> None:
    records, errors = await plan.resolve_sources(_request('memories'))
    assert records == []
    assert [(e.code, e.project) for e in errors] == [('source_is_library', 'memories')]
    assert 'send to project' in errors[0].message


@pytest.mark.asyncio
async def test_a_workspace_next_to_a_library_is_still_a_source(registry: Any) -> None:
    records, errors = await plan.resolve_sources(_request('cats', 'memories'))
    assert [r.slug for r in records] == ['cats']
    assert [e.code for e in errors] == ['source_is_library']
