"""Unit tests for ``scripts/curation/vlm_worker.py``: the ``label_batch`` client.

The pending-id statement is ``tests/curation/test_vlm_work_selection_text.py`` and
``tests/db/test_vlm_work_list_plans.py``."""

from __future__ import annotations

from typing import Any

from scripts.curation import vlm_worker


# =============================================================================
# label_batch -- a project with no classes yet
# =============================================================================


def _mock_client(status: int, body: dict[str, Any]) -> Any:
    import httpx

    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(status, json=body))
    )


def _job_client(result: dict[str, Any]) -> Any:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            return httpx.Response(202, json={'job_id': 'j1', 'status': 'queued'})
        return httpx.Response(200, json={'id': 'j1', 'status': 'completed', 'result': result})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_label_batch_reports_no_classes_instead_of_raising() -> None:
    import asyncio

    async def _run() -> dict[str, Any]:
        async with _job_client({'no_classes': True}) as client:
            return await vlm_worker.label_batch(
                client, api='http://api', api_prefix='/curation', slug='default', crop_ids=['a']
            )

    assert asyncio.run(_run()) == {'no_classes': True}


def test_label_batch_still_raises_on_other_errors() -> None:
    import asyncio

    import httpx
    import pytest

    async def _run() -> None:
        async with _mock_client(500, {'detail': 'boom'}) as client:
            await vlm_worker.label_batch(
                client, api='http://api', api_prefix='/curation', slug='default', crop_ids=['a']
            )

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(_run())
    assert exc_info.value.response.status_code == 500
