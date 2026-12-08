"""A malformed wire id on a write route is the client's mistake: 404, never the 500 catch-all.

Builds the real app (no lifespan), mounts throwaway routes that turn a path id the way the repository does
(``to_uuid``), and asserts the answer: the 404 the read routes give an id that names no item.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.domain.wire_ids import to_uuid


@pytest.mark.parametrize('method', ['get', 'put', 'post'])
def test_malformed_wire_id_answers_404_not_500(method: str) -> None:
    app = create_app()

    @app.api_route('/__test_wire_id/{crop_id}', methods=['GET', 'PUT', 'POST'])
    async def _turn(crop_id: str) -> dict[str, str]:
        return {'uuid': str(to_uuid(crop_id))}

    client = TestClient(app, raise_server_exceptions=False)
    resp = getattr(client, method)('/__test_wire_id/alpha-item-0001')

    assert resp.status_code == 404, resp.text
    assert 'alpha-item-0001' in resp.json()['detail']


def test_valid_wire_id_is_untouched() -> None:
    app = create_app()

    @app.get('/__test_wire_id/{crop_id}')
    async def _turn(crop_id: str) -> dict[str, str]:
        return {'uuid': to_uuid(crop_id).hex}

    resp = TestClient(app).get('/__test_wire_id/' + 'ab' * 16)

    assert resp.status_code == 200
    assert resp.json() == {'uuid': 'ab' * 16}
