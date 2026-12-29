"""Semantic search needs the frame engine's text model, and nothing else answers for it (ES-C5).

With the text model not ready the route refuses naming it, the refusal never imports ``torch`` or
the tokenizer's package, and the settings that selected the retired in-process backends fail at
startup.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.clients.pe_encoder import PEEncoder


async def no_database():
    yield None


class _NotReadyClient:
    def is_model_ready(
        self, _name: str, client_timeout: float | None = None, headers: Any = None
    ) -> bool:
        return False


def _opensearch() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import shared_curation_app

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    app = shared_curation_app(curation_router)
    app.state.pe_encoder = PEEncoder(model_client_factory=_NotReadyClient)
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


def test_search_refuses_naming_the_text_model(client: TestClient) -> None:
    resp = client.get('/curation/projects/default/search/text', params={'q': 'white pickup truck'})
    assert resp.status_code == 503
    assert "the frame engine's text model 'pe_text_encoder'" in resp.json()['detail']


def test_the_refusal_imports_no_torch_and_no_tokenizer_package() -> None:
    # What the refusal itself imports: the app's own import chain may already hold torch.
    code = textwrap.dedent(
        """
        import sys

        from src.clients.pe_encoder import PEEncoder, PETextModelNotReadyError

        class _Client:
            def is_model_ready(self, name, client_timeout=None, headers=None):
                return False

        enc = PEEncoder(model_client_factory=_Client)
        before = set(sys.modules)
        try:
            enc.warm_text_encoder()
        except PETextModelNotReadyError:
            pass
        else:
            raise SystemExit('warm-up must refuse')
        leaked = sorted(
            m for m in set(sys.modules) - before if m.split('.')[0] in ('torch', 'core')
        )
        raise SystemExit(f'the refusal imported {leaked[:5]}' if leaked else 0)
        """
    )
    done = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert done.returncode == 0, done.stdout + done.stderr
