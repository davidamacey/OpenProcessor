"""``GET {api_prefix}/about`` and the two text routes beside it: the facts the About dialog shows
(release, commit, licence, copyright, source offer) come from the server, never from the frontend."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.access import PUBLIC_ROUTES
from src.services import about


@pytest.fixture(autouse=True)
def _no_build_identity(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ('OP_BUILD_SHA', 'OP_BUILD_VERSION', 'OP_BUILD_DATE'):
        monkeypatch.delenv(name, raising=False)
    about.get_settings.cache_clear()
    yield
    about.get_settings.cache_clear()


def test_a_build_with_baked_identity_reports_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_BUILD_SHA', '0123456789abcdef0123456789abcdef01234567')
    monkeypatch.setenv('OP_BUILD_VERSION', '0.7.0-w32c')
    monkeypatch.setenv('OP_BUILD_DATE', '2026-12-05T10:00:00Z')
    info = about.about_info('/curation')
    assert info.release_version == '0.7.0-w32c'
    assert info.commit == '0123456'
    assert info.build_date == '2026-12-05T10:00:00Z'


def test_without_baked_identity_the_release_is_the_version_file_and_the_commit_is_unknown() -> None:
    info = about.about_info('/curation')
    assert info.release_version == about.get_settings().api_version
    assert info.commit is None
    assert info.build_date is None


def test_the_licence_copyright_and_offers_are_served() -> None:
    info = about.about_info('/curation')
    assert info.product == 'OpenProcessor'
    assert info.api_version == 'v1'
    assert info.license_id == 'AGPL-3.0-or-later'
    assert info.copyright.startswith('Copyright')
    assert info.source_url == 'https://github.com/davidamacey/OpenProcessor'
    assert info.docs_url == 'https://davidamacey.github.io/OpenProcessor/'
    assert info.license_path == '/curation/about/license'
    assert info.notices_path == '/curation/about/notices'


def test_the_features_name_what_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    features = {f.key: f.on for f in about.about_info('/curation').features}
    assert features['faces'] is False
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    assert {f.key: f.on for f in about.about_info('/curation').features}['faces'] is True


def test_the_licence_and_notice_texts_are_the_files_of_the_repo() -> None:
    licence = about.text_file('license')
    notices = about.text_file('notices')
    assert licence is not None
    assert 'GNU AFFERO GENERAL PUBLIC LICENSE' in licence.read_text()
    assert notices is not None
    assert 'Third-Party Code Attribution' in notices.read_text()


@pytest.fixture
def client() -> TestClient:
    from src.routers.curation import about as about_router

    app = FastAPI()
    app.include_router(about_router.global_router, prefix='/curation')
    return TestClient(app)


def test_the_route_serves_the_facts(client: TestClient) -> None:
    body = client.get('/curation/about').json()
    assert body['license_id'] == 'AGPL-3.0-or-later'
    assert body['notices_path'] == '/curation/about/notices'


@pytest.mark.parametrize('kind', ['license', 'notices'])
def test_the_text_routes_serve_plain_text(client: TestClient, kind: str) -> None:
    response = client.get(f'/curation/about/{kind}')
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/plain')
    assert len(response.text) > 1000


def test_an_unknown_text_is_404(client: TestClient) -> None:
    assert client.get('/curation/about/secrets').status_code == 404


def test_the_about_routes_are_public_so_the_sign_in_page_can_offer_the_source() -> None:
    for path in ('/curation/about', '/curation/about/license', '/curation/about/notices'):
        assert ('GET', path) in PUBLIC_ROUTES
