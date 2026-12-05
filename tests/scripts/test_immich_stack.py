"""``scripts/bench/immich_stack.py``: the throwaway Immich stack of the chapter 9 Immich import row (lane K2).

No container is started: the compose rendering, the files it writes and the bootstrap calls against a recorded
Immich (v3.4.2 shapes).
"""

from __future__ import annotations

import json
import stat
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import yaml

from scripts.bench import immich_stack as stack


if TYPE_CHECKING:
    from pathlib import Path

# the release file's own shape (the compose file of v3.4.2), trimmed to what the renderer reads
UPSTREAM = """
name: immich
services:
  immich-server:
    container_name: immich_server
    image: ghcr.io/immich-app/immich-server:${IMMICH_VERSION:-release}
    volumes:
      - ${UPLOAD_LOCATION}:/data
    env_file:
      - .env
    ports:
      - '2283:2283'
    depends_on:
      - redis
      - database
  immich-machine-learning:
    container_name: immich_machine_learning
    image: ghcr.io/immich-app/immich-machine-learning:${IMMICH_VERSION:-release}
    volumes:
      - model-cache:/cache
  redis:
    container_name: immich_redis
    image: docker.io/valkey/valkey:9
  database:
    container_name: immich_postgres
    image: ghcr.io/immich-app/postgres:14
    environment:
      POSTGRES_PASSWORD: ${DB_PASSWORD}
volumes:
  model-cache:
"""


def test_the_rendered_compose_has_no_machine_learning_no_container_names_and_a_loopback_port() -> (
    None
):
    spec = yaml.safe_load(stack.render_compose(UPSTREAM, 2293, None))
    assert set(spec['services']) == {'immich-server', 'redis', 'database'}
    assert not any('container_name' in s for s in spec['services'].values())
    assert 'volumes' not in spec
    assert 'name' not in spec
    assert spec['services']['immich-server']['ports'] == ['127.0.0.1:2293:2283']
    assert 'immich-machine-learning' not in json.dumps(spec)


def test_a_server_image_name_replaces_the_registry_name_and_keeps_the_tag_variable() -> None:
    spec = yaml.safe_load(stack.render_compose(UPSTREAM, 2293, 'immich-server'))
    assert spec['services']['immich-server']['image'] == 'immich-server:${IMMICH_VERSION}'


def test_the_env_pins_the_release_turns_machine_learning_off_and_holds_a_password(
    tmp_path: Path,
) -> None:
    text = stack.render_env(tmp_path, 'abc123')
    lines = dict(line.split('=', 1) for line in text.splitlines())
    assert lines['IMMICH_VERSION'] == 'v3.4.2'
    assert lines['IMMICH_MACHINE_LEARNING_ENABLED'] == 'false'
    assert lines['DB_PASSWORD'] == 'abc123'
    assert lines['UPLOAD_LOCATION'].startswith(str(tmp_path))
    assert lines['DB_DATA_LOCATION'].startswith(str(tmp_path))


def test_write_makes_a_private_env_once_and_keeps_it_on_a_second_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stack, 'upstream_compose', lambda _repo: UPSTREAM)
    folder = tmp_path / 'stack'
    assert stack.write_stack(folder, tmp_path, 2293, None) == ['compose.yml', '.env']
    env = folder / '.env'
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    first = env.read_text()
    assert stack.write_stack(folder, tmp_path, 2293, None) == ['compose.yml']
    assert env.read_text() == first


def test_the_compose_command_names_the_project_and_the_folder(tmp_path: Path) -> None:
    command = stack.compose_command(tmp_path, 'immich-c9imp', 'down', '-v')
    assert command[:4] == ['docker', 'compose', '-p', 'immich-c9imp']
    assert command[-2:] == ['down', '-v']
    assert str(tmp_path / 'compose.yml') in command


def fake_immich(calls: list[tuple[str, str]], *, admin_taken: bool = False) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        route = (request.method, request.url.path)
        calls.append(route)
        if route == ('GET', '/api/server/ping'):
            return httpx.Response(200, json={'res': 'pong'})
        if route == ('POST', '/api/auth/admin-sign-up'):
            body = json.loads(request.content)
            assert set(body) == {'email', 'name', 'password'}
            return httpx.Response(400 if admin_taken else 201, json={})
        if route == ('POST', '/api/auth/login'):
            return httpx.Response(201, json={'accessToken': 'tok'})
        if route == ('POST', '/api/api-keys'):
            assert request.headers['authorization'] == 'Bearer tok'
            body = json.loads(request.content)
            assert body['permissions'] == ['all']
            return httpx.Response(201, json={'secret': 'the-key-secret'})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_bootstrap_signs_the_admin_up_logs_in_and_keeps_the_key_private(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    with httpx.Client(base_url='http://immich.test/api', transport=fake_immich(calls)) as client:
        done = stack.bootstrap(client, tmp_path)
    assert [c[1] for c in calls] == ['/api/auth/admin-sign-up', '/api/auth/login', '/api/api-keys']
    key = tmp_path / 'key'
    assert key.read_text().strip() == 'the-key-secret'
    for name in ('key', 'admin.json'):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
    assert 'the-key-secret' not in json.dumps(done)
    assert 'password' not in json.dumps(done)


def test_bootstrap_refuses_a_stack_that_already_has_a_key(tmp_path: Path) -> None:
    (tmp_path / 'key').write_text('old\n')
    with (
        httpx.Client(base_url='http://immich.test/api', transport=fake_immich([])) as client,
        pytest.raises(SystemExit),
    ):
        stack.bootstrap(client, tmp_path)


def test_bootstrap_stops_when_the_admin_sign_up_is_refused(tmp_path: Path) -> None:
    transport = fake_immich([], admin_taken=True)
    with (
        httpx.Client(base_url='http://immich.test/api', transport=transport) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        stack.bootstrap(client, tmp_path)
    assert not (tmp_path / 'key').exists()


def test_a_server_that_never_answers_ping_stops_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stack, 'READY_POLL_SECONDS', 0.0)

    def never(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with (
        httpx.Client(base_url='http://immich.test/api', transport=httpx.MockTransport(never)) as c,
        pytest.raises(SystemExit),
    ):
        stack.wait_ready(c, seconds=0.0)


def test_the_bootstrap_step_prints_the_files_and_not_the_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out: dict[str, Any] = {}
    code = stack.main(
        ['bootstrap', '--dir', str(tmp_path), '--base-url', 'http://immich.test/api'],
        transport=fake_immich([]),
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert set(out) == {'key', 'admin'}
