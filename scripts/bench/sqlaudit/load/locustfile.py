"""Locust entry point of the SQL and API speed audit load (plan 18 section 6).

Headless, one 7-minute turn, with the CSV files the report reads::

    OP_LOAD_HOST=http://localhost:4603 OP_LOAD_PROJECT=<slug> OP_LOAD_API_KEY=<key> \\
    OP_LOAD_EMAIL=<account> OP_LOAD_PASSWORD=<password> OP_LOAD_LINK_ID=<id> OP_LOAD_LINK_KEY=<key> OP_LOAD_LINK_SLUG=<slug> \\
    .venv/bin/locust -f scripts/bench/sqlaudit/load/locustfile.py --headless --host "$OP_LOAD_HOST" \\
        --run-time 7m --csv <out>/pass_a --csv-full-history

Each persona is one user class with ``fixed_count`` users and ``wait_time = constant_throughput(rate)`` (open-loop pacing,
https://docs.locust.io/en/stable/writing-a-locustfile.html#wait-time). The key user classes send ``Authorization: Bearer``;
the account persona signs in with a cookie and so sends no key (a cookie and a key together are refused with 400).
"""

from __future__ import annotations

import os
import random
import time
from typing import TYPE_CHECKING, Any

import gevent
from locust import HttpUser, constant, constant_throughput, task
from requests.exceptions import RequestException

from scripts.bench.sqlaudit.load import cursor
from scripts.bench.sqlaudit.load.resolve import Pools, fill_body, fill_params, fill_path
from scripts.bench.sqlaudit.load.scenarios import PERSONAS
from scripts.bench.sqlaudit.load.stream_user import STREAM_TIMEOUT_SECONDS


if TYPE_CHECKING:
    from collections.abc import Callable

    from scripts.bench.sqlaudit.load.steps import Persona, Step

PROJECT = os.environ.get('OP_LOAD_PROJECT', 'default')
COOKIE_PERSONAS = frozenset({'account_sharing'})
READ_TIMEOUT_SECONDS = 60


class PersonaUser(HttpUser):
    """Base of the paced personas; ``build_user`` fills the class attributes of each."""

    abstract = True
    persona: Persona

    def on_start(self) -> None:
        self.pools = Pools(random.Random())
        self.picks = 0
        self.client.headers['Origin'] = os.environ.get('OP_LOAD_HOST', self.host or '')
        if self.persona.name in COOKIE_PERSONAS:
            self.client.post(
                '/curation/auth/login',
                json={
                    'email': os.environ.get('OP_LOAD_EMAIL', ''),
                    'password': os.environ.get('OP_LOAD_PASSWORD', ''),
                },
                name='/curation/auth/login',
            )
        else:
            key = os.environ.get('OP_LOAD_API_KEY', '')
            self.client.headers['Authorization'] = f'Bearer {key}'

    @task
    def act(self) -> None:
        step = random.choices(self.persona.steps, weights=[s.weight for s in self.persona.steps])[0]
        self.picks += 1
        if step.every > 1 and self.picks % step.every:
            return
        self._run(step)

    def _run(self, step: Step) -> None:
        path = fill_path(step, self.pools, PROJECT)
        params = fill_params(step, self.pools)
        body = fill_body(step, self.pools)
        if path is None or params is None or body is None:
            return
        name = step.contract_path

        def fetch(page_params: dict[str, Any]) -> Any:
            with self.client.request(
                step.method,
                path,
                name=name,
                params={**params, **page_params} or None,
                json=body or None,
                timeout=READ_TIMEOUT_SECONDS,
                catch_response=True,
            ) as response:
                if response.status_code >= 400:
                    response.failure(f'{response.status_code}')
                    return None
                try:
                    answer = response.json()
                except ValueError:
                    return None
                for pool, key in step.harvest.items():
                    self.pools.add(pool, cursor.harvest_ids(answer, key))
                return answer

        if step.walk:
            for _ in cursor.walk(fetch, {}, pages=step.walk):
                pass
        else:
            fetch({})


class StreamUser(HttpUser):
    """Holds the event streams open for the turn and reads their lines (plan 18 6.1)."""

    abstract = True
    persona: Persona
    wait_time = constant(1)

    def on_start(self) -> None:
        self.pools = Pools()
        key = os.environ.get('OP_LOAD_API_KEY', '')
        self.client.headers['Authorization'] = f'Bearer {key}'

    @task
    def hold(self) -> None:
        deadline = time.monotonic() + STREAM_TIMEOUT_SECONDS
        readers = [gevent.spawn(self._read, step, deadline) for step in self.persona.steps]
        gevent.joinall(readers, timeout=STREAM_TIMEOUT_SECONDS + 5)

    def _read(self, step: Step, deadline: float) -> None:
        path = fill_path(step, self.pools, PROJECT)
        if path is None:
            return
        with self.client.get(
            path,
            name=step.contract_path,
            stream=True,
            timeout=(5, 30),
            headers={'Accept': 'text/event-stream'},
            catch_response=True,
        ) as response:
            try:
                for _line in response.iter_lines():
                    if time.monotonic() >= deadline:
                        break
            except (RequestException, OSError) as error:
                response.failure(f'stream ended: {type(error).__name__}')
            else:
                response.success()


def build_user(persona: Persona) -> type[HttpUser]:
    base: Callable[..., Any] = StreamUser if persona.stream else PersonaUser
    attrs: dict[str, Any] = {'persona': persona, 'fixed_count': persona.users, 'abstract': False}
    if not persona.stream:
        attrs['wait_time'] = constant_throughput(persona.rate)
    return type(f'{persona.name.title().replace("_", "")}User', (base,), attrs)  # type: ignore[arg-type]


USER_CLASSES = [build_user(p) for p in PERSONAS]
for _cls in USER_CLASSES:
    globals()[_cls.__name__] = _cls
