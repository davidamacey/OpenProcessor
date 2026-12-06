"""What every row shares: the caller of the API, the Postgres connection, the options."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import psycopg

from scripts.bench._accounts_http import Client
from scripts.lib import api_auth


if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable
    from pathlib import Path

    from scripts.bench._accounts_http import Reply

CONNECT_TIMEOUT_S = 15


def read_api_key(path: Path) -> api_auth.ApiKey:
    """The key from its file (stripped); never printed (``ApiKey`` redacts itself)."""
    return api_auth.ApiKey(path.read_text(encoding='utf-8').strip())


class Api:
    """The API of the stack under check: bearer key, bounded calls, the curation prefix."""

    def __init__(
        self, base_url: str, key: api_auth.ApiKey, prefix: str, client: Client | None = None
    ) -> None:
        api_auth.auth_headers(key, base_url)  # refuses a key over plain http to a LAN address
        self.base_url = base_url
        self.prefix = prefix
        self._key = key
        self._client = client or Client(base_url)

    def send(self, method: str, path: str, **kwargs: Any) -> Reply:
        return self._client.send(method, path, key=self._key.reveal(), **kwargs)

    def get(self, path: str, **kwargs: Any) -> Reply:
        return self.send('GET', path, **kwargs)

    def project_path(self, project: str, path: str) -> str:
        return f'{self.prefix}/projects/{project}{path}'

    def headers(self) -> dict[str, str]:
        return api_auth.auth_headers(self._key, self.base_url)

    def close(self) -> None:
        self._client.close()


def pg_connect() -> psycopg.Connection[Any]:
    """The superuser connection from the libpq environment (``PGHOST``, ``PGPORT``, ``PGUSER``,
    ``PGDATABASE``, ``PGPASSFILE``); no password is taken on a command line."""
    if not os.environ.get('PGHOST') and not os.environ.get('PGSERVICE'):
        msg = 'set PGHOST, PGPORT, PGUSER, PGDATABASE and PGPASSFILE for the stack Postgres'
        raise SystemExit(msg)
    return psycopg.connect(connect_timeout=CONNECT_TIMEOUT_S, autocommit=True)


@dataclass
class Ctx:
    args: argparse.Namespace
    api: Api
    connect: Callable[[], psycopg.Connection[Any]] = field(default=pg_connect)
