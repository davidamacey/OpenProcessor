"""What every row receives: the stack, the app origin, the people and their saved state (lane EK13)."""

from __future__ import annotations

import json
import os
import re
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_http import Client


if TYPE_CHECKING:
    from scripts.bench._accounts_stack import Stack

# The checkout the kit runs from. The contract, the password list and the browser tests are files of the
# tree; an installed folder (`--install-dir`, made by setup-openprocessor.sh) holds the deploy files only.
TREE = Path(__file__).resolve().parents[2]
STATE_NAME = 'people.json'
KEY_PATTERN = re.compile(r'op_[^\s"_]{8}_[A-Za-z0-9_-]{20,}')
PASSWORD_BYTES = 18


@dataclass
class Person:
    """One person of the gate. The password and key are secrets: they live in the 0600 state file, never in a report."""

    name: str
    email: str
    password: str
    user_id: str = ''
    key: str = ''


@dataclass
class Options:
    install_dir: Path
    app_url: str
    origin: str
    verify: bool | str = True
    py_service: str = 'api'
    py_port: int = 8000
    setup_link: str = ''
    owner_email: str = ''
    owner_password_file: Path | None = None
    a_libraries: list[tuple[str, Path]] = field(default_factory=list)
    b_upload_folder: Path | None = None
    expiry_wait_s: float = 960.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ctx:
    stack: Stack
    work: Path
    options: Options
    ops: list[tuple[str, str]]
    specs: list[dict[str, Any]]
    people: dict[str, Person] = field(default_factory=dict)
    slugs: dict[str, str] = field(default_factory=dict)  # a_lib, b_lib
    issued: list[str] = field(default_factory=list)  # setup tokens, key secrets, PINs the kit made
    _sessions: dict[str, Client] = field(default_factory=dict)

    def new_client(self) -> Client:
        o = self.options
        return Client(o.app_url, origin=o.origin, verify=o.verify)

    def session(self, name: str) -> Client:
        """The person signed in with a password (one cookie jar per person, made once per run)."""
        if name not in self._sessions:
            self._sessions[name] = sign_in(self.new_client(), self.people[name])
        return self._sessions[name]

    def fresh_session(self, name: str) -> Client:
        return sign_in(self.new_client(), self.people[name])

    def set_session(self, name: str, client: Client) -> None:
        self._sessions[name] = client

    def remember(self, secret: str) -> None:
        """Keep a secret the kit issued so the audit and dump rows can prove it is nowhere it must not be."""
        self.issued.append(secret)
        self.save()

    def secrets_issued(self) -> list[str]:
        return [s for p in self.people.values() for s in (p.password, p.key) if s] + self.issued

    @property
    def state_path(self) -> Path:
        return self.work / 'state' / STATE_NAME

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            'people': {k: asdict(p) for k, p in self.people.items()},
            'slugs': self.slugs,
            'issued': self.issued,
        }
        self.state_path.write_text(json.dumps(body))
        self.state_path.chmod(0o600)

    def load(self) -> None:
        if self.state_path.is_file():
            body = json.loads(self.state_path.read_text())
            self.people = {k: Person(**v) for k, v in body['people'].items()}
            self.slugs = body['slugs']
            self.issued = body.get('issued', [])


def new_password() -> str:
    return secrets.token_urlsafe(
        PASSWORD_BYTES
    )  # 24 characters: above the 15 minimum, not on any list


def sign_in(client: Client, person: Person) -> Client:
    reply = client.send(
        'POST', wire.LOGIN, json={'email': person.email, 'password': person.password}
    )
    if reply.status != 200:
        raise RuntimeError(f'sign-in of {person.name} answered {reply.status} {reply.error}')
    return client


def environment_with(**extra: str) -> dict[str, str]:
    return {**os.environ, **extra}
