"""The Cropwright basic-auth switch and its file are retired: accounts replace the shared login."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env


NAMES = ('OP_CROPWRIGHT_BASIC_AUTH', 'OP_CROPWRIGHT_BASIC_AUTH_FILE')
CONTRACT = Path(__file__).resolve().parents[2] / 'contracts' / 'json' / 'retired_env.json'


@pytest.mark.parametrize('name', NAMES)
def test_a_leftover_variable_stops_the_process(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, 'true')
    with pytest.raises(RuntimeError, match=name) as raised:
        reject_retired_env()
    assert 'sign in with an account' in str(raised.value)


def test_both_names_are_in_the_table_and_the_rust_contract() -> None:
    listed = {entry['name']: entry['was'] for entry in json.loads(CONTRACT.read_text())['retired']}
    for name in NAMES:
        assert name in RETIRED_ENV
        assert listed[name] == RETIRED_ENV[name]
