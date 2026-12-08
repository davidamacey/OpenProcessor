"""The file limit the API names in a refusal is the one the engine applies: same variable, same default
and the same range as ``engine/crates/frame_engine/src/settings.rs``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.config import frame_engine
from src.config.env import EnvError


SETTINGS_RS = Path(__file__).resolve().parents[2] / 'engine/crates/frame_engine/src/settings.rs'


def test_the_default_and_the_range_are_the_engines_own() -> None:
    text = SETTINGS_RS.read_text()
    default = re.search(r'^\s*max_message_mib:\s*(\d+),', text, re.MULTILINE)
    assert default is not None
    assert int(default.group(1)) == frame_engine.MAX_MESSAGE_MIB_DEFAULT
    read = re.search(
        rf'"{frame_engine.MAX_MESSAGE_MIB_VAR}",\s*d\.max_message_mib,\s*(\d+),\s*([\d_]+),', text
    )
    assert read is not None
    assert (int(read.group(1)), int(read.group(2))) == frame_engine.MAX_MESSAGE_MIB_LIMITS


def test_the_variable_sets_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(frame_engine.MAX_MESSAGE_MIB_VAR, raising=False)
    assert frame_engine.max_message_mib() == 256
    monkeypatch.setenv(frame_engine.MAX_MESSAGE_MIB_VAR, '512')
    assert frame_engine.max_message_mib() == 512


@pytest.mark.parametrize('value', ['0', '2048', 'many'])
def test_a_value_the_engine_would_refuse_refuses_here_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(frame_engine.MAX_MESSAGE_MIB_VAR, value)
    with pytest.raises(EnvError, match=frame_engine.MAX_MESSAGE_MIB_VAR):
        frame_engine.max_message_mib()
