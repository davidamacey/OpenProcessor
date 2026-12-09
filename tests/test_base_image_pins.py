"""The Python base of each Dockerfile must agree with the interpreter paths it hard-codes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


def _one(pattern: str, rel: str) -> str:
    (found,) = re.findall(pattern, _read(rel), re.M)
    return found


_PYTHON_FROM = re.compile(r'^FROM python:(\d+\.\d+)-slim-trixie@(sha256:[0-9a-f]{64})', re.M)


@pytest.mark.parametrize('rel', ['Dockerfile'])
def test_every_stage_of_an_image_uses_one_python_base_and_its_paths(rel: str) -> None:
    text = _read(rel)
    bases = _PYTHON_FROM.findall(text)
    assert bases, rel
    assert len(set(bases)) == 1, bases
    minor = bases[0][0]
    stated = set(re.findall(r'python(\d+\.\d+)(?=/|\s|$)', re.sub(r'\bpython:\S+', '', text)))
    assert stated <= {minor}, (rel, minor, stated)
