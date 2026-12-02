"""Pin a build input and review per-service container hardening: build inputs are immutable."""

from __future__ import annotations

import re

from compose._helpers import REPO_ROOT


ROOT_DOCKERFILE = REPO_ROOT / 'Dockerfile'


def test_source_checkout_build_arg_defaults_to_a_full_commit() -> None:
    text = ROOT_DOCKERFILE.read_text()
    stage = re.search(
        r'^FROM \S+ AS builder-segmenter$(.*?)(?=^FROM )', text, re.MULTILINE | re.DOTALL
    )
    assert stage, 'the root Dockerfile must hold the builder-segmenter stage'
    match = re.search(r'^ARG SAM3_SHA=(\S+)$', stage.group(1), re.MULTILINE)
    assert match, 'the source checkout stage must declare its revision build arg'
    assert re.fullmatch(r'[0-9a-f]{40}', match.group(1)), match.group(1)
