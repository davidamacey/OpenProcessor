"""The shared engine's proto is linted and formatted by buf, and from its freeze on it cannot change in a way
that breaks a client (``engine/crates/op_vision_proto``).

``buf breaking`` compares a schema with a past one, and no released copy of the beta package exists to hold it to yet.
So the two go together: ``v1beta1`` with no ``buf-breaking`` hook, or ``v1`` with that hook and an ``--against``.
These tests read files only and run no tool.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CRATE = 'engine/crates/op_vision_proto'
PROTO_ROOT = REPO_ROOT / CRATE / 'proto' / 'op' / 'vision'
BUF_REPO = 'https://github.com/bufbuild/buf'
BEFORE_THE_FREEZE = ('buf-format', 'buf-lint')


def _buf_repo() -> dict[str, Any]:
    config = yaml.safe_load((REPO_ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8'))
    found = [repo for repo in config['repos'] if repo['repo'] == BUF_REPO]
    assert len(found) == 1, f'{BUF_REPO} must be listed once, found {len(found)}'
    repo: dict[str, Any] = found[0]
    return repo


def _proto() -> Path:
    found = sorted(PROTO_ROOT.glob('*/vision.proto'))
    assert len(found) == 1, f'exactly one version folder holds the proto, found {found}'
    return found[0]


def _package(proto: Path) -> str:
    match = re.search(r'^package\s+([\w.]+);', proto.read_text(encoding='utf-8'), re.MULTILINE)
    assert match, f'{proto} declares no package'
    return match[1]


def freeze_problems(package: str, hooks: list[dict[str, Any]]) -> list[str]:
    """What is wrong with this pairing of the package and the hooks; empty when nothing is."""
    breaking = [hook for hook in hooks if hook['id'] == 'buf-breaking']
    if package == 'op.vision.v1beta1':
        return ['buf-breaking has no frozen package to hold'] if breaking else []
    if package != 'op.vision.v1':
        return [f'{package} is neither the beta nor the frozen package']
    if not breaking:
        return ['the frozen package needs the buf-breaking hook']
    if '--against' not in breaking[0].get('args', []):
        return ['buf-breaking needs --against, the freeze commit']
    return []


def test_buf_is_pinned_by_commit_and_runs_on_the_proto_crate() -> None:
    repo = _buf_repo()
    assert re.fullmatch(r'[0-9a-f]{40}', str(repo['rev'])), (
        f'rev {repo["rev"]!r} is not a commit: a tag can be moved'
    )
    hooks = {hook['id']: hook for hook in repo['hooks']}
    assert set(BEFORE_THE_FREEZE) <= set(hooks)
    for hook_id, hook in hooks.items():
        assert hook.get('files') == f'^{CRATE}/', hook_id
        assert CRATE in hook.get('args', []), f'{hook_id} is not pointed at the module'


def test_a_breaking_check_exists_exactly_from_the_freeze_on() -> None:
    assert freeze_problems(_package(_proto()), _buf_repo()['hooks']) == []


@pytest.mark.parametrize(
    ('package', 'hooks'),
    [
        ('op.vision.v1', [{'id': 'buf-lint'}]),
        ('op.vision.v1', [{'id': 'buf-breaking', 'args': ['engine']}]),
        ('op.vision.v1beta1', [{'id': 'buf-breaking', 'args': ['--against', 'x']}]),
        ('op.vision.v1alpha1', []),
        ('op.vision.v2', []),
    ],
    ids=[
        'frozen-unguarded',
        'guard-without-a-past',
        'beta-guarded',
        'retired-alpha',
        'unknown-package',
    ],
)
def test_the_freeze_rule_refuses(package: str, hooks: list[dict[str, Any]]) -> None:
    assert freeze_problems(package, hooks)


def test_the_freeze_rule_accepts_the_frozen_pairing() -> None:
    hooks = [{'id': 'buf-breaking', 'args': ['--against', 'x']}]
    assert freeze_problems('op.vision.v1', hooks) == []


def test_the_proto_folder_matches_its_package() -> None:
    proto = _proto()
    assert _package(proto) == f'op.vision.{proto.parent.name}'


def test_the_module_lints_the_standard_rules_and_breaks_by_file() -> None:
    buf = yaml.safe_load((REPO_ROOT / CRATE / 'buf.yaml').read_text(encoding='utf-8'))
    assert buf['modules'] == [{'path': 'proto'}]
    assert buf['lint'] == {'use': ['STANDARD']}
    assert buf['breaking'] == {'use': ['FILE']}
