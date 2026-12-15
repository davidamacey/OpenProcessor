"""Where a VLM labeler may be built, and how an HTTP client to an endpoint
may be built. One factory constructs every labeler, so an endpoint's
image cap, JSON mode, timeout, rate limit and identity apply the same way
everywhere; and no client to a model endpoint follows a redirect, so a
registered URL cannot bounce a request (or its key) somewhere else."""

from __future__ import annotations

import ast
from pathlib import Path

from _scan import parsed, sources, spelling


ROOT = Path(__file__).resolve().parents[1]
SCAN = ('src', 'scripts')
FACTORY = 'src/services/labeling/vlm_factory.py'


def _sources(*needles: str, tops: tuple[str, ...] = SCAN) -> list[tuple[str, ast.AST]]:
    """The trees of the files of ``tops`` that spell any of ``needles`` (every file when none is given)."""
    paths = (
        sources(*tops)
        if not needles
        else sorted({p for needle in needles for p in spelling(needle, *tops)})
    )
    return [(path.relative_to(ROOT).as_posix(), parsed(path)) for path in paths]


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)
            if called == name:
                out.append(node)
    return out


def test_only_the_factory_constructs_a_vlm_labeler() -> None:
    trees = _sources('VlmLabeler')
    builders = {rel for rel, tree in trees if _calls(tree, 'VlmLabeler') and rel != FACTORY}
    assert builders == set(), f'construct labelers through vlm_factory: {sorted(builders)}'
    assert _calls(dict(trees)[FACTORY], 'VlmLabeler')


def test_the_worker_builds_its_labeler_through_the_factory_alias() -> None:
    rel = 'scripts/curation/worker/runner.py'
    tree = parsed(ROOT / rel)
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == 'src.services.labeling.vlm_factory'
        for alias in node.names
    }
    assert 'build_vlm_labeler' in imported
    assert not any(
        isinstance(n, ast.ImportFrom)
        and n.module == 'src.services.labeling.vlm_labeler'
        and any(a.name == 'VlmLabeler' for a in n.names)
        for n in ast.walk(tree)
    )


def test_no_http_client_in_the_labeling_package_follows_redirects() -> None:
    offenders = []
    for rel, tree in _sources(tops=('src/services/labeling',)):
        for call in _calls(tree, 'AsyncClient') + _calls(tree, 'Client'):
            flag = next((k.value for k in call.keywords if k.arg == 'follow_redirects'), None)
            if not (isinstance(flag, ast.Constant) and flag.value is False):
                offenders.append(f'{rel}:{call.lineno}')
    assert offenders == [], f'follow_redirects=False must be explicit: {offenders}'


def test_nothing_turns_redirects_on_anywhere_a_model_endpoint_is_called() -> None:
    offenders = [
        f'{rel}:{node.value.lineno}'
        for rel, tree in _sources('follow_redirects')
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword)
        and node.arg == 'follow_redirects'
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]
    assert offenders == [], offenders


def test_only_the_endpoint_registry_reads_the_vlm_environment_variables() -> None:
    """``OP_VLM_URL`` / ``OP_VLM_MODEL`` / ``OP_VLM_API_KEY`` are the ``env``
    built-in's definition. Reading them anywhere else would be a second,
    ungated way to pick an endpoint."""
    allowed = {
        'src/services/labeling/vlm_endpoints.py',  # the built-in itself
        'src/services/labeling/vlm_client.py',  # the labeler constructor's unit-test defaults
        'src/config/retired_env.py',  # names of retired variables, for the startup warning
    }
    readers = set()
    for rel, tree in _sources('OP_VLM'):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in (
                'OP_VLM_URL',
                'OP_VLM_MODEL',
                'OP_VLM_API_KEY',
            ):
                readers.add(rel)
    assert readers <= allowed, sorted(readers - allowed)
