"""Worker recycling is staggered: a service that recycles after N requests also sets a jitter."""

from __future__ import annotations

import re
from typing import cast

from compose._helpers import _services


def _args(service: dict[str, object]) -> list[str]:
    command = service.get('command') or []
    return (
        command.split()
        if isinstance(command, str)
        else [str(a) for a in cast('list[object]', command)]
    )


def _flag(args: list[str], name: str) -> str | None:
    for arg in args:
        if arg.startswith(f'{name}='):
            return arg.split('=', 1)[1]
    return None


def test_api_recycle_sets_jitter() -> None:
    args = _args(_services()['api-py'])
    assert _flag(args, '--limit-max-requests') is not None, 'api no longer recycles workers'
    jitter = _flag(args, '--limit-max-requests-jitter')
    assert jitter is not None, 'workers recycle in lockstep: --limit-max-requests-jitter missing'
    assert 0 < int(jitter) < int(_flag(args, '--limit-max-requests') or 0)


def test_every_recycling_service_sets_jitter() -> None:
    for name, svc in _services().items():
        args = _args(svc)
        if _flag(args, '--limit-max-requests') is not None:
            assert _flag(args, '--limit-max-requests-jitter') is not None, name


def test_uvicorn_floor_supports_the_jitter_flag() -> None:
    """``--limit-max-requests-jitter`` exists from uvicorn 0.41.0; an older one rejects it."""
    from compose._helpers import REPO_ROOT

    for name in (
        'requirements/requirements.txt',
        'requirements/requirements-test.txt',
        'pyproject.toml',
    ):
        lines = (REPO_ROOT / name).read_text().splitlines()
        spec = [ln for ln in lines if 'uvicorn[standard]' in ln]
        assert spec, name
        match = re.search(r'(?:==|>=)(\d+)\.(\d+)\.(\d+)', spec[0])
        assert match, f'{name}: {spec[0]!r}'
        assert tuple(map(int, match.groups())) >= (0, 41, 0), f'{name}: {spec[0]!r}'


def test_control_flag_parser_tells_present_from_absent() -> None:
    assert _flag(['--limit-max-requests=10', '--x'], '--limit-max-requests') == '10'
    assert _flag(['--limit-max-requests=10'], '--limit-max-requests-jitter') is None
    assert (
        _flag(
            ['--limit-max-requests=10', '--limit-max-requests-jitter=1'],
            '--limit-max-requests-jitter',
        )
        == '1'
    )
