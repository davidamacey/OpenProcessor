"""The lint, type and hook configuration must point at files that exist.

A glob or path that matches nothing is how a guard goes quiet: the directory it
named was renamed or deleted and nothing noticed. These checks fail on the first
stale entry.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]

# Cache and tool directories that never exist in a clean checkout.
EPHEMERAL = ('.git/', '.venv/', '__pycache__/', '.pytest_cache/', '.mypy_cache/', '.ruff_cache/')


def _tracked() -> list[str]:
    out = subprocess.run(
        ['git', 'ls-files', '-z'], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p]


TRACKED = _tracked()
PYPROJECT = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
PRE_COMMIT = yaml.safe_load((REPO_ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8'))


def _glob_matches(pattern: str) -> bool:
    """Gitignore-style glob: ``**/`` spans directories, ``*`` stays inside one path segment."""
    regex = re.escape(pattern).replace(r'\*\*/', '(?:.*/)?').replace(r'\*', '[^/]*')
    compiled = re.compile(regex + r'\Z')
    return any(compiled.match(p) for p in TRACKED)


@pytest.mark.parametrize('pattern', PYPROJECT['tool']['ruff']['include'])
def test_ruff_include_globs_match_a_tracked_file(pattern: str) -> None:
    assert _glob_matches(pattern), f'ruff include {pattern!r} matches no tracked file'


@pytest.mark.parametrize('pattern', PYPROJECT['tool']['ruff']['lint']['per-file-ignores'])
def test_ruff_per_file_ignore_keys_match_a_tracked_file(pattern: str) -> None:
    assert _glob_matches(pattern), f'per-file-ignores key {pattern!r} matches no tracked file'


def _first_party_overrides() -> list[str]:
    modules: list[str] = []
    for override in PYPROJECT['tool']['mypy']['overrides']:
        names = override['module']
        modules += [names] if isinstance(names, str) else names
    return [m for m in modules if m.split('.')[0] in {'src', 'scripts', 'export', 'docker'}]


# One test over the whole list, not a parametrize: the first-party override list is empty today (the
# debt is paid), and an empty parameter set is a skip, which the gate verdict counts as NOT MEASURED.
def test_mypy_override_modules_resolve() -> None:
    for module in _first_party_overrides():
        base = module.removesuffix('.*')
        path = REPO_ROOT / base.replace('.', '/')
        if module.endswith('.*'):
            assert path.is_dir(), f'{module}: package not found'
        else:
            assert path.with_suffix('.py').is_file() or path.is_dir(), f'{module}: module not found'


def test_mypy_override_modules_are_importable_names() -> None:
    for module in _first_party_overrides():
        top = module.split('.', maxsplit=1)[0]
        assert importlib.util.find_spec(top) is not None or (REPO_ROOT / top).is_dir(), module


_PATH_TOKEN = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9_./-]*')


def _alternative_end(text: str, i: int) -> int:
    """Index of the ``|`` or unmatched ``)`` that ends the alternative running through ``i``."""
    depth = 0
    while i < len(text):
        char = text[i]
        if char == '(':
            depth += 1
        elif char == ')' and depth == 0:
            return i
        elif char == ')':
            depth -= 1
        elif char == '|' and depth == 0:
            return i
        i += 1
    return i


def _literal_prefixes(regex: str) -> list[str]:
    """Leading literal path of every alternative of a (possibly verbose) regex. A group that follows
    literal path text continues that path (``src/(a/|b/)`` is ``src/a/`` and ``src/b/``)."""
    text = re.sub(r'\(\?x\)', '', regex)
    text = re.sub(r'\s+', '', text).replace('\\.', '.')
    found: list[str] = []

    def alternatives(i: int, base: str) -> int:
        while True:
            i = alternative(i, base)
            if i < len(text) and text[i] == '|':
                i += 1
                continue
            return i

    def group(i: int, base: str) -> int:
        """Parse the group opened at ``i``; returns the index after its ``)``."""
        i += 3 if text.startswith('(?:', i) else 1
        return alternatives(i, base) + 1

    def alternative(i: int, base: str) -> int:
        i += text.startswith('^', i)
        if text.startswith('(', i):
            return _alternative_end(text, group(i, base))
        match = _PATH_TOKEN.match(text, i)
        token = match.group(0) if match else ''
        i += len(token)
        quantified = text[i : i + 1] in {'*', '+', '?', '['}
        if quantified:
            token = token.rsplit('/', 1)[0] + '/' if '/' in token else ''
        if '/' in token:
            found.append(base + token)
        if token and not quantified and text.startswith('(', i):
            i = group(i, base + token)
        return _alternative_end(text, i)

    alternatives(0, '')
    return found


def _hook_patterns() -> list[tuple[str, str]]:
    patterns: list[tuple[str, str]] = []
    if PRE_COMMIT.get('exclude'):
        patterns.append(('global exclude', PRE_COMMIT['exclude']))
    patterns.extend(
        (f'{hook["id"]}.{key}', hook[key])
        for repo in PRE_COMMIT['repos']
        for hook in repo['hooks']
        for key in ('files', 'exclude')
        if hook.get(key)
    )
    return patterns


@pytest.mark.parametrize(('where', 'regex'), _hook_patterns())
def test_pre_commit_path_prefixes_exist(where: str, regex: str) -> None:
    for prefix in _literal_prefixes(regex):
        if prefix.startswith(EPHEMERAL):
            continue
        assert any(p.startswith(prefix) or p == prefix.rstrip('/') for p in TRACKED), (
            f'{where}: path prefix {prefix!r} matches no tracked file'
        )


def test_literal_prefix_extraction_reads_alternations() -> None:
    assert _literal_prefixes(r'^(src/domain/|tests/|frontend/)') == [
        'src/domain/',
        'tests/',
        'frontend/',
    ]
    assert _literal_prefixes('(?x)^(\n  a/b/|\n  c\\.d/\n)') == ['a/b/', 'c.d/']
    assert _literal_prefixes(r'^(.*\.md|security-reports/)') == ['security-reports/']


def test_literal_prefix_extraction_joins_a_group_that_follows_a_literal() -> None:
    """``src/(routers/curation/(a|b)|core/(c))\\.py`` is the paths ``src/routers/curation/a`` ...,
    not the root-level paths ``routers/curation/`` and ``core/``: a group that follows literal path
    text continues that path."""
    assert _literal_prefixes(
        r'^(src/(routers/curation/(ingest|upload)|core/(limits|disk))\.py)$'
    ) == [
        'src/',
        'src/routers/curation/',
        'src/core/',
    ]
    assert _literal_prefixes(r'^native/(.*/)?Cargo\.toml$|^scripts/(a|b/c)\.py$') == [
        'native/',
        'scripts/',
        'scripts/b/c',
    ]
