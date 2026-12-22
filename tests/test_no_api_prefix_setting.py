"""The API prefix and the OpenAPI tag are constants: no setting reads or passes them.

``/curation`` is ``CURATION_PREFIX`` and ``Curation`` is ``CURATION_TAG`` (``src/config/curation.py``);
Cropwright reads the prefix from one constant (``frontend/src/lib/api.ts``). ``OP_API_PREFIX``,
``OP_API_TAG`` and ``PUBLIC_API_PREFIX`` are retired names: a 0.7.0 ``.env`` that still sets one is
stripped by the upgrade when it holds the fixed value and refused otherwise. Only the retired lists,
the catalog, the records and the tests that pin the refusal may spell them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

_RECORDS = (
    'CHANGELOG.md',
    'docs/design/',
    'docs/releases/',
    'docs/reviews/',
    'tests/parity/ledger/',
    'frontend/docs/releases/',
)

_RETIRED_HOMES = (
    'src/config/retired_env.py',
    'src/config/env_catalog.toml',
    'scripts/lib/retired_env.sh',
    'scripts/codegen/retired_env_contract.py',
    'contracts/json/retired_env.json',
    'docs-site/docs/configuration/environment-reference.mdx',
    'tests/test_no_api_prefix_setting.py',
    'frontend/src/lib/apiPrefixScan.test.ts',
    'tests/test_env_surface.py',
    'tests/config/test_retired_env.py',
    'tests/installer/test_env_upgrade.py',
    'tests/installer/test_retired_env_refusal.py',
    # Every setting name of the 0.7.0 template: the record the upgrade's one-rule-per-name test walks.
    'tests/installer/fixtures/v070_env_keys.txt',
)

_SETTING = r'OP_API_PREFIX|OP_API_TAG|PUBLIC_API_PREFIX'
_ATTRIBUTE = r'(config(\(\))?|cfg)\.api_(prefix|tag)\b|CurationConfig\.api_prefix|\bapi_tag\b'


def _git_grep(pattern: str, *, paths: tuple[str, ...], allowed: tuple[str, ...]) -> list[str]:
    exclude = [f':(exclude){p}' for p in allowed]
    done = subprocess.run(
        ['git', 'grep', '-n', '-I', '-E', '-e', pattern, '--', *paths, *exclude],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.stdout.splitlines()


def test_no_file_reads_or_passes_the_prefix_or_tag_setting() -> None:
    hits = _git_grep(_SETTING, paths=('.',), allowed=(*_RECORDS, *_RETIRED_HOMES))
    assert hits == [], 'a retired prefix or tag setting is still spelled:\n' + '\n'.join(hits)


def test_the_curation_config_has_no_prefix_or_tag_field() -> None:
    hits = _git_grep(
        _ATTRIBUTE, paths=('src', 'scripts', 'docker', 'tests'), allowed=_RETIRED_HOMES
    )
    assert hits == [], 'a config field for the prefix or tag is still read:\n' + '\n'.join(hits)
