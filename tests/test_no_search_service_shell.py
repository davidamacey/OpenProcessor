"""The search service is gone from compose, the installer, the CLI and the shell libraries.

A ratchet: no compose file declares a service, volume or port for it, ``env.template`` carries none
of its variables, and the only shell file that still names it is the retired-variable list
(``scripts/lib/retired_env.sh``), which refuses each former variable. The Python side (imports,
settings) is ``tests/test_no_search_service.py``. The excluded paths are the ones the owner's
ruling M8 lists: the retired-variable lists, the migrations, the vector-store benchmark and the
changelog.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r'opensearch', re.IGNORECASE)
COMPOSE_FILES = sorted(
    [*REPO_ROOT.glob('docker-compose*.yml'), *(REPO_ROOT / 'docker' / 'test').glob('compose*.yml')]
)
SHELL_FILES = sorted(
    {
        REPO_ROOT / 'Makefile',
        REPO_ROOT / 'openprocessor',
        REPO_ROOT / 'setup-openprocessor.sh',
        *(REPO_ROOT / 'scripts' / 'lib').glob('*.sh'),
        *REPO_ROOT.joinpath('scripts').glob('*.sh'),
    }
)
# Ruling M8: the files that may still name the service.
RETIRED_LIST = REPO_ROOT / 'scripts' / 'lib' / 'retired_env.sh'
# The installer's vm.max_map_count check was only the search service's need.
KERNEL_SETTING = 'max_map_count'


def _load(path: Path) -> dict:
    """The compose file as data; the merge tags ``!reset`` and ``!override`` are dropped first."""
    return yaml.safe_load(re.sub(r'!(reset|override)\b', '', path.read_text())) or {}


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def test_the_compose_files_are_found() -> None:
    names = {p.name for p in COMPOSE_FILES}
    assert {'docker-compose.yml', 'docker-compose.dev.yml', 'compose.yml'} <= names


def test_no_compose_service_volume_or_port_names_the_search_service() -> None:
    bad: list[str] = []
    for path in COMPOSE_FILES:
        doc = _load(path)
        for section in ('services', 'volumes', 'networks'):
            bad += [
                f'{_rel(path)}: {section}.{k}' for k in doc.get(section) or {} if NAME.search(k)
            ]
        for name, svc in (doc.get('services') or {}).items():
            if 'dashboards' in name:
                bad.append(f'{_rel(path)}: services.{name}')
            for dep in (svc or {}).get('depends_on') or []:
                if NAME.search(dep):
                    bad.append(f'{_rel(path)}: services.{name}.depends_on {dep}')
    assert not bad, bad


def test_no_compose_file_mentions_the_search_service_at_all() -> None:
    hits = [_rel(p) for p in COMPOSE_FILES if NAME.search(p.read_text())]
    assert not hits, hits


def test_env_template_carries_none_of_its_variables() -> None:
    template = (REPO_ROOT / 'env.template').read_text()
    assert not NAME.search(template)
    assert 'DASHBOARDS' not in template


def test_only_the_retired_list_names_it_in_the_shell() -> None:
    assert RETIRED_LIST.is_file()
    hits = [_rel(p) for p in SHELL_FILES if p != RETIRED_LIST and NAME.search(p.read_text())]
    assert not hits, hits


def test_the_retired_list_refuses_each_former_variable() -> None:
    text = RETIRED_LIST.read_text()
    for name in (
        'OPENSEARCH_URL',
        'OPENSEARCH_HEAP',
        'OPENSEARCH_PORT',
        'OPENSEARCH_IMAGE',
        'OPENSEARCH_DASHBOARDS_PORT',
        'OPENSEARCH_DASHBOARDS_IMAGE',
    ):
        assert f'"{name}|' in text, name


def test_the_installer_no_longer_checks_the_kernel_map_count() -> None:
    hits = [_rel(p) for p in SHELL_FILES if KERNEL_SETTING in p.read_text()]
    assert not hits, hits


def test_the_sizing_library_replaced_the_heap_library() -> None:
    assert (REPO_ROOT / 'scripts' / 'lib' / 'host_sizing.sh').is_file()
    assert not (REPO_ROOT / 'scripts' / 'lib' / 'opensearch_heap.sh').exists()
