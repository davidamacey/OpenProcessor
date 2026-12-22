"""Triton is gone: the native frame engine mounts the model repository and serves the models itself.

The guard keeps every Triton server path (the service, its image, its Dockerfile, its network, its
settings and ports) out of the tracked tree. Records may name them: ``CHANGELOG.md``, the plans under
``docs/design/``, the research and review notes, the measurement and release records of past versions
(``docs/benchmarks/``, ``docs/releases/``, ``docs/PERFORMANCE.md``), the third-party credits in
``ATTRIBUTION.md``, the parity ledgers, the generated test-duration table, and the files of the three-stack
research bed (stacks A and B are Triton stacks by definition). The retired lists and the
tests that pin the refusal may spell the retired names, because they must. No path is owed any more:
the engine's own Triton protocol went with lane v8-rust-teardown.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from compose._helpers import _load_yaml, compose_files


ROOT = Path(__file__).resolve().parents[1]

_RECORDS = (
    'CHANGELOG.md',
    'ATTRIBUTION.md',
    'docs/design/',
    'docs/benchmarks/',
    'docs/releases/',
    'docs/research/',
    'docs/reviews/',
    'docs/PERFORMANCE.md',
    'tests/parity/ledger/',
    '.test_durations',
)

#: The three-stack research bed (plan 05 section 5): stacks A (Python and Triton, tag baseline-python-before-rust) and B
#: (v0.7.0) are the historical Triton stacks the benchmark compares the native engine against, so the bed's own files
#: must name their Triton service, image and ports. Nothing in the product does. Files, not a wildcard over docker/ or
#: scripts/.
_BENCH_RECORDS = (
    'docker/bench/three_stacks/config.env',
    'docker/bench/three_stacks/up.sh',
    'scripts/research/bench3/overlay.py',
    'tests/research_scripts/test_bench3_digests.py',
    'tests/research_scripts/test_bench3_overlay.py',
    'tests/research_scripts/test_bench3_run_hold.py',
    'tests/research_scripts/test_bench3_up.py',
)

#: Where a retired name is spelled on purpose: the retired lists, and the tests that pin them.
_RETIRED_HOMES = (
    'scripts/codegen/backend_names_allowlist.txt',  # the other name guard's allow list
    'src/config/retired_env.py',
    'scripts/lib/retired_env.sh',
    'scripts/codegen/retired_env_contract.py',
    'contracts/json/retired_env.json',
    # The allow list of the name guard spells what it allows.
    'scripts/codegen/backend_names_allowlist.txt',
    'tests/test_no_triton.py',
    'tests/test_env_surface.py',
    'tests/config/test_retired_env.py',
    'tests/config/test_retired_env_model_names.py',
    'tests/compose/test_engine_callers_env.py',
    'tests/installer/test_env_upgrade.py',
    'tests/installer/test_env_upgrade_rewrite.py',
    'tests/installer/test_retired_env_loaded_names.py',
    # Every setting name of the 0.7.0 template, and the upgrade tests that must seed or expect those names to
    # show each one is renamed: without them a 0.7.0 name nobody listed stays in .env and does nothing.
    'tests/installer/fixtures/v070_env_keys.txt',
    'tests/installer/test_env_upgrade_start_list.py',
    'tests/installer/test_env_upgrade_universe.py',
    # The upgrade acceptance seeds an install of the previous release, whose .env names the retired setting.
    'scripts/release/acceptance_phases_upgrade.sh',
    # The round installs the previous release with that release's own installer flags.
    'scripts/test/lib/round_install.sh',
    'tests/scripts/test_round_nodes.py',
    'tests/scripts/test_round_sh.py',
    'tests/scripts/test_round_v070.py',
    'scripts/release/acceptance_run.sh',
    'tests/release/test_acceptance_upgrade.py',
)

_SERVER_PATH = (
    r'triton-server|tritonserver|Dockerfile\.triton|docker/triton|openprocessor-triton|triton_net'
    r'|triton-sdk|fake[-_]triton|\bOP_TRITON_|OP_HOME_TRITON|OP_TEST_TRITON'
    r'|TRITON_(GPU_ID|HTTP_PORT|GRPC_PORT|METRICS_PORT|HTTP_URL)'
)


def _git_grep(pattern: str, *, allowed: tuple[str, ...]) -> list[str]:
    exclude = [f':(exclude){p}' for p in allowed]
    done = subprocess.run(
        ['git', 'grep', '-n', '-I', '-i', '-E', '-e', pattern, '--', '.', *exclude],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.stdout.splitlines()


def test_the_triton_image_files_are_not_tracked() -> None:
    done = subprocess.run(
        ['git', 'ls-files', '--', 'Dockerfile.triton', 'docker/triton'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.split() == []


def test_nothing_names_a_triton_server_path() -> None:
    hits = _git_grep(_SERVER_PATH, allowed=(*_RECORDS, *_BENCH_RECORDS, *_RETIRED_HOMES))
    assert hits == [], 'a Triton server path outside the records:\n' + '\n'.join(hits)


def test_no_compose_file_of_the_product_has_a_triton_service_image_network_or_volume() -> None:
    """The names the stack is made of (a service, an image, a network, a volume, a dependency)."""
    files = compose_files(ROOT)
    assert len(files) == 10
    found: list[str] = []
    for path in files:
        name = str(path.relative_to(ROOT))
        compose = _load_yaml(path)
        services = compose.get('services') or {}
        names = [
            *services,
            *(compose.get('networks') or {}),
            *(compose.get('volumes') or {}),
            *(str(spec.get('image', '')) for spec in services.values()),
            *(str(spec.get('container_name', '')) for spec in services.values()),
            *(dep for spec in services.values() for dep in (spec.get('depends_on') or {})),
        ]
        found += [f'{name}: {n}' for n in names if 'triton' in n.lower()]
    assert found == []
