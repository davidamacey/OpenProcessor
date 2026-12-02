"""The ML image (lane B2 of the image chapter): one table row, one override variable, two services.

The evaluator image became ``openprocessor-ml`` and also runs the probe worker. These tests read the
image table, the compose files, the release script and the CI scan matrix as text; no Docker runs.
Docs: https://docs.docker.com/reference/compose-file/services/ (image, command, healthcheck) and
https://docs.docker.com/reference/compose-file/build/ (build target).
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services
from compose.test_image_policy import image_table


EVALUATOR = 'curation-evaluator'
PROBE = 'curation-probe-worker'
# Where the bake-off worker came from: the old evaluator ENTRYPOINT and HEALTHCHECK (Dockerfile:277-280).
BAKEOFF_COMMAND = (
    'celery -A scripts.curation.bakeoff.bakeoff_tasks worker -Q gpu_eval --pool=prefork '
    '--concurrency=1 --max-tasks-per-child=5'
)
BAKEOFF_HEALTH = (
    'celery -A scripts.curation.bakeoff.bakeoff_tasks inspect ping --timeout 10 '
    '-d "celery@$$(hostname)" > /dev/null || exit 1'  # `$$`: Compose's escape for a literal `$`
)
SCAN_WORKFLOW = REPO_ROOT / '.github' / 'workflows' / 'security-scan.yml'
RETIRED_NAMES = ('openprocessor-evaluator', 'OP_EVALUATOR_IMAGE')
# These files record the past (release history, measured numbers) and keep the old names.
PAST_RECORDS = (
    'CHANGELOG.md',
    'docs/benchmarks/',
    'docs/image_size_audit.md',
    'tests/compose/test_ml_image_wiring.py',  # names them to forbid them
)


def _command(service: dict[str, Any]) -> str:
    cmd = service.get('command') or ''
    return cmd if isinstance(cmd, str) else ' '.join(str(c) for c in cmd)


def test_the_table_has_an_ml_row_and_no_evaluator_row() -> None:
    rows = {key: (env, dockerfile.name, target) for key, env, dockerfile, target in image_table()}
    assert 'evaluator' not in rows
    assert rows['ml'] == ('OP_ML_IMAGE', 'Dockerfile', 'ml')
    text = (REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh').read_text()
    assert '"ml|OP_ML_IMAGE|build|Dockerfile|openprocessor-ml|ml"' in text


def test_both_ml_services_run_the_ml_image_with_no_latest_fallback() -> None:
    for name in (EVALUATOR, PROBE):
        image = str(_services()[name]['image'])
        assert image.startswith('${OP_ML_IMAGE:-'), image
        assert '/openprocessor-ml:' in image
        assert 'latest' not in image


def test_every_image_key_has_exactly_one_compose_override_variable() -> None:
    compose = (REPO_ROOT / 'docker-compose.yml').read_text()
    for key, env, *_ in image_table():
        used = {
            m.group(1)
            for m in re.finditer(r'^\s+image: \$\{(\w+):-', compose, re.MULTILINE)
            if m.group(1) == env
        }
        assert used == {env}, f'{key}: no compose service reads {env}'
        assert not re.search(rf'\${{{env}:-[^}}]*latest', compose), f'{key} falls back to latest'


def test_the_evaluator_command_and_health_check_are_the_old_entrypoint_and_healthcheck() -> None:
    service = _services()[EVALUATOR]
    assert _command(service) == BAKEOFF_COMMAND
    health = service['healthcheck']
    assert health['test'] == ['CMD-SHELL', BAKEOFF_HEALTH]
    assert (health['interval'], health['timeout'], health['start_period'], health['retries']) == (
        '60s',
        '15s',
        '60s',
        3,
    )


def test_the_dev_overlay_builds_both_ml_services_from_target_ml() -> None:
    dev = _load_yaml(REPO_ROOT / 'docker-compose.dev.yml')['services']
    for name in (EVALUATOR, PROBE):
        build = dev[name]['build']
        assert (build['dockerfile'], build['target']) == ('Dockerfile', 'ml'), name


@pytest.mark.parametrize('service', [EVALUATOR, PROBE])
def test_the_ml_services_keep_the_gpu_free_evaluator_profile_split(service: str) -> None:
    profiles = _services()[service]['profiles']
    assert profiles == (['evaluator'] if service == EVALUATOR else ['curation'])


def test_the_release_script_lists_ml_and_the_table_resolves_it_to_target_ml() -> None:
    script = (REPO_ROOT / 'scripts' / 'release' / 'build_and_publish.sh').read_text()
    usage = re.search(r'--only LIST\s+comma-separated subset of: (\S+)', script)
    assert usage
    listed = usage.group(1).split(',')
    assert 'evaluator' not in listed
    assert listed == [key for key, *_ in image_table()]
    probe = subprocess.run(
        [
            'bash',
            '-c',
            'source scripts/lib/image_keys.sh; image_key_field ml target; image_key_field ml image',
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.split() == ['ml', 'openprocessor-ml']


def test_no_tracked_file_outside_the_past_records_names_the_retired_evaluator_image() -> None:
    hits = subprocess.run(
        ['git', 'grep', '-l', *(a for n in RETIRED_NAMES for a in ('-e', n))],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    stale = [h for h in hits if not h.startswith(PAST_RECORDS)]
    assert not stale, f'retired image name still in: {stale}'


def test_the_ci_scan_matrix_covers_every_built_image_and_filters_each() -> None:
    workflow = _load_yaml(SCAN_WORKFLOW)
    scan = workflow['jobs']['image-scan']
    rows = {row['image']: row for row in scan['strategy']['matrix']['include']}
    table = {key: (dockerfile, target) for key, _, dockerfile, target in image_table()}
    assert set(rows) == set(table)
    for key, (dockerfile, target) in table.items():
        assert REPO_ROOT / rows[key]['file'] == dockerfile, key
        assert (rows[key]['target'] or '') == target, key
    filters = next(
        step['with']['filters'] for step in scan['steps'] if 'paths-filter' in step.get('uses', '')
    )
    filter_keys = set(re.findall(r'^(\w+):', filters, re.MULTILINE))
    assert filter_keys == set(table) | {'root'}
    root = filters.split('api: *root')[0]
    assert "'requirements-ml.txt'" in root


def test_the_ci_scan_builds_the_named_contexts_the_rust_images_need() -> None:
    text = SCAN_WORKFLOW.read_text()
    assert 'contains(fromJSON(\'["server", "frame_engine"]\'), matrix.image)' in text
    assert "'--build-context contracts_json=contracts/json'" in text
