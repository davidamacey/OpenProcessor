"""The two-host run (scripts/test/two_host_s3.sh): `--plan` prints the steps and runs nothing, and the script
and its overlay name only services the product's compose file defines."""

from __future__ import annotations

import re
import subprocess

from installer_harness import REPO_ROOT


SCRIPT = REPO_ROOT / 'scripts' / 'test' / 'two_host_s3.sh'
OVERLAY = REPO_ROOT / 'docker' / 'test' / 'compose.second_host.yml'


def _compose_services() -> set[str]:
    text = (REPO_ROOT / 'docker-compose.yml').read_text()
    return set(re.findall(r'^  ([a-z][a-z0-9-]+):$', text, re.MULTILINE))


def test_plan_prints_every_step_and_touches_nothing(tmp_path) -> None:
    done = subprocess.run(
        [str(SCRIPT), '--plan'],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={'PATH': '/usr/bin:/bin', 'OP_S3_ROOT': str(tmp_path / 'run')},
    )

    assert done.returncode == 0, done.stderr
    numbered = [ln for ln in done.stdout.splitlines() if re.match(r'\s*\d+\. ', ln)]
    assert len(numbered) == 10
    text = done.stdout
    for needle in ('storage move', 'GPU 2', 'GPU 0', 'op-s3-a', 'op-s3-b', '45 minutes'):
        assert needle in text
    assert not (tmp_path / 'run').exists()


def test_an_unknown_argument_prints_the_usage_and_exits_two() -> None:
    done = subprocess.run(
        [str(SCRIPT), '--bogus'], check=False, capture_output=True, text=True, timeout=30
    )

    assert done.returncode == 2
    assert '--plan' in done.stderr


def test_the_workers_of_host_b_are_services_and_the_overlay_covers_each() -> None:
    script = SCRIPT.read_text()
    listed = re.search(r'^B_SERVICES=\((.*)\)$', script, re.MULTILINE)
    assert listed
    workers = set(listed.group(1).split())
    assert workers <= _compose_services()
    overlay = OVERLAY.read_text()
    for worker in workers:
        assert re.search(rf'^  {worker}: \*own-volumes-only$', overlay, re.MULTILINE), worker
    assert '!override' in overlay
    assert 'external: true' in overlay


def _down(root, script=SCRIPT):
    return subprocess.run(
        [str(script), '--down'],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={'PATH': '/usr/bin:/bin', 'OP_S3_ROOT': str(root)},
    )


def test_down_refuses_a_folder_the_script_did_not_make(tmp_path) -> None:
    root = tmp_path / 'precious'
    root.mkdir()
    (root / 'file').write_text('keep')

    done = _down(root)

    assert done.returncode == 1
    assert 'refusing to remove' in done.stderr
    assert (root / 'file').exists()


def test_down_removes_a_folder_that_holds_the_run_marker(tmp_path) -> None:
    root = tmp_path / 'run'
    root.mkdir()
    (root / '.two_host_s3_run').write_text('')

    done = _down(root)

    assert done.returncode == 0, done.stderr
    assert not root.exists()
