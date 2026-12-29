"""Another app uses the image engine of a real install (``-m install_cli``), as the guide tells its author to.

``./openprocessor engine-clients add`` makes the client, and the app runs in a container of its own: an image with the
client package and one script (``outside_app/``), on the engine's network alone, with the client's secret file as its
only share of the install. The live tests of the engine (``tests/live/test_vision_*.py``) sign in as the product's own
client from the test host; no other test is a caller the operator added.

Run: ``OP_TEST_INSTALL_DIR=<dir> .venv/bin/python -m pytest tests/install -m install_cli``. The install needs the
segmenter tier.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.install_cli

ROOT: Final = Path(__file__).resolve().parents[2]
APP: Final = ROOT / 'tests' / 'install' / 'outside_app'
SAMPLE: Final = ROOT / 'data' / 'samples' / 'coco_va'
NAME: Final = 'outside-app'
IMAGE: Final = 'op-local/outside-app:test'
#: What a first app asks for. A photo with a person answers each of them.
TASKS: Final = {'TASK_DETECT', 'TASK_FACES', 'TASK_TEXT', 'TASK_EMBED_IMAGE', 'TASK_SEGMENT_PROMPT'}


def _install() -> Path:
    raw = os.environ.get('OP_TEST_INSTALL_DIR', '')
    assert raw, (
        'OP_TEST_INSTALL_DIR names the folder of the install to drive (tier py-install-cli sets it)'
    )
    return Path(raw)


def _run(*argv: str, timeout: float = 1200) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != 'OP_PROJECT'}
    return subprocess.run(  # nosec B603  fixed argv
        list(argv), capture_output=True, text=True, timeout=timeout, check=False, env=env
    )


def _clients(*args: str) -> subprocess.CompletedProcess[str]:
    return _run(str(_install() / 'openprocessor'), 'engine-clients', *args)


def _photo() -> Path:
    """The sample photo with the largest person."""
    truth = json.loads((SAMPLE / 'coco_gt.json').read_text())
    person = next(c['id'] for c in truth['categories'] if c['name'] == 'person')
    largest = max(
        (a for a in truth['annotations'] if a['category_id'] == person), key=lambda a: a['area']
    )
    name = next(i['file_name'] for i in truth['images'] if i['id'] == largest['image_id'])
    return SAMPLE / 'images' / Path(name).name


@pytest.fixture(scope='module')
def app() -> Iterator[None]:
    package = ROOT / 'clients' / 'python'
    built = _run(
        'docker', 'build', '--quiet', '--tag', IMAGE, '--build-context', f'app={APP}',
        '--file', str(APP / 'Dockerfile'), str(package),
    )  # fmt: skip
    assert built.returncode == 0, built.stderr
    try:
        yield
    finally:
        _run('docker', 'image', 'rm', IMAGE)


def _network(added: str) -> str:
    """The network that ``add`` prints for the other app's compose file."""
    names = [ln.split()[-1] for ln in added.splitlines() if ln.strip().endswith('_engine_net')]
    assert len(set(names)) == 1, added
    return names[0]


def _ask(network: str, secret: Path) -> dict[str, Any]:
    photo = _photo()
    done = _run(
        'docker', 'run', '--rm', '--network', network, '--user', f'{os.getuid()}:{os.getgid()}',
        '--volume', f'{secret}:/run/secrets/op_engine_client_secret:ro',
        '--volume', f'{photo}:/photo.jpg:ro',
        IMAGE, 'openprocessor-engine:8001', NAME, '/run/secrets/op_engine_client_secret', '/photo.jpg',
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


def test_an_app_the_operator_adds_gets_real_answers_and_none_once_it_is_removed(
    app: None, tmp_path: Path
) -> None:
    added = _clients('add', NAME)
    assert added.returncode == 0, added.stderr + added.stdout
    network = _network(added.stdout + added.stderr)
    secret = _install() / 'secrets' / 'engine' / 'clients' / NAME
    kept = tmp_path / 'secret'
    try:
        assert secret.read_text().strip() not in added.stdout + added.stderr
        checked = _clients('check', NAME)
        assert checked.returncode == 0, checked.stderr
        kept.write_text(secret.read_text())
        kept.chmod(0o600)
        said = _ask(network, secret)
    finally:
        removed = _clients('remove', NAME)

    assert said['caller'] == NAME
    assert set(said['served']) >= TASKS
    assert said['not_ok'] == {}
    assert 'person' in said['detected']
    assert said['analyzed'] == said['detected']
    assert said['vector'] in (512, 1024)
    photo, spreadsheet = said['similarities']
    assert photo > spreadsheet
    # words, then one click: each finds something that is neither nothing nor the whole picture
    assert len(said['masks']) == 2
    for masks in said['masks']:
        assert masks
        for fills_the_picture, share in masks:
            assert fills_the_picture
            assert 0.0 < share < 1.0

    assert removed.returncode == 0, removed.stderr
    assert not secret.exists()
    assert _ask(network, kept) == {'refused': 'UNAUTHENTICATED'}
