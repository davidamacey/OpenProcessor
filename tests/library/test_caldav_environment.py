"""The CalDAV client runs on ``requests``, and ``niquests`` and ``urllib3-future`` never join the environment.

``caldav`` 3.7.0 requires ``niquests``, which requires ``urllib3-future``; that package's ``.pth`` file copies
its own ``urllib3_future`` over the ``urllib3`` of site-packages at interpreter start, which every other HTTP
client of the deployment (OpenSearch, the frame engine, Docker, botocore) imports. The project therefore pins the
niquests-free alpha ``3.7.0a0`` (https://caldav.readthedocs.io/stable/http-libraries.html). These tests fail the
day a package change brings either back, or a manifest drifts from the pin.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PIN = 'caldav==3.7.0a0'
FORBIDDEN = ('niquests', 'urllib3-future', 'urllib3_future')


@pytest.mark.parametrize('name', FORBIDDEN)
def test_the_package_that_would_replace_urllib3_is_not_installed(name: str) -> None:
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version(name)
    assert importlib.util.find_spec(name.replace('-', '_')) is None


def test_urllib3_is_the_release_the_distribution_says() -> None:
    """The overriding ``.pth`` rewrites the files of ``urllib3`` and leaves its metadata: compare the two."""
    import urllib3

    assert urllib3.__version__ == importlib.metadata.version('urllib3')
    assert not (Path(urllib3.__file__).parent / '.u3f_sync').exists()


def test_caldav_uses_requests_for_its_calls() -> None:
    from caldav.lib import http_sync

    assert http_sync.USE_REQUESTS
    assert not http_sync.USE_NIQUESTS


def _lines(path: str) -> list[str]:
    text = (ROOT / path).read_text(encoding='utf-8')
    return [ln.split('#', 1)[0].strip() for ln in text.splitlines() if ln.split('#', 1)[0].strip()]


@pytest.mark.parametrize(
    'path', ['requirements/requirements.txt', 'requirements/requirements-test.txt']
)
def test_each_manifest_pins_the_niquests_free_alpha_and_names_neither_package(path: str) -> None:
    lines = _lines(path)
    assert PIN in lines
    assert not [
        ln for ln in lines if re.match(r'(niquests|urllib3[-_]future)\b', ln, re.IGNORECASE)
    ]


def test_pyproject_pins_the_same_alpha() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    dependencies = data['project']['dependencies']
    assert PIN in dependencies
    assert not [d for d in dependencies if re.match(r'(niquests|urllib3[-_]future)\b', d, re.I)]
