"""The generated cloud-init document and the licence table.

What these prove that nothing else does: the user data a person pastes into a cloud console is what the
sources say (a stale copy fails), it fits AWS's user-data limit, its files are the ones the first-boot
script expects, and the licence screen names every model `ATTRIBUTION.md` documents.

Docs: https://cloudinit.readthedocs.io/en/latest/reference/modules.html#write-files,
https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instancedata-add-user-data.html (16 KB).
"""

from __future__ import annotations

import importlib.util
import re
from typing import TYPE_CHECKING

import yaml

from deploy._helm import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


CLOUD = REPO_ROOT / 'deploy' / 'cloud'
_spec = importlib.util.spec_from_file_location(
    'render_cloud_init', REPO_ROOT / 'scripts' / 'release' / 'render_cloud_init.py'
)
assert _spec is not None
assert _spec.loader is not None
render_cloud_init = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_cloud_init)


def test_generated_files_are_not_stale() -> None:
    assert render_cloud_init.main(['--check']) == 0


def test_a_stale_copy_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale = tmp_path / 'user-data.yaml'
    stale.write_text('#cloud-config\n')
    monkeypatch.setattr(render_cloud_init, 'OUTPUTS', (stale,))
    assert render_cloud_init.main(['--check']) == 1


def test_user_data_fits_the_aws_limit_with_room() -> None:
    size = len((CLOUD / 'user-data.yaml').read_bytes())
    assert size < render_cloud_init.MAX_USER_DATA_BYTES
    assert size < 15 * 1024, 'close to the 16 KB limit: gzip the files or trim the scripts'


def test_vultr_vendor_data_is_the_same_document() -> None:
    assert (CLOUD / 'vultr' / 'vendor-data.yaml').read_text() == (
        CLOUD / 'user-data.yaml'
    ).read_text()


def test_the_document_writes_what_first_boot_reads_and_runs_it_once() -> None:
    text = (CLOUD / 'user-data.yaml').read_text()
    assert text.startswith('#cloud-config\n')
    doc = yaml.safe_load(text)
    files = {f['path']: f for f in doc['write_files']}
    assert set(files) == {
        '/etc/openprocessor/cloud.env',
        '/etc/openprocessor/model-licences.tsv',
        '/usr/local/sbin/openprocessor-first-boot',
        '/etc/update-motd.d/90-openprocessor',
    }
    assert files['/usr/local/sbin/openprocessor-first-boot']['permissions'] == '0755'
    assert (
        files['/usr/local/sbin/openprocessor-first-boot']['content']
        == (CLOUD / 'first-boot.sh').read_text()
    )
    assert (
        files['/etc/update-motd.d/90-openprocessor']['content'] == (CLOUD / 'motd.sh').read_text()
    )
    assert doc['runcmd'] == [['/usr/local/sbin/openprocessor-first-boot']]
    version = (REPO_ROOT / 'VERSION').read_text().strip()
    assert f'OP_VERSION=v{version}\n' in files['/etc/openprocessor/cloud.env']['content']
    assert 'OP_FOOTPRINT=auto' in files['/etc/openprocessor/cloud.env']['content']


def test_no_secret_is_in_the_user_data() -> None:
    """User data is readable from the instance metadata service by any process on the box."""
    text = (CLOUD / 'user-data.yaml').read_text()
    assert not re.search(r'/setup/[A-Za-z0-9._~-]{8,}', text), 'a setup link is in the user data'
    assert not re.search(
        r'AKIA[0-9A-Z]{12,}|BEGIN [A-Z ]*PRIVATE KEY|(?i:password|secret)=[^\s$"]', text
    )


def test_licence_table_matches_the_attribution_file() -> None:
    attribution = (REPO_ROOT / 'ATTRIBUTION.md').read_text()
    rows = [
        line.split('\t')
        for line in (CLOUD / 'model-licences.tsv').read_text().splitlines()
        if line and not line.startswith('#')
    ]
    assert all(len(row) >= 3 and row[2].startswith('https://') for row in rows)
    names = ' '.join(row[0] for row in rows)
    for model, heading in (
        ('PE-Core', 'Perception Encoder'),
        ('Ultralytics YOLO', 'Ultralytics YOLO'),
        ('PP-OCRv6', 'PP-OCRv6'),
        ('InsightFace', 'InsightFace'),
        ('MobileCLIP2-S2', 'MobileCLIP'),
    ):
        assert model in names, f'{model} is missing from model-licences.tsv'
        assert heading in attribution, f'{heading} is missing from ATTRIBUTION.md'
    by_model = {row[0]: row[1] for row in rows}
    assert (
        next(v for k, v in by_model.items() if 'InsightFace' in k)
        .lower()
        .startswith('non-commercial')
    )
    assert 'research' in next(v for k, v in by_model.items() if 'MobileCLIP' in k).lower()
