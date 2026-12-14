"""The DigitalOcean and AWS image templates and the other listing files (nothing is submitted).

What this proves that nothing else does: the Packer template parses and is formatted, and the partner
scripts it runs are pinned by commit and checked by hash before they run.

Docs: https://developer.hashicorp.com/packer/docs/commands/validate,
https://github.com/digitalocean/marketplace-partners (the layout and the image checks).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from deploy._helm import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

CLOUD = REPO_ROOT / 'deploy' / 'cloud'


def test_digitalocean_template_pins_the_partner_scripts() -> None:
    hcl = (CLOUD / 'digitalocean' / 'openprocessor.pkr.hcl').read_text()
    assert 'sha256sum -c -' in hcl
    for script in ('90-cleanup.sh', '99-img-check.sh'):
        assert script in hcl
    assert 'no-verify' not in hcl
    assert (
        'curl -fsSL https://raw.githubusercontent.com/digitalocean/marketplace-partners/$PARTNERS_COMMIT/'
        in hcl
    )


TEMPLATE_VARS = {
    'digitalocean': {
        'openprocessor_version': '0.6.0',
        'base_image': 'x',
        'droplet_size': 'y',
        'do_token': 'x',
    },
    'aws': {'openprocessor_version': '0.6.0'},
}
SHARED_FILES = ('first-boot.sh', 'motd.sh', 'model-licences.tsv')


def _template(vendor: str) -> str:
    return (CLOUD / vendor / 'openprocessor.pkr.hcl').read_text()


def _assert_template_validates(vendor: str) -> None:
    directory = CLOUD / vendor
    args = [
        item for key, value in TEMPLATE_VARS[vendor].items() for item in ('-var', f'{key}={value}')
    ]
    # -syntax-only: the plugin download of `packer init` needs the network.
    result = subprocess.run(
        ['packer', 'validate', '-syntax-only', *args, str(directory)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    fmt = subprocess.run(
        ['packer', 'fmt', '-check', str(directory)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert fmt.returncode == 0, fmt.stdout


needs_packer = pytest.mark.skipif(
    shutil.which('packer') is None, reason='packer is not installed (the hook fails without it)'
)


@needs_packer
def test_digitalocean_template_validates() -> None:
    _assert_template_validates('digitalocean')


@needs_packer
def test_aws_template_validates() -> None:
    _assert_template_validates('aws')


@pytest.mark.parametrize('vendor', sorted(TEMPLATE_VARS))
def test_templates_share_the_scripts_and_never_copy_them(vendor: str) -> None:
    hcl = _template(vendor)
    for name in SHARED_FILES:
        assert f'${{path.root}}/../{name}' in hcl
        assert not (CLOUD / vendor / name).exists()


@pytest.mark.parametrize('vendor', sorted(TEMPLATE_VARS))
def test_templates_bake_no_secret(vendor: str) -> None:
    hcl = _template(vendor)
    assert not re.search(r'AKIA[0-9A-Z]{16}', hcl)
    assert not re.search(r'\b\d{12}\b', hcl), 'a hard-coded account id'
    assert not re.search(r'(secret_key|access_key|password)\s*=\s*"', hcl)
    assert not re.search(r'api_token\s*=\s*"', hcl)


def test_aws_template_has_no_encrypted_snapshot_and_names_the_ami_owner() -> None:
    hcl = _template('aws')
    assert 'encrypt_boot = false' in hcl
    assert 'kms_key_id' not in hcl
    assert 'Encrypted' not in hcl
    assert 'source_ami_filter' in hcl
    assert re.search(r'source_ami_owners"?\s*{[^}]*default\s*=\s*\["amazon"\]', hcl, re.S)
    assert 'owners      = var.source_ami_owners' in hcl
    assert 'authorized_keys' in hcl  # the cleanup removes baked keys


def test_the_packer_hook_fails_closed_without_packer(tmp_path: Path) -> None:
    script = REPO_ROOT / 'scripts' / 'deploy' / 'validate_packer_templates.sh'
    copy = tmp_path / 'scripts' / 'deploy' / script.name
    copy.parent.mkdir(parents=True)
    shutil.copy(script, copy)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool in ('dirname', 'compgen'):
        found = shutil.which(tool)
        if found:
            (bin_dir / tool).symlink_to(found)
    result = subprocess.run(
        ['/bin/bash', str(copy)],
        capture_output=True,
        text=True,
        env={'PATH': str(bin_dir)},
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert 'packer is not installed' in result.stderr


def test_cloud_images_workflow_runs_only_by_hand() -> None:
    text = (REPO_ROOT / '.github' / 'workflows' / 'cloud-images.yml').read_text()
    triggers = text.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
    assert re.findall(r'^  (\w+):', triggers, re.M) == ['workflow_dispatch']
    assert 'if: inputs.build' in text
