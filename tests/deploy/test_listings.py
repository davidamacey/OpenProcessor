"""The DigitalOcean image template and the other listing files (nothing is submitted).

What this proves that nothing else does: the Packer template parses and is formatted, and the partner
scripts it runs are pinned by commit and checked by hash before they run.

Docs: https://developer.hashicorp.com/packer/docs/commands/validate,
https://github.com/digitalocean/marketplace-partners (the layout and the image checks).
"""

from __future__ import annotations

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


@pytest.mark.skipif(
    shutil.which('packer') is None, reason='packer is not installed (the hook fails without it)'
)
def test_digitalocean_template_validates() -> None:
    directory = CLOUD / 'digitalocean'
    args = [
        '-var',
        'openprocessor_version=0.6.0',
        '-var',
        'base_image=x',
        '-var',
        'droplet_size=y',
        '-var',
        'do_token=x',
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
