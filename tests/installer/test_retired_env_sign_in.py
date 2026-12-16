"""The eleven sign-in names of plan 25 card E7 moved into the server settings: the installer's list, the Python
refusal and the import registry name the same eleven, the upgrade moves a 0.7.0 ``.env``'s values to the import file
and a start with one still set is refused with the place it moved to."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env
from src.services.settings_import.registry import ServerField, handlers


LIB = Path(__file__).resolve().parents[2] / 'scripts' / 'lib' / 'retired_env.sh'
SIGN_IN = {
    n for n, h in handlers().items() if isinstance(h, ServerField) and h.section == 'sign_in'
}
WHERE = 'Settings > Server settings > Sign-in'


def _bash(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source {LIB}\n{script}', 'bash', *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={'PATH': os.environ['PATH']},
    )


def _listed() -> dict[str, str]:
    block = re.search(r'RETIRED_MOVED_ENV=\(\n(.*?)\n\)', LIB.read_text(), re.DOTALL)
    assert block is not None
    return dict(re.findall(r'"([A-Z0-9_]+)\|([^"]+)"', block.group(1)))


def test_the_installer_list_the_python_refusal_and_the_import_registry_name_the_same_eleven() -> (
    None
):
    assert len(SIGN_IN) == 11
    assert set(_listed()) == SIGN_IN
    assert set(RETIRED_ENV) >= SIGN_IN
    assert set(_listed().values()) == {WHERE}


def test_the_upgrade_moves_the_values_to_the_import_file_and_prints_names_only(
    tmp_path: Path,
) -> None:
    env = tmp_path / '.env'
    env.write_text(
        'KEEP=1\nOP_OIDC_ISSUER=https://idp.private-host.example\nOP_PASSWORD_MIN_LENGTH=15\n'
        'OP_OIDC_CLIENT_SECRET_FILE=/run/secrets/oidc/client_secret\n'
    )
    done = _bash('migrate_retired_env "$1"', str(env))
    assert done.returncode == 0, done.stderr
    assert env.read_text() == 'KEEP=1\nOP_OIDC_CLIENT_SECRET_FILE=/run/secrets/oidc/client_secret\n'
    imported = (tmp_path / '.install' / 'settings-import.env').read_text().splitlines()
    assert sorted(imported) == [
        'OP_OIDC_ISSUER=https://idp.private-host.example',
        'OP_PASSWORD_MIN_LENGTH=15',
    ]
    assert 'private-host' not in done.stdout + done.stderr


def test_a_checkout_that_still_sets_one_is_refused_with_the_place_it_moved_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_OIDC_ISSUER', 'https://idp.private-host.example')
    with pytest.raises(
        RuntimeError, match=r'OP_OIDC_ISSUER was removed: set it in Settings > Server settings'
    ) as caught:
        reject_retired_env()
    assert 'private-host' not in str(caught.value)


def test_every_name_the_installer_moves_has_an_import_handler() -> None:
    """A name moved to the import file with no handler would be dropped with the file once imported."""
    block = re.search(r'RETIRED_MOVED_ENV=\(\n(.*?)\n\)', LIB.read_text(), re.DOTALL)
    assert block is not None
    listed = set(re.findall(r'^\s+["\']([A-Z0-9_]+)\|', block.group(1), re.MULTILINE))
    assert listed == set(handlers())
