"""Plan 28, card I1 follow-up: the read-only retired-name check reads a file once.

``_refuse_retired_env_in`` asked ``awk`` about each of about seventy names; it now loads the names of the file in one
pass. The refusal text and order are unchanged; the process count is the new part.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT
from test_shell_builtin_helpers import bash, counting_path


if TYPE_CHECKING:
    from pathlib import Path

RETIRED = REPO_ROOT / 'scripts' / 'lib' / 'retired_env.sh'
RETIRED_ENV_FILE = (
    'OP_TRITON_PRELOAD=a\nTRITON_URL=http://x\nOP_REGION_DETECTION_FOO=1\nOP_REGION_DETECTION_BAR=2\n'
    'API_PORT=4603\n# TRITON_URL=commented\n'
)


@pytest.mark.parametrize('flag', ['', '--migratable-ok'])
def test_refusing_retired_names_names_the_same_variables_without_awk(
    tmp_path: Path, flag: str
) -> None:
    env = tmp_path / '.env'
    env.write_text(RETIRED_ENV_FILE)
    path, log = counting_path(tmp_path, 'awk')
    script = f'source {shlex.quote(str(RETIRED))}; _refuse_retired_env_in {shlex.quote(str(env))} {flag!r}; echo "rc=$?"'
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    if flag:
        assert 'rc=0' in out.stdout, out.stderr
    else:
        assert 'rc=1' in out.stdout
        for name in (
            'OP_TRITON_PRELOAD',
            'TRITON_URL',
            'OP_REGION_DETECTION_BAR',
            'OP_REGION_DETECTION_FOO',
        ):
            assert name in out.stderr, out.stderr
        assert out.stderr.count('TRITON_URL') == 1, 'a commented line must not count'
        assert out.stderr.index('OP_REGION_DETECTION_BAR') < out.stderr.index(
            'OP_REGION_DETECTION_FOO'
        )
    assert log.read_text() == ''


def test_a_clean_env_file_is_not_refused_and_starts_no_awk(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('API_PORT=4603\nOP_TIERS=core\n')
    path, log = counting_path(tmp_path, 'awk')
    script = f'source {shlex.quote(str(RETIRED))}; _refuse_retired_env_in {shlex.quote(str(env))} ""; echo "rc=$?"'
    out = bash(script, tmp_path, path=path)
    assert 'rc=0' in out.stdout, out.stderr
    assert log.read_text() == ''
