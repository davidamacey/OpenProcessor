"""A pipeline must not die of SIGPIPE under pipefail, and an unexpected failure must name its step.

The v0.7.0 upgrade of a real install exited 141 and rolled back with no reason: the installer reads the
Cropwright host IP out of the `compose config --format json` text with an awk that exits at the first
match, the JSON of a full install is far past the 64 KiB pipe buffer, so the writer was killed by SIGPIPE
and `set -o pipefail` turned that into the exit status of the whole step.
"""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

from _setup_dry_run_helpers import configure
from installer_harness import PROJECT


if TYPE_CHECKING:
    from installer_harness import Shimmed

# mawk (the awk of this host) reads ahead up to about 256 KiB before an early `exit` leaves the writer
# blocked; a JSON of 700 KiB kills the writer every time, the real stack's is in that range.
BIG = 600 * 1024


def _big_compose_json(*, services_after: int = 1500) -> str:
    """The shape of `compose config --format json` of a full install: Cropwright early, then a lot more."""
    filler = ',\n'.join(
        f'    "worker-{i:03d}": {{\n'
        f'      "container_name": "{PROJECT}-worker-{i:03d}",\n'
        f'      "environment": {{"NOTE": "{"x" * 400}"}}\n'
        '    }'
        for i in range(services_after)
    )
    return (
        '{\n'
        f'  "name": "{PROJECT}",\n'
        '  "networks": {\n'
        f'    "triton_net": {{\n      "name": "{PROJECT}_triton_net"\n    }}\n'
        '  },\n'
        '  "services": {\n'
        '    "cropwright": {\n'
        f'      "container_name": "{PROJECT}-cropwright",\n'
        '      "ports": [\n'
        '        {\n          "host_ip": "127.0.0.1",\n          "published": "5184",\n          "target": 8080\n        }\n'
        '      ]\n'
        '    },\n'
        f'{filler}\n'
        '  }\n'
        '}\n'
    )


def test_cropwright_check_survives_a_compose_config_larger_than_the_pipe_buffer(
    shimmed: Shimmed,
) -> None:
    big = _big_compose_json()
    assert len(big) > BIG
    shimmed.flag('config.json', big)
    result = configure(shimmed, '--local-only', tiers='cropwright')
    assert result.returncode == 0, result.stderr
    assert 'Cropwright configured on 127.0.0.1' in result.stdout + result.stderr


def test_an_unexpected_failure_names_the_line_the_function_and_the_command(
    shimmed: Shimmed,
) -> None:
    mkdir = shimmed.bin / 'mkdir'
    mkdir.write_text(
        '#!/bin/bash\n'
        'for a in "$@"; do\n'
        '    [[ "$a" == */library-backup ]] && { echo "mkdir: shim refuses $a" >&2; exit 73; }\n'
        'done\n'
        'exec /usr/bin/mkdir "$@"\n'
    )
    mkdir.chmod(mkdir.stat().st_mode | stat.S_IXUSR)
    result = configure(shimmed, tiers='core')
    assert result.returncode == 73, result.stderr
    err = result.stderr
    assert 'unexpected failure' in err
    assert 'exit 73' in err
    assert 'setup-openprocessor.sh:' in err
    assert 'mkdir -p' in err
    assert ' in do_install: ' in err
