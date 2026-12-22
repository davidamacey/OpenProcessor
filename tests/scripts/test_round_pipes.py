"""The round runs with ``set -o pipefail``: a reader that stops at its first match (``grep -q``) ends the writer of the
pipe with SIGPIPE, and the pipeline then fails although it matched. No list may be searched that way. The lists here
are padded far beyond a pipe buffer, so the writer is still writing when the reader leaves, on any host."""

from __future__ import annotations

import json
import re
import shutil
from typing import TYPE_CHECKING

from tests.scripts.test_round_real import Round, make_executable


if TYPE_CHECKING:
    from pathlib import Path

pytest_plugins = ('tests.scripts.test_round_real',)

PADDING = 20000


def test_a_named_tier_is_known_however_long_the_tier_list_is(rnd: Round) -> None:
    python = shutil.which('python3')
    assert python is not None
    make_executable(
        rnd.bin / 'python3',
        f'#!/bin/bash\n{python} "$@" || exit\n'
        f'if [[ "$*" == *"tiers.py list --round" ]]; then seq -f pad-%g {PADDING}; fi\n',
    )
    done = rnd.run('--dry-run', '--only', 'py-offline')
    assert 'unknown tier' not in done.stderr, done.stderr[-2000:]
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_cargo_feature_is_found_however_many_the_workspace_has(
    rnd: Round, tmp_path: Path
) -> None:
    select = (rnd.root / 'scripts' / 'test' / 'tiers.toml').read_text(encoding='utf-8')
    wanted = [
        f
        for row in re.findall(r'^select = ".*features=([^ "]+)', select, re.MULTILINE)
        for f in row.split(',')
    ]
    packages: dict[str, dict[str, list[str]]] = {}
    for feature in wanted:
        crate, name = feature.split('/')
        packages.setdefault(crate, {})[name] = []
    packages['zz_padding'] = {f'f{n}': [] for n in range(PADDING)}
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(
        json.dumps({'packages': [{'name': k, 'features': v} for k, v in packages.items()]})
    )
    make_executable(
        rnd.bin / 'cargo', f'#!/bin/bash\nif [[ $1 == metadata ]]; then cat {metadata}; fi\n'
    )
    (rnd.root / 'engine').mkdir()
    # round.sh puts $HOME/.cargo/bin first: a home of its own keeps the stub cargo in front
    done = rnd.run('--preflight', '--only', 'rust-host', HOME=str(tmp_path))
    assert 'the cargo feature' not in done.stderr, done.stderr[-2000:]
