"""No early-exiting consumer after a pipe in a shell file that runs under `pipefail`.

`producer | grep -q pattern` stops reading at the first match; a producer that is still writing gets
SIGPIPE, and under `set -o pipefail` the pipeline then reports the producer's failure although the
pattern was found (about 1 run in 500 for `docker info | grep -q nvidia`: the installer concluded
"no GPU runtime" at random). The fix is to capture the output first (`out=$(cmd) || true`, then
`grep -q ... <<<"$out"`), which has no pipe.

The scan covers every tracked shell file that sets `pipefail`, plus `scripts/lib/` (sourced by the
installer and the CLI, which set it). It flags `| grep -q`, `-m`, `--quiet` and `--max-count` after a
command, except after `echo` or `printf` of a variable (a bounded producer). A site that is safe for a
stated reason goes in ALLOWED with that reason; an entry that no longer matches fails the test, so the
list only shrinks.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EARLY_EXIT = re.compile(
    r'(?<!\|)\|(?!\|)\s*grep\s+(?:-[A-Za-z]*[qm][A-Za-z0-9]*|--quiet|--max-count)\b'
)
BOUNDED_PRODUCERS = frozenset({'echo', 'printf'})
SOURCED_UNDER_PIPEFAIL = ('scripts/lib/',)

# (path, the line's text up to the pipe) -> why the producer cannot outrun the consumer.
ALLOWED: dict[tuple[str, str], str] = {
    ('scripts/lib/setup_services.sh', 'curl -s localhost:${API_PORT}/health 2>/dev/null'): (
        'a health document of a few hundred bytes, written in one write: far under the pipe buffer'
    ),
    (
        'scripts/lib/setup_services.sh',
        (
            'curl -s -o /dev/null -w "%{http_code}" '
            '"localhost:${TRITON_HTTP_PORT}/v2/models/${model}/ready" 2>/dev/null'
        ),
    ): 'the body goes to /dev/null and only a three-digit status code is written',
    ('scripts/lib/setup_services.sh', 'curl -s localhost:${API_PORT}/health'): (
        'the same small health document'
    ),
}


def tracked_shell_files() -> list[Path]:
    names = subprocess.run(
        ['git', 'ls-files'], cwd=ROOT, capture_output=True, text=True, check=True, timeout=60
    ).stdout.splitlines()
    found = []
    for name in names:
        path = ROOT / name
        if not path.is_file():
            continue
        if name.endswith('.sh'):
            found.append(path)
        elif '.' not in path.name and not path.is_symlink():
            head = path.read_bytes()[:64]
            if head.startswith(b'#!') and (b'bash' in head.split(b'\n')[0] or b'/sh' in head):
                found.append(path)
    return found


def under_pipefail(path: Path, text: str) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    return 'pipefail' in text or relative.startswith(SOURCED_UNDER_PIPEFAIL)


def producer_of(before_pipe: str) -> str:
    """The command that feeds the pipe: the last simple command before it."""
    last = re.split(r'&&|\|\||;|\(|\$\(|!', before_pipe)[-1].strip()
    return re.sub(r'^(?:(?:if|elif|while|until|then|do)\s+)+', '', last)


def findings(path: Path) -> list[tuple[str, int, str]]:
    """`(relative path, line number, producer text)` of each unsafe consumer in the file."""
    text = path.read_text(errors='replace')
    if not under_pipefail(path, text):
        return []
    relative = path.relative_to(ROOT).as_posix()
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith('#'):
            continue
        match = EARLY_EXIT.search(line)
        if match is None:
            continue
        producer = producer_of(line[: match.start()])
        words = producer.split()
        if words and words[0] in BOUNDED_PRODUCERS:
            continue
        found.append((relative, number, producer))
    return found


def all_findings() -> list[tuple[str, int, str]]:
    return [f for path in tracked_shell_files() for f in findings(path)]


def test_no_early_exiting_grep_follows_a_pipe_under_pipefail():
    unsafe = [
        f'{path}:{number}: `{producer} | grep -q ...`: capture the output first'
        for path, number, producer in all_findings()
        if (path, producer) not in ALLOWED
    ]
    assert unsafe == [], '\n'.join(unsafe)


def test_every_allowed_site_still_exists_and_has_a_reason():
    seen = {(path, producer) for path, _n, producer in all_findings()}
    stale = [key for key in ALLOWED if key not in seen]
    assert stale == [], f'allowlist entries that match nothing: {stale}'
    assert all(len(reason) > 20 for reason in ALLOWED.values())


@pytest.mark.parametrize(
    ('line', 'flagged'),
    [
        ('docker info 2>/dev/null | grep -q nvidia', True),
        ('if ! docker info | grep -qi "Username"; then', True),
        ('x | grep -Fxq "$v"', True),
        ('x | grep -m1 foo', True),
        ('echo "$out" | grep -q foo', False),
        ('printf %s "$out" | grep -q foo', False),
        ('x | grep -c foo', False),
        ('grep -q foo <<<"$out"', False),
        ('x | grep -E foo', False),
    ],
)
def test_the_scan_recognises_the_pattern(line, flagged, tmp_path):
    script = tmp_path / 'scripts' / 'lib' / 'x.sh'
    script.parent.mkdir(parents=True)
    script.write_text(f'#!/bin/bash\n{line}\n')
    globals()['ROOT'] = tmp_path
    try:
        assert bool(findings(script)) is flagged
    finally:
        globals()['ROOT'] = Path(__file__).resolve().parents[1]
