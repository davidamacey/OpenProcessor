"""Plan 28, card I1: the installer's bash built-ins give the same answers as the commands they replaced.

Each test sources ``setup-openprocessor.sh`` (``OP_SOURCE_ONLY=1``) and runs the helper next to the old command on
the same input, so it proves equality and not a hand-written expectation. The library half (scripts/lib/) is card I2.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import SCRIPT


if TYPE_CHECKING:
    from pathlib import Path


def bash(script: str, cwd: Path, *, path: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``script`` after sourcing the installer, on a minimal environment."""
    env = {
        'PATH': path or '/usr/bin:/bin',
        'HOME': str(cwd),
        'LANG': 'C.UTF-8',
        'OP_SOURCE_ONLY': '1',
    }
    return subprocess.run(
        ['bash', '-c', f'source {shlex.quote(str(SCRIPT))}; {script}'],
        check=False,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


def counting_path(tmp_path: Path, tool: str) -> tuple[str, Path]:
    """A PATH whose first entry holds a wrapper of ``tool`` that logs one line per call, then runs the real one."""
    real = next(p for p in ('/usr/bin', '/bin') if os.access(f'{p}/{tool}', os.X_OK))
    shim = tmp_path / 'countbin'
    shim.mkdir(exist_ok=True)
    log = tmp_path / f'{tool}.calls'
    log.touch()
    wrapper = shim / tool
    wrapper.write_text(
        f'#!/bin/bash\necho "$*" >> {shlex.quote(str(log))}\nexec {real}/{tool} "$@"\n'
    )
    wrapper.chmod(0o755)
    return f'{shim}:/usr/bin:/bin', log


# --- H1: the checksum list and the batched hash run ------------------------------------------------

# four distinct valid-looking sha256 values
H = [f'{n:064x}' for n in range(1, 5)]

SUMS_CASES = {
    'plain': f'{H[0]}  a\n{H[1]}  b\n',
    'binary_star': f'{H[0]} *a\n{H[1]}  b\n',
    'both_forms_first_wins': f'{H[0]}  a\n{H[1]} *a\n',
    'both_forms_star_first': f'{H[1]} *a\n{H[0]}  a\n',
    'name_with_space': f'{H[0]}  a b\n{H[1]}  c\n',
    'leading_blanks': f'  {H[0]}  a\n\t{H[1]}\tb\n',
    'crlf': f'{H[0]}  a\r\n{H[1]}  b\r\n',
    'no_final_newline': f'{H[0]}  a\n{H[1]}  b',
    'blank_and_short_lines': f'\n{H[0]}\n\n{H[1]}  b\n',
    'path_names': f'{H[0]}  dir/x.txt\n{H[1]} *dir/y.txt\n',
}
LOOKUP_NAMES = ['a', 'b', 'c', 'a b', '*a', 'dir/x.txt', 'dir/y.txt', 'missing', 'x.txt']


@pytest.mark.parametrize('case', sorted(SUMS_CASES))
def test_sums_table_answers_like_the_awk_lookup(tmp_path: Path, case: str) -> None:
    sums = tmp_path / 'SHA256SUMS'
    sums.write_bytes(SUMS_CASES[case].encode())
    names = ' '.join(shlex.quote(n) for n in LOOKUP_NAMES)
    script = f"""
        _sums_load {shlex.quote(str(sums))}
        for n in {names}; do
            old="$(awk -v p="$n" '($2 == p || $2 == "*" p) {{ print $1; exit }}' {shlex.quote(str(sums))})"
            new="${{_OP_SUMS["n:${{n}}"]:-}}"
            printf '%s|%s|%s\\n' "$n" "$old" "$new"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [ln.split('|') for ln in out.stdout.splitlines()]
    assert len(rows) == len(LOOKUP_NAMES)
    for name, old, new in rows:
        assert new == old, f'{case}: {name!r}: awk gave {old!r}, the table {new!r}'
    # the table is not vacuously empty: the plain case finds both names
    if case == 'plain':
        assert {r[0]: r[2] for r in rows}['a'] == H[0]


def staged_tree(root: Path, files: dict[str, bytes]) -> Path:
    tree = root / 'stage'
    for rel, data in files.items():
        f = tree / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return tree


def sums_for(root: Path, files: dict[str, bytes], *, skip: str = '', wrong: str = '') -> Path:
    lines = []
    for rel, data in files.items():
        if rel == skip:
            continue
        digest = hashlib.sha256(b'other' if rel == wrong else data).hexdigest()
        lines.append(f'{digest}  {rel}\n')
    sums = root / 'SHA256SUMS'
    sums.write_text(''.join(lines))
    return sums


TREE = {
    'release-manifest.txt': b'm\n',
    'a.sh': b'echo a\n',
    'sub/b.txt': b'b\n',
    'sub/c d.txt': b'c\n',
}
TREE_NO_SPACE = {k: v for k, v in TREE.items() if ' ' not in k}

PER_FILE_LOOP = """
    first_bad=""
    while IFS= read -r -d '' f; do
        rel="${f#STAGE/}"
        if ! verify_against_sums SUMS "$f" "$rel" 2>/dev/null; then first_bad="$rel"; break; fi
    done < <(find STAGE -type f -print0)
    echo "OLD:${first_bad}"
"""


def run_tree_check(
    tmp_path: Path, stage: Path, sums: Path
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    path, log = counting_path(tmp_path, 'sha256sum')
    script = f"""
        verify_tree_against_sums {shlex.quote(str(sums))} {shlex.quote(str(stage))} 2>&1
        echo "RC:$? BAD:${{VERIFY_BAD_REL}}"
    """
    out = bash(script, tmp_path, path=path)
    return out, log.read_text().splitlines()


def old_first_bad(tmp_path: Path, stage: Path, sums: Path) -> str:
    loop = PER_FILE_LOOP.replace('STAGE', shlex.quote(str(stage))).replace(
        'SUMS', shlex.quote(str(sums))
    )
    out = bash(loop, tmp_path)
    assert out.returncode == 0, out.stderr
    return next(ln for ln in out.stdout.splitlines() if ln.startswith('OLD:'))[4:]


def test_tree_check_passes_with_one_hash_run(tmp_path: Path) -> None:
    stage = staged_tree(tmp_path, TREE_NO_SPACE)
    sums = sums_for(tmp_path, TREE_NO_SPACE)
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert 'RC:0 ' in out.stdout, out.stdout
    assert len(calls) == 1, calls
    assert old_first_bad(tmp_path, stage, sums) == ''


@pytest.mark.parametrize(
    ('kind', 'message'),
    [('wrong', 'checksum mismatch for'), ('skip', 'SHA256SUMS has no entry for')],
)
@pytest.mark.parametrize('victim', ['a.sh', 'sub/b.txt', 'release-manifest.txt'])
def test_tree_check_names_the_same_first_bad_file_as_the_per_file_loop(
    tmp_path: Path, kind: str, message: str, victim: str
) -> None:
    stage = staged_tree(tmp_path, TREE_NO_SPACE)
    sums = sums_for(tmp_path, TREE_NO_SPACE, **{kind: victim})
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert f'{message} {victim}' in out.stdout, out.stdout
    assert f'RC:1 BAD:{victim}' in out.stdout
    assert len(calls) == 1
    assert old_first_bad(tmp_path, stage, sums) == victim


def test_tree_check_refuses_a_name_the_awk_lookup_never_matched(tmp_path: Path) -> None:
    """A name with a space has no entry for awk's second field; it is refused here the same way."""
    stage = staged_tree(tmp_path, TREE)
    sums = sums_for(tmp_path, TREE)
    out, _ = run_tree_check(tmp_path, stage, sums)
    assert 'SHA256SUMS has no entry for sub/c d.txt' in out.stdout, out.stdout
    assert 'RC:1 ' in out.stdout
    assert old_first_bad(tmp_path, stage, sums) == 'sub/c d.txt'


@pytest.mark.parametrize('name', ['we\\ird.txt', 'new\nline.txt'])
def test_tree_check_refuses_a_backslash_or_newline_in_a_name(tmp_path: Path, name: str) -> None:
    files = {**TREE_NO_SPACE, name: b'x'}
    stage = staged_tree(tmp_path, files)
    sums = sums_for(tmp_path, TREE_NO_SPACE)
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert 'RC:1 ' in out.stdout, out.stdout
    assert 'backslash or a newline' in out.stdout
    assert calls == []


def test_tree_check_of_an_empty_folder_hashes_nothing(tmp_path: Path) -> None:
    """sha256sum with no file operand reads stdin and would hang or hash nothing."""
    (tmp_path / 'stage').mkdir()
    sums = sums_for(tmp_path, {})
    out, calls = run_tree_check(tmp_path, tmp_path / 'stage', sums)
    assert 'RC:0 ' in out.stdout, out.stdout
    assert calls == []


def test_single_file_hash_matches_sha256sum_and_cut(tmp_path: Path) -> None:
    f = tmp_path / 'f.bin'
    f.write_bytes(b'\x00payload\xff')
    out = bash(
        f'a="$(_sha256 {shlex.quote(str(f))})"; b="$(sha256sum {shlex.quote(str(f))} | cut -d" " -f1)"; echo "$a|$b"',
        tmp_path,
    )
    got, want = out.stdout.strip().split('|')
    assert got == want == hashlib.sha256(f.read_bytes()).hexdigest()


def test_verify_against_sums_rereads_a_list_loaded_before_the_file_was_replaced(
    tmp_path: Path,
) -> None:
    """The list is cached per path; the fetch loads each fresh download, so a rewritten list is never stale."""
    f = tmp_path / 'f'
    f.write_bytes(b'one')
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text(f'{hashlib.sha256(b"one").hexdigest()}  f\n')
    sums_q, f_q = shlex.quote(str(sums)), shlex.quote(str(f))
    script = f"""
        verify_against_sums {sums_q} {f_q} f && echo first-ok
        printf '%s  f\\n' "$(printf two | sha256sum | cut -d' ' -f1)" > {sums_q}
        printf two > {f_q}
        _sums_load {sums_q}
        verify_against_sums {sums_q} {f_q} f && echo second-ok
    """
    out = bash(script, tmp_path)
    assert out.stdout.split() == ['first-ok', 'second-ok'], out.stderr
