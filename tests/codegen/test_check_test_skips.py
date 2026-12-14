"""check_test_skips.py: a planted skip or ignore is counted, the baseline only shrinks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_test_skips as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def counts(repo: ScratchRepo) -> dict[str, int]:
    return guard.scan(repo.root)[0]


@pytest.mark.parametrize(
    'body',
    [
        'def test_x():\n    pytest.skip("no")',
        'def test_x():\n    pytest.importorskip("x")',
        'def test_x():\n    pytest.xfail("no")',
        '@pytest.mark.skip(reason="x")\ndef test_y():\n    pass',
        '@pytest.mark.skipif(True, reason="x")\ndef test_y():\n    pass',
        '@pytest.mark.xfail\ndef test_y():\n    pass',
        'pytestmark = pytest.mark.skipif(True, reason="x")',
    ],
)
def test_every_python_skip_form_is_counted_once(scratch_repo: ScratchRepo, body: str) -> None:
    scratch_repo.write('tests/test_a.py', f'import pytest\n\n\n{body}\n')
    assert counts(scratch_repo) == {'tests/test_a.py': 1}


def test_a_skip_inside_a_string_is_not_a_site(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py', 'SOURCE = "pytest.skip(1)"\n\n\ndef test_x():\n    assert SOURCE\n'
    )
    assert counts(scratch_repo) == {}


def test_a_rust_ignore_counts_unless_it_is_a_judged_writer_or_in_a_card_file(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'engine/crates/a/tests/t.rs',
        '#[test]\n#[ignore = "slow"]\nfn a() {}\n#[ignore]\nfn b() {}\n',
    )
    scratch_repo.write(
        'engine/crates/a/tests/w.rs',
        '#[test]\n#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]\nfn a() {}\n',
    )
    scratch_repo.write(
        'engine/crates/a/tests/card_device.rs',
        'let c = card();\n#[test]\n#[ignore = "needs a card"]\nfn a() {}\n',
    )
    assert counts(scratch_repo) == {'engine/crates/a/tests/t.rs': 2}


def test_vitest_swift_and_kotlin_sites_are_counted(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'frontend/src/lib/a.test.ts',
        "it.skip('x', () => {});\ndescribe.only('y', () => {});\nit.todo('z');\n// it.skip('comment')\n",
    )
    scratch_repo.write(
        'phone/ios/CropwrightUITests/A.swift',
        'func testA() throws {\n  throw XCTSkip("x")\n  XCTExpectFailure("y")\n}\n',
    )
    scratch_repo.write(
        'phone/android/core/src/test/java/A.kt',
        '@Ignore\n@Test fun a() { assumeTrue(x) }\n',
    )
    assert counts(scratch_repo) == {
        'frontend/src/lib/a.test.ts': 3,
        'phone/ios/CropwrightUITests/A.swift': 2,
        'phone/android/core/src/test/java/A.kt': 2,
    }


def test_a_file_outside_the_tests_is_not_read(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'import pytest\n\n\ndef f():\n    pytest.skip("x")\n')
    assert counts(scratch_repo) == {}


def test_a_new_skip_fails_and_a_fixed_one_must_lower_the_baseline(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'tests/test_a.py', 'import pytest\n\n\ndef test_x():\n    pytest.skip("a")\n'
    )
    baseline = baseline_file('tests/test_a.py\t1\tneeds docker, which the offline tier lacks\n')
    run = ['--root', str(scratch_repo.root), '--baseline', str(baseline)]
    assert guard.main(run) == 0
    scratch_repo.write(
        'tests/test_a.py',
        'import pytest\n\n\ndef test_x():\n    pytest.skip("a")\n    pytest.skip("b")\n',
    )
    assert guard.main(run) == 1
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    assert 1\n')
    assert guard.main(run) == 1
    assert guard.main([*run, '--tighten']) == 0


def test_staged_files_narrow_the_check(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'tests/test_a.py', 'import pytest\n\n\ndef test_x():\n    pytest.skip("a")\n'
    )
    scratch_repo.write('tests/test_b.py', 'def test_y():\n    assert 1\n')
    baseline = baseline_file('tests/test_a.py\t1\tneeds docker, which the offline tier lacks\n')
    run = ['--root', str(scratch_repo.root), '--baseline', str(baseline)]
    assert guard.main([*run, 'tests/test_b.py']) == 0
    assert guard.main([*run, 'tests/test_a.py']) == 0


def test_the_tree_is_clean_against_its_baseline() -> None:
    assert guard.main([]) == 0


def test_a_skip_inside_a_string_or_a_template_of_a_vitest_or_swift_file_is_not_a_site(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'frontend/src/lib/a.test.ts',
        "const a = `it.skip('x')`;\nconst b = \"it.only('y')\";\nconst c = 'describe.todo(1)';\n",
    )
    scratch_repo.write(
        'phone/ios/CropwrightUITests/A.swift',
        'func testA() {\n  let s = "XCTSkip and .disabled"\n}\n',
    )
    assert counts(scratch_repo) == {}
