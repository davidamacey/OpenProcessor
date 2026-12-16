"""check_rust_unused_pub.py: a pub Rust item nothing names is rejected unless it is in the shrink-only baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_rust_unused_pub as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


@pytest.mark.parametrize(
    'definition',
    [
        'pub fn never_called() {}',
        'pub const NEVER_READ: u32 = 1;',
        'pub async fn never_awaited() {}',
        'pub struct NeverBuilt;',
        'pub trait NeverImplemented {}',
        '    pub fn method_nobody_calls(&self) {}',
    ],
)
def test_a_pub_item_nothing_names_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], definition: str
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', f'{definition}\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_pub_item_used_in_another_crate_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', 'pub fn helper() {}\n')
    scratch_repo.write('engine/crates/b/src/lib.rs', 'fn run() { a::helper(); }\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_name_only_in_a_comment_does_not_count_as_a_use(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs',
        '/// See [`only_documented`].\npub fn only_documented() {}\n// only_documented again\n',
    )
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_name_inside_a_string_counts_as_a_use(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs',
        'pub fn by_serde() {}\n#[serde(default = "by_serde")]\nstruct S;\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_slashes_inside_a_string_do_not_start_a_comment(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs',
        'pub fn helper() {}\nfn url() -> &\'static str { "http://x"; helper(); "" }\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_private_or_crate_visible_item_is_not_checked(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', 'fn private() {}\npub(crate) fn scoped() {}\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_the_phone_core_surface_is_used_by_its_kotlin_and_swift_names(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('engine/crates/op_phone_ffi/src/lib.rs', 'pub fn set_cap_bytes() {}\n')
    assert run(scratch_repo, baseline_file('')) == 1
    scratch_repo.write('phone/android/App.kt', 'fun f() { cache.setCapBytes(1) }\n')
    assert run(scratch_repo, baseline_file('')) == 0


@pytest.mark.parametrize(
    'path',
    [
        'engine/kernels/op-nn-kernels/src/lib.rs',
        'engine/crates/libraw_sys/src/bindings.rs',
    ],
)
def test_the_documented_exclusions_are_not_scanned(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str
) -> None:
    scratch_repo.write(path, 'pub fn never_called() {}\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_finding_passes_and_a_stale_line_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', 'pub fn never_called() {}\n')
    key = 'engine/crates/a/src/lib.rs::fn never_called'
    assert run(scratch_repo, baseline_file(f'{key}\t1\tpending\n')) == 0
    scratch_repo.write('engine/crates/a/src/lib.rs', 'fn private() {}\n')
    assert run(scratch_repo, baseline_file(f'{key}\t1\tpending\n')) == 1


@pytest.mark.parametrize(
    ('path', 'body'),
    [
        ('engine/crates/b/tests/use_it.rs', 'fn t() { a::helper(); }\n'),
        ('engine/crates/b/src/tests.rs', 'fn t() { a::helper(); }\n'),
        ('engine/crates/b/src/lib_tests.rs', 'fn t() { a::helper(); }\n'),
        (
            'engine/crates/b/src/lib.rs',
            '#[cfg(test)]\nmod tests {\n    fn t() { if true { a::helper(); } }\n}\n',
        ),
    ],
)
def test_a_use_only_in_test_code_does_not_count(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str, body: str
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', 'pub fn helper() {}\n')
    scratch_repo.write(path, body)
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_pub_item_inside_cfg_test_is_not_a_finding(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs', '#[cfg(test)]\nmod tests {\n    pub fn helper() {}\n}\n'
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_file_declared_as_a_cfg_test_module_is_test_code(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', '#[cfg(test)]\npub mod support;\n')
    scratch_repo.write('engine/crates/a/src/support.rs', 'pub fn helper() {}\n')
    assert run(scratch_repo, baseline_file('')) == 0


TEST_SUPPORT_CFGS = [
    '#[cfg(feature = "test-support")]',
    '#[cfg(any(test, feature = "test-support"))]',
]


@pytest.mark.parametrize('cfg', TEST_SUPPORT_CFGS)
def test_a_pub_item_behind_the_test_support_feature_is_not_a_finding(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], cfg: str
) -> None:
    scratch_repo.write('engine/crates/a/src/lib.rs', f'{cfg}\npub fn helper() {{}}\n')
    assert run(scratch_repo, baseline_file('')) == 0


@pytest.mark.parametrize('cfg', TEST_SUPPORT_CFGS)
def test_a_use_only_behind_the_test_support_feature_does_not_count(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], cfg: str
) -> None:
    # The `;` inside the array type must not end the gated item early: its body stays test-only, so
    # `inner` is still unused (the one baselined finding) and `twin` is no finding.
    scratch_repo.write(
        'engine/crates/a/src/lib.rs',
        f'pub fn inner() {{}}\n{cfg}\npub fn twin(rows: [u8; 4]) -> usize {{\n    inner();\n    rows.len()\n}}\n',
    )
    key = 'engine/crates/a/src/lib.rs::fn inner'
    assert run(scratch_repo, baseline_file(f'{key}\t1\tpending\n')) == 0


def test_a_pub_item_behind_another_feature_is_still_a_finding(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs', '#[cfg(feature = "kernels")]\npub fn helper() {}\n'
    )
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_file_declared_as_a_test_support_module_is_test_code(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'engine/crates/a/src/lib.rs', '#[cfg(feature = "test-support")]\npub mod support;\n'
    )
    scratch_repo.write('engine/crates/a/src/support.rs', 'pub fn helper() {}\n')
    assert run(scratch_repo, baseline_file('')) == 0
