"""check_phone_tests.py: planted Swift and Kotlin tests that cannot fail are caught, real ones are not."""

from __future__ import annotations

from typing import TYPE_CHECKING

import _source_mask
import check_phone_tests as guard
import pytest


if TYPE_CHECKING:
    from conftest import ScratchRepo

SKIPS = 'scripts/dev/gate_skips.txt'
SKIP_LINE = 'HdrUITests::testListed\tcovered-by:ios-device\tneeds the phone\n'
SWIFT = 'phone/ios/CropwrightUITests/ATests.swift'
KOTLIN = 'phone/android/app/src/test/java/ATest.kt'


def rules(repo: ScratchRepo, path: str, source: str) -> list[str]:
    repo.write(SKIPS, SKIP_LINE)
    repo.write(path, source)
    return sorted(v.rule.split(':')[0] for v in guard.find_violations(repo.root)[0])


def swift(body: str, header: str = 'final class ATests: XCTestCase {\n') -> str:
    return f'import XCTest\n{header}  func testA() throws {{\n{body}\n  }}\n}}\n'


def test_the_mask_blanks_comments_and_strings_and_keeps_code_and_offsets() -> None:
    source = 'func a() { let x = "a { \\(f("}")) b" // } c\n /* { */ XCTAssert(x) }\n'
    masked = _source_mask.mask(source, kotlin=False)
    assert len(masked) == len(source)
    assert masked.count('{') == 1
    assert masked.count('}') == 1
    assert 'XCTAssert(x)' in masked
    kotlin = _source_mask.mask('fun a() { val s = "x ${f("}")} }" ; \'}\' }', kotlin=True)
    assert kotlin.count('{') == 2
    assert kotlin.count('}') == 2


def test_a_swift_test_without_an_assertion_is_caught(scratch_repo: ScratchRepo) -> None:
    assert rules(scratch_repo, SWIFT, swift('    let x = 1')) == ['no-assertion']


@pytest.mark.parametrize(
    'body',
    [
        '    XCTAssertTrue(true)',
        '    XCTFail("no")',
        '    #expect(1 == 1)',
        '    try #require(x)',
        '    Issue.record("no")',
    ],
)
def test_every_swift_assertion_form_counts(scratch_repo: ScratchRepo, body: str) -> None:
    assert rules(scratch_repo, SWIFT, swift(body)) == []


def test_an_assertion_in_a_comment_or_a_string_does_not_count(scratch_repo: ScratchRepo) -> None:
    body = '    // XCTAssertTrue(true)\n    let s = "XCTAssertTrue(x)"'
    assert rules(scratch_repo, SWIFT, swift(body)) == ['no-assertion']


def test_a_helper_of_the_target_that_asserts_counts(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'phone/ios/CropwrightUITests/Support.swift',
        'func expectShown(_ x: Int) {\n  XCTAssertTrue(x > 0)\n}\n',
    )
    assert rules(scratch_repo, SWIFT, swift('    expectShown(1)')) == []


def test_a_swift_testing_function_is_read_as_well(scratch_repo: ScratchRepo) -> None:
    source = 'import Testing\nstruct BTests {\n  @Test func ok() { #expect(true) }\n  @Test func empty() { let x = 1 }\n}\n'
    assert rules(scratch_repo, 'phone/ios/CropwrightTests/BTests.swift', source) == ['no-assertion']


def test_a_test_that_returns_when_an_environment_variable_is_unset_is_caught(
    scratch_repo: ScratchRepo,
) -> None:
    body = '    guard ProcessInfo.processInfo.environment["OP_X"] == "1" else { return }\n    XCTAssertTrue(true)'
    assert rules(scratch_repo, SWIFT, swift(body)) == ['env-return']


def test_a_listed_xctskip_passes_and_an_unlisted_one_fails(scratch_repo: ScratchRepo) -> None:
    listed = 'final class HdrUITests: XCTestCase {\n  func testListed() throws {\n    throw XCTSkip("sim")\n    XCTAssertTrue(true)\n  }\n}\n'
    assert rules(scratch_repo, SWIFT, listed) == []
    assert rules(
        scratch_repo, SWIFT, swift('    throw XCTSkip("sim")\n    XCTAssertTrue(true)')
    ) == ['skip']


def test_an_expected_failure_must_be_strict(scratch_repo: ScratchRepo) -> None:
    lenient = '    XCTExpectFailure("x")\n    XCTAssertTrue(false)'
    strict = '    XCTExpectFailure("x", options: .init(), isStrict: true)\n    XCTAssertTrue(false)'
    assert rules(scratch_repo, SWIFT, swift(lenient)) == ['expect-failure']
    assert rules(scratch_repo, SWIFT, swift(strict)) == []


def test_a_disabled_test_is_caught(scratch_repo: ScratchRepo) -> None:
    source = 'struct BTests {\n  @Test(.disabled("x")) func a() { #expect(true) }\n}\n'
    assert rules(scratch_repo, 'phone/ios/CropwrightTests/BTests.swift', source) == ['disabled']


def test_a_known_issue_is_caught(scratch_repo: ScratchRepo) -> None:
    body = '    withKnownIssue { XCTAssertTrue(false) }'
    assert rules(scratch_repo, SWIFT, swift(body)) == ['disabled']


def test_a_sleep_right_before_an_assertion_is_caught_unless_it_says_why(
    scratch_repo: ScratchRepo,
) -> None:
    racy = '    sleep(2)\n    XCTAssertTrue(done)'
    settled = '    sleep(2)  // settle: nothing more is sent\n    XCTAssertTrue(done)'
    assert rules(scratch_repo, SWIFT, swift(racy)) == ['sleep-assert']
    assert rules(scratch_repo, SWIFT, swift(settled)) == []


def test_a_kotlin_test_without_an_assertion_is_caught(scratch_repo: ScratchRepo) -> None:
    source = 'class ATest {\n  @Test\n  fun a() {\n    val x = 1\n  }\n}\n'
    assert rules(scratch_repo, KOTLIN, source) == ['no-assertion']


@pytest.mark.parametrize(
    'body',
    [
        'assertEquals(1, 1)',
        'compose.onNodeWithTag("a").assertIsDisplayed()',
        'check(x)',
        'fail("no")',
        'compose.waitUntil(5) { true }',
    ],
)
def test_every_kotlin_assertion_form_counts(scratch_repo: ScratchRepo, body: str) -> None:
    source = f'class ATest {{\n  @Test\n  fun a() = runTest {{\n    {body}\n  }}\n}}\n'
    assert rules(scratch_repo, KOTLIN, source) == []


def test_a_kotlin_helper_and_the_smoke_comment_stand_in_for_an_assertion(
    scratch_repo: ScratchRepo,
) -> None:
    source = (
        'class ATest {\n  private fun expectShown() { assertTrue(true) }\n\n  @Test\n  fun a() { expectShown() }\n\n'
        '  @Test\n  fun b() {\n    // smoke: the call does not throw\n    install()\n  }\n}\n'
    )
    assert rules(scratch_repo, KOTLIN, source) == []


def test_assume_and_ignore_are_caught(scratch_repo: ScratchRepo) -> None:
    source = 'class ATest {\n  @Ignore\n  @Test\n  fun a() { assumeTrue(x); assertTrue(true) }\n}\n'
    assert rules(scratch_repo, KOTLIN, source) == ['assume', 'ignore']


def test_the_tree_is_clean() -> None:
    assert guard.main([]) == 0
