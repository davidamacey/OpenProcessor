"""The Android ``versionCode`` is derived, never typed (tracker row B.11).

Play refuses an upload whose ``versionCode`` is not above the last one ("Version your app",
https://developer.android.com/studio/publish/versioning), so ``phone/android/app/build.gradle.kts`` derives it from
the one hand-kept ``versionName`` plus an optional ``-PbuildNumber``. Gradle runs on the build Mac only
(``docs/phone_device_testing.md``), so this reads the script as text: the code must come from ``appVersionCode``, the
derivation must use the version and the build number, and the ``printVersionCode`` task the Fastfile asks must exist.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_GRADLE = _ROOT / 'phone' / 'android' / 'app' / 'build.gradle.kts'
_FASTFILE = _ROOT / 'phone' / 'android' / 'fastlane' / 'Fastfile'

_LITERAL_CODE = re.compile(r'^\s*versionCode\s*=\s*\d+\s*$', re.MULTILINE)
_DERIVED_CODE = re.compile(r'^\s*versionCode\s*=\s*appVersionCode\s*$', re.MULTILINE)


def version_code_problems(script: str) -> list[str]:
    """What is wrong with how ``script`` sets Android's ``versionCode``; empty when it is derived."""
    problems = []
    if _LITERAL_CODE.search(script):
        problems.append('versionCode is a typed number')
    if not _DERIVED_CODE.search(script):
        problems.append('versionCode is not set from appVersionCode')
    derivation = re.search(r'val appVersionCode\b.*?(?=\ntasks\.register)', script, re.DOTALL)
    if derivation is None:
        problems.append('appVersionCode is not defined')
    elif 'appVersionName' not in derivation.group(0) or '+ appBuildNumber' not in derivation.group(
        0
    ):
        problems.append('appVersionCode does not add appBuildNumber to the version')
    if 'findProperty("buildNumber")' not in script:
        problems.append('-PbuildNumber is not read')
    if 'tasks.register("printVersionCode")' not in script:
        problems.append('printVersionCode task is missing')
    return problems


def test_the_script_derives_the_version_code() -> None:
    assert version_code_problems(_GRADLE.read_text()) == []


def test_a_typed_version_code_is_refused() -> None:
    typed = _GRADLE.read_text().replace('versionCode = appVersionCode', 'versionCode = 1')
    assert 'versionCode is a typed number' in version_code_problems(typed)


def test_a_derivation_that_ignores_the_build_number_is_refused() -> None:
    script = _GRADLE.read_text().replace('patch * 100 + appBuildNumber', 'patch * 100')
    assert 'appVersionCode does not add appBuildNumber to the version' in version_code_problems(
        script
    )


def test_the_version_name_is_the_one_hand_kept_number() -> None:
    script = _GRADLE.read_text()
    assert len(re.findall(r'^val appVersionName = "\d+\.\d+\.\d+"$', script, re.MULTILINE)) == 1
    assert 'versionName = appVersionName' in script


@pytest.mark.parametrize(
    ('name', 'build', 'code'), [('0.1.0', 0, 10_000), ('1.2.3', 4, 1_020_304), ('0.1.0', 1, 10_001)]
)
def test_the_documented_formula_rises_with_each_release(name: str, build: int, code: int) -> None:
    major, minor, patch = (int(part) for part in name.split('.'))
    assert major * 1_000_000 + minor * 10_000 + patch * 100 + build == code
    assert code > 1  # the typed value every earlier build carried


def test_the_fastfile_asks_gradle_for_the_code() -> None:
    fastfile = _FASTFILE.read_text()
    assert ':app:printVersionCode' in fastfile
    assert '-PbuildNumber=' in fastfile
