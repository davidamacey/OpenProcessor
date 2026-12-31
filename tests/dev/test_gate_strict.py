"""The strict skip policy (scripts/dev/gate_pytest.py, loaded as the plugin `_gate_plugin`).

Each test runs a small pytest session in a temporary folder with the plugin on
(https://docs.pytest.org/en/stable/how-to/writing_plugins.html#testing-plugins, `pytester`) and judges the
outcome counts and the junit file: an unlisted skip is a failure, a module-level skip a collection error,
a listed skip stays a skip, a regeneration switch ends the session. The skip list of a session is its own
file, handed over with the ini option `gate_skips_file`.
"""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET  # nosec B405  the junit file this test just wrote
from pathlib import Path

import pytest


pytest_plugins = ['pytester']

TESTS_DIR = Path(__file__).resolve().parents[1]
LISTED = 'test_listed\tcovered-by:elsewhere\tanother tier runs it\n'
SKIPPING = """
import pytest

def test_unlisted():
    pytest.skip('no data here')

def test_listed():
    pytest.skip('another tier runs it')

@pytest.mark.skipif(True, reason='a marker skip')
def test_marked():
    pass

@pytest.mark.xfail(reason='known')
def test_expected_failure():
    assert False

def test_plain():
    pass
"""


@pytest.fixture
def run(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    """`run(source, strict=True)`: pytest over `source` with the plugin on and `LISTED` as the list."""
    (pytester.path / 'skips.txt').write_text(LISTED)
    pytester.makeini('[pytest]\n')  # its own root: the temporary folder is inside this checkout
    monkeypatch.setenv('PYTHONPATH', str(TESTS_DIR))

    def go(source: str, *, strict: bool = True, **env: str) -> pytest.RunResult:
        for name in ('OP_GATE_STRICT', 'REGENERATE', 'OP_REGEN_X_GOLDEN', 'OP_REGENERATE_X_GOLDEN'):
            monkeypatch.delenv(name, raising=False)
        if strict:
            monkeypatch.setenv('OP_GATE_STRICT', '1')
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        pytester.makepyfile(test_sample=source)
        return pytester.runpytest_subprocess(
            '-p', '_gate_plugin', '-p', 'no:cacheprovider', '-o', 'gate_skips_file=skips.txt',
            '--junitxml=j.xml', '-rs',
        )  # fmt: skip

    return go


def outcomes(pytester: pytest.Pytester) -> dict[str, str]:
    """The junit outcome of each test of the last run: passed, failure, error or skipped."""
    found = {}
    for case in ET.parse(pytester.path / 'j.xml').getroot().iter('testcase'):
        kinds = [c.tag for c in case]
        found[case.get('name', '')] = kinds[0] if kinds else 'passed'
    return found


def test_an_unlisted_skip_is_a_failure_and_a_listed_one_stays_a_skip(run, pytester):
    result = run(SKIPPING)
    assert result.ret == 1
    assert outcomes(pytester) == {
        'test_unlisted': 'failure',
        'test_listed': 'skipped',
        'test_marked': 'error',  # a marker skip happens in set-up: its failure is an error
        'test_expected_failure': 'skipped',  # an xfail is not a skip: left to the ratchet
        'test_plain': 'passed',
    }
    result.stdout.fnmatch_lines(['*unlisted skip: test_sample.py::test_unlisted no data here*'])


def test_without_the_variable_every_skip_stays_a_skip(run, pytester):
    result = run(SKIPPING, strict=False)
    assert result.ret == 0
    assert outcomes(pytester)['test_unlisted'] == 'skipped'
    assert outcomes(pytester)['test_marked'] == 'skipped'


def test_a_module_level_importorskip_is_a_collection_error_under_strict(run):
    source = (
        "import pytest\npytest.importorskip('no_such_module_anywhere')\n\ndef test_a():\n    pass\n"
    )
    result = run(source)
    assert result.ret != 0
    result.stdout.fnmatch_lines(['*unlisted skip: test_sample.py*no_such_module_anywhere*'])
    assert run(source, strict=False).ret == 5  # nothing collected: a skipped module


def test_a_module_level_skip_on_the_list_is_left_alone(run, pytester):
    source = "import pytest\npytest.skip('another tier runs it', allow_module_level=True)\n"
    (pytester.path / 'skips.txt').write_text(
        'test_sample\\.py\tcovered-by:elsewhere\tanother tier\n'
    )
    result = run(source)
    assert result.ret == 5  # nothing ran, but not a failure of the policy
    assert 'unlisted skip' not in result.stdout.str()


@pytest.mark.parametrize('name', ['REGENERATE', 'OP_REGEN_X_GOLDEN', 'OP_REGENERATE_X_GOLDEN'])
def test_a_set_regeneration_switch_ends_the_strict_session(run, name):
    result = run('def test_a():\n    pass\n', **{name: '1'})
    assert result.ret == 4
    result.stderr.fnmatch_lines([f'*{name}*'])
    assert run('def test_a():\n    pass\n', strict=False, **{name: '1'}).ret == 0
    assert run('def test_a():\n    pass\n', **{name: ''}).ret == 0


def test_the_listed_video_page_skip_covers_the_id_with_the_browser_in_it() -> None:
    """pytest-playwright puts the browser's name in a parametrised id: ``[chromium-/p/...]``."""
    path = TESTS_DIR.parent / 'scripts' / 'dev' / 'gate_skips.py'
    spec = importlib.util.spec_from_file_location('gate_skips_under_test', path)
    assert spec is not None
    assert spec.loader is not None
    gate_skips = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate_skips
    spec.loader.exec_module(gate_skips)
    route = '/p/[project]/library/videos/[imageId]'
    reason = f'{route}: the page writes when it opens, so the read-only sweep does not open it'
    entries = gate_skips.load_skip_list()
    for browser in ('', 'chromium-'):
        test_id = f'e2e/live/test_route_sweep.py::test_every_app_route_mounts_with_real_ids[{browser}{route}]'
        assert gate_skips.find_entry(entries, test_id, reason) is not None, test_id
