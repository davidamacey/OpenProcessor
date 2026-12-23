"""Which files a db run collects: the ones that can hold a db test, or the ones ``--db-files`` lists.

Collecting is the db tier's fixed cost: every xdist worker imports every test file it is given, and the tier's
tests sit in a third of them. A run whose ``-m`` expression needs the ``db`` (or ``events_server``) marker
therefore leaves out each test file whose text has no ``mark.db``. ``db_marker_policy`` keeps that true: it stops
a collection that finds a db test in a file without the text.

A run whose expression selects no ``db`` test (the offline suite) leaves out the other way round each file whose
module mark puts the marker on all its tests: 800 of 3,900 files, which every worker imported only to deselect. A
file named as an argument is still collected, so pytest says what it deselected.

``--db-files=FILE`` narrows the run to the test files FILE lists, one per line (``make test-db-affected``). Write it
with the ``=``: pytest looks for its root folder before it knows this option and would take a separate FILE for one
of the paths to run (https://docs.pytest.org/en/stable/reference/customize.html#finding-the-rootdir). A list
of paths as arguments would do the same more slowly: pytest walks an argument's folders again for every
argument (``Session.collect``), which is quadratic for the hundreds of files of ``tests/db``.
Hook: https://docs.pytest.org/en/stable/reference/reference.html#pytest.hookspec.pytest_ignore_collect
"""

from __future__ import annotations

import re
from functools import cache
from itertools import combinations
from pathlib import Path

import pytest
from _pytest.mark.expression import Expression


DB_MARK_TEXT = re.compile(r'\bmark\.db\b')
#: The module mark, at the start of a line and with ``db`` first; ``test_db_code_map`` holds it to the parsed files.
ALL_DB_TEXT = re.compile(r'^pytestmark = \[?\s*pytest\.mark\.db\b', re.MULTILINE)
_TIER_MARKS = frozenset({'db', 'events_server'})
_LISTED = pytest.StashKey[frozenset[Path] | None]()


#: A marker name in a ``-m`` expression; the operators are words of the same shape.
_MARKER_NAME = re.compile(r'[A-Za-z_]\w*')
_EXPRESSION_WORDS = frozenset({'and', 'or', 'not'})
#: Above this many names the combinations are not tried and no file is left out.
_MAX_OTHER_MARKS = 12


def _selects_any(markexpr: str, tier_marks: frozenset[str]) -> bool:
    """Whether ``-m`` selects some test whose tier markers are ``tier_marks``, or may (too many names to try).

    Every combination of the other markers the expression names is tried: ``live and not live_serial``
    is true for a test with ``live`` alone, which neither none nor all of the markers would show.
    """
    expression = Expression.compile(markexpr)
    others = sorted(set(_MARKER_NAME.findall(markexpr)) - _EXPRESSION_WORDS - set(_TIER_MARKS))
    if len(others) > _MAX_OTHER_MARKS:
        return True

    def selects(marked: frozenset[str]) -> bool:
        return bool(expression.evaluate(lambda name, /, **_kwargs: name in marked))

    return any(
        selects(tier_marks | frozenset(chosen))
        for count in range(len(others) + 1)
        for chosen in combinations(others, count)
    )


@cache
def needs_db_mark(markexpr: str) -> bool:
    """Whether ``-m`` selects no test that carries neither the ``db`` nor the ``events_server`` marker."""
    return bool(markexpr) and not _selects_any(markexpr, frozenset())


@cache
def excludes_db_mark(markexpr: str) -> bool:
    """Whether ``-m`` selects no test that carries the ``db`` marker."""
    return bool(markexpr) and not (
        _selects_any(markexpr, frozenset({'db'})) or _selects_any(markexpr, _TIER_MARKS)
    )


def has_db_mark(path: Path) -> bool:
    return DB_MARK_TEXT.search(path.read_text(encoding='utf-8')) is not None


def is_all_db(path: Path) -> bool:
    return ALL_DB_TEXT.search(path.read_text(encoding='utf-8')) is not None


def _is_argument(path: Path, config: pytest.Config) -> bool:
    base = config.invocation_params.dir
    return any(base / arg.partition('::')[0] == path for arg in config.args)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--db-files',
        metavar='FILE',
        default=None,
        help='collect only the test files FILE lists, one path from the repository root per line',
    )


def pytest_configure(config: pytest.Config) -> None:
    listed = config.getoption('db_files')
    if listed is None:
        config.stash[_LISTED] = None
        return
    names = [line for line in Path(listed).read_text(encoding='utf-8').splitlines() if line]
    paths = [config.rootpath / name for name in names]
    if missing := [str(path) for path in paths if not path.is_file()]:
        raise pytest.UsageError(f'--db-files lists files that do not exist: {", ".join(missing)}')
    config.stash[_LISTED] = frozenset(paths)


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """True leaves the file out; None lets the other hooks decide."""
    if not (collection_path.name.startswith('test_') and collection_path.suffix == '.py'):
        return None
    listed = config.stash[_LISTED]
    if listed is not None and collection_path not in listed:
        return True
    if needs_db_mark(config.option.markexpr) and not has_db_mark(collection_path):
        return True
    if (
        excludes_db_mark(config.option.markexpr)
        and is_all_db(collection_path)
        and not _is_argument(collection_path, config)
    ):
        return True
    return None
