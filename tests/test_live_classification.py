"""The live suite's parallel/serial classification cannot rot (tests/live/_classes.py, README)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests._fake_args import fake_as
from tests.live import _classes as classes


LIVE_DIR = Path(__file__).parent / 'live'
REPO_ROOT = Path(__file__).resolve().parents[1]
# Generic verbs are stack-acting only as `_compose.<verb>` or imported from `_compose`.
COMPOSE_ONLY = {'kill', 'stop', 'start', 'up'}


def live_modules() -> set[str]:
    return {p.stem for p in LIVE_DIR.glob('test_*.py')}


def stack_acting_uses(source: str) -> list[str]:
    """Stack-acting helpers a module's code uses, by name (see ``_classes.STACK_ACTING_NAMES``)."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            from_compose = (node.module or '').endswith('_compose')
            found.extend(
                alias.name
                for alias in node.names
                if alias.name in classes.STACK_ACTING_NAMES
                and (alias.name not in COMPOSE_ONLY or from_compose)
            )
        elif isinstance(node, ast.Name) and node.id in classes.STACK_ACTING_NAMES - COMPOSE_ONLY:
            found.append(node.id)
        elif isinstance(node, ast.arg) and node.arg in classes.STACK_ACTING_NAMES - COMPOSE_ONLY:
            found.append(node.arg)
        elif isinstance(node, ast.Attribute) and node.attr in classes.STACK_ACTING_NAMES:
            if node.attr not in COMPOSE_ONLY or (
                isinstance(node.value, ast.Name) and node.value.id == '_compose'
            ):
                found.append(node.attr)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
            first = node.args[0] if node.args else None
            if (
                name == 'compose'
                and isinstance(first, ast.Constant)
                and first.value in classes.STACK_ACTING_COMPOSE_VERBS
            ):
                found.append(f'compose({first.value!r})')
        elif isinstance(node, ast.Constant) and node.value == '/__control':
            found.append('/__control')
    return found


def test_every_live_module_is_classified_exactly_once() -> None:
    sets = [classes.ISOLATED, classes.STACK_ACTING, classes.UNSURE]
    modules = live_modules()
    classified = set().union(*sets)
    assert modules - classified == set(), 'add to a set in tests/live/_classes.py and the README'
    assert classified - modules == set(), 'a classified module no longer exists'
    assert sum(len(s) for s in sets) == len(classified), 'a module is in two sets'


@pytest.mark.parametrize('module', sorted(classes.ISOLATED))
def test_an_isolated_module_uses_no_stack_acting_helper(module: str) -> None:
    uses = stack_acting_uses((LIVE_DIR / f'{module}.py').read_text())
    assert uses == [], f'{module} acts on the stack ({uses}); move it to STACK_ACTING'


@pytest.mark.parametrize('module', sorted(classes.STACK_ACTING))
def test_a_stack_acting_module_really_uses_one(module: str) -> None:
    source = (LIVE_DIR / f'{module}.py').read_text()
    # Stack-wide assertions without a helper (all exports, the whole queue, the swap of the library's database
    # by a restore, the maintenance state a backup holds) are named here.
    assert stack_acting_uses(source) or module in {
        'test_live_models_promote',
        'test_live_restore',
        'test_live_train_promote',
    }, module


def test_the_guard_sees_a_stack_acting_helper() -> None:
    src = 'from . import _compose\nfrom ._engine import engine_refuses\n_compose.kill("x")\n'
    assert 'engine_refuses' in stack_acting_uses(src)
    assert 'kill' in stack_acting_uses(src)
    assert stack_acting_uses('compose("up", "-d")') == ["compose('up')"]
    assert stack_acting_uses('compose("logs", "x")\nstop = 1\nstart = 2') == []


def test_the_s3_modules_are_marked_for_their_tier_and_never_skip_for_a_missing_overlay(
    pytestconfig: pytest.Config,
) -> None:
    from tests.live import conftest

    conftest.pytest_configure(pytestconfig)  # registers the markers, as collecting tests/live does

    assert live_modules() >= classes.NEEDS_S3_OVERLAY | classes.NEEDS_DIRECT_UPLOAD

    class Item:
        def __init__(self, stem: str) -> None:
            self.path = LIVE_DIR / f'{stem}.py'
            self.marks: list[pytest.MarkDecorator] = []

        def add_marker(self, marker: pytest.MarkDecorator) -> None:
            self.marks.append(marker)

    names = [*sorted(classes.NEEDS_S3_OVERLAY | classes.NEEDS_DIRECT_UPLOAD), 'test_live_ingest']
    items = {name: Item(name) for name in names}
    conftest.pytest_collection_modifyitems(fake_as(list, list(items.values())))
    for name, item in items.items():
        marks = {m.name for m in item.marks}
        assert ('live_s3' in marks) is (name in classes.NEEDS_S3_OVERLAY), name
        assert ('live_direct' in marks) is (name in classes.NEEDS_DIRECT_UPLOAD), name
        assert 'skip' not in marks, name


def test_the_modules_that_leave_the_stack_scaled_run_last_and_one_after_the_other(
    pytestconfig: pytest.Config,
) -> None:
    """test_queue_delivery fails on a scaled stack, and it sorts between the two by name."""
    from tests.live import conftest

    conftest.pytest_configure(pytestconfig)

    class Item:
        def __init__(self, path: Path, number: int) -> None:
            self.path, self.number = path, number

        def add_marker(self, marker: pytest.MarkDecorator) -> None:
            del marker

    paths = [LIVE_DIR / f'{stem}.py' for stem in sorted(live_modules())]
    paths.append(
        LIVE_DIR.parent / 'zz' / 'test_one_vs_n.py'
    )  # another folder's file of the same name
    items = [Item(path, n) for path in paths for n in (1, 2)]
    before = list(items)
    conftest.pytest_collection_modifyitems(fake_as(list, items))
    tail = [(i.path.stem, i.number) for i in items[-4:]]
    assert tail == [(stem, n) for stem in classes.ON_SCALE_OVERLAY for n in (1, 2)]
    rest = [i for i in before if i.path.parent != LIVE_DIR or i.path.stem not in tail[0] + tail[2]]
    assert items[:-4] == rest
    assert set(classes.ON_SCALE_OVERLAY) <= classes.STACK_ACTING


def test_a_scaled_stack_is_kept_only_at_the_same_counts_and_with_both_replicas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.live import _scale

    built: list[tuple[Any, ...]] = []
    answers = [True]

    def fake_compose(*args: Any, **_kw: Any) -> Any:
        built.append(args)
        return SimpleNamespace(stdout='')

    def replicas() -> None:
        assert answers[0]

    monkeypatch.setattr(_scale, 'compose', fake_compose)
    monkeypatch.setattr(_scale, 'require_replicas', replicas)
    monkeypatch.setattr(_scale, '_left_at', [])
    counts = {'workers': 4, 'api_replicas': 2, 'jobs_replicas': 2}
    _scale.ensure_scaled(**counts)
    _scale.ensure_scaled(**counts)
    assert len(built) == 1, 'the same stack was built twice'
    _scale.ensure_scaled(**{**counts, 'workers': 1})
    assert len(built) == 2, 'other counts need another stack'
    answers[0] = False
    _scale.ensure_scaled(**{**counts, 'workers': 1})
    assert len(built) == 3, 'a replica that does not answer needs another stack'
    answers[0] = True
    _scale.restore_base_stack()
    _scale.ensure_scaled(**{**counts, 'workers': 1})
    assert [b[0] for b in built[3:]] == ['ps', 'up'], 'a restored stack is not scaled'


def test_a_live_module_carries_no_skipif_on_the_overlays() -> None:
    """A module that needs the overlays is marked and deselected by its tier; a skipif would hide it."""
    for stem in sorted(classes.NEEDS_S3_OVERLAY | classes.NEEDS_DIRECT_UPLOAD):
        source = (LIVE_DIR / f'{stem}.py').read_text()
        assert 'skipif' not in source, stem


def _matrix() -> Any:
    """``scripts/codegen/check_tier_matrix.py``: the rule that gives each collected test its tier."""
    path = REPO_ROOT / 'scripts' / 'codegen' / 'check_tier_matrix.py'
    spec = importlib.util.spec_from_file_location('check_tier_matrix', path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_video_burn_modules_run_in_a_tier_whose_stack_has_a_card_and_the_video_set(
    pytestconfig: pytest.Config,
) -> None:
    """RR5 audit C6: the burn modules were in py-live-serial, whose stack gives media-transcode-worker no card and
    whose tier exports no VIDEO_SET_V_ROOT, so all 26 tests failed there. Their markers, as the conftest sets
    them, must put them in exactly one tier, on a card, with the video set as an input."""
    from tests.live import conftest

    conftest.pytest_configure(pytestconfig)
    burn = sorted(m for m in live_modules() if m.startswith('test_video_burn_'))
    assert len(burn) == 5

    class Item:
        def __init__(self, stem: str) -> None:
            self.path = LIVE_DIR / f'{stem}.py'
            self.marks: list[str] = ['live']

        def add_marker(self, marker: pytest.MarkDecorator) -> None:
            self.marks.append(marker.name)

    items = {stem: Item(stem) for stem in sorted(live_modules())}
    conftest.pytest_collection_modifyitems(fake_as(list, list(items.values())))
    matrix = _matrix()
    tiers = matrix.tier_list.load()
    by_name = {t.name: t for t in tiers}
    marks = {f'tests/live/{stem}.py::t': item.marks for stem, item in items.items()}
    orphans, doubles = matrix.assign_ids(REPO_ROOT, tiers, marks)
    assert orphans == []
    assert doubles == {}
    for stem in burn:
        (owner,) = [
            t.name
            for t in tiers
            if t.kind == 'pytest'
            and any(f'tests/live/{stem}.py'.startswith(p) for p in t.paths)
            and matrix.expression_class()
            .compile(matrix.tier_list.marker_expression(t, REPO_ROOT / 'pyproject.toml'))
            .evaluate(matrix._Marks(set(items[stem].marks)))
        ]
        needs = by_name[owner].needs
        assert any(n.startswith('gpu:') for n in needs), (stem, owner)
        assert 'input:OP_VIDEO_SET_V' in needs, (stem, owner)
        assert by_name[owner].round == 'stack-gpu', (stem, owner)
    assert set(burn) == classes.NEEDS_MEDIA_GPU


def test_the_backup_command_line_test_runs_in_the_install_tier_and_in_no_live_tier(
    pytestconfig: pytest.Config,
) -> None:
    """The checkout's command line refuses the harness project (assert_project_owned), so the module lives in
    tests/install and its one tier is py-install-cli."""
    assert 'test_live_backup_cli' not in live_modules()
    matrix = _matrix()
    tiers = matrix.tier_list.load()
    marks = {'tests/install/test_backup_cli.py::t': ['install_cli']}
    orphans, doubles = matrix.assign_ids(REPO_ROOT, tiers, marks)
    assert orphans == []
    assert doubles == {}
    only = [t for t in tiers if t.name == 'py-install-cli']
    assert [t.select for t in only] == ['install_cli']
    # no other tier takes it: assign_ids reports a test two tiers take as a double
    other = [t for t in tiers if t.name != 'py-install-cli']
    orphans, _ = matrix.assign_ids(REPO_ROOT, other, marks)
    assert orphans == ['tests/install/test_backup_cli.py::t']


def test_the_real_engine_modules_run_in_the_gpu_tier_alone(pytestconfig: pytest.Config) -> None:
    """The stub engine answers boxes of its own making: the shared service's parity and large-page rows are
    deselected unless the expression names ``live_engine``, and the one tier that does is py-gpu."""
    from tests.live import conftest

    conftest.pytest_configure(pytestconfig)
    assert live_modules() >= classes.NEEDS_REAL_ENGINE

    class Item:
        def __init__(self, stem: str) -> None:
            self.path = LIVE_DIR / f'{stem}.py'
            self.marks: list[str] = ['live']

        def add_marker(self, marker: pytest.MarkDecorator) -> None:
            self.marks.append(marker.name)

        def get_closest_marker(self, name: str) -> str | None:
            return name if name in self.marks else None

    matrix = _matrix()
    tiers = matrix.tier_list.load()
    for stem in sorted(classes.NEEDS_REAL_ENGINE):
        item = Item(stem)
        conftest.pytest_collection_modifyitems(fake_as(list, [item]))
        marks = {f'tests/live/{stem}.py::t': item.marks}
        assert matrix.assign_ids(REPO_ROOT, tiers, marks) == ([], {})
        without = [t for t in tiers if t.name != 'py-gpu']
        assert matrix.assign_ids(REPO_ROOT, without, marks) == ([f'tests/live/{stem}.py::t'], {})

        for expression, kept in (('live and not live_serial', 0), ('gpu or live_engine', 1)):
            dropped: list[Item] = []
            config = SimpleNamespace(
                getoption=lambda _name, value=expression: value,
                hook=SimpleNamespace(
                    pytest_deselected=lambda items, into=dropped: into.extend(items)
                ),
            )
            items = [Item(stem), Item('test_live_ingest')]
            conftest.pytest_collection_modifyitems(fake_as(list, items))
            conftest.pytest_deselect_real_engine_tests(
                fake_as(pytest.Config, config), fake_as(list, items)
            )
            assert [i.path.stem for i in items].count(stem) == kept, expression
            assert len(dropped) == 1 - kept, expression
