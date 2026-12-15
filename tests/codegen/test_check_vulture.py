"""check_vulture.py: unused code is rejected unless it is in the shrink-only baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import _unreferenced_names
import check_vulture as guard


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


def test_an_unused_function_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/_probe.py', 'def never_called():\n    return 1\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_function_used_in_another_file_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/a.py', 'def helper():\n    return 1\n')
    scratch_repo.write('src/b.py', 'from src.a import helper\n\nprint(helper())\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_route_handlers_and_validators_are_not_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/routers/r.py',
        'router = object()\n\n\n@router.get("/x")\nasync def get_x():\n    return 1\n\n\n'
        '@field_validator("a")\ndef check_a(v):\n    return v\n',
    )
    # `router` is used by the decorator; the handler and validator are registered by decorators.
    assert run(scratch_repo, baseline_file('')) == 0


def test_declared_class_fields_are_data_not_dead_code(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/m.py',
        'class Wire:\n    never_read: int = 0\n    other: str\n',
    )
    scratch_repo.write('src/use.py', 'from src.m import Wire\n\nprint(Wire)\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_whitelist_entry_silences_a_reviewed_false_positive(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/_probe.py', 'def called_by_name():\n    return 1\n')
    scratch_repo.write(
        'scripts/codegen/vulture_whitelist.py',
        'from src._probe import called_by_name\n\ncalled_by_name  # dispatched by name from a config file\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_finding_may_stay_and_a_new_one_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/_probe.py', 'def old_dead():\n    return 1\n')
    base = baseline_file('src/_probe.py::function old_dead\t1\tdelete in PR 2\n')
    assert run(scratch_repo, base) == 0
    scratch_repo.write(
        'src/_probe.py', 'def old_dead():\n    return 1\n\n\ndef new_dead():\n    return 2\n'
    )
    assert run(scratch_repo, base) == 1


def test_a_stale_entry_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/_probe.py', 'X = 1\n')
    scratch_repo.write('src/use.py', 'from src._probe import X\n\nprint(X)\n')
    assert (
        run(scratch_repo, baseline_file('src/_probe.py::function gone\t1\tdelete in PR 2\n')) == 1
    )


def test_the_real_repo_passes() -> None:
    assert guard.main([]) == 0


def test_handlers_registered_on_an_app_factory_variable_are_not_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/main.py',
        'def create_app():\n    application = object()\n\n'
        '    @application.middleware("http")\n    async def timing(request, call_next):\n'
        '        return await call_next(request)\n\n    return application\n\n\ncreate_app()\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_whitelisted_attribute_name_is_a_use(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/m.py', 'class H:\n    def do_GET(self):\n        return 1\n\n\nprint(H)\n'
    )
    scratch_repo.write(
        'scripts/codegen/vulture_whitelist.py',
        'from types import SimpleNamespace\n\n_ = SimpleNamespace()\n_.do_GET  # http.server dispatch\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_name_only_in_all_and_a_package_reexport_is_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/pkg/mod.py', '__all__ = ["only_exported"]\n\n\ndef only_exported():\n    return 1\n'
    )
    scratch_repo.write(
        'src/pkg/__init__.py',
        'from src.pkg.mod import only_exported\n\n__all__ = ["only_exported"]\n',
    )
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_name_another_symbol_also_carries_is_still_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/a.py', 'def original_key():\n    return 1\n')
    scratch_repo.write(
        'src/b.py', 'def use(original_key):\n    return original_key\n\n\nprint(use(2))\n'
    )
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_module_constant_with_one_mention_is_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/a.py', '_LIMIT = 3\n\n\ndef f():\n    return 1\n\n\nprint(f())\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_name_imported_from_its_module_is_alive(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/pkg/mod.py', 'def helper():\n    return 1\n')
    scratch_repo.write('src/pkg/__init__.py', '')
    scratch_repo.write('src/use.py', 'from src.pkg.mod import helper\n\nprint(helper())\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_name_read_through_a_module_alias_is_alive(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/pkg/mod.py', 'def helper():\n    return 1\n')
    scratch_repo.write('src/pkg/__init__.py', '')
    scratch_repo.write('src/use.py', 'from src.pkg import mod\n\nprint(mod.helper())\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_name_in_a_dispatch_string_is_alive(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'def by_name():\n    return 1\n')
    scratch_repo.write('src/b.py', 'TABLE = {"x": "src.a:by_name"}\n\nprint(TABLE)\n')
    assert 'src/a.py::unreferenced by_name' not in _unreferenced_names.unreferenced(
        scratch_repo.root, ('src',), 'src/clients/_video_engine_pb'
    )


def test_a_name_read_through_a_facade_module_is_alive_and_one_only_listed_there_is_dead(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/impl.py', 'def used():\n    return 1\n\n\ndef listed():\n    return 2\n'
    )
    scratch_repo.write(
        'src/facade.py',
        'from src.impl import listed, used\n\n__all__ = ["listed", "used"]\n',
    )
    scratch_repo.write('src/use.py', 'from src.facade import used\n\nprint(used())\n')
    found = _unreferenced_names.unreferenced(scratch_repo.root, ('src',), 'none')
    assert found == {'src/impl.py::unreferenced listed': 1}
