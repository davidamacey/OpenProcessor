"""Python starts no ExifTool process for reading capture: the front reads it (lane D9)."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from _scan import parsed, sources, spelling

from src.config.queue import TaskQueues
from src.tasks import app as tasks_app


if TYPE_CHECKING:
    import pytest


def test_the_worker_signals_and_the_lifespan_start_no_exiftool_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []

    def refuse(*args: Any, **_kw: Any) -> None:
        started.append(args)
        raise AssertionError('a process was started')

    monkeypatch.setattr(subprocess, 'Popen', refuse)
    queues = tasks_app.app.amqp.queues
    monkeypatch.setattr(queues, '_consume_from', {TaskQueues.JOBS: queues[TaskQueues.JOBS]})

    from celery.signals import worker_process_init

    worker_process_init.send(sender=None)
    tasks_app._on_worker_process_shutdown(pid=1)

    from src.app import lifespan

    assert not hasattr(lifespan, 'start_capture_pool')
    assert not hasattr(lifespan, 'shutdown_capture_pool')
    assert started == []


SRC = Path(__file__).resolve().parents[2] / 'src'
WRITER = 'src/clients/exiftool_client.py'
EXPORT_CALLER = 'src/services/curation/export_support.py'
MAPPER = 'src/domain/capture_metadata.py'
#: The HDR reader is part of the capture module: it names the HDR tags the mapper's first read asks for.
HDR_READER = 'src/domain/capture_hdr.py'
#: An ExifTool tag key in group family 1 or 0 form: the names a capture mapping reads.
TAG_KEY = re.compile(
    r'^(EXIF|ExifIFD|IFD0|GPS|IPTC|Keys|UserData|QuickTime|Composite|XMP(-[\w-]+)?):[A-Za-z]'
)


def _modules(needle: str | None = None) -> dict[str, ast.Module]:
    """The parsed modules of ``src``; with ``needle`` only those whose text spells it (the rest cannot match)."""
    root = SRC.parent
    paths = sources(SRC) if needle is None else spelling(needle, SRC)
    return {p.relative_to(root).as_posix(): parsed(p) for p in paths}


def _imports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f'{node.module}.{a.name}' for a in node.names)
    return names


def test_only_the_export_writer_talks_to_exiftool_and_only_the_export_imports_it() -> None:
    modules = _modules('exiftool')
    uses_package = {
        name
        for name, tree in modules.items()
        if any(i.split('.')[0] == 'exiftool' for i in _imports(tree))
    }
    assert uses_package == {WRITER}
    importers = {
        name
        for name, tree in modules.items()
        if 'src.clients.exiftool_client' in _imports(tree) and name != WRITER
    }
    assert importers == {EXPORT_CALLER}


def test_no_python_module_starts_an_exiftool_process_of_its_own() -> None:
    offenders = [
        f'{name}:{node.lineno}'
        for name, tree in _modules('exiftool').items()
        if name != WRITER
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == 'exiftool'
    ]
    assert offenders == []


def test_only_the_capture_module_maps_capture_tags() -> None:
    mapper_keys = [
        n.value
        for n in ast.walk(_modules()[MAPPER])
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and TAG_KEY.match(n.value)
    ]
    assert len(mapper_keys) > 30, 'the pattern no longer recognizes the mapper keys'
    offenders = sorted(
        {
            f'{name}:{node.lineno}'
            for name, tree in _modules().items()
            if name not in {MAPPER, HDR_READER, WRITER}
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and TAG_KEY.match(node.value)
        }
    )
    assert offenders == []
