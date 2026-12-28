"""One JUnit case per step of a phone gate. The steps a run must have are read from the gate's own source, so a run
that ran none, or fewer, is a failure and never a pass."""

from __future__ import annotations

import ast
import json
import xml.etree.ElementTree as ET  # nosec B405  writes a file, reads none
from pathlib import Path
from typing import Any, Final


REPO: Final = Path(__file__).resolve().parents[2]
PLATFORMS: Final = ('ios', 'android')


def gate_steps(platform: str, root: Path = REPO) -> list[str]:
    """The names of the steps of ``phone/e2e/<platform>_gate.py`` in the order it runs them (``PhoneGate.run``: the
    methods named ``step_*`` of the gate's class, in the order they are written)."""
    source = root / 'phone' / 'e2e' / f'{platform}_gate.py'
    steps = [
        item.name.removeprefix('step_')
        for node in ast.parse(source.read_text(encoding='utf-8')).body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == 'PhoneGate' for base in node.bases)
        for item in node.body
        if isinstance(item, ast.FunctionDef) and item.name.startswith('step_')
    ]
    if not steps:
        raise SystemExit(f'phone gate: {source} has no step_* method of a PhoneGate class')
    return steps


def _ran(results: Path) -> tuple[dict[str, dict[str, Any]], str]:
    """The rows of ``steps.json`` by step name, and why there are none."""
    file = results / 'steps.json'
    if not file.is_file():
        return {}, 'the run brought no steps.json back'
    try:
        return {row['step']: row for row in json.loads(file.read_text(encoding='utf-8'))}, ''
    except (ValueError, KeyError, TypeError) as error:
        return {}, f'steps.json could not be read: {error}'


def write_junit(platform: str, results: Path, out: Path) -> list[str]:
    """Writes ``out`` and answers one line per step that did not pass."""
    suite_name = f'{platform}-gate'
    expected = gate_steps(platform)
    rows, why_none = _ran(results)
    unknown = [step for step in rows if step not in expected]
    suite = ET.Element('testsuite', name=suite_name)
    bad: list[str] = []
    for step in [*expected, *unknown]:
        row = rows.get(step)
        case = ET.SubElement(suite, 'testcase', classname=suite_name, name=step)
        case.set('time', str(row.get('seconds', 0) if row else 0))
        if step in unknown:
            said = 'a step the gate of this tree does not have'
        elif row is None:
            said = why_none or 'did not run'
        elif row.get('ok') is not True:
            said = str(row.get('error') or 'failed')
        else:
            continue
        bad.append(f'{step}: {said}')
        ET.SubElement(case, 'failure', message=said[:500]).text = said
    for name, value in (
        ('tests', len(suite)),
        ('failures', len(bad)),
        ('errors', 0),
        ('skipped', 0),
    ):
        suite.set(name, str(value))
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(out, encoding='utf-8', xml_declaration=True)
    return bad
