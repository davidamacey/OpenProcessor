#!/usr/bin/env python3
"""The settings of an upgrade: which rule carries each 0.7.0 name, and whether an upgraded install ends with the
same keys as a fresh one.

Two jobs:

* ``--table`` prints the settings table of ``docs/releases/upgrade_0.7.0_to_0.8.0.md``: every name of the 0.7.0
  template (``tests/installer/fixtures/v070_env_keys.txt``), its class and where it goes, derived from the env
  catalog (``src/config/env_catalog.toml``) and the lists of ``scripts/lib/retired_env.sh``. The committed
  section must equal this output (``tests/installer/test_env_upgrade_universe.py``).
* ``--upgraded DIR --fresh DIR --allow FILE`` compares the setting **names** of two installs: ``.env`` and
  ``.install/managed.env`` of each, as one set per install (where a name sits is the installer's business).
  A value is never printed or kept. A name the installer writes for one install's footprint and layout (as
  ``.install/state.json`` records them) and not for the other's is expected of that install: the names come from
  the installer's own ``scripts/lib/footprint.sh`` and ``host_sizing.sh``. Every other difference must be explained
  by a row ``NAME<TAB>SIDE<TAB>REASON`` of the allow file, where ``SIDE`` (``upgraded`` or ``fresh``) is the
  install that has the name.

Exit codes: 0 ok, 1 a difference no row explains, 2 misuse or a file that cannot be read.
Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
V070_KEYS = REPO_ROOT / 'tests' / 'installer' / 'fixtures' / 'v070_env_keys.txt'
RETIRED_SH = REPO_ROOT / 'scripts' / 'lib' / 'retired_env.sh'
HOST_SIZING_SH = REPO_ROOT / 'scripts' / 'lib' / 'host_sizing.sh'
_ROOMY_CARD_MIB = 999_999
"""Free memory of a card no footprint writes a shorter start list on (only the names are read)."""
_LISTS = (
    'RETIRED_RENAMED_ENV',
    'RETIRED_STRIPPED_ENV',
    'RETIRED_REMOVED_ENV',
    'RETIRED_FIXED_ENV',
    'RETIRED_MOVED_ENV',
    'RETIRED_MOVED_ENV_PREFIXES',
    'RETIRED_SECRET_ENV',
    'RETIRED_RESET_ENV',
)
NOT_A_SETTING: dict[str, str] = {
    'OP_E2E_GATE': 'a test harness variable that was in the 0.7.0 template by mistake'
}
"""Names of the 0.7.0 template that were never settings, with why."""
_KEY_RE = re.compile(r'^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)=')
_SIDES = ('upgraded', 'fresh')


class InputError(Exception):
    """A file this run needs is missing or breaks its shape."""


def _catalog_names() -> set[str]:
    spec = importlib.util.spec_from_file_location(
        'env_reference_for_keyset', REPO_ROOT / 'scripts' / 'codegen' / 'env_reference.py'
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    names: set[str] = module.load().names()
    return names


def retired_lists() -> dict[str, dict[str, str]]:
    """Every list of ``retired_env.sh`` as NAME -> what follows the ``|`` (empty for a bare name), read by
    sourcing the library, so the table and the upgrade use one definition."""
    body = '; '.join(f'printf "%s\\n" "#{name}" ${{{name}[@]+"${{{name}[@]}}"}}' for name in _LISTS)
    done = subprocess.run(  # nosec B603 B607  fixed argv: sources the repo's own retired_env.sh
        ['bash', '-c', 'source "$1"; ' + body, 'x', str(RETIRED_SH)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if done.returncode != 0:
        raise InputError(f'cannot read {RETIRED_SH}: {done.stderr.strip()}')
    out: dict[str, dict[str, str]] = {name: {} for name in _LISTS}
    current = ''
    for line in done.stdout.splitlines():
        if line.startswith('#'):
            current = line[1:]
        elif line:
            name, _, rest = line.partition('|')
            out[current][name] = rest
    return out


def classify(names: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Each name -> every ``(class, target)`` that claims it. A sound rule set claims each name exactly once."""
    lists = retired_lists()
    catalog = _catalog_names()
    reset = lists['RETIRED_RESET_ENV']
    renamed = lists['RETIRED_RENAMED_ENV']
    stripped = lists['RETIRED_STRIPPED_ENV']
    removed = lists['RETIRED_REMOVED_ENV']
    fixed = lists['RETIRED_FIXED_ENV']
    prefixes = lists['RETIRED_MOVED_ENV_PREFIXES']
    out: dict[str, list[tuple[str, str]]] = {}
    for name in names:
        rules: list[tuple[str, str]] = []
        if name in catalog:
            rules.append(('keep', 'unchanged'))
        if name in renamed:
            new = renamed[name]
            if new in reset:
                rules.append(
                    ('rename + reset', f'`{new}`; a value the installer computed is computed again')
                )
            else:
                rules.append(('rename', f'`{new}`'))
        if name in stripped:
            rules.append(('drop', 'the line is deleted'))
        elif name in removed:
            target = 'the upgrade stops and names what to do'
            if name in fixed:
                target = f'deleted when it is `{fixed[name]}`, else the upgrade stops'
            rules.append(('refuse', target))
        moved = lists['RETIRED_MOVED_ENV'].get(name)
        if moved is None and name not in renamed and name not in stripped:
            moved = next(
                (where for prefix, where in prefixes.items() if name.startswith(prefix)), None
            )
        if moved is not None:
            rules.append(('move into the app', moved))
        if name in lists['RETIRED_SECRET_ENV']:
            secret = lists['RETIRED_SECRET_ENV'][name].partition('|')[0]
            rules.append(('move into a secret file', f'`secrets/{secret}`'))
        if name in NOT_A_SETTING:
            rules.append(('not a setting', NOT_A_SETTING[name]))
        out[name] = rules
    return out


def v070_names() -> list[str]:
    try:
        return V070_KEYS.read_text(encoding='utf-8').split()
    except OSError as exc:
        raise InputError(f'cannot read {V070_KEYS}: {exc.strerror}') from exc


def table() -> str:
    """The markdown table of every 0.7.0 setting (the ledger's section)."""
    lines = ['| Setting | Class | Where it goes |', '|---|---|---|']
    for name, rules in classify(v070_names()).items():
        if len(rules) != 1:
            raise InputError(f'{name}: {len(rules)} upgrade rules, expected exactly one: {rules}')
        kind, target = rules[0]
        lines.append(f'| `{name}` | {kind} | {target} |')
    return '\n'.join(lines) + '\n'


def install_keys(root: Path) -> set[str]:
    """The names ``.env`` and ``.install/managed.env`` of an install assign. Values are dropped on the line."""
    env = root / '.env'
    if not env.is_file():
        raise InputError(f'{env} not found: not an install directory')
    keys: set[str] = set()
    for path in (env, root / '.install' / 'managed.env'):
        if not path.is_file():
            continue
        try:
            with path.open(encoding='utf-8', errors='replace') as handle:
                keys.update(m.group(1) for line in handle if (m := _KEY_RE.match(line)))
        except OSError as exc:
            raise InputError(f'cannot read {path}: {exc.strerror}') from exc
    return keys


def shape_names(root: Path) -> set[str] | None:
    """The names the installer writes for the footprint and layout the install records; ``None`` when it records
    none. Read by running the installer's own tables, so a name added there needs nothing here."""
    state = root / '.install' / 'state.json'
    if not state.is_file():
        return None
    try:
        recorded = json.loads(state.read_text(encoding='utf-8'))
        footprint, layout = recorded.get('footprint'), recorded.get('layout')
    except (OSError, ValueError, AttributeError) as exc:
        raise InputError(f'cannot read {state}: {exc}') from exc
    if not footprint or not layout:
        return None
    # `standard` takes its PostgreSQL memory from the host (host_sizing.sh), the smaller footprints from the table
    body = (
        'source "$1" && footprint_env_lines "$2" "$3" "$4" || exit 1; '
        'if [[ "$2" == standard ]]; then postgres_memory_for_host; fi'
    )
    done = subprocess.run(  # nosec B603 B607  fixed argv: sources the repo's own host_sizing.sh
        ['bash', '-c', body, 'x', str(HOST_SIZING_SH), footprint, str(_ROOMY_CARD_MIB), layout],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if done.returncode != 0:
        raise InputError(f'{state}: no settings for footprint {footprint!r} on layout {layout!r}')
    return {m.group(1) for line in done.stdout.splitlines() if (m := _KEY_RE.match(line))}


def allowed(path: Path) -> set[tuple[str, str]]:
    """The ``(name, side)`` rows of the allow file; a row needs a reason."""
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise InputError(f'cannot read {path}: {exc.strerror}') from exc
    rows: set[tuple[str, str]] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split('\t')]
        if len(parts) != 3 or parts[1] not in _SIDES or not parts[2]:
            raise InputError(f'{path}:{number}: a row is NAME<TAB>upgraded|fresh<TAB>REASON')
        rows.add((parts[0], parts[1]))
    return rows


def differences(upgraded: Path, fresh: Path, allow: Path) -> list[tuple[str, str]]:
    """The ``(name, side that has it)`` pairs neither the installs' shapes nor an allow row explains, sorted."""
    old, new = install_keys(upgraded), install_keys(fresh)
    found = {(n, 'upgraded') for n in old - new} | {(n, 'fresh') for n in new - old}
    shapes = shape_names(upgraded), shape_names(fresh)
    if shapes[0] is not None and shapes[1] is not None:
        found -= {(n, 'upgraded') for n in shapes[0] - shapes[1]}
        found -= {(n, 'fresh') for n in shapes[1] - shapes[0]}
    return sorted(found - allowed(allow))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--table', action='store_true', help='Print the settings table of the ledger.'
    )
    parser.add_argument('--upgraded', type=Path, help='Install directory the upgrade made.')
    parser.add_argument('--fresh', type=Path, help='Install directory of a fresh install.')
    parser.add_argument('--allow', type=Path, help='Allow file: NAME<TAB>SIDE<TAB>REASON.')
    args = parser.parse_args(argv)
    compare = (args.upgraded, args.fresh, args.allow)
    if args.table == any(compare) or (not args.table and not all(compare)):
        parser.error('pass --table, or --upgraded, --fresh and --allow together')
    try:
        if args.table:
            sys.stdout.write(table())
            return 0
        found = differences(args.upgraded, args.fresh, args.allow)
    except InputError as exc:
        sys.stderr.write(f'env_keyset_diff.py: {exc}\n')
        return 2
    for name, side in found:
        sys.stdout.write(f'{side} only: {name}\n')
    if found:
        sys.stderr.write(
            f'env_keyset_diff.py: {len(found)} name(s) no row of {args.allow} explains\n'
        )
        return 1
    sys.stdout.write('the two installs hold the same setting names (allowed differences aside)\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
