"""``python -m src.services.settings_import PATH [--strict]``: import the moved values of an ``.env``-style file.

The installer runs it inside ``db-migrate`` after the migrations (``-v <file>:/run/op-import/settings.env:ro``), and a
checkout runs it on its own ``.env``. Names only are printed, never a value. Exit codes: ``0`` done (also when
nothing was to import), ``2`` a value was refused or, with ``--strict``, a name has no handler: nothing was written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy.orm import Session

from src.db.engine import get_sync_engine
from src.db.session import sync_deployment_tx
from src.services.projects.script_binding import bind_script_actor
from src.services.settings_import.importer import ImportRefusedError, Report, import_values


def _read(path: Path) -> dict[str, str]:
    """The assignments of the file; a line with no value is dropped (python-dotenv: ``.env`` syntax)."""
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def run(path: Path, *, strict: bool) -> int:
    values = _read(path)
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'settings import'):
        try:
            report = import_values(session, values)
            if strict and report.unhandled:
                raise ImportRefusedError(
                    [(tuple(report.unhandled), 'no handler: nothing imported')]
                )
        except ImportRefusedError as exc:
            session.rollback()
            for names, why in exc.problems:
                print(f'refused: {", ".join(names)}: {why}', file=sys.stderr)
            return 2
    _print(report)
    return 0


def _print(report: Report) -> None:
    for label, names in (
        ('imported', report.imported),
        ('kept (the app already has a value)', report.kept),
        ('skipped (not a moved setting)', report.unhandled),
        ('skipped (no region profile in the environment to hold it)', report.no_profile),
    ):
        if names:
            print(f'{label}: {", ".join(names)}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m src.services.settings_import', description=__doc__
    )
    parser.add_argument('path', type=Path, help='an .env-style file with the moved values')
    parser.add_argument('--strict', action='store_true', help='refuse a name with no handler')
    args = parser.parse_args(argv)
    bind_script_actor('settings import')
    return run(args.path, strict=args.strict)


if __name__ == '__main__':
    raise SystemExit(main())
