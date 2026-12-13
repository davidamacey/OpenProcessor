"""The statements of ``src/db/sql/txt_search.sql``, the file that holds the functions of schema ``txt`` as the head has them.

A released revision runs ``schema_0011/txt_search_v070.sql`` (the file as v0.7.0 shipped it); this file is the head's
text, which the tests of the role list, the grants and the installed functions compare with the database.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.db.migrations.schema_0011 import txt_search


LIVE_SQL_FILE: Final = Path(__file__).resolve().parents[1] / 'src' / 'db' / 'sql' / 'txt_search.sql'


def live_statements(part: str) -> list[str]:
    """The statements of one part of the live file, in order, without their closing semicolon."""
    return txt_search.statements(part, LIVE_SQL_FILE.read_text())
