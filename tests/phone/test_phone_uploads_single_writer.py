"""``phone_uploads`` is written in one place: ``src/db/repos/phone_uploads.py`` (plan
``docs/design/phone_async_ingest_plan.md`` section 12, "SQL only in the repository layer"). The one other statement
is the erasure's delete of a refused upload's row, in ``src/db/repos/erasure.py``, and the migration that creates the
table. A scan fails on any other insert, update or delete of the table, so a second writer cannot grow back."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from _scan import sources, text


REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED_ROOTS = ('src', 'scripts', 'docker', 'export')
ALLOWED = (
    'src/db/repos/phone_uploads.py',
    'src/db/repos/erasure.py',
)
_WRITE = re.compile(r'\b(insert\s+into|update|delete\s+from)\s+"?phone_uploads"?\b', re.IGNORECASE)


def writes(source: str) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _WRITE.search(node.value)
    )


def test_only_the_repository_and_the_erasure_write_the_table() -> None:
    offenders = []
    for path in sources(*(REPO_ROOT / root for root in SCANNED_ROOTS)):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (
            rel in ALLOWED or 'phone_uploads' not in text(path).lower()
        ):  # the SQL is matched without case
            continue
        offenders += [f'{rel}:{line}' for line in writes(text(path))]
    assert offenders == [], offenders


def test_the_scan_sees_a_write() -> None:
    assert writes('q = "INSERT INTO phone_uploads (x) VALUES (1)"') == [1]
    assert writes('q = "UPDATE phone_uploads SET state = 1"') == [1]
    assert writes('q = "DELETE FROM phone_uploads"') == [1]
    assert writes('q = "SELECT 1 FROM phone_uploads"') == []
