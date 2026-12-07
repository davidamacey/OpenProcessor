"""The step of revision 0068 (the revision file only calls it): make again the documents that hold plate lines.

The whole-photo OCR line that lies on a stored box (:mod:`src.db.repos.line_on_box`, a box of any state) is no
longer part of ``photo_search.doc`` (:mod:`src.db.repos.search_copy`): plate text reaches the word search only
through the box reading, under its own weight, which the query leaves out while plate reading is off. A document
stored before this revision still holds such a line, so the typed plate found its photo with plate reading off.
This rebuilds exactly those documents with the current statement, as the owner role (which bypasses row security),
over the photos that have a line on a box; a document that would not change is not written, so the step is
idempotent and the installed-database catch-up may replay it.
"""

from __future__ import annotations

from alembic import op

from src.db.repos.search_copy import WHERE_LINE_ON_BOX, rebuild_sql
from src.db.search_config import SEARCH_CONFIG


def upgrade_all() -> None:
    op.execute(rebuild_sql(SEARCH_CONFIG, scope=WHERE_LINE_ON_BOX))
