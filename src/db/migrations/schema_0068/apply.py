"""The step of revision 0068 (the revision file only calls it): make again the documents that hold plate lines.

The whole-photo OCR line that lies on a stored box (a box of any state, at least half of the line inside it) is no
longer part of ``photo_search.doc`` (:mod:`src.db.repos.search_copy`): plate text reaches the word search only
through the box reading, under its own weight, which the query leaves out while plate reading is off. A document
stored before this revision still holds such a line, so the typed plate found its photo with plate reading off.
This rebuilds exactly those documents with the current statement, as the owner role (which bypasses row security),
over the photos that have a line on a box; a document that would not change is not written, so the step is
idempotent and the installed-database catch-up may replay it.
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.repos.search_copy import rebuild_sql
from src.db.search_config import SEARCH_CONFIG


WHERE_LINE_ON_BOX: Final = (
    'WHERE EXISTS (SELECT 1 FROM text_lines tl WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL '
    'AND EXISTS (SELECT 1 FROM items li JOIN box_state b ON b.item_key = li.item_key '
    'WHERE li.photo_key = tl.photo_key AND greatest(0, least(tl.box_norm[3], b.bbox[3]) - '
    'greatest(tl.box_norm[1], b.bbox[1])) * greatest(0, least(tl.box_norm[4], b.bbox[4]) - '
    'greatest(tl.box_norm[2], b.bbox[2])) >= 0.5 * (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) AND (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) > 0))'
)
"""The scope of this revision's rebuild: the photos with a whole-photo line at least half inside a stored box
(ix_text_lines_photo_key, then the box lookup), written out as released."""


def upgrade_all() -> None:
    op.execute(rebuild_sql(SEARCH_CONFIG, scope=WHERE_LINE_ON_BOX))
