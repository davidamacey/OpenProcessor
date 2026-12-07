"""The rule that a whole-photo OCR line lies on a stored box (the plate boxes of a library, the marked regions
of a workspace), as SQL one place owns.

A line and a box are ``[x1, y1, x2, y2]`` in the photo's frame (``text_lines.box_norm``, ``box_state.bbox``;
SQL arrays count from 1). A line is on a box when the area it shares with that box is at least
:data:`LINE_OVERLAP` of its own area. Boxes of any state count: a rejected plate box still marks where the text
is. The readers are the scrub and the purge of sink S5 (:mod:`src.db.repos.identity_text_purge`), the text
route (:mod:`src.db.repos.library_photo_reads`) and the word-search copy (:mod:`src.db.repos.search_copy`),
which keeps such a line out of ``photo_search.doc``: one rule, so no reader can disagree about which lines are
plate text.
"""

from __future__ import annotations

from typing import Final


LINE_OVERLAP: Final = 0.5
"""The share of a whole-photo line that lies inside a box for the line to count as text on it."""


def line_on_box(share: str = ':share') -> str:
    """The predicate over the aliases ``tl`` (``text_lines``) and ``b`` (``box_state``); ``share`` is the SQL
    text of the share: a bind parameter, or the literal of :data:`LINE_OVERLAP` where nothing can be bound."""
    return (
        'greatest(0, least(tl.box_norm[3], b.bbox[3]) - greatest(tl.box_norm[1], b.bbox[1])) '
        '* greatest(0, least(tl.box_norm[4], b.bbox[4]) - greatest(tl.box_norm[2], b.bbox[2])) '
        f'>= {share} * (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) '
        'AND (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) > 0'
    )


LINE_ON_BOX: Final = line_on_box()
"""The predicate with the share as the bind parameter ``:share``, for the statements that bind it."""
