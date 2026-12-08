"""Watermark evidence in a photo's read text (chapter 12): a stock-photo agency's name stamped over the picture.

A stock preview carries the agency's name as text laid over the image, and the whole-photo text reader
stores every line it reads. The evidence is a stored line that names one of the well-known stock agencies
below; nothing else counts (a sign, a caption or a screenshot's words are text too, so text area alone is
no evidence). A photo with this evidence is not printed: its copy on the page would carry another firm's
mark. There is no model and no picture: the pattern is matched against stored text by the database.
"""

from __future__ import annotations

import re
from typing import Final


STOCK_AGENCIES: Final = (
    'shutterstock',
    'getty images',
    'istock',
    'alamy',
    'depositphotos',
    'dreamstime',
    'adobe stock',
    'stock.adobe',
    '123rf',
    'bigstock',
    'pond5',
    'can stock photo',
)
"""Lower case. A space matches any run of spaces or none: the reader often splits or joins two words."""


def watermark_pattern() -> str:
    """The case-insensitive pattern (a POSIX ARE, also valid for ``re``) of every agency name."""
    parts = (r'\s*'.join(re.escape(word) for word in name.split()) for name in STOCK_AGENCIES)
    return '(' + '|'.join(parts) + ')'
