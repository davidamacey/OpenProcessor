"""The body of the config kind ``export_template`` (document ``default``): what a library writes about its owner
into every file that leaves the app.

Four optional texts, each written as its XMP property when set and not at all when empty: the creator
(``dc:Creator``), the rights statement (``dc:Rights``), the credit line (``photoshop:Credit``) and the usage terms
(``xmpRights:UsageTerms``). The tags and the rules that decide where they are written are
:mod:`src.domain.sidecar_tags`; with the location choice ``strip`` none of them is written. ``extra='forbid'``: a
misspelt key is a 422, never ignored.
"""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_TEMPLATE_CHARS: Final = 300
"""The longest text of the template: a line of a credit or a rights statement, not a license."""


def _text(help_text: str) -> Any:
    return Field(default=None, max_length=MAX_TEMPLATE_CHARS, description=help_text)


class ExportTemplateBody(BaseModel):
    model_config = ConfigDict(extra='forbid')

    creator: str | None = _text('The photographer or author (`dc:Creator`). Empty writes nothing.')
    rights: str | None = _text('The copyright line (`dc:Rights`), for example "(c) 2026 Name".')
    credit: str | None = _text('The credit line (`photoshop:Credit`).')
    usage_terms: str | None = _text('How the picture may be used (`xmpRights:UsageTerms`).')

    @field_validator('creator', 'rights', 'credit', 'usage_terms')
    @classmethod
    def _one_clean_line(cls, value: str | None) -> str | None:
        """A single line with no control character, or nothing: the text is a tag value of every export."""
        if value is None:
            return None
        text = value.strip()
        if any(ord(c) < 32 or ord(c) == 127 for c in text):
            msg = 'must be one line of plain text'
            raise ValueError(msg)
        return text or None
