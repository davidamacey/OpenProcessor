"""Which makers write the QuickTime integer dates as UTC (the per-make rule of ``capture@2``).

QuickTime integer date tags "should be stored as UTC" but many cameras store local time
(https://exiftool.org/TagNames/QuickTime.html, the ``QuickTimeUTC`` note), and the file does not
say which. A video date that carries no offset of its own (``Keys:CreationDate`` does on phones)
and has no GPS clock in the same read is read by this table: a make that writes UTC gives the
instant (``offset_source`` ``make_table``), any other make or none gives floating local time.

The table is data. ``scripts/codegen/capture_cases.py`` writes it to
``contracts/json/quicktime_time_rules.json``, the Rust reader embeds that file, and each row's
``fixture`` (a tag set) becomes a generated case both readers must agree on. A make not in the
table is never guessed: a row is added with a fixture when a file shows what the maker does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final


@dataclass(frozen=True)
class QuickTimeRule:
    """One maker: ``make`` is lower case, as the make tag is compared."""

    make: str
    writes_utc: bool
    fixture: dict[str, Any]


def _fixture(make: str) -> dict[str, Any]:
    return {'QuickTime:CreateDate': '2024:03:05 13:22:11', 'Keys:Make': make}


RULES: Final[tuple[QuickTimeRule, ...]] = (
    QuickTimeRule('apple', True, _fixture('Apple')),
    QuickTimeRule('samsung', True, _fixture('samsung')),
    QuickTimeRule('google', True, _fixture('Google')),
    QuickTimeRule('gopro', False, _fixture('GoPro')),
)
_BY_MAKE: Final = {rule.make: rule for rule in RULES}


def rule_for(make: str | None) -> QuickTimeRule | None:
    """The row for ``make`` (ignoring case and padding), or ``None`` for a make not in the table."""
    return None if make is None else _BY_MAKE.get(make.strip().lower())


def rules_document() -> dict[str, Any]:
    """The table as ``contracts/json/quicktime_time_rules.json`` holds it (fixtures stay here)."""
    return {
        'source': 'src/domain/quicktime_time_rules.py',
        'rules': [{'make': r.make, 'writes_utc': r.writes_utc} for r in RULES],
    }
