"""Defaults of a printed document by country: the first day of the week and the paper size.

Both come from the Unicode CLDR 49 file ``common/supplemental/supplementalData.xml`` (SHA-256
``745150ec1408d50e1a272b65654a5dd645f3e60f5cc2898b576f725b28538d1a``), its ``weekData`` element
``firstDay`` and its ``measurementData`` element ``paperSize``; chapter 12's note
``docs/research/print_pdf_stack.md`` (question 4) compared it with Babel and chose these two lists over a
new dependency. CLDR data is under the Unicode licence (https://www.unicode.org/copyright.html).

``firstDay`` is Sunday for 56 territories, Saturday for 14, Friday for MV and Monday for every other
(the file's world entry ``001``); GB's Sunday entry is an ``alt="variant"`` and is left out. ``paperSize``
is ``US-Letter`` for 14 territories and ``A4`` for every other.
"""

from __future__ import annotations

from typing import Final, Literal


Paper = Literal['a4', 'letter']

SUNDAY_FIRST: Final = frozenset(
    [
        'AG',
        'AS',
        'BD',
        'BR',
        'BS',
        'BT',
        'BW',
        'BZ',
        'CA',
        'CO',
        'DM',
        'DO',
        'ET',
        'GT',
        'GU',
        'HK',
        'HN',
        'ID',
        'IL',
        'IN',
        'IS',
        'JM',
        'JP',
        'KE',
        'KH',
        'KR',
        'LA',
        'MH',
        'MM',
        'MO',
        'MT',
        'MX',
        'MZ',
        'NI',
        'NP',
        'PA',
        'PE',
        'PH',
        'PK',
        'PR',
        'PT',
        'PY',
        'SA',
        'SG',
        'SV',
        'TH',
        'TT',
        'TW',
        'UM',
        'US',
        'VE',
        'VI',
        'WS',
        'YE',
        'ZA',
        'ZW',
    ]
)
SATURDAY_FIRST: Final = frozenset(
    ['AF', 'BH', 'DJ', 'DZ', 'EG', 'IQ', 'IR', 'JO', 'KW', 'LY', 'OM', 'QA', 'SD', 'SY']
)
FRIDAY_FIRST: Final = frozenset({'MV'})
LETTER_PAPER: Final = frozenset(
    ['BZ', 'CA', 'CL', 'CO', 'CR', 'GT', 'MX', 'NI', 'PA', 'PH', 'PR', 'SV', 'US', 'VE']
)

_MONDAY: Final = 0
_FRIDAY: Final = 4
_SATURDAY: Final = 5
_SUNDAY: Final = 6


def _territory(country: str | None) -> str | None:
    code = (country or '').strip().upper()
    return code or None


def first_weekday_of(country: str | None) -> int:
    """The first day of the week in ``country`` (two letters; ``None`` or an unknown code: the world
    default, Monday), numbered as Python's ``calendar`` module does: 0 Monday, 4 Friday, 5 Saturday,
    6 Sunday."""
    code = _territory(country)
    if code in SUNDAY_FIRST:
        return _SUNDAY
    if code in SATURDAY_FIRST:
        return _SATURDAY
    if code in FRIDAY_FIRST:
        return _FRIDAY
    return _MONDAY


def paper_size_of(country: str | None) -> Paper:
    """``'letter'`` for the 14 territories whose CLDR paper size is US-Letter, else ``'a4'``."""
    return 'letter' if _territory(country) in LETTER_PAPER else 'a4'
