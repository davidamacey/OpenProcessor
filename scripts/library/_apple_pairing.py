"""Reading an iCloud Photos data copy: the ``Photo Details`` CSV, its creation date and flags, and which row is
which file (research note RN11, docs/research/import_apple_photos.md).

Pure and strict. Apple publishes no layout for the copy; every name here is one the note labels with its source
(tool authors' reports). Anything the note has not seen is reported by the caller and never guessed: a date that
is not ``GMT``, a flag that is not ``yes`` or ``no``, a column that is not one of the eight.

A row pairs only with a file of its own part (the same ``imgName`` repeats across parts and means another photo
there). Inside one part, two rows with one name that disagree, or two files with one name, pair with nothing:
Apple's ``fileChecksum`` is its own, so nothing here can tell which is which.
"""

from __future__ import annotations

import csv
import datetime as dt
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

NAME_COLUMN: Final = 'imgName'
DETAIL_COLUMNS: Final = (
    'imgName',
    'fileChecksum',
    'favorite',
    'hidden',
    'deleted',
    'originalCreationDate',
    'viewCount',
    'importDate',
)
REQUIRED_COLUMNS: Final = (NAME_COLUMN, 'hidden', 'deleted')
"""Without these a row cannot be told from a hidden or deleted photo, so the part is not read."""
YES, NO = 'yes', 'no'
_MONTHS: Final = (
    'January',
    'February',
    'March',
    'April',
    'May',
    'June',
    'July',
    'August',
    'September',
    'October',
    'November',
    'December',
)
_WEEKDAYS: Final = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
_DATE: Final = re.compile(
    r'^(?P<weekday>[A-Za-z]+) (?P<month>[A-Za-z]+) (?P<day>\d{1,2}),(?P<year>\d{4}) '
    r'(?P<hour>\d{1,2}):(?P<minute>\d{2}) (?P<half>AM|PM) GMT$'
)


def parse_creation(text: str) -> str | None:
    """``Thursday August 29,2013 7:08 AM GMT`` as ``2013-08-29T07:08:00Z``; ``None`` for any other form.

    English names, a ``GMT`` zone and a weekday that matches the date: the one form the note has seen. A
    wrong guess would put photos in the wrong year without a word, so nothing else is tried."""
    found = _DATE.match(text.strip())
    if found is None or found['month'] not in _MONTHS:
        return None
    hour = int(found['hour'])
    if not 1 <= hour <= 12:
        return None
    hour = hour % 12 + (12 if found['half'] == 'PM' else 0)
    try:
        moment = dt.datetime(
            int(found['year']),
            _MONTHS.index(found['month']) + 1,
            int(found['day']),
            hour,
            int(found['minute']),
            tzinfo=dt.UTC,
        )
    except ValueError:
        return None
    if _WEEKDAYS[moment.weekday()] != found['weekday']:
        return None
    return moment.strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_flag(text: str) -> bool | None:
    """``yes`` is true and ``no`` is false; any other spelling is ``None`` (the note has seen no other)."""
    value = text.strip().lower()
    if value == YES:
        return True
    return False if value == NO else None


@dataclass(frozen=True)
class DetailRow:
    """One photo's row: ``None`` is "not stated" (a flag spelled another way, a date not read)."""

    name: str
    favourite: bool | None
    hidden: bool | None
    deleted: bool | None
    taken_utc: str | None
    problems: tuple[str, ...] = ()

    def claim(self) -> tuple[object, ...]:
        return (self.favourite, self.hidden, self.deleted, self.taken_utc)


@dataclass
class Details:
    """What one details file says, and what in it was not understood."""

    rows: list[DetailRow] = field(default_factory=list)
    unknown_columns: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _row(raw: dict[str, str], columns: Collection[str], *, extra_values: bool) -> DetailRow | None:
    name = raw.get(NAME_COLUMN, '').strip()
    if not name:
        return None
    problems: list[str] = []
    if extra_values:
        problems.append(f'{name}: the row has more values than the header has columns')

    def text(column: str) -> str | None:
        return raw[column].strip() if column in columns else None

    flags: dict[str, bool | None] = {}
    for column in ('favorite', 'hidden', 'deleted'):
        value = text(column)
        flags[column] = None if value is None else parse_flag(value)
        if value is not None and flags[column] is None:
            problems.append(f'{name}: {column} is {value!r}, not yes or no')
    taken = None
    when = text('originalCreationDate')
    if when is not None:
        taken = parse_creation(when)
        if taken is None:
            problems.append(f'{name}: originalCreationDate {when!r} is not a GMT date')
    return DetailRow(
        name, flags['favorite'], flags['hidden'], flags['deleted'], taken, tuple(problems)
    )


def read_details(path: Path) -> Details:
    """Read one ``Photo Details`` CSV by column name. A file with no ``imgName``, ``hidden`` or ``deleted``
    column yields no rows (``missing_columns`` says which)."""
    details = Details()
    try:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            header = [c.strip() for c in reader.fieldnames or []]
            details.unknown_columns = [c for c in header if c not in DETAIL_COLUMNS]
            details.missing_columns = [c for c in REQUIRED_COLUMNS if c not in header]
            if details.missing_columns:
                return details
            for raw in reader:
                clean = {k.strip(): v or '' for k, v in raw.items() if isinstance(k, str)}
                row = _row(clean, header, extra_values=None in raw)
                if row is None:
                    details.problems.append(f'a row with no {NAME_COLUMN}')
                    continue
                details.rows.append(row)
                details.problems.extend(row.problems)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        details.missing_columns = list(REQUIRED_COLUMNS)
        details.problems.append(f'not readable: {exc}')
    return details


def read_album_members(path: Path) -> tuple[list[str] | None, list[str]]:
    """The photo names an album CSV lists and its header. ``None`` for the names when the header has no
    ``imgName`` column: the note says the layout of album files is not published, so only that column is read."""
    try:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            header = [c.strip() for c in reader.fieldnames or []]
            if NAME_COLUMN not in header:
                return None, header
            names = [(r.get(NAME_COLUMN) or '').strip() for r in reader]
    except (OSError, UnicodeDecodeError, csv.Error):
        return None, []
    return [n for n in names if n], header


@dataclass
class Pairing:
    """Rows paired to the files of one part, and what did not meet."""

    paired: dict[str, DetailRow] = field(default_factory=dict)
    ambiguous: dict[str, str] = field(default_factory=dict)
    rows_without_file: list[str] = field(default_factory=list)
    files_without_row: list[str] = field(default_factory=list)


def pair_part(rows: Sequence[DetailRow], files: Sequence[str]) -> Pairing:
    """Pair the rows of one part with the file names of the same part (never across parts)."""
    found = Pairing()
    by_name: dict[str, list[DetailRow]] = {}
    for row in rows:
        by_name.setdefault(row.name, []).append(row)
    counts: dict[str, int] = {}
    for name in files:
        counts[name] = counts.get(name, 0) + 1
    for name in sorted(counts):
        candidates = by_name.get(name, [])
        if counts[name] > 1:
            found.ambiguous[name] = f'{counts[name]} files with this name in the part'
        elif not candidates:
            found.files_without_row.append(name)
        elif len({r.claim() for r in candidates}) > 1:
            found.ambiguous[name] = f'{len(candidates)} rows with this name disagree'
        else:
            found.paired[name] = candidates[0]
    found.rows_without_file = sorted(set(by_name) - set(counts))
    return found
