"""The row ``calendar``: month grids, holidays, birthdays and each month's photo, for two years, two week starts, two countries."""

from __future__ import annotations

import calendar
from collections import defaultdict
from functools import lru_cache
from typing import Any

import holidays as holidays_lib

from scripts.bench._eval_api import paged, refuse
from scripts.bench._print_eval_kit import Kit, RowError, create, text_matches, verdict


YEARS = (2027, 2028)  # 2028 is a leap year
WEEK_STARTS = {'monday': calendar.MONDAY, 'sunday': calendar.SUNDAY}
COUNTRIES = ('US', 'DE')
EXPORTED = (
    'US',
    2027,
    'sunday',
)  # the one calendar of the library that is exported for the vision check
PLANTED_FIRST_NAMES = ('Anna', 'Boris', 'Chen', 'Dara', 'Emil')
WEEK_ROWS = 6
COLUMN_SLACK_MM = 0.5


def settings_patch(kit: Kit, body: dict[str, Any]) -> dict[str, Any]:
    """``PATCH {L}/settings`` against the current revision; the settings as served before the change.

    An empty ``body`` only reads (``GET {L}/settings``): the route refuses a patch that changes nothing.
    """
    before = dict(kit.api.get('/library/settings'))
    if not body:
        return before
    kit.api.patch('/library/settings', {**body, 'expected_revision': before['revision']})
    return before


def plant_birthdays(kit: Kit) -> list[tuple[str, int, int]]:
    """Name the five people with the most photos and give them the plan's birth dates; ``(first name, month, day)``."""
    people = sorted(paged(kit.api, '/library/people', 'people'), key=lambda p: -p['photo_count'])
    dates = kit.plan['birth_dates']
    if len(people) < len(dates):
        refuse(f'the library holds {len(people)} people, the five birth dates need {len(dates)}')
    kit.refuse_left_out_people({p['person_id'] for p in people[: len(dates)]})
    planted = []
    for person, (month, day, year), first in zip(people, dates, PLANTED_FIRST_NAMES, strict=False):
        card = kit.api.get(f'/library/people/{person["person_id"]}')
        name = card['name'] or f'{first} Kitperson'
        birth = {'month': month, 'day': day, 'year': year}
        if card['name'] != name or card.get('birth_date') != birth:
            kit.api.patch(
                f'/library/people/{person["person_id"]}',
                {'name': name, 'birth_date': birth, 'expected_revision': card['revision']},
            )
        planted.append((name.split()[0], month, day))
    return planted


def month_of(page_index: int, start_month: int) -> int:
    return (start_month - 1 + page_index) % 12 + 1


def month_pages(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in document['pages'] if p['role'] == 'month']


def cell_axes(page: dict[str, Any]) -> tuple[list[float], list[float]]:
    """The x of each column and the y of each row, from the day numbers' boxes."""
    days = [t for t in page['texts'] if t['role'] == 'day' and t['text'].strip().isdigit()]
    xs = sorted({round(t['box_mm'][0], 1) for t in days})
    ys = sorted({round(t['box_mm'][1], 1) for t in days})
    return xs, ys


def grid_of(page: dict[str, Any]) -> list[list[int]]:
    """The month's weeks as the page shows them (0 for an empty cell), padded to six rows."""
    xs, ys = cell_axes(page)
    grid = [[0] * 7 for _ in range(max(len(ys), WEEK_ROWS))]
    for text in page['texts']:
        if text['role'] == 'day' and text['text'].strip().isdigit():
            grid[ys.index(round(text['box_mm'][1], 1))][xs.index(round(text['box_mm'][0], 1))] = (
                int(text['text'])
            )
    return grid


def reference_grid(year: int, month: int, firstweekday: int) -> list[list[int]]:
    weeks = calendar.Calendar(firstweekday).monthdayscalendar(year, month)
    return [*weeks, *([[0] * 7] * (max(len(weeks), WEEK_ROWS) - len(weeks)))]


def day_in_cell(page: dict[str, Any], text: dict[str, Any]) -> int | None:
    """The day number of the cell the text's centre lies in, or ``None`` when it lies outside the grid."""
    xs, ys = cell_axes(page)
    grid = grid_of(page)
    cx = (text['box_mm'][0] + text['box_mm'][2]) / 2
    cy = (text['box_mm'][1] + text['box_mm'][3]) / 2
    cols = [i for i, x in enumerate(xs) if x - COLUMN_SLACK_MM <= cx]
    rows = [i for i, y in enumerate(ys) if y - COLUMN_SLACK_MM <= cy]
    if not cols or not rows:
        return None
    return grid[rows[-1]][cols[-1]] or None


def texts_by_day(page: dict[str, Any], role: str) -> dict[int, list[str]]:
    found: dict[int, list[str]] = defaultdict(list)
    for text in page['texts']:
        if text['role'] == role and text['text']:
            day = day_in_cell(page, text)
            if day is not None:
                found[day].append(text['text'])
    return found


@lru_cache(maxsize=32)
def listed_holidays(country: str, year: int) -> dict[tuple[int, int], list[str]]:
    """The holidays the pinned ``holidays`` package lists, English names, observed days left out (as the product asks)."""
    found = holidays_lib.country_holidays(country, years=year, observed=False, language='en_US')
    return {(d.month, d.day): found.get_list(d) for d in sorted(found)}


def birthday_cells(month: int, day: int, year: int) -> list[tuple[int, int]]:
    """The cells a planted birthday may be in: its own day, or 28 February or 1 March for 29 February in a common year."""
    if (month, day) == (2, 29) and not calendar.isleap(year):
        return [(2, 28), (3, 1)]
    return [(month, day)]


def birthday_on_page(
    name: str, month: int, day: int, year: int, marks: dict[tuple[int, int], dict[int, list[str]]]
) -> bool | None:
    """Whether the birthday is in an accepted cell of the calendar's pages; ``None`` when no accepted cell's month is in it."""
    cells = [(year, m, d) for m, d in birthday_cells(month, day, year) if (year, m) in marks]
    if not cells:
        return None
    return any(name in text for y, m, d in cells for text in marks[(y, m)].get(d, []))


def check_calendar(
    kit: Kit,
    document: dict[str, Any],
    *,
    year: int,
    start_month: int,
    firstweekday: int,
    country: str,
    planted: list[tuple[str, int, int]],
    birthdays: bool,
    available: set[int],
) -> dict[str, int]:
    """The counts of one calendar: months, grid differences, holidays (listed, missing), birthdays (expected, wrong), month photos."""
    counts = dict.fromkeys(
        (
            'months',
            'grid',
            'holidays',
            'holidays_missing',
            'birthdays',
            'birthdays_wrong',
            'photo_months',
            'photo_wrong',
        ),
        0,
    )
    marks: dict[tuple[int, int], dict[int, list[str]]] = {}
    for i, page in enumerate(month_pages(document)):
        month = month_of(i, start_month)
        page_year = year + (start_month - 1 + i) // 12
        counts['months'] += 1
        counts['grid'] += grid_of(page) != reference_grid(page_year, month, firstweekday)
        shown = texts_by_day(page, 'holiday')
        for (m, d), names in listed_holidays(country, page_year).items():
            if m != month:
                continue
            counts['holidays'] += 1
            counts['holidays_missing'] += not any(
                text_matches(s, n) for s in shown.get(d, []) for n in names
            )
        marks[(page_year, month)] = texts_by_day(page, 'birthday')
        if not birthdays:
            counts['birthdays_wrong'] += sum(len(v) for v in marks[(page_year, month)].values())
        slot = next((s for s in page['slots'] if s.get('image_id')), None)
        if month in available and slot is not None:
            counts['photo_months'] += 1
            counts['photo_wrong'] += int(kit.taken(slot['image_id'])[5:7]) != month
    for name, month, day in planted if birthdays else []:
        for page_year in sorted({y for y, _m in marks}):
            found = birthday_on_page(name, month, day, page_year, marks)
            if found is not None:
                counts['birthdays'] += 1
                counts['birthdays_wrong'] += not found
    return counts


def row_calendar(kit: Kit) -> list[dict[str, Any]]:
    """Calendars for two years, both week starts and a US and a German library; one is exported and recorded."""
    album_id, order = kit.album()
    available = {int(kit.taken(i)[5:7]) for i in order}
    planted = plant_birthdays(kit)
    original = settings_patch(kit, {})
    totals = dict.fromkeys(
        (
            'months',
            'grid',
            'holidays',
            'holidays_missing',
            'birthdays',
            'birthdays_wrong',
            'photo_months',
            'photo_wrong',
        ),
        0,
    )
    try:
        for country in COUNTRIES:
            settings_patch(kit, {'holiday_country': country})
            for year in YEARS:
                for week_start, firstweekday in WEEK_STARTS.items():
                    for birthdays in (True, False):
                        options = {
                            'year': year,
                            'start_month': 1,
                            'week_starts': week_start,
                            'holidays': True,
                            'birthdays': birthdays,
                        }
                        body = kit.body('calendar', {'album_id': album_id}, options)
                        try:
                            if birthdays and (country, year, week_start) == EXPORTED:
                                document, _output, _path = kit.make(
                                    'calendar', f'{country}-{year}-{week_start}', body
                                )
                            else:
                                document = create(kit.api, body)
                        except RowError as exc:
                            print(f'calendar {country} {year} {week_start}: {exc}')
                            totals['grid'] += 12
                            totals['months'] += 12
                            continue
                        counts = check_calendar(
                            kit, document, year=year, start_month=1, firstweekday=firstweekday, country=country,
                            planted=planted, birthdays=birthdays, available=available,
                        )  # fmt: skip
                        for key, value in counts.items():
                            totals[key] += value
    finally:
        settings_patch(kit, {'holiday_country': original.get('holiday_country')})
    return [
        verdict('calendar_grid', totals['grid'], totals['months']),
        verdict('calendar_holidays', totals['holidays_missing'], totals['holidays']),
        verdict('calendar_birthdays', totals['birthdays_wrong'], totals['birthdays'] + 1),
        verdict('calendar_month_photo', totals['photo_wrong'], totals['photo_months']),
    ]
