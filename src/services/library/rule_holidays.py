"""Working the ``holiday`` conditions of a rule out for the library's country when the rule is saved.

A person (or a screen) gives holiday names (``["Christmas Day"]``); the stored value is each name with the days it
falls on (``Christmas Day|1225``, ``domain/holidays.holiday_token``), worked out by the same function the yearly
exclusion rule uses (``exclusion_holiday.holiday_subject``), so the condition the query compiles needs no country and no
database. A value that already holds its days (a rule read back and saved again) is kept as it is. A name the place has
no holiday of, or a library with no holiday country, refuses the save (``422``, from ``holiday_subject``). Changing the
library's holiday country later does not change a rule already saved: save it again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.holidays import DAYS_SEPARATOR, holiday_token, parse_holiday_token
from src.services.library.exclusion_holiday import holiday_subject


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

FIELD = 'holiday'


def _is_worked_out(value: str) -> bool:
    if DAYS_SEPARATOR not in value:
        return False
    try:
        parse_holiday_token(value)
    except ValueError:
        return False
    return True


def _names(rule: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    for item in rule['rules']:
        if 'group' in item:
            found |= _names(item['group'])
        elif item['field'] == FIELD and isinstance(item['value'], list):
            found |= {v for v in item['value'] if isinstance(v, str) and not _is_worked_out(v)}
    return found


def _rewritten(rule: Mapping[str, Any], tokens: Mapping[str, str]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for item in rule['rules']:
        if 'group' in item:
            items.append({'group': _rewritten(item['group'], tokens)})
        elif item['field'] == FIELD and isinstance(item['value'], list):
            items.append({**item, 'value': [tokens.get(v, v) for v in item['value']]})
        else:
            items.append(dict(item))
    return {**rule, 'rules': items}


async def work_out(
    session: AsyncSession, project: uuid.UUID, rule: Mapping[str, Any]
) -> dict[str, Any]:
    """``rule`` (a valid ``library_rule/1``) with every holiday name replaced by its name and days (inside
    ``project_tx``); a rule with no holiday condition is returned as it is.

    Raises:
        RequestRejectedError: ``422`` when the library cannot name a holiday of the rule.
    """
    names = _names(rule)
    tokens: dict[str, str] = {}
    for name in sorted(names):
        subject = await holiday_subject(session, project, name)
        tokens[name] = holiday_token(subject['holiday'], subject['days'])
    return _rewritten(rule, tokens) if tokens else dict(rule)
