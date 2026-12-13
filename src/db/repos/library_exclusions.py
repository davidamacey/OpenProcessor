"""The statements of a library's exclusion rules: the reads, the counts, and the writes.

Every function takes a session inside the library's ``project_tx``. The statement texts are in
:mod:`src.db.queries.library_filter.exclusions`; the rules a service decides are in
:mod:`src.services.library.exclusions`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.exclusions import (
    ALBUM_KEY_SQL,
    AUDIT_SQL,
    DECIDED_PHOTOS_SQL,
    DELETE_ALL_RULES_SQL,
    DELETE_PERSON_RULES_SQL,
    DELETE_RULE_SQL,
    ENABLED_RULES_SQL,
    ENTITY_ID_SQL,
    ENTITY_NAMES_SQL,
    INSERT_RULE_SQL,
    RULE_COUNT_SQL,
    RULE_SQL,
    RULE_TALLIES_SQL,
    RULES_SQL,
    UPDATE_RULE_SQL,
)
from src.db.queries.totals import rows_in_budget


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_RULE = text(RULE_SQL)
_RULES = text(RULES_SQL)
_ENABLED_RULES = text(ENABLED_RULES_SQL)
_ENTITY_NAMES = text(ENTITY_NAMES_SQL)
_RULE_TALLIES = text(RULE_TALLIES_SQL)
_ALBUM_KEY = text(ALBUM_KEY_SQL)
_ENTITY_ID = text(ENTITY_ID_SQL)
_INSERT_RULE = text(INSERT_RULE_SQL)
_RULE_COUNT = text(RULE_COUNT_SQL)
_UPDATE_RULE = text(UPDATE_RULE_SQL)
_DECIDED_PHOTOS = text(DECIDED_PHOTOS_SQL)
_DELETE_RULE = text(DELETE_RULE_SQL)
_AUDIT = text(AUDIT_SQL)
_DELETE_ALL_RULES = text(DELETE_ALL_RULES_SQL)
_DELETE_PERSON_RULES = text(DELETE_PERSON_RULES_SQL)


def _statement(sql: str) -> Any:
    return text(sql)


async def _dicts(
    session: AsyncSession, statement: Any, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [dict(r) for r in (await session.execute(statement, params)).mappings()]


async def all_rules(session: AsyncSession, project: uuid.UUID) -> list[dict[str, Any]]:
    """Every rule of the library, oldest first."""
    return await _dicts(session, _RULES, {'project': project})


async def enabled_rules(session: AsyncSession, project: uuid.UUID) -> list[dict[str, Any]]:
    """Every enabled rule of the library."""
    return await _dicts(session, _ENABLED_RULES, {'project': project})


async def rules_named(
    session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID
) -> list[dict[str, Any]]:
    """The rule ``rule_id`` as a list of at most one row."""
    return await _dicts(session, _RULE, {'project': project, 'rule_id': rule_id})


async def album_names(session: AsyncSession, keys: Sequence[int]) -> list[Any]:
    """The name of each album of ``keys`` (rows of ``entity_key, name``)."""
    return list((await session.execute(_ENTITY_NAMES, {'keys': list(keys)})).all())


async def rule_tallies(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> list[Any]:
    """The reviewed and candidate counts of each rule of ``keys``."""
    return list((await session.execute(_RULE_TALLIES, {'project': project, 'keys': keys})).all())


async def rule_tally(session: AsyncSession, project: uuid.UUID, key: int) -> Any:
    """The reviewed and candidate counts of the one rule ``key`` (its row)."""
    return (await session.execute(_RULE_TALLIES, {'project': project, 'keys': [key]})).one()


async def rule_counts(
    session: AsyncSession, sql: str, params: Mapping[str, Any], budget_ms: int
) -> list[Any] | None:
    """The rows of the counting statement ``sql`` read inside ``budget_ms``, or ``None`` when it ran
    over."""
    return await rows_in_budget(session, _statement(sql), params, budget_ms)


async def album_key(session: AsyncSession, project: uuid.UUID, album_id: uuid.UUID) -> Any:
    """The key of the library's album ``album_id``, or ``None``."""
    found = await session.execute(_ALBUM_KEY, {'project': project, 'album_id': album_id})
    return found.scalar_one_or_none()


async def entity_id(session: AsyncSession, project: uuid.UUID, key: int) -> Any:
    """The public id of the entity ``key``, or ``None``."""
    found = await session.execute(_ENTITY_ID, {'project': project, 'key': key})
    return found.scalar_one_or_none()


async def insert_rule(session: AsyncSession, params: Mapping[str, Any]) -> Any:
    """Insert a rule from ``params`` (``INSERT_RULE_SQL``); its public id."""
    return (await session.execute(_INSERT_RULE, params)).scalar_one()


async def restore_rule(session: AsyncSession, params: Mapping[str, Any]) -> None:
    """Insert a rule from ``params`` (``INSERT_RULE_SQL``) with the id it had; the answer is not read."""
    await session.execute(_INSERT_RULE, params)


async def rule_count(session: AsyncSession, project: uuid.UUID) -> Any:
    """How many rules the library holds."""
    return (await session.execute(_RULE_COUNT, {'project': project})).scalar_one()


async def update_rule(session: AsyncSession, params: Mapping[str, Any]) -> Any:
    """Update a rule at the revision it was read at (``UPDATE_RULE_SQL``); ``None`` when the revision
    moved."""
    return (await session.execute(_UPDATE_RULE, params)).scalar_one_or_none()


async def decided_photos(session: AsyncSession, keys: Sequence[int]) -> list[int]:
    """The photos decided under the rules of ``keys``."""
    found = await session.execute(_DECIDED_PHOTOS, {'keys': list(keys)})
    return [int(k) for k in found.scalars()]


async def delete_rule(session: AsyncSession, project: uuid.UUID, rule_key: int) -> None:
    """Delete one rule."""
    await session.execute(_DELETE_RULE, {'project': project, 'rule_key': rule_key})


async def audit_rows(session: AsyncSession, rule_key: int, limit: int) -> list[Any]:
    """The newest ``limit`` sweep rows of a rule."""
    found = await session.execute(_AUDIT, {'rule_key': rule_key, 'limit': limit})
    return list(found.mappings().all())


async def delete_all_rules(session: AsyncSession, project: uuid.UUID) -> None:
    """Delete every rule of the library."""
    await session.execute(_DELETE_ALL_RULES, {'project': project})


async def delete_person_rules(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> None:
    """Delete the person rules naming the entity keys ``keys``."""
    await session.execute(_DELETE_PERSON_RULES, {'project': project, 'keys': list(keys)})


async def tests_row(session: AsyncSession, sql: str, params: Mapping[str, Any]) -> Any:
    """The one row of the tests statement ``sql`` (``tests_sql``)."""
    return (await session.execute(_statement(sql), params)).one()
