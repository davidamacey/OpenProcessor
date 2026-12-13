"""The writes of ``op.periodic.serving_inventory``: ``serving_reports`` rows and ``gpu_devices.seen_at``.

Functions take the caller's session inside a deployment transaction and never commit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# upsert kept as written: seen_at moves on every write, which the unchanged-row guard would skip
_UPSERT = text(
    'INSERT INTO serving_reports (server, model, version, state, instances, seen_at) '
    'VALUES (:server, :model, :version, :state, :instances, now()) '
    'ON CONFLICT (server, model, version) DO UPDATE SET state = excluded.state, '
    'instances = excluded.instances, seen_at = now()'
)
_DELETE_GONE = text(
    "DELETE FROM serving_reports WHERE server = :server AND NOT (model || '/' || version) "
    '= ANY(:present)'
)
_DELETE_OTHER_SERVERS = text('DELETE FROM serving_reports WHERE NOT server = ANY(:servers)')
_UNAVAILABLE = text(
    "UPDATE serving_reports SET state = 'unavailable', seen_at = now() WHERE server = :server"
)
_SEEN = text('UPDATE gpu_devices SET seen_at = now() WHERE gpu_uuid = ANY(:uuids)')


async def delete_other_servers(session: AsyncSession, servers: Sequence[str]) -> None:
    await session.execute(_DELETE_OTHER_SERVERS, {'servers': list(servers)})


async def mark_unavailable(session: AsyncSession, server: str) -> None:
    await session.execute(_UNAVAILABLE, {'server': server})


async def write_server(
    session: AsyncSession, server: str, rows: list[dict[str, Any]], uuids: Sequence[str]
) -> None:
    """Upsert the server's rows, delete the models gone from its index, mark the cards it names seen."""
    if rows:
        await session.execute(_UPSERT, rows)
    await session.execute(
        _DELETE_GONE,
        {'server': server, 'present': [f'{r["model"]}/{r["version"]}' for r in rows]},
    )
    if uuids:
        await session.execute(_SEEN, {'uuids': list(uuids)})
