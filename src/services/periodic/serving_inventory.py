"""``op.periodic.serving_inventory``: what each model server of the deployment really serves.

Every minute the tick reads each server of the active ``serving_profile``, or the single default server
(the frame engine at ``OP_FRAME_ENGINE_URL``, named :data:`~src.clients.model_router.DEFAULT_SERVER`) when no
profile is active, as the router serves (docs/ARCHITECTURE.md, "Serving profile and the model router"). For
each it reads the engine's repository index (gRPC, :class:`~src.clients.engine_control.EngineControl`) for
the model states and the Prometheus metrics for the cards it names, and
writes ``serving_reports`` (one row per server, model and version; a model gone from the index is
deleted) and refreshes ``gpu_devices.seen_at`` for each card the metrics carry in a ``gpu_uuid``
label. Rows of a server the deployment no longer has (the default server once a profile is active,
or a server dropped from the profile) are deleted. A server that does not answer has all its rows marked ``unavailable``: the router sends
nothing to a server whose report lacks the model, so an unreachable one fails closed.

The profile names the gRPC and metrics addresses. The metrics read uses ``httpx`` and the
metrics text is parsed with ``prometheus_client.parser``
(https://prometheus.github.io/client_python/parser/).
"""

from __future__ import annotations

from typing import Any

import httpx
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import text

from src.clients.engine_control import EngineControl, EngineControlError
from src.clients.model_router import DEFAULT_SERVER
from src.config.env import env_int
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger
from src.db.session import async_session_factory, deployment_tx
from src.services.config_store.research_kinds import active_serving_profile


logger = get_logger(__name__)

TIMEOUT_S = 5.0
_STATES = {'READY': 'ready', 'LOADING': 'loading', 'UNLOADING': 'unloading'}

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


def _host(address: str) -> str:
    return address.rsplit(':', 1)[0]


def gpu_uuids(metrics_text: str) -> set[str]:
    """The ``gpu_uuid`` label values of every sample in a Prometheus text exposition."""
    return {
        sample.labels['gpu_uuid']
        for family in text_string_to_metric_families(metrics_text)
        for sample in family.samples
        if 'gpu_uuid' in sample.labels
    }


def _metrics_port() -> int:
    return env_int('OP_FRAME_ENGINE_METRICS_PORT', 8002, minimum=1, maximum=65535)


def servers_of(
    active: tuple[Any, int] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The servers to read and the instances per model: the active profile's, or the default server."""
    if active is None:
        url = frame_engine_url()
        return [
            {
                'name': DEFAULT_SERVER,
                'grpc_url': url,
                'metrics_url': f'{_host(url)}:{_metrics_port()}',
            }
        ], {}
    body = active[0].body
    return list(body['servers']), dict(body.get('instances', {}))


async def _read_server(
    client: httpx.AsyncClient, server: dict[str, Any]
) -> tuple[list[dict[str, Any]], set[str]]:
    index: list[dict[str, Any]] = list(await EngineControl(server['grpc_url']).index())
    metrics = await client.get(f'http://{server["metrics_url"]}/metrics')
    metrics.raise_for_status()
    return index, gpu_uuids(metrics.text)


async def tick(*, client: httpx.AsyncClient | None = None) -> dict[str, int]:
    """Refresh every server of the deployment; ``{'servers': n, 'unreachable': m}``."""
    servers, instances = servers_of(await active_serving_profile())
    async with async_session_factory()() as session, deployment_tx(session, 'serving'):
        await session.execute(_DELETE_OTHER_SERVERS, {'servers': [s['name'] for s in servers]})
    owned = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT_S)
    unreachable = 0
    try:
        for server in servers:
            name = server['name']
            try:
                index, uuids = await _read_server(http, server)
            except (httpx.HTTPError, ValueError, EngineControlError) as exc:
                unreachable += 1
                logger.warning('serving_inventory_unreachable', server=name, error=str(exc))
                async with async_session_factory()() as session, deployment_tx(session, 'serving'):
                    await session.execute(_UNAVAILABLE, {'server': name})
                continue
            rows = [
                {
                    'server': name,
                    'model': entry['name'],
                    'version': int(entry['version']),
                    'state': _STATES.get(entry.get('state', ''), 'unavailable'),
                    'instances': instances.get(entry['name']),
                }
                for entry in index
                if entry.get('version')  # no version: a config with no weights is not serving
            ]
            async with async_session_factory()() as session, deployment_tx(session, 'serving'):
                if rows:
                    await session.execute(_UPSERT, rows)
                await session.execute(
                    _DELETE_GONE,
                    {'server': name, 'present': [f'{r["model"]}/{r["version"]}' for r in rows]},
                )
                if uuids:
                    await session.execute(_SEEN, {'uuids': sorted(uuids)})
    finally:
        if owned:
            await http.aclose()
    return {'servers': len(servers), 'unreachable': unreachable}
