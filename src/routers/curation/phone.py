"""Curation router sub-module: the phone app's server side (the change feed, devices, backup checks and
the phone's media).

Chapter 16's lanes append their routes here, each a thin adapter over one service function: ``POST
{L}/phone/sync/stream`` and the acks, ``GET {L}/phone/config`` and ``/connect``, the devices, ``POST
{L}/phone/backup/check`` and ``/verify``, and the phone's thumbnail, preview and original reads. The wire
models are in ``src/schemas/curation/phone.py``.

The feed (lane L-SF): the stream takes no ``DbSessionDep``. Its dependency opens the stream in one short
transaction and refuses there (404 ``device_not_found``, 422 ``sync_type_unknown``, 503 when the pool has
no connection), before the answer starts; the lines are then written from a generator, each page read in
its own transaction (``src/services/phone/feed.py``). FastAPI streams a generator route as
``application/jsonl`` (https://fastapi.tiangolo.com/tutorial/stream-json-lines/).

The principal (chapter 13's ``Principal.api_key_id``) is not on this line yet: the services take the
request's credential and refuse another credential's device; until chapter 13 joins, the routes pass
``None``. Annotations are not postponed here: FastAPI reads the body models and the stream's item type
at runtime.
"""

from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.routers.curation._common import router
from src.schemas.curation.phone import SyncAckRequest, SyncLine, SyncResetRequest, SyncStreamRequest
from src.services.library.scope import require_library
from src.services.phone import acks, feed


TAG = 'Phone'
LIBRARY = [Depends(require_library)]


async def _opened(body: SyncStreamRequest) -> feed.Opened:
    return await feed.open_stream(current_project_id(), body, None)


@router.post('/library/phone/sync/stream', tags=[TAG], dependencies=LIBRARY)
async def phone_sync_stream(
    opened: Annotated[feed.Opened, Depends(_opened)],
) -> AsyncIterable[SyncLine]:
    """What changed since the device's last ack, one `SyncLine` per line (`application/jsonl`): each
    requested kind in the order asked, then `sync.complete.v1` whose acks move every checkpoint to the
    horizon. A photo, album or member the phone may not see (hidden, trashed, locked, kept out by a hide
    rule, gone) is a delete line. The only line is `sync.reset.v1` when the app asks for it or its
    checkpoints can no longer be continued (ahead of a restored database, below the pruned floor, a kind
    no longer served): the app clears its store and asks again. 404 `device_not_found`, 422
    `sync_type_unknown`."""
    async for line in feed.lines(opened):
        yield line


@router.post('/library/phone/sync/ack', status_code=204, tags=[TAG], dependencies=LIBRARY)
async def phone_sync_ack(body: SyncAckRequest) -> Response:
    """Store the last ack of each kind the app has saved. A checkpoint only moves forward: an ack sent
    twice, or an older one, changes nothing. 404 `device_not_found`, 422 `sync_type_unknown`."""
    await acks.post_acks(current_project_id(), body, None)
    return Response(status_code=204)


@router.delete('/library/phone/sync/ack', status_code=204, tags=[TAG], dependencies=LIBRARY)
async def phone_sync_reset(body: SyncResetRequest) -> Response:
    """Drop the device's checkpoints of these kinds (the app's own reset): its next stream of them
    starts from the beginning. 404 `device_not_found`."""
    await acks.drop_acks(current_project_id(), body, None)
    return Response(status_code=204)


__all__ = ['TAG', 'phone_sync_ack', 'phone_sync_reset', 'phone_sync_stream', 'router']
