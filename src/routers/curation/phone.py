"""Curation router sub-module: the phone app's server side (the change feed, devices, backup checks and
the phone's media).

Chapter 16's lanes append their routes here, each a thin adapter over one service function: ``POST
{L}/phone/sync/stream`` and the acks, ``GET {L}/phone/config`` and ``/connect``, the devices, ``POST
{L}/phone/backup/check`` and ``/verify``, and the phone's thumbnail, preview and original reads. The wire
models are in ``src/schemas/curation/phone.py``.
"""

from __future__ import annotations

from src.routers.curation._common import router


TAG = 'Phone'

__all__ = ['TAG', 'router']
