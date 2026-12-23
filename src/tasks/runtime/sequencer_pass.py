"""Ask for a pass of the home GPU sequencer now, not at its next tick.

The sequencer (``src/services/periodic/home_sequencer.py``) runs every 15 s. A job that lets go of the card, and a pass
that stopped at its time budget with models still to load, would otherwise leave the card idle until the next tick
while people wait for the models. The tick stays the guarantee: a message the broker does not take costs only the wait
for it. It is sent through the app of the worker that runs the job, so the GPU images need no producer of their own.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Final

import redis
from celery import current_app
from kombu.exceptions import KombuError

from src.config.footprint import sequencer_enabled


logger = logging.getLogger(__name__)

TASK: Final = 'op.periodic.model_idle_unload'
EXPIRES_S: Final = 15
"""A message no worker took by then is dropped: the scheduled tick has come."""


async def ask_for_pass() -> None:
    """Send the sequencer's task once; nothing without the home sequencer. A broker that is away is logged."""
    if not sequencer_enabled():
        return
    try:
        await asyncio.to_thread(current_app.send_task, TASK, expires=EXPIRES_S)
    except (KombuError, redis.RedisError, OSError) as exc:
        logger.warning('sequencer_pass_not_asked error=%s', exc)
