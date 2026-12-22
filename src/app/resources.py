"""Shared application resources (managed by the lifespan)."""

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from src.clients.model_pool import AsyncModelPool
from src.clients.video_engine import VideoEngineClient


class AppResources:
    """Container for shared application resources."""

    shared_executor: ThreadPoolExecutor | None = None
    async_model_pool: AsyncModelPool | None = None
    #: A pool on the frame engine's address (src/clients/frame_engine.py).
    frame_engine_pool: AsyncModelPool | None = None
    #: Channels to the video engines (OP_VIDEO_ENGINE_URLS), for the one bounded ``Status`` call of the Processing
    #: page; the analysis job opens its own client for its event loop.
    video_engine: VideoEngineClient | None = None
    project_registry_poll_task: asyncio.Task[None] | None = None
    ops_metrics_task: asyncio.Task[None] | None = None
    config_store_poll_task: asyncio.Task[None] | None = None
    event_bus_started: bool = False


def get_shared_executor() -> ThreadPoolExecutor:
    """
    Get the shared ThreadPoolExecutor for CPU-bound tasks.

    Use this for parallel preprocessing (JPEG decode, resize, etc.)
    instead of creating per-request executors.

    Returns:
        ThreadPoolExecutor: Shared executor instance

    Raises:
        RuntimeError: If called before lifespan initialization
    """
    if AppResources.shared_executor is None:
        raise RuntimeError('Shared executor not initialized. Call during lifespan.')
    return AppResources.shared_executor


def get_async_model_pool() -> AsyncModelPool:
    """
    Get the high-throughput async connection pool to the frame engine.

    Use this for batch ingestion and high-concurrency operations.
    Features:
    - 4 gRPC channels with round-robin selection
    - Semaphore-based backpressure (max 64 concurrent)
    - Statistics tracking

    Returns:
        AsyncModelPool: Shared pool instance

    Raises:
        RuntimeError: If called before lifespan initialization
    """
    if AppResources.async_model_pool is None:
        raise RuntimeError('AsyncModelPool not initialized. Call during lifespan.')
    return AppResources.async_model_pool


def get_frame_engine_pool() -> AsyncModelPool:
    """The pool on the frame engine (GPU decode of photo ingest)."""
    if AppResources.frame_engine_pool is None:
        raise RuntimeError('frame engine pool not initialized. Call during lifespan.')
    return AppResources.frame_engine_pool


def get_video_engine() -> VideoEngineClient | None:
    """The client of the video engines (``Status`` only: the Processing page asks whether they run a choice), or
    ``None`` while there is none: analysis is off or the engine settings are not valid."""
    return AppResources.video_engine


@contextmanager
def job_frame_engine_pool(pool: AsyncModelPool) -> Iterator[None]:
    """Make ``pool`` (opened by the job for its own event loop) the frame-engine pool of the derived-file
    readers for the body of the job. A Celery job has no lifespan, and a reader that finds no pool opens
    and closes one per call; a job that renders many files holds one for the whole run instead. A job
    process runs one job at a time (a library worker is ``-c 1 --max-tasks-per-child=1``)."""
    AppResources.frame_engine_pool = pool
    try:
        yield
    finally:
        AppResources.frame_engine_pool = None


@contextmanager
def job_model_pool(pool: AsyncModelPool | None) -> Iterator[None]:
    """Make ``pool`` (the job's own pool on the frame engine, opened for its event loop) the app's model pool
    for the body of the job, where the engine calls load and reload a plan's models (``OP_MODEL_ON_DEMAND``).
    ``None`` leaves things as they are: a job that needs no model loading holds no pool. A job process runs one
    job at a time (a library worker is ``-c 1 --max-tasks-per-child=1``)."""
    if pool is None:
        yield
        return
    previous = AppResources.async_model_pool
    AppResources.async_model_pool = pool
    try:
        yield
    finally:
        AppResources.async_model_pool = previous
