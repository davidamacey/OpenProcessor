"""
FastAPI dependency injection for shared resources.

Uses FastAPI's Depends() pattern for proper lifecycle management.
Resources are created once and reused across requests.
"""

import logging
from typing import Annotated, Any

import tritonclient.grpc as grpcclient
import tritonclient.grpc.aio as grpcclient_aio
from fastapi import Depends

from src.clients.model_client_manager import ModelClientManager
from src.config.frame_engine import frame_engine_url


logger = logging.getLogger(__name__)


# =============================================================================
# Application State (managed by lifespan context)
# =============================================================================
class AppState:
    """
    Application state container for shared resources.

    Resources are initialized in lifespan and accessed via dependencies.
    This avoids global state while providing singleton-like behavior.
    """

    def __init__(self) -> None:
        self._frame_engine_async_client: grpcclient_aio.InferenceServerClient | None = None


# Global app state - initialized in lifespan
app_state = AppState()


# =============================================================================
# Model client factory
# =============================================================================
class FrameEngineClientFactory:
    """
    Factory for creating model inference clients.

    Provides both sync and async clients with connection pooling.
    """

    @staticmethod
    def get_sync_client() -> grpcclient.InferenceServerClient:
        """Get sync frame engine gRPC client with connection pooling."""
        return ModelClientManager.get_sync_client(frame_engine_url())

    @staticmethod
    async def get_async_client() -> grpcclient_aio.InferenceServerClient:
        """Get async frame engine gRPC client (lazy initialization)."""
        if app_state._frame_engine_async_client is None:
            logger.info(f'Initializing async engine client ({frame_engine_url()})...')
            app_state._frame_engine_async_client = await ModelClientManager.get_async_client(
                frame_engine_url()
            )
            logger.info('Async model client ready (batching enabled)')
        return app_state._frame_engine_async_client

    @staticmethod
    async def close_all() -> None:
        """Close all the frame engine connections."""
        await ModelClientManager.close_all()
        app_state._frame_engine_async_client = None
        logger.info('All the frame engine connections closed')


# =============================================================================
# FastAPI Dependencies (use with Depends())
# =============================================================================
async def get_async_frame_engine() -> grpcclient_aio.InferenceServerClient:
    """Dependency for async model client."""
    return await FrameEngineClientFactory.get_async_client()


# Type aliases for cleaner endpoint signatures
AsyncFrameEngineDep = Annotated[Any, Depends(get_async_frame_engine)]
