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
        self.pytorch_models: dict[str, Any] = {}
        self._triton_async_client: grpcclient_aio.InferenceServerClient | None = None


# Global app state - initialized in lifespan
app_state = AppState()


# =============================================================================
# Triton Client Factory
# =============================================================================
class TritonClientFactory:
    """
    Factory for creating Triton inference clients.

    Provides both sync and async clients with connection pooling.
    """

    @staticmethod
    def get_sync_client() -> grpcclient.InferenceServerClient:
        """Get sync Triton gRPC client with connection pooling."""
        return ModelClientManager.get_sync_client(frame_engine_url())

    @staticmethod
    async def get_async_client() -> grpcclient_aio.InferenceServerClient:
        """Get async Triton gRPC client (lazy initialization)."""
        if app_state._triton_async_client is None:
            logger.info(f'Initializing async engine client ({frame_engine_url()})...')
            app_state._triton_async_client = await ModelClientManager.get_async_client(
                frame_engine_url()
            )
            logger.info('Async Triton client ready (batching enabled)')
        return app_state._triton_async_client

    @staticmethod
    async def close_all() -> None:
        """Close all Triton connections."""
        await ModelClientManager.close_all()
        app_state._triton_async_client = None
        logger.info('All Triton connections closed')


# =============================================================================
# FastAPI Dependencies (use with Depends())
# =============================================================================
async def get_async_triton() -> grpcclient_aio.InferenceServerClient:
    """Dependency for async Triton client."""
    return await TritonClientFactory.get_async_client()


def get_pytorch_models() -> dict[str, Any]:
    """Dependency for PyTorch models."""
    return app_state.pytorch_models


# Type aliases for cleaner endpoint signatures
AsyncTritonDep = Annotated[Any, Depends(get_async_triton)]
PyTorchModelsDep = Annotated[dict[str, Any], Depends(get_pytorch_models)]
