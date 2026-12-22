"""Shared fixtures for the ingest-profile tests: a fake Triton pool and profile bodies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import pytest


FUSED = ['output0']


class Pool:
    def __init__(self) -> None:
        self.ready: dict[str, bool] = {}
        self.outputs: dict[str, list[str]] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.default_ready = True
        #: Why a model of ``ready`` = ``False`` is not loaded: ``unloaded`` (it loads on its next use), else the
        #: engine's reason for a load that failed.
        self.reasons: dict[str, str] = {}
        self.metadata_reads: list[str] = []

    async def probe_model_ready(
        self, name: str, *, channel: int = 0, timeout: float | None = None
    ) -> bool:
        return self.ready.get(name, self.default_ready)

    async def get_model_output_names(self, name: str) -> list[str]:
        self.metadata_reads.append(name)
        return self.outputs.get(name, FUSED)

    async def get_model_output_shape(self, name: str, _output: str) -> tuple[int, ...]:
        return self.shapes.get(name, (-1, 300, 6))

    async def repository_index(self) -> list[dict[str, str]]:
        """The engine's index of the models a test set ``ready`` for."""
        return [
            {
                'name': name,
                'version': '1',
                'state': 'READY' if ready else 'UNAVAILABLE',
                'reason': '' if ready else self.reasons.get(name, 'failed to load: bad plan'),
            }
            for name, ready in self.ready.items()
        ]

    async def model_config(self, name: str) -> dict[str, Any]:
        """The engine's answer for the model's ``config.pbtxt``, loaded or not (no batch axis in ``dims``)."""
        dims = [str(d) for d in self.shapes.get(name, (-1, 300, 6))[1:]]
        outputs = self.outputs.get(name, FUSED)
        return {'name': name, 'output': [{'name': o, 'dims': dims} for o in outputs]}

    def serve_control(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Answer the repository calls of ``ModelControlService`` from this pool."""
        from src.services.models.model_control import ModelControlService

        async def index(_self: object) -> list[dict[str, str]]:
            return await self.repository_index()

        async def config(_self: object, name: str) -> dict[str, Any]:
            return await self.model_config(name)

        monkeypatch.setattr(ModelControlService, 'get_repository_index', index)
        monkeypatch.setattr(ModelControlService, 'get_model_config', config)


def body(
    model: str = 'birds',
    primary: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """A stored body with one detector; a longer list is written out as ``detectors``."""
    return {'detectors': [{'model': model, **(primary or {})}], **extra}
