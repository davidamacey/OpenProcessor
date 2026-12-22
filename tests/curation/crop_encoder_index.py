"""The region worker's one question to the model repository, answered by a stub in place of
``ModelControlService`` in the runner."""

from __future__ import annotations


def crop_encoder_index(installed: bool = False) -> type:
    """A ``ModelControlService`` whose index lists the crop encoder only when ``installed``."""
    rows = [{'name': 'pe_crop_encoder', 'version': '1', 'state': 'READY', 'reason': ''}]

    class _Control:
        async def get_repository_index(self) -> list[dict[str, str]]:
            return rows if installed else []

    return _Control
