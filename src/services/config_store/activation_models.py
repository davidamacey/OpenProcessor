"""The models an ingest or region profile runs, and the refusal to activate one that names a model that is off."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.db.repos import server_settings as settings_repo
from src.services.models import residency
from src.services.models.model_unload_guard import profile_run_models
from src.services.server_settings import store


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile

#: The axes whose documents name models the engine serves.
MODEL_AXES: Final = frozenset({'ingest_profile', 'detection_profile'})


def decode_profile(name: str, body: dict[str, Any]) -> DetectionProfile | None:
    """The region profile of ``body``, or ``None`` when it does not decode (the validator reports that)."""
    from src.services.detection.profile_registry import region_profile_from_dict

    try:
        return region_profile_from_dict({**body, 'name': name}, source='validate')
    except (TypeError, ValueError, KeyError):
        return None


def models_of(axis: str, name: str, body: dict[str, Any]) -> list[str]:
    """The models the document runs, in a fixed order."""
    if axis == 'ingest_profile':
        detectors = [d for d in body.get('detectors') or [] if isinstance(d, dict)]
        return [m for d in detectors if isinstance(m := d.get('model'), str)]
    if axis == 'detection_profile':
        return sorted(profile_run_models([decode_profile(name, body)]))
    return []


async def refuse_models_off(
    session: AsyncSession, axis: str, name: str, body: dict[str, Any]
) -> None:
    """In the transaction that writes the activation: takes the lock a change of the models that are off takes,
    then reads what is stored.

    Raises:
        RequestRejectedError: 409 ``model_disabled``, naming the model.
    """
    if axis not in MODEL_AXES:
        return
    await settings_repo.lock_model_choice(session, shared=True)
    off = (await store.read_committed(session)).models.turned_off
    residency.refuse_off(models_of(axis, name, body), off)


__all__ = ['decode_profile', 'models_of', 'refuse_models_off']
