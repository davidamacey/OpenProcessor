"""The TensorRT engines of a model version, as their records say: ``<version>/trt/<key>/engine.json`` beside
``engine.plan`` (written by ``export/trt``). Read here for one thing: what a model takes on the card it runs on.

A record counts when its card is the given card and its plan is there. Whether the engine still matches the
TensorRT libraries is the engine's own check at load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.core.logging import get_logger


if TYPE_CHECKING:
    from pathlib import Path


logger = get_logger(__name__)

_MIB: Final = 1024 * 1024


class _Card(BaseModel):
    model_config = ConfigDict(extra='ignore')

    name: str
    compute_capability: str


class _Profile(BaseModel):
    model_config = ConfigDict(extra='ignore')

    device_memory_bytes: int = Field(ge=0)


class _Record(BaseModel):
    model_config = ConfigDict(extra='ignore')

    card: _Card
    profiles: list[_Profile] = Field(min_length=1)
    weights_bytes: int = Field(ge=0)
    built_at: str = ''


def engine_mib(version_dir: Path, *, card_name: str, compute_capability: str) -> int | None:
    """Weights plus the largest profile's working memory of the newest engine of this card, in MiB (rounded
    up); ``None`` when the version has no engine of this card."""
    newest: _Record | None = None
    for path in version_dir.glob('trt/*/engine.json'):
        if not (path.parent / 'engine.plan').is_file():
            continue
        try:
            record = _Record.model_validate_json(path.read_bytes())
        except (OSError, ValidationError) as exc:
            logger.warning('engine_record_unreadable', path=str(path), error=str(exc))
            continue
        same_card = (record.card.name, record.card.compute_capability) == (
            card_name,
            compute_capability,
        )
        if same_card and (newest is None or record.built_at > newest.built_at):
            newest = record
    if newest is None:
        return None
    total = newest.weights_bytes + max(p.device_memory_bytes for p in newest.profiles)
    return -(-total // _MIB)
