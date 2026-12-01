"""The bases and the example helpers every library wire model is built from.

They live here, below ``library_organise``, so that a model ``library_organise`` itself nests (the phone
hints of a photo's detail) can be built from them without importing ``library_organise`` back.
``library_organise`` imports them and every other wire module still takes them from there.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


def examples(*items: dict[str, Any]) -> ConfigDict:
    """The examples of a model, as the config that carries them."""
    return ConfigDict(json_schema_extra={'examples': list(items)})


def example(**data: Any) -> ConfigDict:
    """The one example of a model, as the config that carries it."""
    return examples(data)


def sample(model: type[BaseModel], index: int = 0) -> dict[str, Any]:
    """An example of ``model`` (made by ``example``), to nest in another example."""
    extra = model.model_config.get('json_schema_extra')
    if not isinstance(extra, dict):
        raise TypeError(f'{model.__name__} has no example')
    found: list[dict[str, Any]] = extra['examples']  # type: ignore[assignment]
    return found[index]


class LibraryWire(BaseModel):
    """A request model: unknown fields are refused."""

    model_config = ConfigDict(extra='forbid')


class LibraryResponse(LibraryWire):
    """An answer model: every field is required in the exported schema, defaults included."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)
