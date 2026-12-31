"""The bases and the example helpers every library wire model is built from.

They live here, below ``library_organise``, so that a model ``library_organise`` itself nests (the phone
hints of a photo's detail) can be built from them without importing ``library_organise`` back.
``library_organise`` imports them and every other wire module still takes them from there.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, model_validator


def _no_nul(value: str) -> str:
    if '\x00' in value:
        raise ValueError('must not hold a NUL character')
    return value


StoredText = Annotated[str, AfterValidator(_no_nul)]
"""For text a person types that is stored: PostgreSQL ``text`` and ``jsonb`` hold no NUL
(https://www.postgresql.org/docs/18/datatype-character.html)."""


def examples(*items: dict[str, Any]) -> ConfigDict:
    """The examples of a model, as the config that carries them."""
    return ConfigDict(json_schema_extra={'examples': list(items)})


def example(**data: Any) -> ConfigDict:
    """The one example of a model, as the config that carries it."""
    return examples(data)


def sample(model: type[BaseModel], index: int = 0) -> dict[str, Any]:
    """A copy of an example of ``model`` (made by ``example``), to nest in another example; a copy, so a
    test that edits it cannot change the example every other test and the contract read."""
    extra = model.model_config.get('json_schema_extra')
    if not isinstance(extra, dict):
        raise TypeError(f'{model.__name__} has no example')
    found = extra['examples']
    if not isinstance(found, list) or not isinstance(entry := found[index], dict):
        raise TypeError(f'{model.__name__} has no example {index}')
    return copy.deepcopy(entry)


class LibraryWire(BaseModel):
    """A request model: unknown fields are refused."""

    model_config = ConfigDict(extra='forbid')


class LibraryResponse(LibraryWire):
    """An answer model: every field is required in the exported schema, defaults included."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    @model_validator(mode='before')
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        """Take back an answer as it was served: its computed fields are output, not input, and the
        examples carry them because the schema lists them as required."""
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in cls.model_computed_fields}
        return data
