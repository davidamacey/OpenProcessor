"""Wire models of the library's encoder: which image model its photos were embedded with, which
model the library chose (``PUT {L}/encoder``), which models this install has built, and the re-embed
between them.

The base classes and the examples helpers come from ``library_organise`` (one copy). Every field is
required in the exported schema; the sentence in ``reason`` is served and shown as it is.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
)


EncoderKey = Literal['pe', 'mobileclip']
EncoderState = Literal['ready', 'switch_needed', 're_embedding', 'failed']


class EncoderProgress(LibraryResponse):
    model_config = example(done=18_200, total=63_400)

    done: int = Field(description='Photos, boxes and objects embedded so far, over the three runs.')
    total: int = Field(description='Photos, boxes and objects to embed, over the three runs.')


class EncoderOption(LibraryResponse):
    model_config = example(encoder='mobileclip', label='MobileCLIP2-S2', built=True)

    encoder: EncoderKey
    label: str = Field(description='The encoder as a person reads it.')
    built: bool | None = Field(
        description='Whether this install has built its models (only a built one may be chosen); '
        'null when the model server cannot be asked.'
    )


class LibraryEncoder(LibraryResponse):
    model_config = example(
        encoder='pe',
        label='PE-Core L/14-336',
        model='pe_core_l14_336@1',
        chosen_encoder='mobileclip',
        chosen_label='MobileCLIP2-S2',
        install_encoder='pe',
        install_label='PE-Core L/14-336',
        options=[
            {'encoder': 'pe', 'label': 'PE-Core L/14-336', 'built': True},
            {'encoder': 'mobileclip', 'label': 'MobileCLIP2-S2', 'built': True},
        ],
        revision=7,
        state='switch_needed',
        reason=(
            "This library's photos were embedded with PE-Core L/14-336; it is set to "
            'MobileCLIP2-S2. Search, things, memories and stacks need a re-embed: 12,400 photos '
            'and 51,000 objects, no re-ingest.'
        ),
        progress=None,
        job_ids=[],
    )

    encoder: str = Field(description="The library's encoder: `pe` or `mobileclip`.")
    label: str = Field(description='The same, as a person reads it.')
    model: str = Field(description="`key@version` of the library's frame space model.")
    chosen_encoder: EncoderKey = Field(
        description="The encoder the library chose (the install's until it chooses): what its "
        'vectors are re-embedded with.'
    )
    chosen_label: str = Field(description='The same, as a person reads it.')
    install_encoder: EncoderKey = Field(
        description="The install's encoder (`OP_CORE_ENCODER`): the default of a library."
    )
    install_label: str = Field(description='The same, as a person reads it.')
    options: list[EncoderOption] = Field(
        description='Both encoders, each with whether this install has built it.'
    )
    revision: int = Field(
        description='The library settings revision the choice was read at: the '
        '`expected_revision` of a `PUT`.'
    )
    state: EncoderState
    reason: str = Field(description='A served sentence for the state.')
    progress: EncoderProgress | None = Field(
        description='Set only while `state` is `re_embedding`; otherwise null.'
    )
    job_ids: list[str] = Field(description='The re-embed jobs running or waiting; empty otherwise.')


class LibraryEncoderChoice(LibraryWire):
    """The body of ``PUT {L}/encoder``."""

    model_config = example(encoder='mobileclip', expected_revision=7)

    encoder: EncoderKey = Field(
        description='`pe` or `mobileclip`; it must be built on this install.'
    )
    expected_revision: int = Field(
        ge=0, description='The `revision` of the last read; a stale one is 409 `revision_conflict`.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())

__all__ = [
    'WIRE_MODELS',
    'EncoderKey',
    'EncoderOption',
    'EncoderProgress',
    'EncoderState',
    'LibraryEncoder',
    'LibraryEncoderChoice',
]
