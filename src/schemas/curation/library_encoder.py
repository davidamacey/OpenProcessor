"""Wire model of the library's encoder: which image model its photos were embedded with, whether
that is the model this install serves, and the re-embed that fixes a difference.

The base classes and the examples helpers come from ``library_organise`` (one copy). Every field is
required in the exported schema; the sentence in ``reason`` is served and shown as it is.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import LibraryResponse, collect_wire_models, example


EncoderState = Literal['ready', 'switch_needed', 're_embedding', 'failed']


class EncoderProgress(LibraryResponse):
    model_config = example(done=18_200, total=63_400)

    done: int = Field(description='Photos, boxes and objects embedded so far, over the three runs.')
    total: int = Field(description='Photos, boxes and objects to embed, over the three runs.')


class LibraryEncoder(LibraryResponse):
    model_config = example(
        encoder='pe',
        label='PE-Core L/14-336',
        model='pe_core_l14_336@1',
        install_encoder='mobileclip',
        install_label='MobileCLIP2-S2',
        state='switch_needed',
        reason=(
            "This library's photos were embedded with PE-Core L/14-336; this install serves "
            'MobileCLIP2-S2. Search, things, memories and stacks need a re-embed: 12,400 photos '
            'and 51,000 objects, no re-ingest.'
        ),
        progress=None,
        job_ids=[],
    )

    encoder: str = Field(description="The library's encoder: `pe` or `mobileclip`.")
    label: str = Field(description='The same, as a person reads it.')
    model: str = Field(description="`key@version` of the library's frame space model.")
    install_encoder: str = Field(description="The install's library encoder: `pe` or `mobileclip`.")
    install_label: str = Field(description='The same, as a person reads it.')
    state: EncoderState
    reason: str = Field(description='A served sentence for the state.')
    progress: EncoderProgress | None = Field(
        description='Set only while `state` is `re_embedding`; otherwise null.'
    )
    job_ids: list[str] = Field(description='The re-embed jobs running or waiting; empty otherwise.')


WIRE_MODELS = collect_wire_models(__name__, globals())

__all__ = ['WIRE_MODELS', 'EncoderProgress', 'EncoderState', 'LibraryEncoder']
