"""The embedding registry the offline tier reads: the three default spaces of a fresh project.

``resolve._load`` is PostgreSQL; offline tests get this stand-in instead (a ``db`` test runs the
real one). A test that needs another space calls ``add``; ``reset`` returns to the defaults.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.domain.embedding_spaces import ResolvedSpace, Target, space_key
from src.services.embedding_spaces import encoder_guard, resolve
from tests._legacy_space_names import legacy_vector_field, physical_vector_field


if TYPE_CHECKING:
    import pytest

DEFAULT_KEY = 'pe_core_l14_336_v1'
DIM = 4


def default_space(target: Target, key: str = DEFAULT_KEY, dim: int = DIM) -> ResolvedSpace:
    vector_table = (
        f'vec.v1_{"f" if target is Target.FRAME else "b" if target is Target.BOX else "i"}_{key}'
    )
    return ResolvedSpace(
        space_key=key,
        target=target,
        vector_field=legacy_vector_field(target, vector_table),
        dim=dim,
        model_key=key.rsplit('_v', 1)[0],
        model_version=1,
        # frame vectors come from the frame encoder, item and box vectors from the crop encoder
        triton_image_model='pe_image_encoder' if target is Target.FRAME else 'pe_crop_encoder',
        triton_text_model='pe_text_encoder',
        vector_table=vector_table,
        # the frame encoder's 336 input; the crop encoder's default 224
        input_size=336 if target is Target.FRAME else 224,
    )


def new_space(
    target: Target, model_key: str, *, text_model: str | None = None, dim: int = DIM
) -> ResolvedSpace:
    """A space created after the 0.6.0 layout: the registry names its fields (``vec_<key>``)."""
    key = space_key(model_key, 1)
    return ResolvedSpace(
        space_key=key,
        target=target,
        vector_field=physical_vector_field(key, target),
        dim=dim,
        model_key=model_key,
        model_version=1,
        triton_image_model=f'{model_key}_image',
        triton_text_model=text_model,
        vector_table=f'vec.v1_{"f" if target is Target.FRAME else "b" if target is Target.BOX else "i"}_{key}',
        input_size=224,
    )


class EmbeddingRegistryFake:
    def __init__(self) -> None:
        self.kind = 'workspace'  # what the record's project row says (the guard words its remedy)
        self.reset()

    def reset(self) -> None:
        self.spaces: list[ResolvedSpace] = [
            default_space(Target.ITEM),
            default_space(Target.BOX),
            default_space(Target.FRAME),
        ]
        self.primary: dict[Target, str] = {
            Target.ITEM: DEFAULT_KEY,
            Target.BOX: DEFAULT_KEY,
            Target.FRAME: DEFAULT_KEY,
        }

    def add(self, space: ResolvedSpace, *, primary: bool = False) -> ResolvedSpace:
        self.spaces.append(space)
        if primary:
            self.primary[space.target] = space.space_key
        resolve.clear_cache()
        return space

    def entry(self) -> resolve._Entry:
        import uuid

        return resolve._Entry(
            uuid.uuid4(),
            0,
            tuple(self.spaces),
            tuple((t, k) for t, k in self.primary.items()),
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> EmbeddingRegistryFake:
        async def load(_slug: str) -> resolve._Entry:
            return self.entry()

        async def epoch(_slug: str) -> int:
            return 0

        async def find_row(_slug: str) -> Any:
            return SimpleNamespace(kind=self.kind, reserved=False, id=uuid.uuid4())

        resolve.clear_cache()
        monkeypatch.setattr(resolve, '_load', load)
        monkeypatch.setattr(resolve, '_current_epoch', epoch)
        monkeypatch.setattr(encoder_guard, 'find_row', find_row)
        return self
