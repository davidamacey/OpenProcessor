"""The switches that keep a stage out of the stored processing choice: faces and plates.

A stage under a switch (:data:`~src.domain.stage_choice.Switch`) is not a field of a stored choice: it runs while the
deployment allows it and the library's own setting has it on, and a read adds it (plan 15 section 4.1). The domain
functions are synchronous and take the two sets this module reads once per request or job, inside the caller's
``project_tx``:

* ``allowed``: the deployment's ceilings (``OP_FACES_ENABLED``; ``OP_PLATE_TEXT_MAX_MODE`` not ``off``);
* ``on``: the library's own settings among them (``faces_enabled`` of its settings; its plate mode not ``off``). Always
  a subset of ``allowed``.

A model turned off (the server settings) takes its stages away (:attr:`Switches.off`), and a switch goes with the
stage it stands for: it is then in neither set.

A workspace has no library settings, so its only switch is ``faces`` and it is on whenever the deployment allows it:
the workspace's own opt-in is the stored stage ``face_traits``, which a read keeps only while the switch is on (plan
17 section 3.6). It reads plates through its region profile, so ``plates`` is never one of its switches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.config.plate_text import plate_text_ceiling
from src.domain import model_sets
from src.domain.processing_choice import switches_off
from src.services.core_encoder import install_encoder
from src.services.curation.plate_text_mode import project_mode
from src.services.library.encoder_choice import chosen_key, project_encoder
from src.services.server_settings import store as server_settings_store


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.model_sets import EncoderFamily
    from src.domain.processing_choice import ChoiceKind, ProcessingStage
    from src.domain.stage_choice import Switch
    from src.services.library.settings import LibraryValues


@dataclass(frozen=True)
class Switches:
    """The switches the deployment allows and the library has on."""

    allowed: frozenset[Switch]
    on: frozenset[Switch]
    off: frozenset[ProcessingStage] = field(default_factory=frozenset)
    """The stages a turned-off model takes away."""

    def __post_init__(self) -> None:
        if not self.on <= self.allowed:
            msg = 'a switch can be on only while the deployment allows it'
            raise ValueError(msg)


NONE: Switches = Switches(frozenset(), frozenset())
"""The switches of a deployment that allows neither (and of nothing else)."""


def deployment_allowed(kind: ChoiceKind, off: frozenset[ProcessingStage]) -> frozenset[Switch]:
    """The switches the deployment allows a ``kind``: the environment's ceilings, less the switches whose stage is
    in ``off``."""
    out: set[Switch] = set()
    if faces_enabled():
        out.add('faces')
    if plate_text_ceiling() != 'off':
        out.add('plates')
    return frozenset(out) - switches_off(kind, off)


async def switches(
    session: AsyncSession, project_id: uuid.UUID, values: LibraryValues | None
) -> Switches:
    """The switches of the project: ``values`` are its library settings (``None``: a workspace, which has none and
    holds only the faces switch, on while the deployment allows it). Runs inside the caller's ``project_tx``; one read
    of the server settings, and one of the privacy row for a library.

    Raises:
        PrivacyRowError: the stored privacy row does not parse (fail closed: no reader guesses).
    """
    settings = await server_settings_store.read(session)
    encoder = install_encoder().key if values is None else chosen_key(values)
    off = model_sets.stages_off(settings.models.turned_off, encoder=encoder)
    if values is None:
        workspace = deployment_allowed('workspace', off) & {'faces'}
        return Switches(workspace, workspace, off)
    allowed = deployment_allowed('library', off)
    on: set[Switch] = set()
    if 'faces' in allowed and values.faces_enabled:
        on.add('faces')
    if 'plates' in allowed and await project_mode(session, project_id) != 'off':
        on.add('plates')
    return Switches(allowed, frozenset(on), off)


async def vector_encoder() -> EncoderFamily:
    """The encoder the bound project's vectors are made with; opens its own session."""
    encoder = await project_encoder()
    return install_encoder().key if encoder is None else encoder.key


async def stages_turned_off() -> frozenset[ProcessingStage]:
    """The stages a turned-off model takes away from the bound project, under the encoder of its vectors. For a
    reader that holds no library settings; reads the server settings and opens its own session for the encoder."""
    settings = await server_settings_store.current()
    return model_sets.stages_off(settings.models.turned_off, encoder=await vector_encoder())
