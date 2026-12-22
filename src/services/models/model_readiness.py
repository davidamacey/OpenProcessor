"""Which models the deployment requires, and whether they are READY.

``/health`` and ``/ready`` use this so an install whose startup model failed to
load (an empty ``models/<name>/1/``, a missing engine) reports not ready and
names the model, instead of looking healthy because the frame engine process is live. The index it reads is both servers' rows, each
model's from the server that serves it (``src/services/models/model_control.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.clients import model_residency
from src.config import get_settings
from src.config.env import env_str
from src.config.faces import (
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_RECOGNISER,
    face_model_names,
    faces_enabled,
)
from src.config.installed_tiers import installed_tiers
from src.services.core_encoder import install_encoder


if TYPE_CHECKING:
    from collections.abc import Collection

#: What the repository index says (``reason``; the engine's rows are put in the frame engine's words) of a model that is in the repository and not
#: loaded. The model repository extension documents ``state`` and ``reason`` as free text
#: (https://github.com/triton-inference-server/server/blob/r26.11/docs/protocol/extension_model_repository.md);
#: the server writes ``unloaded``, matched here in lower case without its ending.
UNLOADED_REASON = 'unload'
#: States of a model that is on its way to READY or back to unloaded: not a fault.
_TRANSIENT_STATES = frozenset({'LOADING', 'UNLOADING'})


def required_model_names() -> list[str]:
    """Models whose absence makes the API unable to serve its core routes.

    ``OP_REQUIRED_MODELS`` (comma list) replaces the default. The default is
    the always-exported inference set, the models of the library encoder (``OP_CORE_ENCODER``)
    and, when the ``curation`` tier is installed (or the install is unmanaged), the PE image and
    crop encoders that workspaces need; OCR is left out because the minimal profile skips it.
    The active core encoder's engines are required whatever the list says: the installer writes
    the list once, for the encoder chosen at install time, and a later switch of ``OP_CORE_ENCODER``
    must not leave a missing engine looking healthy. With ``OP_FACES_ENABLED=false`` the face
    models are dropped from either list, so a list written before faces were switched off cannot
    hold readiness hostage.
    """
    names = list(dict.fromkeys([*_configured_or_default(), *active_core_models()]))
    if faces_enabled():
        return names
    face_models = face_model_names()
    return [n for n in names if n not in face_models]


def active_core_models() -> list[str]:
    """The served models the active core encoder cannot serve without.

    The image engines always. The text tower only for MobileCLIP: the PE text tower has an
    ONNX Runtime fallback (``src/clients/pe_encoder.py``), the MobileCLIP one has none.
    """
    core = install_encoder()
    names = [core.frame.model, core.crop.model]
    if core.key == 'mobileclip':
        names.append(core.text_model)
    return list(dict.fromkeys(names))


def _configured_or_default() -> list[str]:
    configured = [n.strip() for n in env_str('OP_REQUIRED_MODELS').split(',') if n.strip()]
    if configured:
        return configured
    models = get_settings().models
    core = install_encoder()
    wanted = [
        models.YOLO_MODEL,
        FRAME_ENGINE_FACE_DETECTOR,
        FRAME_ENGINE_FACE_RECOGNISER,
        core.frame.model,
        core.crop.model,
        core.text_model,
    ]
    # Workspaces are PE only whatever the library encoder is, and the installer builds the PE
    # models for them with the curation tier. A library-only install on MobileCLIP has no PE
    # models to wait for; an install the installer did not manage (no tiers) keeps them.
    tiers = installed_tiers()
    if tiers is None or 'curation' in tiers:
        wanted += [models.PE_IMAGE_MODEL, models.PE_CROP_MODEL]
    return list(dict.fromkeys(wanted))


def crop_input_problem(config: dict[str, Any] | None, model: str, size: int) -> str | None:
    """Why the crop engine ``model`` is not built at ``size`` (``PE_CROP_SIZE``), else ``None``.

    ``config`` is the answer of ``GET /v2/models/<model>/config`` (the model configuration
    extension: the ModelConfig as JSON, int64 ``dims`` as strings, the batch axis not among
    them). A config that cannot be read, or has no ``images`` input of ``[3, H, W]``, is a
    problem: the size is not known to be right.
    """
    inputs = (config or {}).get('input') or []
    dims = next((i.get('dims') for i in inputs if i.get('name') == 'images'), None)
    if not isinstance(dims, list) or len(dims) != 3:
        return f"{model}: the server's configuration has no 'images' input of [3, H, W]"
    built = tuple(int(d) for d in dims[1:])
    if built != (size, size):
        return (
            f'{model} is built at {built[0]}x{built[1]} but PE_CROP_SIZE is {size}: '
            'set PE_CROP_SIZE to the size of the engine, or rebuild it at that size (./openprocessor models install --only pe)'
        )
    return None


def encoder_input_problem(config: dict[str, Any] | None, model: str) -> str | None:
    """Why the image encoder ``model`` takes no UINT8 ``images`` input, else ``None``.

    The engine sends every model UINT8 pixels (the ``/255`` is in the graph). A MobileCLIP build
    from before that change takes FP32 and would receive bytes it cannot read. ``config`` is
    the answer of ``GET /v2/models/<model>/config`` (``data_type`` is ``TYPE_UINT8``).
    """
    inputs = (config or {}).get('input') or []
    kind = next((i.get('data_type') for i in inputs if i.get('name') == 'images'), None)
    if kind == 'TYPE_UINT8':
        return None
    return (
        f"{model}: its 'images' input is {kind or 'not in the configuration'}, the engine sends "
        'TYPE_UINT8; rebuild it: `./openprocessor models install --only mobileclip`'
    )


def ocr_input_problem(config: dict[str, Any] | None, model: str) -> str | None:
    """Why the OCR model ``model`` takes no UINT8 ``x`` input, else ``None``.

    The engine sends the OCR models UINT8 pixels (the normalisation is in the graph). A float
    build would be sent bytes it cannot read, and every text call would fail at run time.
    ``config`` is the answer of ``GET /v2/models/<model>/config`` (``data_type`` is
    ``TYPE_UINT8``).
    """
    inputs = (config or {}).get('input') or []
    kind = next((i.get('data_type') for i in inputs if i.get('name') == 'x'), None)
    if kind == 'TYPE_UINT8':
        return None
    return (
        f"{model}: its 'x' input is {kind or 'not in the configuration'}, the engine sends "
        'TYPE_UINT8; rebuild it: `./openprocessor models install --only ocr`'
    )


def on_demand_model_names(required: list[str]) -> list[str]:
    """The required models that only have to be loadable: under ``OP_MODEL_ON_DEMAND=true`` the
    ones ``OP_MODEL_PRELOAD`` leaves out. The frame engine loads the preload list at start, every other model
    loads on its first call and may be unloaded again, so it need not be READY for the stack to be
    ready. Without the switch, or when the preload list is not set (frame engine then loads the stock
    list, which holds every default required model), every required model must be READY."""
    preload = model_residency.preloaded_models()
    if not model_residency.on_demand() or preload is None:
        return []
    return [n for n in required if n not in preload]


def unloaded_ok_model_names(required: list[str]) -> list[str]:
    """The models of ``required`` that only have to be unloaded, not READY: those of the embedding family
    ``OP_CORE_ENCODER`` does not name (``model_residency.inactive_encoder_models``). A default install
    preloads only the active family, so they sit unloaded until a call needs them, on every footprint.
    Unlike the on-demand models they pass only when the frame engine holds them unloaded: one that is still loading
    keeps the stack not ready, so a model on its way up is waited for."""
    inactive = model_residency.inactive_encoder_models()
    return [n for n in required if n in inactive]


def _never_loaded(entry: dict[str, str]) -> bool:
    """A model the frame engine has not tried to load since it started: with explicit model control the index
    lists it by name alone (no version, state or reason), and ``models_not_ready`` reads that as
    ``UNKNOWN``. It is how every model a ``--load-model`` list leaves out looks after a frame engine start."""
    return entry['state'] in ('', 'UNKNOWN')


def _is_unloaded(entry: dict[str, str]) -> bool:
    explicit = entry['state'] == 'UNAVAILABLE' and UNLOADED_REASON in entry['reason'].lower()
    return explicit or _never_loaded(entry)


def _is_loadable(entry: dict[str, str]) -> bool:
    state = entry['state']
    return state == 'READY' or state in _TRANSIENT_STATES or _is_unloaded(entry)


def installed_models(repository_index: list[dict[str, Any]]) -> frozenset[str]:
    """The models the engine lists that serve or can be loaded: READY, loading or unloading, or
    ``UNAVAILABLE`` for the reason it gives an unloaded model, and with a version on disk. A model it
    does not list, lists with a load error, or lists with no version (a folder that holds only its
    config: the weights were never installed) is not installed."""
    return frozenset(
        str(e.get('name', ''))
        for e in repository_index
        if e.get('name')
        and e.get('version')
        and e.get('state')  # a model never loaded may be a directory whose engine was never built
        and _is_loadable({'state': str(e.get('state') or ''), 'reason': str(e.get('reason') or '')})
    )


def models_not_ready(
    repository_index: list[dict[str, Any]],
    required: list[str],
    on_demand: Collection[str] = (),
    unloaded_ok: Collection[str] = (),
) -> list[dict[str, str]]:
    """The required models that fail the rule, as ``{name, state, reason}``.

    A model needs a READY version. One of ``on_demand`` only has to be loadable: in the index with
    state READY, LOADING or UNLOADING, ``UNAVAILABLE`` for the reason frame engine gives an unloaded
    model, or listed by name alone (never loaded since the frame engine started). One of ``unloaded_ok`` passes
    only when the frame engine holds it unloaded in either way. A model the frame engine does not
    list at all is ``MISSING``, and one that is ``UNAVAILABLE`` for a load error stays not ready. An
    engine that was never built shows as never loaded until a load is tried; the load that a call
    makes then fails with the frame engine's error.
    """
    ready: set[str] = set()
    seen: dict[str, dict[str, str]] = {}
    for entry in repository_index:
        name = str(entry.get('name', ''))
        if not name:
            continue
        if entry.get('state') == 'READY':
            ready.add(name)
        seen[name] = {
            'name': name,
            'state': str(entry.get('state') or 'UNKNOWN'),
            'reason': str(entry.get('reason') or ''),
        }
    loadable = {n for n in on_demand if n in seen and _is_loadable(seen[n])}
    loadable |= {n for n in unloaded_ok if n in seen and _is_unloaded(seen[n])}
    return [
        seen.get(name, {'name': name, 'state': 'MISSING', 'reason': 'not in the model repository'})
        for name in required
        if name not in ready and name not in loadable
    ]


def models_unloaded(repository_index: list[dict[str, Any]], names: list[str]) -> list[str]:
    """Those of ``names`` that the index lists and shows with no READY version: the on-demand
    models a call has to load first."""
    listed = {str(e.get('name', '')) for e in repository_index}
    ready = {str(e.get('name', '')) for e in repository_index if e.get('state') == 'READY'}
    return [n for n in names if n in listed and n not in ready]


def unserved_models(
    repository_index: list[dict[str, Any]], names: list[str]
) -> tuple[list[dict[str, str]], list[str]]:
    """The one readiness rule for any list of models: ``(not_ready, unloaded)``.

    ``not_ready`` are the models that fail it (READY, or loadable when ``on_demand_model_names``
    says so, or unloaded and of the inactive embedding family; a missing model or a failed load
    always fails). ``unloaded`` are the models that pass without being READY: a call that needs
    them loads them first."""
    on_demand = on_demand_model_names(names)
    unloaded_ok = unloaded_ok_model_names(names)
    bad = models_not_ready(repository_index, names, on_demand, unloaded_ok)
    held = {m['name'] for m in bad}
    return bad, [
        n
        for n in models_unloaded(repository_index, list(dict.fromkeys([*on_demand, *unloaded_ok])))
        if n not in held
    ]
