"""Which Triton models the deployment requires, and whether they are READY.

``/health`` and ``/ready`` use this so an install whose startup model failed to
load (an empty ``models/<name>/1/``, a missing engine) reports not ready and
names the model, instead of looking healthy because the Triton process is live.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.config.env import env_str
from src.config.faces import face_model_names, faces_enabled
from src.config.installed_tiers import installed_tiers
from src.services.core_encoder import core_encoder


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
    """The Triton models the active core encoder cannot serve without.

    The image engines always. The text tower only for MobileCLIP: the PE text tower has an
    ONNX Runtime fallback (``src/clients/pe_encoder.py``), the MobileCLIP one has none.
    """
    core = core_encoder()
    names = [core.frame.model, core.crop.model]
    if core.key == 'mobileclip':
        names.append(core.text_model)
    return list(dict.fromkeys(names))


def _configured_or_default() -> list[str]:
    configured = [n.strip() for n in env_str('OP_REQUIRED_MODELS').split(',') if n.strip()]
    if configured:
        return configured
    models = get_settings().models
    core = core_encoder()
    wanted = [
        models.YOLO_MODEL,
        models.FACE_DETECT_MODEL,
        models.ARCFACE_MODEL,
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
        'TYPE_UINT8; rebuild it: `make export-mobileclip`'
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
        'TYPE_UINT8; use a model built by `make export-paddleocr`'
    )


def models_not_ready(
    repository_index: list[dict[str, Any]], required: list[str]
) -> list[dict[str, str]]:
    """The required models with no READY version, as ``{name, state, reason}``.

    A model Triton does not list at all is ``MISSING``.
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
    return [
        seen.get(name, {'name': name, 'state': 'MISSING', 'reason': 'not in the Triton repository'})
        for name in required
        if name not in ready
    ]
