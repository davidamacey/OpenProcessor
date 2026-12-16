"""The region :class:`~src.config.DetectionProfile` documents of the bound project, and resolution of
its *active* region profile.

**Neutral by default.** A project with no activation has no active profile:
:func:`get_active_region_profile` returns ``None``, ``GET /curation/methods``
advertises an empty ``detection_profile`` axis, and region detection (the
detection worker's cascade) stays off. Consumers must treat ``None`` as
"no region detection configured" and degrade cleanly.

The app ships with **no built-in region profile** and reads none from the environment or from
code: a project's region profiles are config-store documents (``examples/region_profiles/``
holds worked examples a person can create from the Region profiles screen), and the active one
is the project's activation. The upgrade imports the environment's profile a 0.7.0 install ran
(``OP_REGION_PROFILE_PATH``, ``OP_REGION_DETECTION_<FIELD>``) as a document of each project
(``src/services/settings_import/profile_documents.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger


logger = get_logger(__name__)


if TYPE_CHECKING:
    from src.config import DetectionProfile

#: Profile keys removed from the schema; a stored or submitted document that
#: still carries one is rejected with a message naming it, never silently
#: dropped. A stored profile that fails to load is skipped with a logged
#: warning (see :func:`_stored_profiles`), so an old dev-index document cannot
#: take the registry down.
RETIRED_PROFILE_FIELDS = frozenset(
    {
        'ocr_pipeline_model',
        'ocr_det_model',
        'ocr_det_version',
        'ocr_det_input_size',
        'ocr_det_prob_floor',
        'aspect_min',
        'aspect_max',
    }
)


def region_profile_from_dict(data: dict[str, Any], *, source: str = 'file') -> DetectionProfile:
    """Build a :class:`DetectionProfile` from a flat ``{field_name: value}``
    mapping (the decoded JSON of a profile file).

    Underscore-prefixed keys (``_comment`` etc.) are ignored; any other
    unknown key is rejected, and ``name`` is required. Tuple fields
    (``letterbox_fill``, ``auto_confirm_aspect``, ``auto_confirm_area_frac``)
    and frozenset fields (``secondary_shape_groups``,
    ``parent_classes``, ``text_stopwords``, ``text_placeholders``) are given
    as JSON lists. ``source`` names the input in error messages. Raises on
    anything malformed -- a typo must fail loudly, not silently fall back
    to a default.
    """
    from dataclasses import fields as dc_fields

    from src.config import DetectionProfile

    if not isinstance(data, dict):
        msg = f'region profile {source!r} must be a JSON object'
        raise ValueError(msg)
    values = {k: v for k, v in data.items() if not k.startswith('_')}
    if values.get('class_ids') == []:
        # Retired field (primary class ids moved to the project ingest
        # policy): older stored docs still carry it empty. A non-empty value
        # would have been a class filter, so it stays an unknown-field error.
        del values['class_ids']
    retired = sorted(RETIRED_PROFILE_FIELDS & values.keys())
    if retired:
        msg = (
            f'region profile {source!r}: unknown field {retired[0]!r} (retired: removed because '
            'nothing read it; drop '
            f'{", ".join(retired)} from the profile document)'
        )
        raise ValueError(msg)
    if 'name' not in values:
        msg = f'region profile {source!r} is missing the required "name" field'
        raise ValueError(msg)

    field_by_name = {f.name: f for f in dc_fields(DetectionProfile)}
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        f = field_by_name.get(key)
        if f is None:
            msg = f'region profile {source!r}: unknown field {key!r}'
            raise ValueError(msg)
        annotation = str(f.type)
        if annotation.startswith('tuple'):
            kwargs[key] = tuple(value)
        elif annotation.startswith('frozenset'):
            kwargs[key] = frozenset(value)
        elif annotation.startswith('dict'):
            kwargs[key] = dict(value)
        else:
            kwargs[key] = value
    return DetectionProfile(**kwargs)


def region_profile_from_file(path: str, *, source: str | None = None) -> DetectionProfile:
    """Load a :class:`DetectionProfile` from a JSON file.

    The file is a flat object of ``{field_name: value}`` pairs, decoded by
    :func:`region_profile_from_dict`. See
    ``examples/region_profiles/license_plate.json`` (text-reading) and
    ``examples/region_profiles/vehicle_wheel.json`` (text-free,
    segmenter-only) for worked examples. ``source`` names the file in an
    error message when the path itself must not be shown.
    """
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return region_profile_from_dict(raw, source=source or path)


def _stored_profiles() -> dict[str, DetectionProfile]:
    """The bound project's stored region profiles from the process-local
    config-store snapshot (empty until profile CRUD stores any). No I/O --
    reads whatever the last refresh cached. Malformed stored bodies are
    skipped with a logged warning."""
    from src.services.config_store import get_config_store

    snapshot = get_config_store().current
    profiles: dict[str, DetectionProfile] = {}
    for name, stored in snapshot.profiles.items():
        try:
            profiles[name] = region_profile_from_dict({**stored.body, 'name': name}, source=name)
        except (TypeError, ValueError) as exc:
            logger.warning('stored_region_profile_invalid', name=name, error=str(exc))
    return profiles


def get_profiles() -> dict[str, DetectionProfile]:
    """Every stored profile in the bound project's config-store snapshot, keyed by ``name``."""
    return _stored_profiles()


def resolve_region_profile(profile_name: str | None) -> DetectionProfile | None:
    """The profile called ``profile_name``, or the active one when it is ``None``."""
    if profile_name is None:
        return get_active_region_profile()
    return get_profiles().get(profile_name)


def get_active_region_profile() -> DetectionProfile | None:
    """The bound project's active region profile, or ``None``.

    The config store's activation decides: ``'off'`` (explicit deactivation) and no activation
    at all both return ``None``; a ``(name, revision)`` activation serves the body pinned at
    activation time, so a later ``PUT`` of the document does not go live until a separate
    activate call re-runs the for-activation checks. A pinned body that cannot be decoded or
    is missing, and an activated document that no longer exists, fail closed to ``None``
    (never to the current, possibly-draft document).
    """
    from src.services.config_store import get_config_store

    snapshot = get_config_store().current
    ref = snapshot.active_profile
    if ref is None or ref == 'off':
        return None
    name, revision = ref
    pinned = snapshot.active_profile_body
    if pinned is not None and pinned.name == name:
        try:
            return region_profile_from_dict({**pinned.body, 'name': name}, source=name)
        except (TypeError, ValueError) as exc:
            logger.warning('active_region_profile_pinned_body_invalid', name=name, error=str(exc))
            return None
    stored_current = snapshot.profiles.get(name)
    if revision is not None:
        # The ref names a specific activated revision with no pinned copy: serving the current,
        # unvalidated stored profile under the active name would be the failure class the pin
        # exists to prevent. Only reuse it when it genuinely is that same revision.
        if stored_current is not None and stored_current.revision == revision:
            return get_profiles().get(name)
        logger.error('active_region_profile_pinned_body_missing', name=name, revision=revision)
        return None
    return get_profiles().get(name)


async def confirmed_active_region_profile() -> DetectionProfile | None:
    """The active profile, with "none" confirmed against the config store first.

    A request-path caller that is about to refuse because no profile is active must use this,
    not :func:`get_active_region_profile`: an activation made through another API worker is only
    in this worker's snapshot after the next poll tick, so a "none" is re-checked with
    ``ConfigStore.refresh`` (one indexed epoch read, only on this path). Raises
    :class:`~src.services.config_store.store.ConfigStoreUnavailableError` when the store cannot
    be read, so the caller refuses instead of guessing."""
    profile = get_active_region_profile()
    if profile is not None:
        return profile
    from src.services.config_store import get_config_store
    from src.services.config_store.store import ConfigStoreUnavailableError

    if (await get_config_store().refresh()).stale:
        msg = 'the config store could not be read'
        raise ConfigStoreUnavailableError(msg)
    return get_active_region_profile()


def region_profile_or_neutral() -> DetectionProfile:
    """The active profile, or a neutral one (no detector model, generic
    name) for call sites that only need profile-independent identity
    strings — e.g. the ``human`` detector name stamped on manual edits."""
    from src.config import DetectionProfile

    active = get_active_region_profile()
    return active if active is not None else DetectionProfile(name='region')


__all__ = [
    'confirmed_active_region_profile',
    'get_active_region_profile',
    'get_profiles',
    'region_profile_from_dict',
    'region_profile_from_file',
    'region_profile_or_neutral',
    'resolve_region_profile',
]
