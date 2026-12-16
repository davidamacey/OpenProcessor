"""In-memory registry of region :class:`~src.config.DetectionProfile`
instances, and resolution of the deployment's *active* region profile.

**Neutral by default.** An unconfigured deployment registers no profile:
:func:`get_active_region_profile` returns ``None``, ``GET /curation/methods``
advertises an empty ``detection_profile`` axis, and region detection (the
detection worker's cascade) stays off. Consumers must treat ``None`` as
"no region detection configured" and degrade cleanly.

The app ships with **no built-in region profile** and reads none from the environment: a
project's region profiles are config-store documents (``examples/region_profiles/`` holds worked
examples a person can create from the Region profiles screen), and the active one is the
project's activation. The upgrade imports the environment's profile a 0.7.0 install ran
(``OP_REGION_PROFILE_PATH``, ``OP_REGION_DETECTION_<FIELD>``) as the document
``deployment-default``, activated in each project that had none
(``src/services/settings_import/region_profile.py``).

A deployment's own startup code can still add a profile with :func:`register_profile`; every
registered profile is advertised and selectable by name, and the first one registered is the
default of a project with no activation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger


logger = get_logger(__name__)


if TYPE_CHECKING:
    from src.config import DetectionProfile

_REGISTRY: dict[str, DetectionProfile] = {}
_DEFAULT_NAME: str | None = None


def register_profile(profile: DetectionProfile, *, default: bool = False) -> None:
    """Register (or replace) a profile under its own ``name``.

    The first profile ever registered becomes the default automatically;
    pass ``default=True`` to make a later registration the default instead
    (e.g. an operator explicitly re-pointing the default region type).
    """
    global _DEFAULT_NAME  # noqa: PLW0603 - module-level registry, mirrors CurationConfig's singleton pattern
    _REGISTRY[profile.name] = profile
    if default or _DEFAULT_NAME is None:
        _DEFAULT_NAME = profile.name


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


def registered_profile_names() -> frozenset[str]:
    """The names of the code-registered profiles (no stored profiles)."""
    return frozenset(_REGISTRY)


def get_profiles() -> dict[str, DetectionProfile]:
    """Every registered profile, keyed by ``name`` -- code-registered
    plus every stored profile in the bound project's config-store
    snapshot."""
    return {**_REGISTRY, **_stored_profiles()}


def resolve_region_profile(profile_name: str | None) -> DetectionProfile | None:
    """The profile called ``profile_name``, or the active one when it is ``None``."""
    if profile_name is None:
        return get_active_region_profile()
    return get_profiles().get(profile_name)


def get_active_region_profile() -> DetectionProfile | None:
    """The deployment's active region profile.

    The config store's activation wins when set:
    ``'off'`` (explicit deactivation) returns ``None`` even if a
    code-registered default exists; a ``(name, revision)`` activation
    resolves against :func:`get_profiles` (code-registered or stored).
    With no activation recorded at all, falls back to the code-registered
    default, if any.
    """
    from src.services.config_store import get_config_store

    snapshot = get_config_store().current
    ref = snapshot.active_profile
    if ref == 'off':
        return None
    if ref is not None:
        name, revision = ref
        # serve the revision pinned at
        # activation time, not whatever `<name>`'s current doc says now --
        # a PUT after activation must not go live until a separate
        # activate call re-runs the for-activation checks.
        if (
            snapshot is not None
            and snapshot.active_profile_body is not None
            and snapshot.active_profile_body.name == name
        ):
            try:
                return region_profile_from_dict(
                    {**snapshot.active_profile_body.body, 'name': name}, source=name
                )
            except (TypeError, ValueError) as exc:
                logger.warning(
                    'active_region_profile_pinned_body_invalid', name=name, error=str(exc)
                )
                # a decode failure on the
                # pinned body must not fail open to the current
                # (possibly-draft) doc below either.
                return _REGISTRY.get(_DEFAULT_NAME) if _DEFAULT_NAME is not None else None
        if revision is not None:
            # N5 fix: the ref names a specific activated revision with no
            # pinned copy (a genuine 404 in `_resolve_active_body`,
            # distinct from "no revision to pin", which never reaches
            # here). `get_profiles().get(name)` would otherwise silently
            # serve the CURRENT, unvalidated stored profile under the
            # active name -- the B1 failure class. Only reuse it when it
            # genuinely IS that same revision; else fail closed to the
            # registered default and log loudly.
            stored_current = snapshot.profiles.get(name) if snapshot is not None else None
            if stored_current is not None and stored_current.revision == revision:
                profile = get_profiles().get(name)
                if profile is not None:
                    return profile
            logger.error('active_region_profile_pinned_body_missing', name=name, revision=revision)
            return _REGISTRY.get(_DEFAULT_NAME) if _DEFAULT_NAME is not None else None
        profile = get_profiles().get(name)
        if profile is not None:
            return profile
        # Activated id no longer exists (deleted stored profile) -- fall
        # through to the registered default rather than silently going dark.
    return _REGISTRY.get(_DEFAULT_NAME) if _DEFAULT_NAME is not None else None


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


def _reset_registry_for_tests() -> None:
    """Test-only escape hatch -- the module-level registry otherwise leaks
    across test cases."""
    global _DEFAULT_NAME  # noqa: PLW0603  # module-level cache set lazily
    _REGISTRY.clear()
    _DEFAULT_NAME = None


__all__ = [
    'confirmed_active_region_profile',
    'get_active_region_profile',
    'get_profiles',
    'region_profile_from_dict',
    'region_profile_from_file',
    'region_profile_or_neutral',
    'register_profile',
    'resolve_region_profile',
]
