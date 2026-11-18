"""Generic curation/labeling subsystem configuration.

Holds index names, filesystem roots and API-surface constants for the
`curation` namespace (see
``docs/design/curation_design_rationale.md`` §2.1).

``CurationConfig`` replaces module-level constants and hardcoded
enum values with typed, deployment-configurable settings.
Index *values* are deployment data (a given operator's OpenSearch may
already have data under different index names), so they live on this
dataclass rather than in code. ``IndexRole`` + ``index_name()``
(``src.config.curation_roles``) give a stable, typo-proof way to look a
configured index name up by its logical role; the bound-project accessors
live in ``src.config.curation_accessors``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.curation_roles import INDEX_ROLE_ATTR
from src.config.env import (
    env_bool,
    env_float,
    env_int,
    env_optional_path,
    env_optional_str,
    env_path,
    env_str,
)
from src.config.nested_limit import MAX_BOXES_PER_ITEM_DEFAULT_SPACE, NESTED_DOCS_LIMIT


if TYPE_CHECKING:
    from collections.abc import Mapping


# Minimum active-learning probe entropy (nats) for the 'all' review
# tab's catch-all clause. Before this, the tab matched on `exists
# probe_pred_entropy`, which after one probe run matches almost every
# non-holdout item -- a no-op filter in practice. Tune per-deployment;
# 1.0 nats is a reasonable default for a handful-of-classes cohort.
PROBE_ENTROPY_REVIEW_MIN = 1.0

# The engine's own limit on detectors per photo (INTERFACE section 8); the product
# setting ``OP_INGEST_MAX_DETECTORS`` may be lower, never higher.
MAX_INGEST_DETECTORS_LIMIT = 8


# Identity sentinel: "derive this path from ``state_dir``" (compared with
# ``is`` in ``CurationConfig.__post_init__``, never by value).
_FOLLOWS_STATE_DIR = Path('<follows state_dir>')
# "Take this from the ``default`` project's ``resources_for_new``" (an
# index name can never contain ``<``; the path is compared with ``is``).
_FROM_DEFAULT_PROJECT = '<from the default project>'
_FROM_DEFAULT_PROJECT_PATH = Path('<from the default project>')


def _tile_url(url: str) -> str:
    """``url`` when it is a tile template (``{z}``, ``{x}`` and ``{y}``); a deployment with a
    malformed one must not start and silently show a grey map."""
    if not all(token in url for token in ('{z}', '{x}', '{y}')):
        msg = f'OP_MAP_TILE_URL must contain {{z}}, {{x}} and {{y}}: {url!r}'
        raise ValueError(msg)
    return url


@dataclass(frozen=True)
class CurationConfig:
    """Index names, filesystem roots and API-surface config for curation.

    Defaults are the generic OSS names. A deployment with existing data
    under different names (e.g. a proprietary-dataset overlay)
    constructs its own instance — see the design rationale in
    ``docs/design/curation_design_rationale.md`` §2.1. That overlay
    is not part of this generic module.
    """

    # Index names are never configured by env: every project's names are
    # ``{OP_PROJECT_INDEX_PREFIX}{slug}__{role}`` (``resources_for_new``),
    # resolved from the bound project. These fields exist so a caller can
    # construct an explicit ``CurationConfig`` (unit tests, one-off tools);
    # ``get_curation_config()`` always answers from the bound project. Left
    # unset, an explicit instance takes the ``default`` project's names and
    # data paths from ``resources_for_new`` (see __post_init__) -- there is
    # no second naming path.
    images_index: str = _FROM_DEFAULT_PROJECT
    items_index: str = _FROM_DEFAULT_PROJECT

    class_registry_path: Path = _FROM_DEFAULT_PROJECT_PATH
    # Optional deployment-supplied VLM PromptPack (see
    # ``src.services.labeling.vlm_prompts.PromptPack.from_json`` and
    # ``docs/design/curation_design_rationale.md``'s PromptPack section).
    # ``None`` (the default) means "use the generic built-in pack" —
    # unlike the other paths on this dataclass there is no on-disk
    # default to fall back to, since most deployments never need one.
    prompt_pack_path: Path | None = None
    # Additional selectable packs (OP_PROMPT_PACK_PATHS, comma-separated),
    # advertised on GET /methods alongside the default pack and the
    # built-in generic pack; chosen per run / via the settings default.
    prompt_pack_paths: tuple[Path, ...] = ()
    source_root: Path = Path('./data/images')
    export_root: Path = _FROM_DEFAULT_PROJECT_PATH
    # ST-4: keep-last retention for auto-named (timestamped) export dirs
    # under export_root. 0 = keep all. Never touches custom-named exports,
    # the `current` symlink target, or any dir pinned by a job/run/bake-off.
    export_keep_last: int = 5
    source_path_aliases: Mapping[str, Path] = field(default_factory=dict)
    # OP_PHOTO_PATH_URL: the Rust front's internal listener; empty where nothing needs it.
    photo_path_url: str = ''
    state_dir: Path = Path('/var/lib/openprocessor')
    crop_cache_dir: Path = Path('/dev/shm/openprocessor_crops')  # nosec B108 — intentional tmpfs cache
    # ST-1: crop-cache prune threshold. write_crop_cache had no cap, so a
    # tmpfs mount without an OS-level size limit grows unbounded. 0 disables
    # pruning (op.periodic.cache_prune becomes a no-op).
    # One cap over every project's directory under crop_cache_dir; an evicted
    # crop is a cache miss (re-cropped from the source image), not an error.
    crop_cache_max_bytes: int = 3 * 1024**3
    # Long-side caps in pixels. 0 = off (the crop at source size, the VLM payload at
    # crop_bytes.VLM_CROP_SIZE).
    crop_max_side: int = 0
    vlm_crop_max_side: int = 0
    # BA-1: server-managed, content-addressed root for uploaded image
    # bytes (POST /ingest/upload). Added to _configured_roots() (see
    # image_serving.py) so the path guards accept it. Default lives
    # under state_dir, following the crop_cache_dir precedent for a
    # server-owned data directory that isn't a mounted source archive.
    upload_root: Path = _FROM_DEFAULT_PROJECT_PATH

    # BA-2/BA-5: /ingest/upload + /ingest/batch request limits, served on
    # GET /ingest/config so a client never has to hardcode them.
    upload_max_images_per_request: int = 128
    upload_max_bytes_per_request: int = 512 * 1024 * 1024  # 512 MiB
    upload_accepted_extensions: tuple[str, ...] = ('.jpg', '.jpeg', '.png')
    batch_max_items_per_request: int = 512

    # POST /search/image: the query picture is decoded and encoded per request, so it has its own
    # byte cap (read before any decode) and a decoded-pixel cap (read from the header), far below
    # the ingest limits.
    search_image_max_bytes: int = 20 * 1024 * 1024  # 20 MiB
    search_image_max_pixels: int = 50_000_000  # 50 MP

    api_prefix: str = '/curation'
    api_tag: str = 'Curation'

    # The map page's raster tiles. The BROWSER fetches them from this URL, so each tile request
    # tells the tile server which area is on screen: point it at a self-hosted tile server to keep
    # locations on the LAN. Placeholders {z}/{x}/{y} are required.
    map_tile_url: str = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
    map_tile_attribution: str = '© OpenStreetMap contributors'

    embedding_dim: int = 512
    encoder_embedding_dim: int = 1024

    hnsw_ef_construction: int = 128
    hnsw_m: int = 16

    # Bake-off harness (src/routers/curation/bakeoff.py,
    # scripts/curation/bakeoff/). Previously hardcoded to owner-private
    # absolute paths -- one of which named the location of a
    # licensed proprietary image corpus and must never appear in this repo
    # as a literal string. jobs/out mirror the state_dir/training_staging
    # precedent below; eval_root is a data root, so it mirrors
    # source_root/export_root instead.
    bakeoff_eval_root: Path = _FROM_DEFAULT_PROJECT_PATH

    # Searchable per-item text (src/domain/item_text.py): the
    # region worker stores every OCR line read on the item crop. Effective
    # only when the active region profile names an OCR pipeline model.
    item_text_enabled: bool = True
    # Lines below this recognition score are not stored. 0.5 is PaddleOCR's
    # own ``drop_score`` default for its end-to-end system.
    item_text_min_confidence: float = 0.5

    # Browser-reachable MLflow base URL (e.g. ``https://mlflow.example.com``).
    # The trainer only ever sees ``MLFLOW_TRACKING_URI``, a container
    # hostname (e.g. ``http://curation-mlflow:5000``) unreachable from a
    # browser -- ``src/services/training/jobs.py`` rewrites the served
    # ``mlflow_run_url`` to use the public MLflow base instead: this URL
    # verbatim when set, else <request host>:``mlflow_port``
    # (``src.services.resource_links.service_url``); ``None`` outside a
    # request, never the internal hostname.
    mlflow_public_url: str | None = None

    # Browser-reachable monitoring UIs, served on ``GET /settings`` as
    # ``resource_links``; an explicit URL is served verbatim (reverse proxy).
    grafana_url: str | None = None
    prometheus_url: str | None = None
    dashboards_url: str | None = None
    # Host ports the services are published on (compose defaults; 0 =
    # disabled). Unset URLs are derived as <request host>:<port>.
    grafana_port: int = 4605
    prometheus_port: int = 4604
    dashboards_port: int = 4608
    mlflow_port: int = 4609
    # Gateway mode (``OP_GATEWAY_SUBPATHS``): the frontend's nginx serves the
    # four UIs under /grafana/, /prometheus/, /dashboards/ and /mlflow/ on its
    # one published port, so their unset URLs are served path-relative instead
    # of <request host>:<port> (``src.services.resource_links.service_url``).
    gateway_subpaths: bool = False

    # Confidence floor gating the item wire's `probe_actionable` field
    # (see `src.services.curation.wire.serialize_item` and
    # `docs/design/curation_api_contract.md`). `probe_actionable` is true
    # only when the probe disagrees with the item's current class AND
    # the probe's top-1 posterior (`probe_pred_confidence`) is at least
    # this floor -- offering "accept model's class" when the probe itself
    # is barely more confident than a coin flip would be misleading.
    #
    # **Confidence, not entropy, is the gating signal.** `probe_pred_entropy`
    # (see `src.services.curation.probe_predictions`) is a raw Shannon
    # entropy in nats, bounded by `log(nc)` where `nc` is the probe
    # checkpoint's class count -- a value that varies across probe
    # versions/class-subsets and is not stored per item. A fixed threshold
    # against it would silently drift stricter or looser as `nc` changes.
    # `probe_pred_confidence` (the top-1 posterior after the sum-to-1
    # normalization in `probe_models._summarize_prediction_raw`) is always
    # in `[0, 1]` by construction regardless of `nc`, and is written in the
    # same bulk update as `probe_pred_class` (see `run_probe_inference`), so
    # it is reliably present whenever the probe has scored an item. 0.5
    # means the probe's top class holds a majority of the posterior mass --
    # a deployment-tunable bar, not a magic number.
    probe_actionable_min_confidence: float = 0.5

    # The most boxes one region-box write may carry (PUT .../regions, batch PUT, batch_box_state
    # targets), served on /health and /regions/vocabulary as
    # region_profile.limits.max_boxes_per_write. It is bounded by the nested-document limit of
    # one item document (OpenSearch k-NN issue 3623; src/config/nested_limit.py): a value above
    # the bound is refused at startup. The exact per-item check happens at write time
    # (src/domain/nested_limit.py) and also counts further box spaces and assist attributes.
    region_max_boxes_per_write: int = MAX_BOXES_PER_ITEM_DEFAULT_SPACE

    # The frame engine (native/frame_engine/) decodes every photo once and builds the detector letterbox,
    # the PE squares, the blur sums and the crop JPEGs. On by default (the installer writes 0 for
    # profiles whose card has no room for it, which runs the host stage instead).
    ingest_gpu_decode: bool = True

    # The most detectors one ingest profile may list (the engine takes at most
    # ``MAX_INGEST_DETECTORS_LIMIT``). Read by Python only; every detector adds one
    # model call per photo.
    ingest_max_detectors: int = 4

    # --- Project-scoped fields (see ``PROJECT_SCOPED_FIELDS`` in
    # ``src.config.curation_accessors`` and
    # the project-isolation design §2.2/§3.3).
    # No env var sets any project-scoped field: ``get_curation_config()``
    # resolves them from the bound project's persisted resources. The
    # defaults only shape an explicitly constructed ``CurationConfig``
    # (unit tests, one-off tools). The two state paths follow
    # ``state_dir`` unless set explicitly (see __post_init__), so a config
    # built with ``state_dir=tmp`` never points at the real location.
    project_slug: str = 'default'
    project_state_dir: Path = _FOLLOWS_STATE_DIR
    bakeoff_results_dir: Path = _FOLLOWS_STATE_DIR
    mlflow_experiment: str = 'openprocessor'
    model_prefix: str = ''

    def __post_init__(self) -> None:
        if not 1 <= self.ingest_max_detectors <= MAX_INGEST_DETECTORS_LIMIT:
            msg = (
                f'OP_INGEST_MAX_DETECTORS={self.ingest_max_detectors} is outside '
                f'1..{MAX_INGEST_DETECTORS_LIMIT}: the engine runs at most '
                f'{MAX_INGEST_DETECTORS_LIMIT} detectors on a photo'
            )
            raise ValueError(msg)
        if not 1 <= self.region_max_boxes_per_write <= MAX_BOXES_PER_ITEM_DEFAULT_SPACE:
            msg = (
                f'OP_REGION_MAX_BOXES_PER_WRITE={self.region_max_boxes_per_write} is outside '
                f'1..{MAX_BOXES_PER_ITEM_DEFAULT_SPACE}: an item document with '
                f'{NESTED_DOCS_LIMIT} or more nested documents (each box takes two: the box and '
                "its vector) is read back with another document's vectors, "
                'https://github.com/opensearch-project/k-NN/issues/3623'
            )
            raise ValueError(msg)
        unset_indexes = [
            attr
            for attr in INDEX_ROLE_ATTR.values()
            if getattr(self, attr) == _FROM_DEFAULT_PROJECT
        ]
        unset_paths = [
            attr
            for attr in _DEFAULT_PROJECT_PATH_FIELDS
            if getattr(self, attr) is _FROM_DEFAULT_PROJECT_PATH
        ]
        if unset_indexes or unset_paths:
            from src.config.projects import DEFAULT_SLUG, resources_for_new

            resources = resources_for_new(DEFAULT_SLUG, self)
            role_of = {attr: role for role, attr in INDEX_ROLE_ATTR.items()}
            for attr in unset_indexes:
                object.__setattr__(self, attr, resources.indexes[role_of[attr]])
            for attr in unset_paths:
                object.__setattr__(self, attr, getattr(resources, attr))
        if self.project_state_dir is _FOLLOWS_STATE_DIR:
            object.__setattr__(self, 'project_state_dir', self.state_dir)
        if self.bakeoff_results_dir is _FOLLOWS_STATE_DIR:
            object.__setattr__(self, 'bakeoff_results_dir', self.state_dir / 'bakeoff_jobs')

    @classmethod
    def from_env(cls, prefix: str = 'OP_') -> CurationConfig:
        """Build a :class:`CurationConfig` from ``{prefix}*`` env vars.

        Every field is optional; unset env vars fall back to the
        dataclass default. This is the OSS-facing override mechanism —
        deployment-specific overlays (like a future proprietary-dataset
        profile) are expected to construct the dataclass directly
        instead.
        """
        defaults = cls()

        def _str(name: str, default: str) -> str:
            return env_str(f'{prefix}{name}', default)

        def _path(name: str, default: Path) -> Path:
            return env_path(f'{prefix}{name}', default)

        def _optional_path(name: str, default: Path | None) -> Path | None:
            return env_optional_path(f'{prefix}{name}') or default

        def _optional_str(name: str, default: str | None) -> str | None:
            return env_optional_str(f'{prefix}{name}') or default

        def _int(
            name: str, default: int, *, minimum: int | None = None, maximum: int | None = None
        ) -> int:
            return env_int(f'{prefix}{name}', default, minimum=minimum, maximum=maximum)

        def _float(name: str, default: float) -> float:
            return env_float(f'{prefix}{name}', default)

        def _bool(name: str, default: bool) -> bool:
            return env_bool(f'{prefix}{name}', default)

        return cls(
            prompt_pack_path=_optional_path('PROMPT_PACK_PATH', defaults.prompt_pack_path),
            prompt_pack_paths=tuple(
                Path(part.strip())
                for part in _str('PROMPT_PACK_PATHS', '').split(',')
                if part.strip()
            )
            or defaults.prompt_pack_paths,
            source_root=_path('SOURCE_ROOT', defaults.source_root),
            export_keep_last=_int('EXPORT_KEEP_LAST', defaults.export_keep_last),
            source_path_aliases=_parse_source_path_aliases(
                _str('SOURCE_PATH_ALIASES', ''), defaults.source_path_aliases
            ),
            photo_path_url=_str('PHOTO_PATH_URL', defaults.photo_path_url),
            state_dir=_path('STATE_DIR', defaults.state_dir),
            crop_cache_dir=_path('CROP_CACHE_DIR', defaults.crop_cache_dir),
            crop_cache_max_bytes=_int('CROP_CACHE_MAX_BYTES', defaults.crop_cache_max_bytes),
            crop_max_side=_int('CROP_MAX_SIDE', defaults.crop_max_side),
            vlm_crop_max_side=_int('VLM_CROP_MAX_SIDE', defaults.vlm_crop_max_side),
            upload_max_images_per_request=_int(
                'UPLOAD_MAX_IMAGES_PER_REQUEST', defaults.upload_max_images_per_request
            ),
            upload_max_bytes_per_request=_int(
                'UPLOAD_MAX_BYTES_PER_REQUEST', defaults.upload_max_bytes_per_request
            ),
            upload_accepted_extensions=tuple(
                e.strip().lower()
                for e in _str(
                    'UPLOAD_ACCEPTED_EXTENSIONS', ','.join(defaults.upload_accepted_extensions)
                ).split(',')
                if e.strip()
            ),
            batch_max_items_per_request=_int(
                'BATCH_MAX_ITEMS_PER_REQUEST', defaults.batch_max_items_per_request
            ),
            search_image_max_bytes=_int('SEARCH_IMAGE_MAX_BYTES', defaults.search_image_max_bytes),
            search_image_max_pixels=_int(
                'SEARCH_IMAGE_MAX_PIXELS', defaults.search_image_max_pixels
            ),
            api_prefix=_str('API_PREFIX', defaults.api_prefix),
            api_tag=_str('API_TAG', defaults.api_tag),
            map_tile_url=_tile_url(_str('MAP_TILE_URL', defaults.map_tile_url)),
            map_tile_attribution=_str('MAP_TILE_ATTRIBUTION', defaults.map_tile_attribution),
            mlflow_public_url=_optional_str('MLFLOW_PUBLIC_URL', defaults.mlflow_public_url),
            grafana_url=_optional_str('GRAFANA_URL', defaults.grafana_url),
            prometheus_url=_optional_str('PROMETHEUS_URL', defaults.prometheus_url),
            dashboards_url=_optional_str('DASHBOARDS_URL', defaults.dashboards_url),
            grafana_port=_int('GRAFANA_PORT', defaults.grafana_port),
            prometheus_port=_int('PROMETHEUS_PORT', defaults.prometheus_port),
            dashboards_port=_int('DASHBOARDS_PORT', defaults.dashboards_port),
            mlflow_port=_int('MLFLOW_PORT', defaults.mlflow_port),
            gateway_subpaths=_bool('GATEWAY_SUBPATHS', defaults.gateway_subpaths),
            embedding_dim=_int('EMBEDDING_DIM', defaults.embedding_dim),
            encoder_embedding_dim=_int('ENCODER_EMBEDDING_DIM', defaults.encoder_embedding_dim),
            hnsw_ef_construction=_int('HNSW_EF_CONSTRUCTION', defaults.hnsw_ef_construction),
            hnsw_m=_int('HNSW_M', defaults.hnsw_m),
            item_text_enabled=_bool('ITEM_TEXT_ENABLED', defaults.item_text_enabled),
            item_text_min_confidence=_float(
                'ITEM_TEXT_MIN_CONFIDENCE', defaults.item_text_min_confidence
            ),
            probe_actionable_min_confidence=_float(
                'PROBE_ACTIONABLE_MIN_CONFIDENCE', defaults.probe_actionable_min_confidence
            ),
            region_max_boxes_per_write=_int(
                'REGION_MAX_BOXES_PER_WRITE', defaults.region_max_boxes_per_write
            ),
            ingest_gpu_decode=_bool('INGEST_GPU_DECODE', defaults.ingest_gpu_decode),
            ingest_max_detectors=_int(
                'INGEST_MAX_DETECTORS',
                defaults.ingest_max_detectors,
                minimum=1,
                maximum=MAX_INGEST_DETECTORS_LIMIT,
            ),
        )


def _parse_source_path_aliases(raw: str, default: Mapping[str, Path]) -> Mapping[str, Path]:
    """Parse ``OP_SOURCE_PATH_ALIASES`` into ``{alias: root}``.

    Two accepted shapes: a JSON object (``{"archive": "/data/archive"}``)
    or a comma-separated ``alias=path`` list
    (``archive=/data/archive,nightly=/data/nightly``). Empty/unset keeps
    ``default``. Anything malformed raises ``ValueError`` — a silently
    dropped alias would 404 every image served through it.
    """
    raw = raw.strip()
    if not raw:
        return default
    pairs: dict[str, str]
    if raw.startswith('{'):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            msg = f'OP_SOURCE_PATH_ALIASES is not valid JSON: {exc}'
            raise ValueError(msg) from exc
        if not isinstance(loaded, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in loaded.items()
        ):
            msg = 'OP_SOURCE_PATH_ALIASES JSON must be an object of string alias -> string path'
            raise ValueError(msg)
        pairs = loaded
    else:
        pairs = {}
        for entry in (e.strip() for e in raw.split(',')):
            if not entry:
                continue
            alias, sep, path = entry.partition('=')
            if not sep:
                msg = f'OP_SOURCE_PATH_ALIASES entry {entry!r} must be alias=path'
                raise ValueError(msg)
            pairs[alias.strip()] = path.strip()
    aliases: dict[str, Path] = {}
    for alias, path in pairs.items():
        if not alias or not path or '/' in alias:
            msg = f'OP_SOURCE_PATH_ALIASES has an invalid alias/path pair: {alias!r}={path!r}'
            raise ValueError(msg)
        aliases[alias] = Path(path)
    return aliases


_DEFAULT_PROJECT_PATH_FIELDS = (
    'class_registry_path',
    'export_root',
    'upload_root',
    'bakeoff_eval_root',
)
