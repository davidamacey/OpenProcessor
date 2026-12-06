"""GPU-arbiter deployment configuration.

Three deployment-specific facts live here as data rather than as
hardcoded logic: which GPU ids a training job may target (a
module-level allowed-ids frozenset), which docker containers to
stop/start to free GPUs for a run (a module-level container-name
tuple), and the name of the trainer container to probe for
reachability (a module-level constant). All three are host/deployment
facts, not generic training-pipeline logic, so they live here rather
than in the arbiter tick (``src/services/periodic/gpu_arbiter.py``).

**Default is permissive/empty, deliberately.** A generic OSS install has
no fixed GPU layout and no fixed set of sibling containers to coordinate
with, so:

- ``allowed_gpu_ids=frozenset()`` means *no restriction* — any GPU id the
  caller requests is accepted. A deployment that wants to pin training to
  specific GPUs (e.g. a two-GPU overlay restricting to ``{0, 2}``) sets
  this explicitly.
- ``containers=()`` means *nothing to stop/start* — GPU-arbiter container
  coordination becomes a no-op rather than an error when unconfigured
  (see ``tests/curation/test_gpu_arbiter_config.py``).

Every field is settable from the environment via
:meth:`GpuArbiterConfig.from_env` (``OP_GPU_ALLOWED_IDS``,
``OP_GPU_ARBITER_CONTAINERS``, ``OP_GPU_LABELS``, ``OP_TRAIN_DEFAULT_GPUS``),
which is what :func:`get_gpu_arbiter_config` builds the process-wide
default from — so a deployment pins its GPU policy in its env file, not
in code.

**GPU-scoped containers.** ``OP_GPU_ARBITER_CONTAINERS`` entries may
carry an optional GPU scope: ``name@2`` (single GPU) or ``name@0/2``
(``/`` separates ids within one entry's scope because ``,`` already
separates containers). A bare ``name`` is unscoped and keeps the
original semantics — stopped only when a claim spans more than one
GPU. A scoped container is stopped whenever the training claim
intersects its GPU set, regardless of claim size (see
:func:`src.domain.gpu_claims.containers_to_stop`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config.env import env_str
from src.config.footprint import HOME_FOOTPRINTS, footprint


def _parse_gpu_scope(name: str, raw_ids: str) -> frozenset[int]:
    """Parse the ``ids`` half of a ``name@ids`` container entry (``/``-separated)."""
    tokens = [t.strip() for t in raw_ids.split('/')]
    if not any(tokens):
        msg = f'OP_GPU_ARBITER_CONTAINERS entry {name!r} has an empty GPU scope after "@"'
        raise ValueError(msg)
    ids: set[int] = set()
    for token in tokens:
        if not token:
            continue
        try:
            gpu_id = int(token)
        except ValueError as exc:
            msg = (
                f'OP_GPU_ARBITER_CONTAINERS entry {name!r} has a non-integer GPU scope id {token!r}'
            )
            raise ValueError(msg) from exc
        if gpu_id < 0:
            msg = f'OP_GPU_ARBITER_CONTAINERS entry {name!r} has a negative GPU scope id {token!r}'
            raise ValueError(msg)
        ids.add(gpu_id)
    return frozenset(ids)


def _parse_container_gpus(raw: str) -> tuple[tuple[str, frozenset[int] | None], ...]:
    """Parse ``OP_GPU_ARBITER_CONTAINERS`` into ``(name, gpu_scope | None)`` pairs.

    ``,`` separates container entries; each entry is either a bare
    ``name`` (unscoped, ``None``) or ``name@ids`` where ``ids`` is
    ``/``-separated (``name@2``, ``name@0/2``).
    """
    entries: list[tuple[str, frozenset[int] | None]] = []
    for raw_entry in raw.split(','):
        entry = raw_entry.strip()
        if not entry:
            continue
        if '@' in entry:
            name, _, scope = entry.partition('@')
            name = name.strip()
            if not name:
                msg = f'OP_GPU_ARBITER_CONTAINERS entry {entry!r} is missing a container name'
                raise ValueError(msg)
            entries.append((name, _parse_gpu_scope(name, scope)))
        else:
            entries.append((entry, None))
    return tuple(entries)


def _parse_gpu_labels(raw: str) -> dict[int, str]:
    """Parse ``OP_GPU_LABELS`` (``id=label,id=label,...``) into ``{id: label}``."""
    labels: dict[int, str] = {}
    for raw_entry in raw.split(','):
        entry = raw_entry.strip()
        if not entry:
            continue
        if '=' not in entry:
            msg = f'OP_GPU_LABELS entry {entry!r} is missing "="'
            raise ValueError(msg)
        raw_id, _, label = entry.partition('=')
        raw_id = raw_id.strip()
        label = label.strip()
        if not label:
            msg = f'OP_GPU_LABELS entry {entry!r} has an empty label'
            raise ValueError(msg)
        try:
            gpu_id = int(raw_id)
        except ValueError as exc:
            msg = f'OP_GPU_LABELS entry {entry!r} has a non-integer GPU id {raw_id!r}'
            raise ValueError(msg) from exc
        if gpu_id < 0:
            msg = f'OP_GPU_LABELS entry {entry!r} has a negative GPU id {raw_id!r}'
            raise ValueError(msg)
        labels[gpu_id] = label
    return labels


def reject_arbiter_on_home_footprint() -> None:
    """Refuse to start with the Docker-socket arbiter named on a home footprint.

    ``tiny`` and ``small`` serve GPU claims with the home GPU sequencer, which needs no Docker socket; the arbiter
    overlay would give a container root-equivalent control of the host for nothing there. The choice is made once,
    from ``OP_FOOTPRINT`` (docs/design/deployment_profiles_plan.md section 6.4). Called at every process entry
    point next to the retired-env guard, so the overlay's worker, the API and the beat all stop on it.
    """
    if footprint() in HOME_FOOTPRINTS and env_str('OP_GPU_ARBITER_CONTAINERS').strip():
        msg = (
            f'OP_GPU_ARBITER_CONTAINERS is set on the {footprint()} footprint: the home GPU sequencer '
            'serves GPU claims there and the Docker-socket arbiter overlay is refused. Unset '
            'OP_GPU_ARBITER_CONTAINERS and do not start docker-compose.gpu-arbiter.yml.'
        )
        raise RuntimeError(msg)


@dataclass(frozen=True)
class GpuArbiterConfig:
    """Deployment facts for the GPU arbiter tick (:mod:`src.services.periodic.gpu_arbiter`).

    ``containers`` are stopped (in order) when a training/bake-off run
    claims all configured GPUs, and started (in the same order) when the
    run releases them. Empty by default — see module docstring.

    ``container_gpus`` is the parsed ``name -> gpu scope`` pairing (same
    order as ``containers``); ``None`` means unscoped (original
    "stop only on a multi-GPU claim" behavior). ``gpu_labels`` maps a
    GPU id to a human-readable card name for the served ``/train/gpus``
    options (unset ids just render as ``GPU {id}``). ``default_train_gpus``
    is the ``cuda_visible_devices`` value new training specs default to
    when the caller doesn't supply one.
    """

    allowed_gpu_ids: frozenset[int] = field(default_factory=frozenset)
    containers: tuple[str, ...] = ()
    container_gpus: tuple[tuple[str, frozenset[int] | None], ...] = ()
    gpu_labels: dict[int, str] = field(default_factory=dict)
    default_train_gpus: str | None = None
    bakeoff_host_gpus: str | None = None

    @classmethod
    def from_env(cls) -> GpuArbiterConfig:
        """Build a :class:`GpuArbiterConfig` from ``OP_*`` env vars.

        - ``OP_GPU_ALLOWED_IDS`` — comma-separated GPU ids a training /
          bake-off job may target (e.g. ``0,2``). Unset or empty keeps
          the permissive default (any id).
        - ``OP_GPU_ARBITER_CONTAINERS`` — comma-separated container names,
          each optionally scoped to specific GPU ids with ``name@ids``
          (``ids`` is ``/``-separated, e.g. ``vllm-server@2`` or
          ``vllm-server@0/2``). Scoped containers are stopped (in order)
          whenever a training claim intersects their GPU set; unscoped
          entries keep the original behavior (stopped only when a claim
          spans more than one GPU). Restarted (in the same order) when the
          run releases the GPUs. Unset/empty = nothing to coordinate.
        - ``OP_GPU_LABELS`` — comma-separated ``id=label`` pairs (e.g.
          ``0=RTX A6000,2=RTX A6000``) used to build human-readable
          ``/train/gpus`` option labels. Unset/empty = no labels (options
          fall back to ``GPU {id}``).
        - ``OP_TRAIN_DEFAULT_GPUS`` — the ``cuda_visible_devices`` value a
          new training spec defaults to when the caller omits it. Unset =
          derive from ``allowed_gpu_ids`` (see
          ``src.services.training.job_models.default_train_gpu_value``).
        - ``OP_BAKEOFF_HOST_GPUS`` — comma-separated *host* GPU ids the
          bake-off evaluator container is attached to (e.g. ``0``; distinct
          from ``OP_BAKEOFF_GPUS``, which is the evaluator's *container-local*
          id). When set, enqueueing a bake-off only stops containers whose
          configured GPU scope (:func:`containers_to_stop`) intersects this
          set, instead of stopping every configured container -- a bake-off
          on an idle GPU must not stop a service pinned to a different one.
          Unset = today's behavior (stop everything configured).

        A malformed ``OP_GPU_ALLOWED_IDS`` (non-integer or negative token),
        ``OP_GPU_ARBITER_CONTAINERS`` scope (non-integer or negative id, or
        an empty scope after ``@``), or ``OP_GPU_LABELS`` entry (missing
        ``=``, non-integer or negative id) raises ``ValueError`` rather than
        silently degrading — a typo in a GPU fence must not remove the
        fence.
        """
        raw_ids = env_str('OP_GPU_ALLOWED_IDS', '')
        ids: set[int] = set()
        for token in (t.strip() for t in raw_ids.split(',')):
            if not token:
                continue
            try:
                gpu_id = int(token)
            except ValueError as exc:
                msg = (
                    f'OP_GPU_ALLOWED_IDS must be a comma-separated list of GPU ids, got {raw_ids!r}'
                )
                raise ValueError(msg) from exc
            if gpu_id < 0:
                msg = f'OP_GPU_ALLOWED_IDS must not contain negative ids, got {raw_ids!r}'
                raise ValueError(msg)
            ids.add(gpu_id)
        container_gpus = _parse_container_gpus(env_str('OP_GPU_ARBITER_CONTAINERS', ''))
        containers = tuple(name for name, _ in container_gpus)
        gpu_labels = _parse_gpu_labels(env_str('OP_GPU_LABELS', ''))
        default_train_gpus = env_str('OP_TRAIN_DEFAULT_GPUS') or None
        bakeoff_host_gpus = env_str('OP_BAKEOFF_HOST_GPUS') or None
        return cls(
            allowed_gpu_ids=frozenset(ids),
            containers=containers,
            container_gpus=container_gpus,
            gpu_labels=gpu_labels,
            default_train_gpus=default_train_gpus,
            bakeoff_host_gpus=bakeoff_host_gpus,
        )

    def is_gpu_allowed(self, gpu_id: int) -> bool:
        """``True`` unless ``allowed_gpu_ids`` is non-empty and excludes it."""
        if not self.allowed_gpu_ids:
            return True
        return gpu_id in self.allowed_gpu_ids


_default_gpu_arbiter_config: GpuArbiterConfig | None = None


def get_gpu_arbiter_config() -> GpuArbiterConfig:
    """Module-level default ``GpuArbiterConfig`` instance.

    Built via :meth:`GpuArbiterConfig.from_env` on first use, so the
    ``OP_GPU_*`` env vars take effect for every
    consumer (the lifespan reconcile loop, training-job GPU validation,
    the bake-off router). Like the other ``OP_*`` config it is resolved
    once per process — set the env before startup.
    """
    global _default_gpu_arbiter_config  # noqa: PLW0603 - lazily-built module singleton
    if _default_gpu_arbiter_config is None:
        _default_gpu_arbiter_config = GpuArbiterConfig.from_env()
    return _default_gpu_arbiter_config
