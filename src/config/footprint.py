"""The footprint of this deployment (``OP_FOOTPRINT``), its layout (``OP_LAYOUT``) and the value table per footprint.

Python twin of ``scripts/lib/footprint.sh``, which holds the same table for the installer and the CLI;
``tests/test_footprint_tables.py`` keeps the two equal. Every number is a proposal until the
measurement wave replaces it (docs/design/deployment_profiles_plan.md sections 5.3, 5.4, 6.3, 7.1, 7.2;
docs/design/v080_rust/07_deployment_layouts_plan.md section 5). An empty cell means the footprint does not
set the key.
"""

from __future__ import annotations

from typing import Final

from src.config.env import env_bool, env_choice


FOOTPRINTS: Final = ('tiny', 'small', 'standard')
DEFAULT_FOOTPRINT: Final = 'standard'
HOME_FOOTPRINTS: Final = ('tiny', 'small')
"""The footprints that share one small card: they use the home GPU sequencer, never the Docker-socket arbiter."""
LAYOUTS: Final = ('home', 'scale')
"""The packaging: ``home`` runs the app's processes in one combined container, ``scale`` one container per queue."""
SMALL_MIN_FREE_MIB: Final = 11264
"""Free VRAM of the engine's card, in MiB, from which it is in the 12 GB class (the ``small`` profile). Twin of
``scripts/lib/footprint.sh``, as :data:`MINIMAL_MIN_FREE_MIB` is."""
MINIMAL_MIN_FREE_MIB: Final = 8192
"""Free VRAM from which a card holds the ``minimal`` profile."""

# key -> (tiny, small, standard)
TABLE: Final[dict[str, tuple[str, str, str]]] = {
    # standard stays at today's installer value (32) until lane 10's 8-versus-32 UI latency check
    # decides the cap (plan section 5.3); the compose default and env.template still say 8.
    'API_WORKERS_CAP': ('1', '2', '32'),
    # The compose default is 8; on home the one container holds the workers' memory too.
    'API_WORKERS_CAP_HOME': ('1', '2', '8'),
    'OP_HOME_BULK_CONCURRENCY': ('1', '3', '4'),
    'OP_HOME_FAST_CONCURRENCY': ('3', '3', '3'),
    'OP_HOME_MAX_MEMORY_PER_CHILD_KB': ('1200000', '1000000', '1200000'),
    # tiny: front 256, uvicorn 1024, worker 1536, worker-fast 1024, beat 512. small: 256, 1536, 3072, 1024, 512.
    # standard: front 256, 8 uvicorn processes at about 0.4 GiB, 4 bulk slots at the 1.2 GB child cap, 3 fast
    # slots, beat. The curation tier's two stream workers add 512m in the overlay.
    'OP_HOME_APP_MEM_LIMIT': ('4352m', '6400m', '12g'),
    'OP_HOME_BACKUP_MEM_LIMIT': ('768m', '2g', '2g'),
    'OP_HOME_ENGINE_MEM_RESERVATION': ('1g', '1536m', ''),
    'OP_PG_SHARED_BUFFERS': ('256MB', '512MB', '1GB'),
    'OP_PG_MAX_CONNECTIONS': ('64', '100', '400'),
    'OP_PG_MEM_LIMIT': ('1g', '2g', '4g'),
    'OP_PG_EFFECTIVE_CACHE_SIZE': ('2GB', '4GB', '3GB'),
    'OP_PG_WORK_MEM': ('4MB', '8MB', '16MB'),
    'OP_PG_MAINTENANCE_WORK_MEM': ('64MB', '256MB', '256MB'),
    'OP_VALKEY_MAXMEMORY': ('128mb', '256mb', '1gb'),
    'OP_VALKEY_MEM_LIMIT': ('256m', '512m', '2g'),
    'OP_DB_API_CONNECTIONS_TOTAL': ('16', '16', '128'),
    'OP_MODEL_ON_DEMAND': ('true', 'true', 'false'),
    'OP_MODEL_IDLE_UNLOAD_S': ('300', '300', '0'),
    'OP_STAGED_INGEST': ('true', 'false', 'false'),
    'OP_DEFAULT_TIERS': ('core,cropwright', 'core,cropwright', ''),
    'MIN_RAM_MIB': ('7168', '14336', '28672'),
    'MIN_FREE_VRAM_MIB': ('3277', '7168', '8192'),
    'AUTO_MIN_FREE_VRAM_MIB': ('3277', '7168', '14336'),
}


LIBRARY_RESIDENCY: Final = {'OP_MODEL_ON_DEMAND': 'true', 'OP_MODEL_IDLE_UNLOAD_S': '300'}
"""The residency of an install without the ``curation`` tier: every model loads on first use and unloads after 300 idle
seconds (docs/design/v080_rust/19_library_gpu_memory_plan.md, mechanism 1). Twin of ``LIBRARY_ON_DEMAND`` and
``LIBRARY_IDLE_UNLOAD_S`` in ``scripts/lib/footprint.sh``."""


def residency_for(tiers: str) -> dict[str, str]:
    """The ``.env`` lines the residency of an install with these tiers (comma or space separated) sets: the library
    residency when the list is recorded and has no ``curation`` tier, else none (the footprint's cells decide)."""
    listed = [t for t in tiers.replace(',', ' ').split() if t]
    return {} if not listed or 'curation' in listed else dict(LIBRARY_RESIDENCY)


def footprint() -> str:
    """``OP_FOOTPRINT``; ``standard`` when unset. An unknown value raises ``EnvError`` naming the variable."""
    return env_choice('OP_FOOTPRINT', FOOTPRINTS, DEFAULT_FOOTPRINT)


def layout_for(name: str) -> str:
    """The layout an install of footprint ``name`` has when it records none: ``tiny`` and ``small`` are ``home``,
    ``standard`` is ``scale`` (an install made before layouts existed keeps its shape)."""
    if name not in FOOTPRINTS:
        msg = f'unknown footprint {name!r} (known: {", ".join(FOOTPRINTS)})'
        raise ValueError(msg)
    return 'home' if name in HOME_FOOTPRINTS else 'scale'


def layout() -> str:
    """``OP_LAYOUT``; the layout of the footprint when unset. An unknown value raises ``EnvError`` naming the variable."""
    return env_choice('OP_LAYOUT', LAYOUTS, layout_for(footprint()))


def value(name: str, key: str) -> str:
    """The cell of ``key`` for footprint ``name`` (empty when the footprint does not set it)."""
    if name not in FOOTPRINTS:
        msg = f'unknown footprint {name!r} (known: {", ".join(FOOTPRINTS)})'
        raise ValueError(msg)
    return TABLE[key][FOOTPRINTS.index(name)]


def triton_on_demand() -> bool:
    """``OP_MODEL_ON_DEMAND``: Triton loads a model that is not preloaded when a client is about to call it. Unset,
    the compose default is ``false``; the installer writes the footprint's cell into ``.env``. A value that is not a boolean raises ``EnvError``."""
    return env_bool('OP_MODEL_ON_DEMAND', False)


def sequencer_enabled() -> bool:
    """Whether the home GPU sequencer serves the GPU claims: a home footprint (``tiny``, ``small``) whose Triton
    loads on demand, because the models the sequencer takes off the card for a job come back on the next call.
    ``standard`` uses the Docker-socket arbiter when its overlay is on."""
    return footprint() in HOME_FOOTPRINTS and triton_on_demand()


def staged_ingest() -> bool:
    """``OP_STAGED_INGEST``: a library's ingest reads only the detector and the library vector and leaves its faces and
    text for the ``faces`` and ``ocr`` scopes of the reprocess. Unset, the footprint's cell decides (``tiny`` true);
    a value that is not a boolean raises ``EnvError``."""
    return env_bool('OP_STAGED_INGEST', value(footprint(), 'OP_STAGED_INGEST') == 'true')
