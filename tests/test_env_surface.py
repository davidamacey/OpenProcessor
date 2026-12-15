"""Guard against a documentation/reality mismatch (see
docs/design/curation_design_rationale.md): ``env.template`` used to document *zero*
curation vars while the code read over a hundred ``OP_*`` env vars, and
there is no mechanism to keep the two in sync as new ones get added.

Two directions:

1. Every ``OP_*`` literal passed to ``os.environ.get(...)``/``os.getenv(...)`` or a ``src.config.env`` ``env_*(...)`` reader
   anywhere under :data:`_SCANNED_ROOTS`, PLUS every var implied by the
   ``from_env``-driven config dataclasses (``CurationConfig``,
   ``DetectionProfile``, ``BakeoffProfile``), must appear somewhere in
   ``env.template`` (commented out is fine -- this repo's convention is to
   ship every optional var pre-commented with its default).
2. Every ``OP_*``-shaped token in ``env.template`` must correspond to a
   real var read somewhere in the code (catches documenting a var that
   was renamed/removed and never updated).

``DetectionProfile``/``BakeoffProfile`` are documented via a 2-3-example +
"see the dataclass" pattern rather than enumerating every field -- their
prefixes are allowlisted for direction 1 with that reason.
"""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path
from typing import Any

from scripts.curation.bakeoff.profile import BakeoffProfile
from src.config.detection_profile import DetectionProfile
from src.config.retired_env import RETIRED_ENV


REPO_ROOT = Path(__file__).resolve().parents[1]

_DIRECT_ENV_RE = re.compile(
    r'(?:os\.(?:environ\.get|getenv)|env_(?:str|optional_str|int|float|bool|path|optional_path|raw|is_set|choice))'
    r"\(\s*['\"](OP_[A-Z0-9_]+)['\"]"
)

# A variable named once in a module-level ``<NAME>_ENV`` or ``<NAME>_VAR`` constant (``= 'OP_...'``) and
# read through it (``env_int(REFRESH_INTERVAL_ENV, ...)``, ``env_bool(UPLOAD_DIRECT_VAR)``).
_ENV_CONSTANT_RE = re.compile(
    r"^[A-Z0-9_]*_(?:ENV|VAR)(?::\s*Final)?\s*=\s*['\"](OP_[A-Z0-9_]+)['\"]", re.M
)

# First-party Python this repo ships. ``docker/`` holds the side-car container
# sources (the trainer watcher, the test-harness fakes) -- they are not
# importable from ``src/`` but they read ``OP_*`` vars a deployment has to set,
# so leaving them unscanned would let the trainer's whole env surface drift out
# of env.template unnoticed.
_SCANNED_ROOTS = ('src', 'scripts', 'docker', 'export')

# The Rust server reads settings through ``op_config::Env``: a literal passed to ``get``, ``require``,
# ``raw``, ``int``, ``float`` or ``boolean`` (``env.require::<u16>("OP_X")``), or a ``const NAME: &str = "OP_X"`` the crate keeps
# its key names in. Only code outside tests counts: a file under ``tests/`` is skipped, and a
# source file is cut at its trailing ``#[cfg(test)]`` module, whose literals are fixtures.
_RUST_ENV_READ_RE = re.compile(
    r'\.(?:get|require|raw|int|float|boolean)(?:::<[^>(]*>)?\(\s*"(OP_[A-Z0-9_]+)"'
)
_RUST_ENV_CONSTANT_RE = re.compile(
    r"\bconst\s+[A-Z0-9_]+\s*:\s*&(?:'static\s+)?str\s*=\s*\"(OP_[A-Z0-9_]+)\""
)
_RUST_SKIP_DIRS = {'target', 'tests'}

# Prefixes documented via a "2-3 examples + see the dataclass" convention
# rather than one env.template line per field (DetectionProfile has ~30
# fields) -- direction 1 (code -> env.template) is
# allowlisted for these; direction 2 (env.template -> code) still checks
# every literal env.template actually spells out.
_PATTERN_DOCUMENTED_PREFIXES = (
    'OP_INGEST_PRIMARY_',
    'OP_INGEST_SECONDARY_',
    'OP_REGION_DETECTION_',
    'OP_BAKEOFF_PROFILE_',
)

# Vars read by code but intentionally not surfaced in env.template. Keep this real -- if
# something lands here, document why.
_CODE_SIDE_ALLOWLIST: dict[str, str] = {
    # A secret the wave's evaluation scripts read from the caller's shell (scripts/bench/library_eval_video.py
    # --transcribe-url); never a runtime setting and never written to a template.
    'OP_EVAL_TRANSCRIBE_TOKEN': 'the evaluation scripts read it from the shell, as a secret',
    # The one password the gate kits give the people they make on a test stack (scripts/bench/_test_password.py);
    # a kit setting for closed test networks, documented in INSTALLATION.md, never a runtime setting.
    'OP_TEST_PASSWORD': 'the gate kits read it from the shell; it is documented in INSTALLATION.md',
    # The SQL audit's load plan reads the target and the sign-in it logs in with from the caller's shell
    # (scripts/bench/sqlaudit/load/locustfile.py, its docstring lists them); credentials and a test target, never a
    # runtime setting.
    'OP_LOAD_HOST': 'the load plan reads its target from the shell',
    'OP_LOAD_PROJECT': 'the load plan reads its project slug from the shell',
    'OP_LOAD_API_KEY': 'the load plan reads its API key from the shell, as a secret',
    'OP_LOAD_EMAIL': 'the load plan reads its sign-in from the shell',
    'OP_LOAD_PASSWORD': 'the load plan reads its password from the shell, as a secret',
    # Set by the combined `api` container itself, never by a person: compose derives the tier flag from the
    # installed profiles and each member's s6 run script (docker/app/s6-rc.d/*/run) names its own key file
    # and log source.
    'OP_SERVICE_KEY_FILE': 'a member run script of the combined api container names its own key file',
    'OP_LOG_SOURCE': 'a member run script of the combined api container names itself in its log lines',
    'OP_HOME_CURATION': 'compose derives it from the installed tiers for the combined api container',
    # Developer-tooling switches read by the commit hooks and the wave runner (scripts/codegen/cargo_affected.py,
    # scripts/codegen/check_kernel_writer.py), set in a shell; never a deployment setting.
    'OP_CARGO_SCOPE': 'the wave runner sets it for the scoped cargo hooks; a developer switch, not a setting',
    'OP_KERNEL_LANE': 'the wave lane table names the one lane that may change kernels; a developer switch',
}

# Tokens that look like OP_* but are prose/pattern placeholders in
# env.template, not real env vars a user would set verbatim.
_TEMPLATE_SIDE_ALLOWLIST = {
    'OP_',  # pattern-prefix mentions, e.g. "Pattern: OP_INGEST_PRIMARY_<ATTR>"
    'OP_DETECTION_',  # the retired prefix, named in the migration note
    'OP_INGEST_PRIMARY_',
    'OP_INGEST_SECONDARY_',
    'OP_REGION_DETECTION_',
    'OP_BAKEOFF_PROFILE_',
    # G-06: compose-only var -- docker-compose.yml's own
    # ${OP_SOURCE_ROOT_HOST:-./data/source} interpolation is the reader,
    # not Python code. OP_SOURCE_ROOT (the in-container path it feeds)
    # IS read by src/config/curation.py and stays subject to this check.
    'OP_SOURCE_ROOT_HOST',
    # shell/compose-only var: deploy/compose/docker-compose.data-dir.yml's ${OP_DATA_DIR} and scripts/lib/data_dir.sh
    # (the CLI's start check) are the readers, not Python code.
    'OP_DATA_DIR',
    # shell-only var: the `openprocessor` CLI and setup-openprocessor.sh (repo root, outside the scanned roots) read it
    # and write docker-compose.source-roots.yml from it; compose then feeds the services' own OP_SOURCE_PATH_ALIASES.
    'OP_SOURCE_EXTRA_ROOTS',
    # shell-only var: scripts/lib/segmenter_weights.sh (fetch_segmenter_weights) reads it as the default
    # source of the SAM 3 files, not Python code.
    'OP_SEGMENTER_WEIGHTS_SOURCE',
    # compose-only var: every secret mount's ${OP_SECRETS_DIR:-./secrets} interpolation is the reader,
    # so a git worktree can share the main checkout's secrets folder.
    'OP_SECRETS_DIR',
    # compose-only var: `backup-worker`'s ${OP_BACKUP_DIR:-./library-backup} mount is the reader (the folder of
    # the default backup target); `./openprocessor backup init` creates it in shell.
    'OP_BACKUP_DIR',
    # shell/compose-only var: deploy/compose/docker-compose.backup-nas.yml's ${OP_BACKUP_NAS_DIR} and scripts/lib/backup_nas.sh
    # (the start check) are the readers, not Python code.
    'OP_BACKUP_NAS_DIR',
    # compose-only vars -- docker-compose.yml's own
    # ${OP_IMAGE_REPO:-davidamacey}/openprocessor:${OP_IMAGE_TAG:-latest}
    # interpolation is the reader, not Python code (see fresh-start E2E
    # findings 2026-09-25).
    'OP_IMAGE_REPO',
    'OP_IMAGE_TAG',
    # Installer plan §3.2/§7: compose-only vars -- each
    # per-service image override and the bind-address prefix are read by
    # docker-compose.yml's own ${VAR:-default} interpolation, not Python
    # code.
    'OP_API_IMAGE',
    'OP_SERVER_IMAGE',
    'OP_TRITON_IMAGE',
    'OP_ML_IMAGE',
    'OP_MEDIA_REMUX_CONCURRENCY',
    'OP_MEDIA_TRANSCODE_CONCURRENCY',
    # The video engine and its media-analyse worker (docker-compose.yml's own ${VAR:-default} interpolation
    # and docker/video-engine/entrypoint.sh in the container read them, not Python code).
    'OP_MEDIA_ANALYSE_CONCURRENCY',
    'OP_VIDEO_ENGINE_IMAGE',
    'OP_VIDEO_ENGINE_SLOTS',
    'OP_VIDEO_ENGINE_FRESH_SLOTS',
    'OP_VIDEO_DETECTOR_PRECISION',
    # The Cropwright https listener: frontend/docker-entrypoint.sh reads it in the container.
    'OP_TLS_HSTS',
    # Computed by docker-compose.yml from the bind addresses and handed to the UI gateway and the phone-upload
    # service, which read them in their start scripts; env.template names them to say they are not settings.
    'OP_UI_PUBLISH_ADDRESS',
    'OP_PHONE_UPLOAD_PUBLISH_ADDRESS',
    'OP_EXPORT_IMAGE',
    'OP_SEGMENTER_IMAGE',
    'OP_FRAME_ENGINE_IMAGE',
    'OP_POSTGRES_IMAGE',
    'OP_TRAINER_IMAGE',
    'OP_LIBRARY_RENDER_IMAGE',
    'OP_BIND_ADDRESS',
    'OP_UI_BIND_ADDRESS',
    # deploy/compose/docker-compose.gpu-clustering.yml's own device pin (make cluster-gpu).
    'OP_CLUSTER_GPU_DEVICE',
    # deploy/compose/docker-compose.docs.yml's own ${OP_DOCS_IMAGE:-...} interpolation is the reader.
    'OP_DOCS_IMAGE',
    # The Cropwright service's own ${VAR:-default} interpolation in docker-compose.yml (and
    # frontend/docker-entrypoint.sh in the container) reads these, not Python code.
    'OP_CROPWRIGHT_IMAGE',
    'OP_CROPWRIGHT_BIND_ADDRESS',
    'OP_CROPWRIGHT_PORT',
    'OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB',
    'OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB',
    # `openprocessor vlm use` waits for the VLM; read by scripts/lib/vlm_switch.sh (bash).
    'OP_VLM_WAIT_S',
    'OP_VLM_POLL_S',
    # Control plane: read by docker-compose.yml's own ${VAR:-default} interpolation (the Postgres,
    # Valkey and Celery services).
    'OP_PG_MAX_CONNECTIONS',
    'OP_PG_SHARED_BUFFERS',
    'OP_PG_EFFECTIVE_CACHE_SIZE',
    'OP_PG_WORK_MEM',
    'OP_PG_MAINTENANCE_WORK_MEM',
    'OP_PG_MEM_LIMIT',
    'OP_VALKEY_MAXMEMORY',
    'OP_VALKEY_MEM_LIMIT',
    'OP_UID',
    'OP_GID',
    # The one host folder for downloaded model files: docker-compose.yml's own ${OP_MODEL_CACHE_DIR:-./cache}
    # bind mounts and the installer / scripts/lib/bind_dirs.sh (bash) read it, not Python code.
    'OP_MODEL_CACHE_DIR',
    'OP_JOBS_CONCURRENCY',
    'OP_JOBS_MAX_MEMORY_PER_CHILD_KB',
    'OP_JOBS_MEM_LIMIT',
    # The phone upload drain's worker (docker-compose.yml `phone-ingest-worker`): its concurrency, recycle
    # threshold and memory limit, as for the jobs worker above.
    'OP_PHONE_INGEST_CONCURRENCY',
    'OP_PHONE_INGEST_MAX_MEMORY_PER_CHILD_KB',
    'OP_PHONE_INGEST_MEM_LIMIT',
    'OP_INTERACTIVE_CONCURRENCY',
    'OP_INTERACTIVE_MEM_LIMIT',
    'OP_STOP_GRACE_JOBS',
    'OP_PERIODIC_MEM_LIMIT',
    'OP_BEAT_MEM_LIMIT',
    # Read by compose interpolation only: the jobs replica count and the per-service stop grace
    # periods in docker-compose.yml, the PgBouncer overlay's image and pool sizes in
    # deploy/compose/docker-compose.pgbouncer.yml, the Docker socket group of the GPU-arbiter overlay and the
    # source folder the quarantine overlay opens for the front.
    'OP_JOBS_REPLICAS',
    'OP_STOP_GRACE_TRAIN',
    'OP_STOP_GRACE_EVAL',
    'OP_STOP_GRACE_EXPORT',
    'OP_STOP_GRACE_AUTOLABEL',
    'OP_STOP_GRACE_ASSIST_LOOP',
    'OP_PGBOUNCER_IMAGE',
    'OP_PGBOUNCER_POOL_SIZE',
    'OP_PGBOUNCER_MAX_CLIENT_CONN',
    'OP_PGBOUNCER_MAX_PREPARED',
    'OP_DOCKER_GID',
    'OP_QUARANTINE_OVERLAY',
    'OP_QUARANTINE_SOURCE_HOST',
    'OP_QUARANTINE_SOURCE_TARGET',
    # Read by compose interpolation only: the home layout's worker concurrency, the memory limits of the
    # combined container and of the backup runner, the recycle threshold and the curation switch in
    # deploy/compose/docker-compose.home.yml. The footprint tier (src/config/footprint.py, scripts/lib/footprint.sh) writes
    # their defaults into the .env, and scripts/lib/compose_files.sh derives OP_HOME_CURATION.
    'OP_HOME_APP_MEM_LIMIT',
    'OP_HOME_BACKUP_MEM_LIMIT',
    'OP_HOME_BULK_CONCURRENCY',
    'OP_HOME_CURATION',
    'OP_HOME_FAST_CONCURRENCY',
    'OP_HOME_MAX_MEMORY_PER_CHILD_KB',
    'OP_HOME_ENGINE_MEM_RESERVATION',
}


def _rust_env_vars_read_by_code() -> set[str]:
    found: set[str] = set()
    for path in (REPO_ROOT / 'engine').rglob('*.rs'):
        if _RUST_SKIP_DIRS & set(path.relative_to(REPO_ROOT / 'engine').parts):
            continue
        text = path.read_text(encoding='utf-8', errors='ignore').split('#[cfg(test)]')[0]
        found.update(_RUST_ENV_READ_RE.findall(text))
        found.update(_RUST_ENV_CONSTANT_RE.findall(text))
    # a retired name the engine only refuses (``OP_FRAME_ENGINE_SWITCH_INTERVAL_MS``) is not a setting
    return found - set(RETIRED_ENV)


def _direct_env_vars_read_by_code() -> set[str]:
    found: set[str] = _rust_env_vars_read_by_code()
    for root in _SCANNED_ROOTS:
        for path in (REPO_ROOT / root).rglob('*.py'):
            text = path.read_text(encoding='utf-8', errors='ignore')
            found.update(_DIRECT_ENV_RE.findall(text))
            found.update(_ENV_CONSTANT_RE.findall(text))
    return found


def _from_env_derived_vars() -> set[str]:
    derived = set()
    for f in fields(DetectionProfile):
        for prefix in ('OP_INGEST_PRIMARY_', 'OP_INGEST_SECONDARY_', 'OP_REGION_DETECTION_'):
            derived.add(f'{prefix}{f.name.upper()}')
    for f in fields(BakeoffProfile):
        derived.add(f'OP_BAKEOFF_PROFILE_{f.name.upper()}')
    # CurationConfig.from_env uses manual per-field keys (not always the
    # field name uppercased, e.g. source_path_aliases -> OP_SOURCE_PATH_ALIASES)
    # -- regex-scan the classmethod's own source for the literal keys it
    # passes to its _str/_path/_int/_float/_bool helpers, rather than guessing.
    curation_src = (REPO_ROOT / 'src/config/curation.py').read_text()
    for m in re.finditer(r"_(?:str|path|int|float|bool)\(\s*'([A-Z0-9_]+)'", curation_src):
        derived.add(f'OP_{m.group(1)}')
    return derived


def _op_tokens(text: str) -> set[str]:
    # A name is matched whole: ``PE_CROP_MODEL`` does not contain the name ``OP_MODEL``.
    return set(re.findall(r'(?<![A-Z0-9_])OP_[A-Z0-9_]*', text))


def _env_template_tokens() -> set[str]:
    return _op_tokens((REPO_ROOT / 'env.template').read_text())


def test_the_rust_scan_finds_the_storage_settings_and_ignores_test_fixtures() -> None:
    found = _rust_env_vars_read_by_code()
    assert {'OP_LANDING_ROOT', 'OP_SOURCE_ROOT'} <= found
    # op_config's own tests read made-up names such as OP_PORT and OP_ABSENT.
    assert not {'OP_PORT', 'OP_ABSENT', 'OP_BAD'} & found


def test_a_name_inside_a_longer_name_is_not_a_token() -> None:
    text = '# PE_CROP_MODEL=x\n# PE_CROP_SIZE=224\n# OP_REAL=1\n# Pattern: OP_INGEST_PRIMARY_<ATTR>'
    assert _op_tokens(text) == {'OP_REAL', 'OP_INGEST_PRIMARY_'}


def test_every_op_env_var_read_by_code_is_documented_in_env_template() -> None:
    code_vars = _direct_env_vars_read_by_code() | _from_env_derived_vars()
    template_tokens = _env_template_tokens()

    missing = sorted(
        v
        for v in code_vars
        if v not in template_tokens
        and v not in _CODE_SIDE_ALLOWLIST
        and not v.startswith(_PATTERN_DOCUMENTED_PREFIXES)
    )
    assert not missing, (
        f'OP_* env vars read by {"/, ".join(_SCANNED_ROOTS)}/ but not documented '
        f'anywhere in env.template: {missing}'
    )


def test_every_op_env_var_in_env_template_is_read_by_code() -> None:
    code_vars = _direct_env_vars_read_by_code() | _from_env_derived_vars()
    template_tokens = _env_template_tokens()

    orphaned = sorted(
        t
        for t in template_tokens
        if t not in code_vars
        and t not in _TEMPLATE_SIDE_ALLOWLIST
        and not t.startswith(_PATTERN_DOCUMENTED_PREFIXES)
    )
    assert not orphaned, (
        f'env.template documents OP_* var(s) that nothing in {"/, ".join(_SCANNED_ROOTS)}/ '
        f'actually reads (stale/renamed?): {orphaned}'
    )


def test_bakeoff_profile_env_examples_name_real_fields() -> None:
    """``OP_BAKEOFF_PROFILE_<FIELD>`` examples in env.template must be real fields.

    The prefix is pattern-documented, so the orphan check above skips it; this
    keeps its examples honest when a BakeoffProfile field is removed.
    """
    fields_ = {f'OP_BAKEOFF_PROFILE_{f.name.upper()}' for f in fields(BakeoffProfile)}
    examples = {
        t
        for t in _env_template_tokens()
        if t.startswith('OP_BAKEOFF_PROFILE_') and t != 'OP_BAKEOFF_PROFILE_'
    }
    assert examples, 'env.template should show at least one OP_BAKEOFF_PROFILE_<FIELD> example'
    assert examples <= fields_, sorted(examples - fields_)
    assert 'OP_BAKEOFF_PROFILE_CLASS_FILTER' in examples


def test_no_env_var_names_a_project_resource() -> None:
    """Every project's index names and data paths come from its persisted
    record (``resources_for_new``), ``default`` included: no env var may
    configure one project's index or registry/export/upload/eval path."""
    retired = {
        'OP_IMAGES_INDEX',
        'OP_ITEMS_INDEX',
        'OP_LABELS_CONFIRMED_INDEX',
        'OP_CLASSES_INDEX',
        'OP_CLUSTERS_INDEX',
        'OP_SETTINGS_INDEX',
        'OP_UMAP_STATE_INDEX',
        'OP_UMAP_VIZ_STATE_INDEX',
        'OP_ITEMS_INDEX_OVERRIDE',
        'OP_REGISTRY_PATH',
        'OP_EXPORT_ROOT',
        'OP_UPLOAD_ROOT',
        'OP_BAKEOFF_EVAL_ROOT',
    }
    assert not (retired & _from_env_derived_vars())
    assert not (retired & _env_template_tokens())
    offenders = sorted(
        f'{path.relative_to(REPO_ROOT)}: {var}'
        for root in ('src', 'scripts', 'docker')
        for path in (REPO_ROOT / root).rglob('*')
        if path.is_file() and path.suffix in {'.py', '.yml', '.yaml', '.sh'}
        for var in retired
        if re.search(rf'\b{var}\b', path.read_text(encoding='utf-8', errors='replace'))
    )
    assert offenders == []


_SMTP_VARS = (
    'OP_SMTP_HOST',
    'OP_SMTP_PORT',
    'OP_SMTP_SECURITY',
    'OP_SMTP_USERNAME',
    'OP_SMTP_FROM',
    'OP_SMTP_PASSWORD_FILE',
)


def test_the_mail_account_is_documented_and_reaches_only_the_services_that_need_it() -> None:
    """Every ``OP_SMTP_*`` is in ``env.template``; the API gets the account but never the password file, and
    only the periodic worker (the one that sends) is given it and the mount of its folder."""
    from tests.compose._helpers import _load_yaml

    tokens = _env_template_tokens()
    assert set(_SMTP_VARS) <= tokens
    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']

    def env_of(name: str) -> dict[str, str]:
        raw = services[name]['environment']
        return dict(item.split('=', 1) for item in raw)

    for name in ('api-py', 'periodic-worker'):
        env = env_of(name)
        for var in _SMTP_VARS[:5]:
            assert env[var] == f'${{{var}:-}}', (name, var)
    assert 'OP_SMTP_PASSWORD_FILE' not in env_of('api-py')
    assert env_of('periodic-worker')['OP_SMTP_PASSWORD_FILE'] == '/run/secrets/op_smtp/password'
    mounting = sorted(
        name
        for name, service in services.items()
        if any('/run/secrets/op_smtp' in str(v) for v in service.get('volumes') or [])
    )
    assert mounting == ['periodic-worker']


def test_the_opentranscribe_token_file_is_documented_and_mounted_where_the_address_is_set() -> None:
    """Every service that is given ``OP_TRANSCRIBE_URL`` also gets ``OP_TRANSCRIBE_TOKEN_FILE`` and the read-only
    mount of the token's folder (nothing signs in with a token, so each caller reads the file itself)."""
    from tests.compose._helpers import _load_yaml

    assert 'OP_TRANSCRIBE_TOKEN_FILE' in _env_template_tokens()
    services = _load_yaml(REPO_ROOT / 'docker-compose.yml')['services']

    def names(service: dict[str, Any]) -> set[str]:
        raw = service.get('environment') or []
        return {str(item).split('=', 1)[0] for item in raw}  # a mapping iterates its keys

    callers = {n for n, s in services.items() if 'OP_TRANSCRIBE_URL' in names(s)}
    assert callers
    for name in callers:
        service = services[name]
        assert 'OP_TRANSCRIBE_TOKEN_FILE' in names(service), name
        assert any(
            str(v).endswith('/transcribe:/run/secrets/op_transcribe:ro')
            for v in service.get('volumes') or []
        ), name
