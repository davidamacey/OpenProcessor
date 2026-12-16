# Plan 25: a minimal env file, settings in the app

Status: plan, not built; **its recommendations are accepted** (coordinator, 15 Dec 2026: section 7). Written
15 Dec 2026 by lane `v8-env-plan` against `int/v080` at `e01ce23c5b`; reviewed the same day against `8ebd5cdbe5`
by the plan audit (plan 21 section 9), which corrected what lane `v8-c2-config` had already done (the five
`CROPWRIGHT_*` refusals are gone), fixed names, gave every card its missing files and put the cards into the waves
of plan 21 and the shared-file table of plan 23 section 4. Every name below was read with `rg`; a lane re-checks
each name first and stops on a mismatch.

## 1. The owner's rule, and the user's job

**Owner (binding, 15 Dec 2026):** the env file is minimal: only what is needed to start the app. Settings belong in
the app, with defaults and a control in the UI, wherever that is right, so people are not overwhelmed. Follow
industry practice.

**Why it matters for the user's job.** A person installs OpenProcessor to let the detector find objects, label them
cluster by cluster in their own classes and train a model, and to keep a photo library. Today the first file they
open is `env.template`: 1,821 lines and 496 variable names (19 active, the rest commented), and the installer copies
all of it into their `.env` (`scripts/lib/env_generator.sh:55` `env_generate`: `install -m 600` of the whole
template on a fresh install). Mixed in are a handful of things they must decide (ports, GPUs, where photos live,
the public address), dozens the installer computes, hundreds of tuning knobs, choices that belong on a settings
screen (sign-in, email, phones, curation features), four secrets set as plain values, and some names that do
nothing. After this plan the person sees 24 names, each with one line; the installer's computed values live in a
file the installer owns; everything else is either a documented operator setting with a safe default, a control
in the app, or gone.

## 2. Industry practice this plan follows (pages read 15 Dec 2026)

- **The Twelve-Factor App, "Config"** (<https://12factor.net/config>): config is "everything that is likely to vary
  between deploys" and lives in the environment as "granular controls, each fully orthogonal". Things that do not
  vary between deploys belong in code. So: deployment facts (ports, paths, GPUs, the public URL, external
  services) stay env; product choices a person changes while using the app are not deploy config and go to the
  app's own settings; fixed names (the `/curation` prefix, embedding sizes) become code.
- **Docker Compose, `.env` and interpolation**
  (<https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/>): `.env` is the default
  file; `${VAR:-default}` keeps a default in the compose file; "You can use multiple `--env-file` options ... Later
  files can override variables from earlier files." **Setting env in services**
  (<https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/>): `env_file` takes a
  list "evaluated in order", and `required: false` (Compose 2.24.0) ignores a missing file. Card E4a uses both so
  the installer's computed values live in `.install/managed.env` and the person's `.env` wins over them.
- **Docker secrets in Compose** (<https://docs.docker.com/compose/how-tos/use-secrets/>): environment variables
  "are often available to all processes, and it can be difficult to track access"; the `_FILE` convention points
  an image at a secret file. The repo already follows it (`OP_SMTP_PASSWORD_FILE`, `OP_OIDC_CLIENT_SECRET_FILE`,
  `OP_DB_*_PASSWORD_FILE`); card E5 brings the four stragglers in line. Grafana's own form is
  `GF_<Section>_<Key>__FILE` (<https://grafana.com/docs/grafana/latest/setup-grafana/configure-docker/>);
  Hugging Face reads its token from the file `HF_TOKEN_PATH` names
  (<https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables>).
- **Immich, the closest comparable self-hosted app.** Its Compose `.env` has seven names (`UPLOAD_LOCATION`,
  `DB_DATA_LOCATION`, `TZ`, `IMMICH_VERSION`, `DB_PASSWORD`, `DB_USERNAME`, `DB_DATABASE_NAME`;
  <https://docs.immich.app/install/docker-compose>). Tuning lives on one reference page
  (<https://docs.immich.app/install/environment-variables>), not in the file. Product choices are in the admin UI
  (<https://docs.immich.app/administration/system-settings>): OAuth and password login, jobs, machine learning,
  map, notifications (mail server), the server's public domain, storage template, trash, video transcoding. A
  locked-out admin has a server command (`enable-password-login`,
  <https://docs.immich.app/administration/server-commands>). This plan copies that split.
- **PhotoPrism** (<https://docs.photoprism.app/getting-started/config-options/>) keeps every option in env or an
  `options.yml`, and "changes ... always require a restart". It is the contrast: one flat list is the pattern the
  owner rejected.
- **The env-audit method** (the `env-audit` skill): every variable checked for a production reader (direct reads,
  wrapper reads such as `env_int`, Rust `op_config::Env` reads, compose `${VAR}`, pydantic `BaseSettings` fields,
  dataclass `from_env` readers, and dynamic `getattr` reads such as `src/services/resource_links.py:63`), never by
  name match alone; a read in the config module is a declaration, not a consumer.

**Decision taken here (no second file of examples).** Class B goes to one generated reference page, not to an
`env.advanced.example`: a second 400-line example file is the thing the owner asked to stop, and the Immich
pattern is the reference page. The page shows `NAME=default` lines a person can copy.

## 3. The inventory and the four classes

Scope: every name in `env.template`, the root compose files (`docker-compose*.yml`, `${VAR}` outside comments),
the installer (`setup-openprocessor.sh`, `scripts/setup.sh`, `scripts/lib/*.sh`) and the CLI (`openprocessor`),
`src/config/**` (including the pydantic `Settings` in `src/config/settings.py` and the `from_env` dataclasses),
the Rust `op_config::Env` readers under `engine/crates/`, the Cropwright runtime config
(`frontend/docker-entrypoint.sh`, `frontend/.env.example`) and the helm values. 577 names were found; about 55 are
not settings at all (OS and toolchain names such as `PATH`, `CUDA_VISIBLE_DEVICES`; test fixtures such as
`FAKE_VLM_PORT`, `R8_RUN_DIR`; build-script names such as `OUT_DIR`) and stay out of every list. Lane
`v8-c2-config` (`cb519f66a4`) has since deleted five of them, the 0.6.0 `CROPWRIGHT_*` names that were kept only
to be refused. The other 515 are classified below; the appendix gives every one with its reader.

| Class | Meaning | In `env.template` today | Not in it | Total |
|---|---|---|---|---|
| **A** required to start | the starter template: paths, ports, bind address, GPU ids, public URL, tiers and install shape | 23 | 1 (`COMPOSE_PROFILES`, written by the installer) | **24** |
| **B** deployment or operator | env with a safe default, documented on the generated reference page, not in the starter template | 404 | 10 | **414** |
| **C** app setting | moves into the product's settings (DB-backed), with a default and a UI control | 58 | 0 | **58** |
| **D** dead, duplicate or wrong | deleted (or turned into a secret file); retired by the repo's rule | 11 | 8 | **19** |

Class B by kind (the reference page groups them so): 61 **managed** (the installer computes them: footprint,
host sizing, GPU plan, VLM catalog, TLS state; they move to `.install/managed.env`), 71 **wiring** (compose or
helm sets them; change only for an external database, queue or proxy), 218 **tuning** (limits, pools, timeouts,
model names, ceilings), 12 **ports** of optional profiles, 24 **image pins**, 28 **developer** (build, tests,
bench, scripts).

### 3.1 Rules used to classify

- **A** only when a fresh install cannot start right without a decision about the host: where data and photos
  live, which ports and address are published, which GPU runs what, the public URL, the tiers and install shape,
  the image version, and the two model choices the installer builds models for (`OP_CORE_ENCODER`,
  `OP_FACES_ENABLED`). Secrets are never A: they are files in `secrets/`.
- **B ceilings stay env.** A setting that caps what people may turn on in the app (`OP_PLATE_TEXT_MAX_MODE`,
  `OP_VLM_EXTERNAL_POLICY`, `OP_UPLOAD_ACCEPTED_EXTENSIONS`, `OP_S3_ALLOWED`) is an operator decision the UI must
  not undo; the choice inside the ceiling is already in the app (library settings `plate_text_mode`,
  `faces_enabled`).
- **B when a process needs it before it can read the database** or outside Python: the Rust front, the frame
  engine, compose, nginx. Example: `OP_MAP_TILE_URL` looks like an app setting (Immich has it in the UI), but
  Cropwright's nginx builds its content security policy from it at start (`docker-compose.yml:2301`), so it stays
  B. Moving it would need the CSP served by the API: a later change, not this round.
- **C** when it is a product choice a person changes while using the app, read only by Python after the database
  is up, and the app already has a settings home for it (deployment settings, project settings, the config
  store) or one is added by this plan.
- **D** when nothing reads it, when it duplicates another name, when it is a secret set as a value, or when it is
  a knob the code must not offer (a fixed prefix, a vector size that only changes a label).

### 3.2 Class A: the starter template (24 names)

The proposed `env.template` after card E1b, in order. Commented lines show the default; the installer fills the
values it decides. Each line is the one-line comment the generator writes.

| # | Name | One line (the comment in the template) | Default |
|---|---|---|---|
| 1 | `COMPOSE_PROJECT_NAME` | Name of this stack; a second stack on the host needs its own. | `openprocessor` |
| 2 | `COMPOSE_PROFILES` | The compose profiles of the installed tiers (the installer writes it from `OP_TIERS`). | installer |
| 3 | `OP_TIERS` | The installed tiers, for example `core,cropwright,render`; change with the installer's `--tiers`. | installer |
| 4 | `OP_FOOTPRINT` | Host size: `tiny`, `small` or `standard`; change with `./openprocessor footprint set`. | `standard` |
| 5 | `OP_LAYOUT` | Process packaging: `home` (one app container) or `scale`; change with `./openprocessor layout set`. | footprint's |
| 6 | `OP_IMAGE_TAG` | The release the images come from. | this release |
| 7 | `OP_BIND_ADDRESS` | Address the API and services publish on; keep `127.0.0.1` unless on a trusted network. | `127.0.0.1` |
| 8 | `OP_CROPWRIGHT_BIND_ADDRESS` | Address the web app publishes on (a LAN address opens only the web app). | `OP_BIND_ADDRESS` |
| 9 | `OP_PUBLIC_URL` | The address people open, an origin such as `https://photos.example.test:5184`; required beyond loopback. | empty |
| 10 | `API_PORT` | Host port of the API. | `4603` |
| 11 | `OP_CROPWRIGHT_PORT` | Host port of the web app. | `5184` |
| 12 | `PHONE_UPLOAD_PORT` | Host port of the phone upload service. | `4617` |
| 13 | `FRAME_ENGINE_GPU_ID` | GPU (nvidia-smi index) that decodes photos and runs the models; a list such as `0,2` adds encoder cards. | `0` |
| 14 | `API_GPU_ID` | GPU of the API, the model export and the probe worker. | `0` |
| 15 | `MEDIA_GPU_ID` | GPU of the video transcode, remux and render workers. | `0` |
| 16 | `SEGMENTER_GPU_ID` | GPU of the segmenter (tier `segmenter`). | `0` |
| 17 | `VLM_GPU_ID` | GPU of the local VLM (tier `vlm`). | `0` |
| 18 | `OP_DATA_DIR` | Host folder for PostgreSQL and Valkey data, on SSD or NVMe. | Docker volumes |
| 19 | `OP_SOURCE_ROOT_HOST` | Host folder of your photos, mounted read-only. | `./data/source` |
| 20 | `OP_SOURCE_EXTRA_ROOTS` | More photo folders, `alias=/host/folder` comma separated. | empty |
| 21 | `OP_STORAGE_URL` | Where originals and derived files are kept: `file:///data/store` (a Docker volume) or `s3://bucket`. | `file:///data/store` |
| 22 | `OP_MODEL_CACHE_DIR` | Host folder for downloaded model files, shared by installs. | `./cache` |
| 23 | `OP_CORE_ENCODER` | Image encoder of the library: `pe` or `mobileclip`. | `pe` |
| 24 | `OP_FACES_ENABLED` | Face models on this server (`false`: none are installed or run). | `true` |

The generator writes the file in four short groups with one header line each (install, network, GPUs, storage
and models), plus a two-line header: where every other setting is documented (the reference page) and that secrets
are files under `secrets/`. Target length: under 90 lines. The env-surface guard caps it at 25 names.

### 3.3 Class C: settings that move into the app (58 names)

The app already has three settings homes: `deployment_settings` (key and JSONB value with a revision,
`src/db/models/projects.py:97`, keys limited by `DEPLOYMENT_SETTING_KEYS`, `src/db/models/projects.py:30`),
`project_settings` (JSONB columns per project, `src/db/repos/settings.py:38` `SETTINGS_COLUMNS`), and the config
store (revisioned documents per project and one global store, `src/services/config_store/`). Per-process caching
follows the library settings: `deployment_counters` rows read through
`src/services/projects/counter_watch.py` (a change reaches every process within `WINDOW_SECONDS`, 1 s).

| Group | Names | Home | Screen | Card |
|---|---|---|---|---|
| Sign-in (11) | `OP_PASSWORD_SIGN_IN`, `OP_PASSWORD_MIN_LENGTH`, `OP_OIDC_ISSUER`, `OP_OIDC_CLIENT_ID`, `OP_OIDC_SCOPES`, `OP_OIDC_ROLE_CLAIM`, `OP_OIDC_QUOTA_CLAIM`, `OP_OIDC_ADMIN_GROUP`, `OP_OIDC_ALLOW_HTTP`, `OP_OIDC_AUTO_CREATE`, `OP_OIDC_BUTTON_TEXT` | `deployment_settings` key `server_settings`, section `sign_in` | new admin screen **Server settings** (`/admin/settings`), section Sign-in | E7, UI E11 |
| Email (5) | `OP_SMTP_HOST`, `OP_SMTP_PORT`, `OP_SMTP_SECURITY`, `OP_SMTP_USERNAME`, `OP_SMTP_FROM` | same key, section `email` | Server settings, section Email | E6, E11 |
| Phones (2) | `OP_PHONE_HINTS`, `OP_PHONE_TITLE_DRAFTS` | section `phones` | Server settings, section Phones | E6, E11 |
| Videos (1) | `OP_MEDIA_TRANSCODE` | section `videos` | Server settings, section Videos | E6, E11 |
| Exports (1) | `OP_EXPORT_KEEP_LAST` | section `exports` | Server settings, section Exports | E6, E11 |
| Curation features (5) | `OP_SCORES_ENABLED`, `OP_SCORES_SHADOW` (one tri-state `scores`: off, shadow, on), `OP_SEMANTIC_SEARCH_ENABLED`, `OP_VIZ_PROJECTION_ENABLED`, `OP_SELECT_DIVERSE_ENABLED` | `project_settings.features` (new column) | new project screen **Features** (`/p/[project]/settings/features`) | E8, UI E8b |
| Labelling words (3) | `OP_NEW_CLASS_GENERIC_TERMS`, `OP_NEW_CLASS_NON_OBJECT_TERMS`, `OP_PROBE_ACTIONABLE_MIN_CONFIDENCE` | `project_settings.features` | Features screen | E8, E8b |
| Region profile and item text (20) | `OP_REGION_PROFILE`, `OP_REGION_PROFILE_PATH`, the 14 `OP_REGION_DETECTION_*` names in the template (and the whole `OP_REGION_DETECTION_<FIELD>` pattern), `OP_ITEM_TEXT_ENABLED`, `OP_ITEM_TEXT_MIN_CONFIDENCE` | config store region profile documents (item text becomes two profile fields) | existing **Region profiles** screen | E9a |
| Prompt packs (2) | `OP_PROMPT_PACK_PATH`, `OP_PROMPT_PACK_PATHS` | config store prompt pack documents | existing **Prompt packs** screen | E9a |
| Ingest detectors (12) | the 12 `OP_INGEST_PRIMARY_*` and `OP_INGEST_SECONDARY_*` names in the template (and both patterns) | a built-in default ingest profile in code; per project the config store ingest profile, as today | existing **Ingest profiles** screen | E9b |

The env-built defaults of the last three rows duplicate the config store, which the app already reads first
(`src/services/curation/ingest_detector.py:80` `project_ingest_profiles`: an active stored profile wins, the env
profile is the fallback `source='env'`). The repo rule "no duplicate of something that exists" says one of the
two goes; the app copy has the UI, revisions and per-project scope.

What stays env on purpose, beside the ceilings above: `OP_PUBLIC_URL`, `OP_LOOPBACK_PORTS`, `OP_EXTRA_ORIGINS`,
`OP_TRUSTED_PROXIES` (the Rust front reads them for CORS and forwarding before any request),
`OP_OIDC_CLIENT_SECRET_FILE` and `OP_SMTP_PASSWORD_FILE` (secrets are files, never database values: the existing
rule in `src/config/opentranscribe.py`'s docstring), `OP_MEDIA_CACHE_MAX_GB` (disk budget), and the phone upload
limits (tusd reads `OP_PHONE_UPLOAD_MAX_BYTES` at start).

### 3.4 Class D: deleted (19 names)

| Name | Why (evidence) | Card |
|---|---|---|
| `GPU_ID` | Active line `GPU_ID=0` in the template ("Which GPU to use"); written by `scripts/lib/config.sh:314`, read from `.env` by nothing (the installer's `GPU_ID` is a shell variable, `scripts/lib/setup_prereq.sh:110`). **Live defect**: a person sets it and nothing moves. | E3 |
| `OP_PE_TEXT_TRITON_MODEL` | A second override of `PE_TEXT_MODEL`: `src/clients/pe_encoder.py:130` reads it, while residency and model choices read `TritonModelConfig.PE_TEXT_MODEL` (`src/clients/model_residency.py:76`); setting only one splits them. Renamed to `PE_TEXT_MODEL`. | E3 |
| `OP_EMBEDDING_DIM`, `OP_ENCODER_EMBEDDING_DIM` | Only the `dims` label of the served model choices reads them (`src/services/curation/model_choices.py:240`, `:252`); the vectors use the constants `EMBEDDING_DIM` (`src/services/embedding.py:25`) and `PE_EMBEDDING_DIM` (`src/clients/pe_encoder.py:88`). **Live defect**: the setting changes a number on screen, not a vector. | E3 |
| `DEFAULT_MAX_RESIZE`, `MIN_MODEL_SIZE`, `EMBEDDING_CACHE_SIZE`, `EMBEDDING_CACHE_TTL`, `AFFINE_CACHE_SIZE`, `API_TITLE`, `API_DESCRIPTION` | Fields of the pydantic `Settings` (`src/config/settings.py:97` to `:123`), so env-settable, read by nothing (`rg '\.default_max_resize\b'` and the rest: 0 hits outside the class). | E3 |
| `API_VERSION` | The `Settings.api_version` field (`src/config/settings.py:128`) lets env override the served version; `OP_BUILD_VERSION` is the one way (`src/config/settings.py:22`). | E3 |
| `OP_API_PREFIX`, `PUBLIC_API_PREFIX`, `OP_API_TAG` | The template says `/curation` "is NOT a place to set a deployment-specific historical prefix"; the contracts are generated with `/curation`; a different value breaks Cropwright and every client. Become constants. | E10 |
| `GF_SECURITY_ADMIN_PASSWORD` | A secret as an env value, defaulting to Grafana's documented `admin`. Becomes the file `secrets/grafana/admin_password`, passed as `GF_SECURITY_ADMIN_PASSWORD__FILE`; the installer writes a random one. | E5 |
| `HF_TOKEN` | A secret as an env value (the installer stores it in `.env`). Becomes the file `secrets/huggingface/token`, read through `HF_TOKEN_PATH`. | E5 |
| `OP_VLM_API_KEY` | A secret as an env value: the key of the built-in `env` VLM endpoint (`src/services/labeling/vlm_endpoints.py:56` `ENV_KEY_REF`). Stored endpoints already keep keys as files under `/run/secrets/op_vlm/<slug>` (`vlm_endpoints.py:216`); the built-in one does the same with slug `env_endpoint`. | E5 |
| `OP_TRANSCRIBE_PASSWORD` | A secret as an env value (`src/config/opentranscribe.py`, `PASSWORD_ENV`). Becomes `OP_TRANSCRIBE_PASSWORD_FILE` (default `/run/secrets/op_transcribe/password`), like the token file beside it. | E5 |

Already gone (lane `v8-c2-config`, `cb519f66a4`, merged before this plan's cards start): the five 0.6.0
`CROPWRIGHT_*` names, their compose pass-through, the refusal loop of `frontend/docker-entrypoint.sh`, the list
`RETIRED_ENV_NAMES` and `tests/installer/test_retired_cropwright_env.py`. No card touches them.

Not deleted, only out of the starter template (they are read and needed, so they are B): the compose-derived
twins `OP_FRAME_ENGINE_PRELOAD` (from `OP_MODEL_PRELOAD`, `docker-compose.yml:154`),
`OP_FRAME_ENGINE_CROP_MAX_SIDE` (from `OP_CROP_MAX_SIDE`, `:161`), `OP_GRAFANA_PORT`, `OP_PROMETHEUS_PORT`,
`OP_MLFLOW_PORT` (from the `*_PORT` names, `docker-compose.dev.yml:65`), `OP_HOME_CURATION`; the reference page
marks them "set by compose".

### 3.5 Other findings of the audit (handled inside the cards)

- The template's prose is stale in places (the "Advanced: Triton model-name overrides" header, "Triton does not
  preload the face models", "installer plan §3.2", lane ids `BK6a`, `P4b`). The generated text from the catalog
  replaces it (E1a); summaries carry no lane ids or history.
- `PUBLIC_TRITON_API_URL` (Cropwright's Vite dev origin, `frontend/docker-entrypoint.sh:29`) still says Triton; it
  is B developer. A rename is not in this plan (it is a frontend name with 13 readers); noted for the frontend.
- `scripts/docs/check_docs_vs_code.py` has its own "template" check (`check_template_names`) and "compose" check
  against `env.template`. Once the catalog exists those are a second copy of the guard; E1a points them at the
  catalog and deletes the template-name check (one check per job).

## 4. The design

### 4.1 One catalog, three generated outputs

- **Source:** `src/config/env_catalog.toml` (new). One `[[setting]]` table per A, B, C and D name: `name`, `class`
  (`A`, `B`, `C`, `D`), `group` (the section on the page and in the template), `kind` for B (`managed`, `wiring`,
  `tuning`, `port`, `image`, `developer`), `default` (the text shown; empty means unset), `summary` (one line, at
  most 100 characters, no lane ids or history), `detail` (optional, the rest of today's comment, trimmed),
  `service` (who reads it: `api`, `front`, `engine`, `compose`, `installer`, `workers`, ...), for C `moves_to`
  (the screen) and `card`, for D `card`. A second array `[[internal]]` holds names read by code that are not
  settings (the test-load and kit names now in `_CODE_SIDE_ALLOWLIST` of `tests/test_env_surface.py`), each with
  its reason. Python 3.11+ reads it with `tomllib` (stdlib).
- **Generator:** `scripts/codegen/env_reference.py` (new, `--check` mode for the drift hook) writes:
  1. `env.template`: class A only (after E1b; E1a leaves the template as it is);
  2. `docs-site/docs/configuration/environment-reference.mdx`: every A and B row grouped by `group`, with default,
     summary, detail and service; C rows under "Moving into the app in 0.8.0" until their card removes them; a
     "Secrets" section that lists the secret files under `secrets/`;
  3. `scripts/lib/env_managed_keys.sh`: the bash array `ENV_MANAGED_KEYS` of B `managed` rows, which the
     installer uses to keep its values in `.install/managed.env` (E4a).
- **Hook:** one `env-catalog` entry in `.pre-commit-config.yaml` running the generator with `--check` on changes to
  the catalog, the generator or the three outputs (the pattern of `scripts/codegen/retired_env_contract.py`).

### 4.2 The guard (extends `tests/test_env_surface.py`)

The existing two directions stay and widen from `OP_*` to every name:

1. **Code to catalog.** Every name read by code (the existing scanners: `_DIRECT_ENV_RE`, `_ENV_CONSTANT_RE`,
   `_RUST_ENV_READ_RE`, `_RUST_ENV_CONSTANT_RE`, `_from_env_derived_vars`; plus pydantic `Settings` field names
   upper-cased, the `env_str` reads of `TritonModelConfig`, compose `${VAR}` outside comments in the root compose
   files, and `read_env_var ... NAME` in the installer) is a catalog `setting` or `internal` row, or a key of
   `RETIRED_ENV` (read only to refuse it).
2. **Catalog to code.** Every A, B and C row has at least one reader outside tests and docs.
3. **New: the starter template holds class A only.** The names `env.template` assigns equal the A rows, at most
   25, each with a one-line comment; no B, C or D name appears in it (red the day E1b starts, green when it ends).
4. **New: no secret values.** No A or B row whose name ends in `PASSWORD`, `TOKEN`, `SECRET` or `API_KEY` without
   `_FILE`, `__FILE` or `_PATH` (added by E5, red before E5's changes). A `developer` row (`OP_API_KEY`: a person's
   own shell variable for the command-line scripts, never written to `.env`, never read by the server) is exempt.
5. **New: C and D rows are transitional.** A C or D row must still have a reader (else its card is done and the
   row goes), and the name must not be in `RETIRED_ENV` yet.
6. `scripts/docs/check_docs_vs_code.py` `check_compose_vars` reads the catalog instead of `env.template`.

### 4.3 Where the installer's computed values go (card E4a)

The installer already mirrors what it owns into `.install/managed.env` (`setup-openprocessor.sh:1648` `env_set`,
`:1657` `env_set_default`). After E4a:

- `env_set` writes B `managed` keys only to `.install/managed.env`; A keys still go to `.env`.
- Interpolation: the CLI's compose command (`openprocessor:165`) and the installer's `dc` pass
  `--env-file .install/managed.env --env-file .env` (both when present; later wins, so a person's `.env` value
  overrides a computed one). The Makefile does the same when `.install/managed.env` exists.
- Containers: every service that has `env_file: - path: ./.env` (27 in `docker-compose.yml`, from `:143`; one in
  `docker-compose.home.yml:98`; one in `docker-compose.gpu-arbiter.yml:55`; `rg -n 'env_file:' docker-compose*.yml`)
  lists `./.install/managed.env` first and `./.env` second, both `required: false`. One YAML anchor for the list
  keeps the 29 entries from drifting.
- A checkout (`scripts/setup.sh`, `scripts/lib/config.sh:312`) writes its computed keys to the same
  `.install/managed.env`; `.install/` is git-ignored (the lane checks `.gitignore` and adds the line if needed).

### 4.4 Upgrade from 0.7.0: it just works (cards E2, E4b, E4a, and each C card)

The upgrade already rewrites a 0.7.0 `.env` once in `scripts/lib/retired_env.sh` `migrate_retired_env` (renames,
strips, keeps the old file as `.env.pre-0.8.0` mode 600), called from `setup-openprocessor.sh:4605` and `:4607`. This plan
extends that one place; no second migration path.

1. **Moved settings (C).** New list `RETIRED_MOVED_ENV` in `scripts/lib/retired_env.sh` (`NAME|where it lives
   now`, one line per name, added by each C card). `migrate_retired_env` copies each moved name's uncommented
   value to `.install/settings-import.env` (mode 600, `NAME=value` lines, values never in argv or logs) and
   removes the line from `.env`. (E2 writes the mechanism; each C card adds its names.)
2. **Secrets (D, E5).** New list `RETIRED_SECRET_ENV` (`NAME|secret file|new variable`). `migrate_retired_env`
   writes each value to its file under the install's `secrets/` (mode 600, never printed) and removes the line.
3. **Import into the database (E4b).** After `db-migrate` has run and before the app services start, the
   installer runs, only when `.install/settings-import.env` exists, in one container with the migration:
   `docker compose run --rm -T --user <file owner> -v <file>:/run/op-import/settings.env:ro db-migrate sh -c
   'python -m scripts.db.migrate upgrade && python -m scripts.db.migrate check && python -m
   src.services.settings_import --strict /run/op-import/settings.env'`, then deletes the file. (No `--no-deps`: the
   upgrade has stopped postgres, so `run` starts it.) The importer (E2, `src/services/settings_import/`) parses
   each value with the validator the env reader used (a value the start would have refused is refused the same
   way, naming the variable), and writes it **only where the app has no value yet** (never overwrites a value set
   in the UI). Deployment values go to `server_settings`; per-project values (E8, E9a, E9b) go to every live
   project that has none. It runs in one transaction, is idempotent and prints names only. `--strict` refuses a
   name with no handler and keeps the file.
   A failed import stops the upgrade and **resumes, it does not roll back**: the import runs after the commit
   point and after the migration, so putting the 0.7.0 files and `.env` back would leave 0.7.0 on a 0.8.0
   schema. The file stays (mode 600), the upgrade record stays in `state.json`, and the same command run again
   imports again. Until the file is imported `./openprocessor start` runs the import first and every other
   command that could bring the app up is refused. After a `--no-start` upgrade, `./openprocessor start`
   finishes it.
4. **Rewrite of `.env` (E4a).** After steps 1 and 2: the new `.env` is the generated starter template with the
   A values of the old file filled in, then one block "Your settings kept from 0.7.0" with every other uncommented
   line of the old file that is a B name and differs from its default (managed keys whose value equals
   `.install/managed.env` are dropped). The old file stays as `.env.pre-0.8.0`.
5. **After the upgrade** every moved and deleted name is in `RETIRED_ENV` (`src/config/retired_env.py`), so a
   checkout or a hand-edited `.env` that sets one is refused at start with the place it moved to (for example
   `OP_SMTP_HOST was removed: set it in Settings > Server settings > Email; the upgrade imported your value`).
   `python -m src.services.settings_import <path to a .env>` is the same import for a checkout. The Rust twin is
   regenerated (`scripts/codegen/retired_env_contract.py`, `contracts/json/retired_env.json`).
6. **Removed names that lose nothing** (`GPU_ID`, `OP_EMBEDDING_DIM`, `OP_ENCODER_EMBEDDING_DIM`, `OP_API_TAG`,
   `OP_API_PREFIX` when it equals `/curation`) go on `RETIRED_STRIPPED_ENV`: the upgrade deletes them silently.
   `OP_PE_TEXT_TRITON_MODEL` goes on `RETIRED_RENAMED_ENV` (to `PE_TEXT_MODEL`).

### 4.5 Server settings (deployment-wide, card E2)

- **Storage:** one `deployment_settings` row, key `server_settings` (migration adds the key to the check
  constraint, the way `0070_transcript_link_key.py` added `opentranscribe_link`). Value: a JSON document with the
  sections `sign_in`, `email`, `phones`, `videos`, `exports`, written whole with `expected_revision` (409 on a
  stale revision, the `src/db/repos/settings.py` pattern). A missing row means every default.
- **Model:** `src/services/server_settings/model.py` `ServerSettings` (pydantic, frozen) with every field of the
  table in 3.3 and the same default and bounds the env reader has today (for example `password_min_length` 8 to
  64, `smtp_security` one of `starttls`, `tls`, `none`, `media_transcode` one of `nvenc`, `off`,
  `export_keep_last` at least 0).
- **Cache:** `src/services/server_settings/store.py`: `async def read(session)` caches on a new counter row
  `server_settings` in `deployment_counters`, bumped in the same transaction as the write
  (`src/db/repos/deployment_counters.py`); a worker without a request session uses `async def current()`, which
  opens `deployment_tx`. An unreadable row is an error, never a silent default (fail closed).
- **How code reads a setting (fixed here, so E6 and E7 do not each invent it).** Today's readers are plain
  functions called from anywhere (`smtp_settings()`, `account_settings()`, `MediaSettings.from_env()`,
  `hints_enabled()`), many of them in synchronous helpers with no session. The counter watch is async
  (`CounterWatch.revision`), so a synchronous helper cannot ask it. The rule: **the entry point reads the settings
  once and passes the section down as a value.** A route reads through a FastAPI dependency
  (`read(session)`); a Celery task reads once at its start through `def read_sync(session)` (a plain read on the
  task's own session, no cache: one indexed row per task); a helper that used to read the environment takes the
  section (`SignIn`, `Email`, ...) as an argument. No helper opens a session of its own and no module keeps a
  process-global copy. The start-up refusals that read the environment in `src/app/factory.py` (`smtp_settings()`
  for a half-set mail account) move to the validation of the `PATCH`; the network part of `account_settings()`
  stays there.
- **Routes** (admin only, registered in `src/routers/_access.py`): `GET /curation/admin/settings` (values, revision,
  and the served option lists and words the screen shows) and `PATCH /curation/admin/settings` (one section or
  more, `expected_revision`). Thin handlers over the service; `make contracts` in the same commit.
- **Audit:** each write adds a line to the existing admin audit log (`GET /curation/admin/audit`) naming the
  section, never a value.

### 4.6 Project features (card E8)

- **Storage:** new nullable JSONB column `project_settings.features` (migration; `SETTINGS_COLUMNS` gains it).
  Null means the defaults, which equal today's env defaults (`scores` off, `semantic_search` on,
  `viz_projection` off, `select_diverse` off, empty term lists, `probe_actionable_min_confidence` 0.5 as in
  `CurationConfig`).
- **Routes:** `GET /curation/projects/{project}/settings/features` and
  `PATCH /curation/projects/{project}/settings/features` (`expected_revision`, 409 on stale). Cached per project
  through the existing `project_settings:<project id>` counter.
- **Readers:** `src/services/curation/strategy_flags.py` (`_scores_enabled`, `_scores_shadow`,
  `_select_diverse_enabled`, `_semantic_search_enabled`, `_viz_projection_enabled`) read the bound project's
  features; the same for `src/routers/curation/scores.py:35`, `viz.py:54`, `_search_params.py:26`,
  `src/services/curation/diverse_order.py:120`, `src/services/system_capabilities.py:403`,
  `src/services/curation/new_class_terms.py:53`, `src/routers/curation/probe.py`, and
  `scripts/curation/backfill_scores.py:56`.

## 5. Cards

Every card: worktree `.claude/worktrees/<lane>`, branch `lane/<lane>` from `int/v080` at its wave's base; the
rules of plan 23 section 2 apply in full (shared environments, red first, light checks only, no database, compose,
GPU or full-suite run in a lane, `scripts/dev/lane_check.sh` green before hand-back, the corner-cut checklist,
CHANGELOG and upgrade-note sentences handed to Q9, never `--no-verify`, never push). Read
`docs/development/code_standards.md` first. Every card cites the pages of section 2 it relied on. Names below were
read at `e01ce23c5b`; re-check with `rg` and stop on a mismatch.

**Shared files of these cards** (each card edits only its own lines; the coordinator merges hunk by hunk):
`src/config/env_catalog.toml` (a card deletes or edits only its own rows; generated outputs are rerun by the
coordinator at merge), `src/config/retired_env.py` with `contracts/json/retired_env.json` (regenerated) and
`scripts/lib/retired_env.sh` (own entries only; its lists today are `RETIRED_REMOVED_ENV`, `RETIRED_RENAMED_ENV`
and `RETIRED_STRIPPED_ENV`), `tests/test_env_surface.py` (own test or guard item only), `src/config/curation.py`
(a card removes only its own `CurationConfig` fields and their `from_env` lines), the compose files (own lines
only), `src/routers/_access.py` and `src/routers/curation/__init__.py` (own route and import lines). Every file
these cards share with a card of plans 22 to 24 is ordered in plan 23 section 4.

**Rules for every card of this plan, beside plan 23 section 2:**

- **Every reader, not only the ones listed.** The first step is `rg -l '<each name of the card>'` over the whole
  tree except `docs/design/`, `docs/research/`, `docs/releases/`, `docs/benchmarks/` and the changelogs. The card
  owns every hit for its names: code, the compose files (the home overlay too), the helm chart, the harness
  compose files under `docker/test/`, the bench and release scripts, the tests, and the sentences of docs pages
  that name the variable (the `docs-vs-code` hook is red while a page names a variable nothing reads). A hit in a
  file that an open lane owns (plan 23 section 4) is reported and waits for that lane. The docs lanes Q8a and Q8b
  start after these cards and keep their sentences.
- **Revision numbers are reserved** (plan 23 section 2, migrations): E2 writes `0103`, E8 writes `0104`.
- **A new `scripts/lib/*.sh`** gets its line in `release-manifest.txt` and is loaded where it is used
  (plan 23 section 2: an installed product gets only the listed files).
- **After the layout lane.** The repo layout lane (plan 26: compose overlays into `deploy/compose/`, the
  requirements files into `requirements/`) merges before wave 1. Where a card below names a moved file, plan 26's
  table of old and new paths wins, and that is not a mismatch to stop on.

### E1a `v8-env-catalog`: the catalog, the generator, the guard (Sonnet, effort high; wave 1; 6 h)

- **Owns:** new `src/config/env_catalog.toml`, new `scripts/codegen/env_reference.py`, new
  `docs-site/docs/configuration/environment-reference.mdx` (generated), new `scripts/lib/env_managed_keys.sh`
  (generated, not yet sourced), `tests/test_env_surface.py`, new `tests/codegen/test_env_reference.py`,
  `scripts/docs/check_docs_vs_code.py` (`_template_names`, `check_compose_vars`, delete `check_template_names` and
  its registration), `tests/test_docs_vs_code.py` (only the cases of those two checks), one hook line in
  `.pre-commit-config.yaml` (PD1 adds its own hook there in the same wave: own lines, merged hunk by hunk), the
  new page's entry in `docs-site/sidebars.ts` (beside `configuration/basic`; own line only). Does **not** change
  `env.template` (E1b does) and does not add `env_managed_keys.sh` to `release-manifest.txt` (E4a does, when it
  sources the file).
- **Steps:** (1) write a throwaway bootstrap under `.claude/tmp/` that reads `env.template` and emits a catalog row
  per name with the comment block above it as `detail`; (2) set `class`, `kind`, `card` from the appendix of this
  plan (the appendix is the spec; a name the lane finds that the appendix lacks, or a class it disagrees with, is
  a question in the hand-back, not a decision); (3) write each `summary` by hand, one line, no lane ids, no history,
  no Triton; (4) the generator and its `--check`; (5) the guard of section 4.2, items 1, 2, 5, 6 (items 3 and 4 come
  with E1b and E5); (6) move `_CODE_SIDE_ALLOWLIST` and `_TEMPLATE_SIDE_ALLOWLIST` of `tests/test_env_surface.py`
  into catalog rows (`internal` or B) and delete both dicts.
- **Red first:** in `tests/test_env_surface.py`, a catalog without `YOLO_MODEL` (a non-`OP_` read) fails direction
  1 (today's scan ignores non-`OP_` names: red on the old code); a catalog row for a name nothing reads fails
  direction 2; `tests/codegen/test_env_reference.py`: an edited reference page fails `--check`.
- **Light checks:** `.venv/bin/python -m pytest tests/test_env_surface.py tests/codegen/test_env_reference.py
  tests/test_docs_vs_code.py -q --no-cov`; `.venv/bin/python scripts/docs/check_docs_vs_code.py`;
  `scripts/dev/lane_check.sh`.
- **Rule for lanes merged after E1a:** a lane that adds a variable adds a catalog row (and, until E1b merges, also
  its `env.template` line). A lane that started before E1a merged and hands back only an `env.template` line gets
  its row written by the coordinator at merge (a two-minute step; the coordinator reruns the generator).
- **Done when:** the guard and the drift hook are green on the merged tree, the reference page builds in the docs
  site (`npm run build` in `docs-site/` is the coordinator's G0 step), and every appendix name is a row.
- **Pending wave run:** `py-offline`; the docs-site build in G0.

### E2 `v8-server-settings`: server settings store, routes and the import command (Sonnet, effort high; wave 1; 5 to 6 h; Opus review before merge: an admin write route and a migration)

- **Owns:** new `src/services/server_settings/` (`model.py`, `store.py` with `read`, `read_sync` and `current`
  as section 4.5 fixes them, `service.py`), new `src/db/repos/server_settings.py`, new migration
  `src/db/migrations/versions/0102_server_settings_key.py` with its `src/db/migrations/schema_0102/` package and
  its offline test under `tests/storage/` (the pattern of `0098_drop_unused_schema`; it adds `server_settings` to
  the check of `deployment_settings`), `src/db/models/projects.py` (`DEPLOYMENT_SETTING_KEYS` gains
  `server_settings`), `tests/storage/test_deployment_setting_keys_offline.py` (it pins the key list),
  `src/db/repos/deployment_counters.py` (the `server_settings` counter name), new
  `src/routers/curation/admin_settings.py` (its import line in `src/routers/curation/__init__.py`) and its wire
  models in new `src/schemas/curation/admin_settings.py`, own lines in `src/routers/_access.py` (class `admin`;
  `tests/auth/test_route_access.py` `test_every_route_has_a_class` is red without them), `contracts/`
  (regenerated), new
  `src/services/settings_import/` (`__main__.py`, `registry.py`: a name to a handler; this card registers no
  handler, the C cards do), `scripts/lib/retired_env.sh` (the empty `RETIRED_MOVED_ENV` and
  `RETIRED_SECRET_ENV` arrays and their handling in `migrate_retired_env`), `tests/db/_schema_head.py` (`HEAD`),
  new tests: `tests/server_settings/test_model.py`, `tests/server_settings/test_routes.py` (stub session),
  `tests/server_settings/test_import.py`, `tests/installer/test_retired_env_moved.py`, a plan test
  `tests/db/test_server_settings_plan.py` (pending wave run, `db` marker) through `tests/db/_site_plan.py`.
- **Names:** `DeploymentSetting`, `DEPLOYMENT_SETTING_KEYS`, `bump_counter`, `bump_counter_sync`,
  `get_counter_watch` (`src/services/projects/counter_watch.py`), `deployment_tx`, `sync_deployment_tx`,
  `RevisionConflictError` (defined in `src/db/repos/config_base.py`, re-exported by `src/db/repos/config.py`),
  `migrate_retired_env`, `refuse_retired_env` (both in `scripts/lib/retired_env.sh`; the Python refusal is
  `reject_retired_env` in `src/config/retired_env.py`).
- **Read first and cite:** the library settings service (`src/services/library/settings.py`, its counter cache),
  `src/db/repos/model_residency.py` (the `deployment_settings` read and upsert SQL), migration
  `0070_transcript_link_key.py`; FastAPI dependencies; PostgreSQL "Transaction Isolation" (the revision check).
- **Red first:** a `PATCH` with a stale revision answers 409; a non-admin answers 403; a field outside its bounds
  answers 422 naming the field; the importer refuses `OP_SMTP_PORT=abc` (once E6 registers it; here a test handler)
  and never overwrites a stored value; `migrate_retired_env` moves a listed name's value into
  `.install/settings-import.env` (mode 600) and out of `.env`, and leaves a commented line alone.
- **Hands back with** the one accepted red of a migration lane (`tests/codegen/test_schema_dump_at_head.py`,
  plan 23 section 2).
- **Light checks:** the new tests, `tests/installer/test_static.py`, `bash -n`, shellcheck and shfmt on
  `scripts/lib/retired_env.sh`, `make contracts-check`, `scripts/dev/lane_check.sh`.
- **Done when:** the routes serve every section with its defaults, the importer and the `.env` extraction work on
  fixtures, and the Opus review has no blocking finding.
- **Pending wave run:** `py-offline`, `py-db` (plan test, the revision race), `acceptance-upgrade` (with E4b).

### E1b `v8-env-starter`: the starter template (Sonnet, effort medium; wave 2, after E1a; 3 to 4 h)

- **Owns:** `env.template` (generated, A only), the generator's template output in
  `scripts/codegen/env_reference.py`, the env-surface guard item 3 (section 4.2), the tests that read
  `env.template` for B names: `tests/test_generic_default_docs.py`, `tests/test_pe_data_parallel.py`,
  `tests/test_footprint_tables.py`, `tests/test_no_search_service_shell.py`, `tests/test_host_sizing.py`,
  `tests/test_harness_matches_product.py`, `tests/compose/test_backup_services.py`,
  `tests/compose/test_control_plane_env_keys.py`, `tests/compose/test_video_engine_service.py`,
  `tests/installer/test_cli_profile_command.py`, `tests/installer/test_env_generator.py` (each repointed to the
  catalog or the generated reference; a test whose subject was "documented in env.template" now asserts "is a
  catalog row"), `docs-site/docs/configuration/basic.mdx` (rewritten around the 24 names),
  `docs-site/docs/configuration/advanced.mdx` (deleted; its content is the reference page; links repointed, and
  its `configuration/advanced` entry removed from `docs-site/sidebars.ts`, or the docs build fails),
  `docs-site/docs/cropwright/configuration/environment-variables.md` (points at the reference).
- **Red first:** guard item 3 with today's template (496 names, red), then green.
- **Not owned:** the installer's use of the template (`env_generate`, `env_set_default` reading template defaults
  at `setup-openprocessor.sh:1660`): A defaults are unchanged and B names leave the template, so
  `env_set_default`'s "template default" for a managed key becomes empty; E4a moves those keys to
  `.install/managed.env`. The lane checks that no installer test goes red because of it and reports any that does.
- **Light checks:** the touched tests, the docs check, `scripts/dev/lane_check.sh`.
- **Done when:** the template holds the 24 names of section 3.2 with one line each and every repointed test is
  green.
- **Pending wave run:** `py-offline`, `install-trt` (a fresh install from the short template).

### E3 `v8-env-dead`: delete the dead and duplicate names (Sonnet, effort medium; wave 2, after E1a; 3 to 4 h)

- **Owns:** `src/config/settings.py` (the seven unread fields; `api_version` becomes a plain property that reads
  `_read_version()`), `src/clients/pe_encoder.py` and `src/clients/pe_text_backends.py` (`OP_PE_TEXT_TRITON_MODEL`
  gone; `TritonModelConfig.PE_TEXT_MODEL` is the one name), `src/config/curation.py` (`embedding_dim`,
  `encoder_embedding_dim` fields and lines), `src/services/curation/model_choices.py` (the constants),
  `scripts/lib/config.sh` (no `GPU_ID` write), `scripts/lib/retired_env.sh` (`GPU_ID`, `OP_EMBEDDING_DIM`,
  `OP_ENCODER_EMBEDDING_DIM` on `RETIRED_STRIPPED_ENV`; `OP_PE_TEXT_TRITON_MODEL|PE_TEXT_MODEL` on
  `RETIRED_RENAMED_ENV`), `src/config/retired_env.py` (the same four), `contracts/json/retired_env.json`
  (regenerated), the catalog rows of these names. The `CROPWRIGHT_*` part of the first draft of this card is
  already done (section 3.4): nothing of it is left to code.
- **Red first:** `tests/config/test_settings_fields.py` (new): every `Settings` field has a reader outside the class
  (red: seven do not); a model-choices test that the served `dims` equal the encoders' constants with the two
  variables set to nonsense (red today); `scripts/lib/config.sh` writes no `GPU_ID` line (red today).
- **Light checks:** touched tests, `tests/test_env_surface.py`, `bash -n`, shellcheck, shfmt,
  `scripts/dev/lane_check.sh`.
- **Done when:** the names are gone from code and catalog, and stripped or renamed as listed.
- **Pending wave run:** `py-offline`, `acceptance-upgrade`.

### E5 `v8-env-secrets`: secrets out of env values (Sonnet, effort high; wave 2, after E1a and E2 merge; 4 to 5 h; Opus review before merge: secrets)

Merge: when its review passes. (The first draft held it for E4b's batch, because until E4b the installer still
writes a given token into `.env`. No stack runs between the two merges, E4b always merges before gate G0, and an
open branch on the shared retired-settings and compose files costs more than it saves.)

- **Owns:** the four readers: `src/config/opentranscribe.py` (`OP_TRANSCRIBE_PASSWORD_FILE`, read like
  `TOKEN_FILE_ENV`), `src/services/labeling/vlm_endpoints.py` and `src/services/labeling/vlm_client.py` (the
  built-in endpoint's key is the secret ref `secret:env_endpoint`), the `HF_TOKEN` readers (`rg -n 'HF_TOKEN'
  src scripts export docker` at start; each moves to `huggingface_hub.get_token()` or the file), the Grafana
  service and the gateway refusal of a default password (the lane finds it with `rg -n
  GF_SECURITY_ADMIN_PASSWORD`), the secret mounts in `docker-compose*.yml` (own lines),
  `scripts/lib/secrets_control_plane.sh` (creates `secrets/grafana/admin_password` with a random value on a fresh
  install), `scripts/lib/retired_env.sh` (the four `RETIRED_SECRET_ENV` entries; the move into a file is E2's
  code in `migrate_retired_env`), `src/config/retired_env.py`, the catalog rows, guard item 4
  (section 4.2) and the OpenTranscribe test of `tests/test_env_surface.py`. Also every sender of the four names
  in the harness and the scripts (`docker/test/compose.yml`, `scripts/lib/setup_services.sh`,
  `scripts/lib/vlm_switch.sh`, `scripts/release/install_steps_check.sh`; `scripts/lib/config.sh` only its
  `HF_TOKEN` lines, E3 and E4a own the rest of that file in their turn).
- **Not owned:** where the installer stores a token it is given (`HF_TOKEN_FILE` or `HF_TOKEN`, read by
  `read_hf_token_unattended` in `setup-openprocessor.sh` and written to `.env` today): E4b. The installer's
  inputs keep their names, so F16b's round input (plan 23) is unchanged.
- **Read first and cite:** the Docker secrets page, the Grafana Docker page (`__FILE`), the huggingface_hub
  environment page (`HF_TOKEN_PATH`), and for vLLM the page of the pinned version on how it reads the token.
- **Red first:** guard item 4 (red: four names); the transcribe settings read the password from a file and never
  from the environment; the built-in VLM endpoint's key comes from its secret file; a `.env` with `HF_TOKEN=x`
  run through `migrate_retired_env` leaves `secrets/huggingface/token` (mode 600, content `x`) and no line in
  `.env`, and prints no value.
- **Light checks:** touched tests, shellcheck and shfmt, `docker compose config --quiet` on touched files,
  `scripts/dev/lane_check.sh`.
- **Done when:** no A or B setting holds a secret value and the moves are covered by tests.
- **Pending wave run:** `py-offline`, `py-live` (VLM labelling with a keyed endpoint, OpenTranscribe link fake),
  `acceptance-upgrade`, monitoring stack start in C6.

### E6 `v8-settings-server-a`: email, phones, videos and exports into the app (Sonnet, effort high; wave 2, after E2, E3 and LD3 merge; 5 h)

LD3 (plan 24, wave 1) edits `src/services/phone/hints.py` first. Readers follow the rule of section 4.5: the
route or task reads the settings once and passes the section down; `src/app/factory.py` loses its
`smtp_settings()` start check (a half-set mail account is refused by the `PATCH` instead, and a missing password
file turns email off with a served reason).

- **Owns:** `src/config/smtp.py` (`smtp_settings()` reads the `email` section; `OP_SMTP_PASSWORD_FILE` stays env),
  `src/config/phone.py` (`hints_enabled`, `title_drafts_enabled`), `src/config/media.py` (`transcode` from the
  `videos` section; `OP_MEDIA_CACHE_MAX_GB` stays env), `src/services/curation/export_retention.py`,
  `scripts/curation/prune_exports.py:85`, the `export_keep_last` lines of `src/config/curation.py`, their callers
  (`src/services/sharing/email/prefs.py`, `outbox.py`, `src/services/periodic/share_notify.py`,
  `src/services/phone/hints.py`, `titles.py`, `src/routers/curation/library_videos.py:82`,
  `src/services/periodic/video_prepare.py`, `src/services/library/video/*.py` that call `MediaSettings.from_env`),
  `src/domain/outbound.py` and `src/services/library/outbound.py` (each entry names its screen, not a variable),
  the import handlers of these 9 names, the compose pass-through lines of these names, `docker/test/compose.mailpit.yml`
  (the harness sets the mail server through `PATCH /curation/admin/settings` instead of env: the lane finds the
  live tests that rely on the overlay with `rg -l mailpit tests/live docker/test scripts/test` and puts the call
  in their shared fixture), the `_SMTP_VARS` test of `tests/test_env_surface.py`, `src/app/factory.py` (the start
  check above), catalog rows, `RETIRED_MOVED_ENV` and `RETIRED_ENV` entries.
- **Red first:** with `server_settings.email.host` set and no env, the outbox sends to that host (red: today it
  reads env); a changed `phones.hints` is seen by another process within the counter window; the importer carries
  each of the 9 values; the outbound list names Settings, not `OP_SMTP_HOST`.
- **Light checks:** touched tests, `make contracts-check`, `scripts/dev/lane_check.sh`.
- **Done when:** no reader of the 9 names is left and the harness mail test path no longer sets them.
- **Pending wave run:** `py-offline`, `py-live` (phone hints), `acceptance-upgrade`; mail through Mailpit is no
  tier of the round: it is the email row of the sharing kit (`scripts/bench/share_eval.py` with
  `scripts/bench/_share_stack.py`, on the harness of `docker/test/README.md` with `compose.mailpit.yml`), a C2
  row of plan 21. The lane owns what that kit and the README's bring-up steps need to set the mail server through
  the settings route instead of env.

### E7 `v8-settings-sign-in`: sign-in settings into the app (Sonnet, effort high; wave 2, after E2 and LD1 merge; 5 to 6 h; Opus review before merge: authentication)

- **Owns:** `src/config/accounts.py` (the network part, `OP_PUBLIC_URL`, `OP_LOOPBACK_PORTS`,
  `OP_EXTRA_ORIGINS`, `OP_TRUSTED_PROXIES`, `OP_OIDC_CLIENT_SECRET_FILE`, stays `AccountSettings`; the sign-in part
  moves to the `sign_in` section), `src/services/accounts/oidc.py`, `oidc_provider.py`, `sign_in.py`,
  `passwords.py`, `passkeys.py`, `src/routers/curation/auth.py` (what the sign-in page is served: password on,
  provider button text), `src/core/auth.py` only where it reads these fields, the import handlers of the 11 names,
  `docker/test/compose.oidc.yml` and `docker/test/compose.oidc-claims.yml` (the fake provider is set through the
  admin route in the seed step), `scripts/admin/users.py` and `scripts/lib/cli_core.sh` `cmd_user` (new
  `./openprocessor user password-sign-in on|off`, the escape hatch, as Immich's `enable-password-login`), catalog
  rows, retired entries.
- **Safety rules (fail closed):** a `PATCH` that turns password sign-in off is refused unless the provider is set
  and its discovery document answered at save time (one bounded fetch with a timeout), so an admin cannot lock
  everyone out from the UI; the OIDC client and discovery cache key on the settings revision, so a change takes
  effect within the counter window and an old client is never used after a change; an unreadable settings row
  refuses sign-in by provider (it never falls back to "provider off, password on"). **The import is the one
  exception to the save check:** the upgrade writes the install's old values as they were, with the env reader's
  validation and no discovery fetch (the provider may be unreachable during an upgrade, and the install already
  ran with those values).
- **Readers follow section 4.5:** `sign_in.py`, `passwords.py`, `passkeys.py` and `oidc.py` take the `sign_in`
  section from their route (a dependency) instead of calling `account_settings()` inside a helper;
  `account_settings()` keeps only the network part, which `src/core/cors.py`, `src/core/auth.py` and
  `src/app/factory.py` still read from the environment.
- **Red first:** password sign-in off is refused with no provider; a provider change reaches another process
  within the window; the CLI command turns password sign-in back on with the database only; the importer carries
  the 11 values.
- **Light checks:** touched tests, shellcheck and shfmt on `cli_core.sh`, `make contracts-check`,
  `scripts/dev/lane_check.sh`.
- **Done when:** sign-in reads the database, the escape hatch works, and the Opus review has no blocking finding.
- **The accounts kit:** the real proof of sign-in by provider is not a tier of the round. It is the kit
  `scripts/bench/accounts_eval.py` on the `op-gate34` harness (`docker/test/README.md`: rows `passwords`, `oidc`
  with Dex, `oidc_claims` with `docker/test/fake_oidc.py`, `passkeys`). The lane owns what the kit needs to set
  the provider through the admin settings route instead of env (the bring-up steps of that README, the kit's
  set-up code under `scripts/bench/_accounts_*.py` where it names these variables, `scripts/bench/_test_password.py`).
- **Pending wave run:** `py-offline`, `py-live` (password sign-in), `fe-passkeys`, the kit's rows `passwords`,
  `oidc`, `oidc_claims` and `passkeys` as C2 rows of plan 21 and again in C6 on the https install, `fe-e2e`
  (sign-in page), `acceptance-upgrade` (an install with OIDC set upgrades and still signs in by provider).

### E8 `v8-settings-features`: curation features and labelling words per project (Sonnet, effort high; wave 2, after E2 merges (the import registry) and A0's delete list is committed; 5 to 6 h)

- **First step:** read A0's list (plan 23). A flag whose route A0 deletes is not moved: it is deleted with the
  route by A1, and this card drops it from its list (report it).
- **Owns:** new migration `0103_project_features` (column `project_settings.features`; revision file,
  `schema_0102/` package and offline test, as `0098_drop_unused_schema`), `src/db/models/config.py`
  (`ProjectSettings`), the schema plan module of `project_settings` under `tests/db/` (the whole-schema test
  compares it), `src/db/repos/settings.py` (`SETTINGS_COLUMNS`, `SettingsRow`), new
  `src/services/curation/project_features.py`, new routes in new `src/routers/curation/project_features.py` (its
  import line in `src/routers/curation/__init__.py`) with wire models, own lines in `src/routers/_access.py`, the
  two routes in `tests/curation/cross_project_leak/_route_tables.py` and `_route_bodies.py` (own lines: shared
  registries of plan 23 section 2), `contracts/`, the readers listed in section 4.6
  (`src/services/system_capabilities.py` only
  its semantic-search rule; PD1 changed `_model_upload` there in wave 1), the harness lines that set these flags
  (`docker/test/compose.yml`), the
  `probe_actionable_min_confidence` lines of `src/config/curation.py`, the frontend readers of these names
  (`frontend/src/lib/strategies.ts`, `frontend/src/lib/components/StrategyBar.svelte`, only where they name the
  variable in words), import handlers (every live project without `features`), catalog rows, retired entries,
  `tests/db/_schema_head.py`.
- **Red first:** with `features.scores = 'on'` in one project and nothing in env, that project's `/methods` lists
  the score strategies and another project's does not (red today: one env flag for all); a stale `PATCH` is 409;
  the importer writes the env values into projects without features and leaves a project with features alone.
- **Hands back with** the migration lane's one accepted red.
- **Light checks:** touched tests, `make contracts-check`, vitest of the touched frontend files,
  `scripts/dev/lane_check.sh`.
- **Done when:** none of the 8 names (or fewer, after A0) is read from env.
- **Pending wave run:** `py-offline`, `py-db` (plan test of the features read and write), `py-live`
  (`/methods` per project), `acceptance-upgrade`.

### E4b `v8-env-import-run`: run the import during upgrade and install (Sonnet, effort high; wave 3, first after F17b, E2 and E5 merge; 4 h; Opus review before merge: upgrade data safety)

- **Owns:** `setup-openprocessor.sh` (after `db-migrate` in the upgrade and install start path: run the importer
  when `.install/settings-import.env` exists, stop the upgrade on its failure, delete the file on success; store a
  token given as `HF_TOKEN_FILE` or `HF_TOKEN` in `secrets/huggingface/token`, never in `.env`: the functions
  around `read_hf_token_unattended`), `openprocessor` (only if `start` is the path
  that runs `db-migrate` after an upgrade with `--no-start`: the lane reads LD1's merged `cmd_start` first), new
  `scripts/lib/settings_import.sh` with its line in `release-manifest.txt` and its `source` line, installer tests
  under `tests/installer/`.
- **Red first:** a 0.7.0 fixture install with `OP_SMTP_HOST`, `OP_PASSWORD_SIGN_IN=false` and `HF_TOKEN` set: after
  the dry-run plan, the import command line is in the plan and `.env` keeps none of the three (red today); a failed
  import keeps `.install/settings-import.env` (mode 600) and a re-run of the same command imports it (resume,
  not rollback: the schema is already migrated).
- **Light checks:** the installer tests, `bash -n`, shellcheck, shfmt, `scripts/dev/lane_check.sh`.
- **Done when:** the upgrade carries every moved value and secret with no manual step.
- **Import file access:** `.install/settings-import.env` is mode 600 and owned by the installing user, while the
  `db-migrate` container may run as another uid and could not read the mounted file: the lane checks the uid and
  either runs the importer as the file's owner or passes the file in a way the container can read (a fixture test
  with a non-root `db-migrate`), and deletes the file after the import.
- **Pending wave run:** `acceptance-upgrade` (0.7.0 to 0.8.0 with moved settings and secrets set),
  `install-trt`, the C6 upgrade row.

### E4a `v8-env-managed`: installer values in `.install/managed.env`, and the `.env` rewrite (Sonnet, effort high; wave 3, after E4b; 5 to 6 h; Opus review before merge: upgrade data safety)

- **Owns:** `setup-openprocessor.sh` (`env_set`, `env_set_default`, the reads of managed keys at `:4753` to
  `:4803`, the compose command), `openprocessor` (the compose command at `:165`), `scripts/lib/env_generator.sh`
  (`env_generate`: the fresh file is the starter template; the upgrade rewrite of section 4.4 step 4),
  `scripts/lib/config.sh`, `scripts/lib/footprint.sh`, `scripts/lib/cli_footprint.sh`, `scripts/lib/cli_gpu.sh`,
  `scripts/lib/host_sizing.sh`, `scripts/setup.sh` (write to `.install/managed.env`), `scripts/lib/compose_files.sh`
  if it builds compose commands, `Makefile` (the compose command; after F19c merged), the `env_file:` lists of
  `docker-compose.yml`, `docker-compose.home.yml`, `docker-compose.gpu-arbiter.yml` (the two overlays where plan
  26's layout lane put them; after E5 and E6 merged their own lines of the compose files; E10 removes its
  pass-through lines in the same wave, disjoint hunks), `.gitignore`
  (`.install/` if missing), `scripts/lib/env_managed_keys.sh` (now sourced; its line in `release-manifest.txt`),
  installer tests, and **the upgrade proof**: `scripts/release/acceptance_phases_upgrade.sh` (after LD6, plan 24)
  seeds the old install's `.env` (`UP_OLD_ENV`) with one moved setting of each merged C card
  (`OP_SMTP_HOST`, `OP_PASSWORD_MIN_LENGTH`, `OP_SCORES_ENABLED`), one secret (`OP_VLM_API_KEY`) and one
  person-set B value, and its check phase asserts after the upgrade: each value is served by
  `GET /curation/admin/settings` or the project's features route, the secret is a mode-600 file and in no `.env`
  line, the B value is kept in the short `.env`, and `.env.pre-0.8.0` holds the old lines. Without this the tier
  `acceptance-upgrade` proves nothing about this plan.
- **E9b's rows:** the installer still writes `OP_INGEST_PRIMARY_DETECTOR_MODEL`. When E9b has not started as this
  lane hands back (its card), this lane re-classes E9b's twelve catalog rows to B, that one as `managed`.
- **Red first:** after a fresh install fixture, `.env` holds only A names and `.install/managed.env` the managed
  ones (red today); a person's `.env` value of a managed key wins over the computed one in
  `docker compose config` (interpolation order); the upgrade rewrite of a 0.7.0 `.env` keeps every person-set
  value and the old file as `.env.pre-0.8.0`.
- **Light checks:** installer tests, `tests/compose/` tests, `docker compose ... config --quiet` with both env files,
  `bash -n`, shellcheck, shfmt, `scripts/dev/lane_check.sh`.
- **Done when:** a fresh `.env` has the 24 names and the upgrade leaves the same plus the person's own overrides.
- **Pending wave run:** `install-trt`, `acceptance-upgrade`, `py-offline` (compose and installer tests), C6.

### E11 `v8-settings-server-ui`: the Server settings screen (Sonnet, effort medium; wave 3, after E6, E7 and PD3 merge (PD3 adds its own row to `ADMIN_ITEMS` first); 4 to 5 h)

- **Owns:** new `frontend/src/routes/admin/settings/+page.svelte` (sections Sign-in, Email, Phones, Videos,
  Exports; served option lists and words only; a stale save shows the 409 message and reloads), the admin item
  in `frontend/src/lib/settings/hubNav.ts` (`ADMIN_ITEMS` gains "Server settings", `hubCurrent` maps the path), the
  hand-written wire types in new `frontend/src/lib/types_admin_settings.ts` pinned by new
  `frontend/src/lib/contract/adminSettingsContract.test.ts`, vitest for the page logic, the user guide page that
  names these settings (`docs-site/docs/operations/accounts-and-sign-in.mdx`, the Sign-in and Email sentences).
- **Red first:** the contract pin fails against a contract without the route (before E2's contract is merged in
  the lane's base it is present, so the red is a planted field mismatch, reported); the nav test lists the item for
  an admin and not for a user.
- **Light checks:** `npm run check`, vitest of touched files, the docs check, `scripts/dev/lane_check.sh`; the page
  opened in a browser against the stub e2e server, full-page screenshots at desktop and 430 px, viewed (the
  owner's rule for UI work).
- **Done when:** every section saves and reloads its values, and the screenshots are in the hand-back.
- **Pending wave run:** `fe-unit`, `fe-e2e`.

### E8b `v8-settings-features-ui`: the Features screen (Sonnet, effort medium; wave 3, after E8 and PD3 merge; 3 h)

- **Owns:** new `frontend/src/routes/p/[project]/settings/features/+page.svelte`, the section entry in
  `frontend/src/lib/settings/settingsNav.ts` (group `project`), the page's rule in
  `frontend/src/lib/projects/projectPanels.ts` (`WORKSPACE_ONLY_PAGES`: the lane decides from the readers of
  section 4.6 whether a library shows the page, and says so), types and contract pin
  (`frontend/src/lib/types_project_features.ts`, `frontend/src/lib/contract/projectFeaturesContract.test.ts`),
  vitest.
- **Light checks and done:** as E11, for one screen.
- **Pending wave run:** `fe-unit`, `fe-e2e`.

### E9a `v8-settings-profiles`: region profile, item text and prompt pack defaults out of env (Sonnet, effort high; wave 3, after PD2, F7a and F19a merge; 5 to 6 h; Opus review before merge: labelling path)

- **Owns:** `src/services/detection/profile_registry.py` (`region_profile_from_env`, `ensure_env_region_profile`
  and their callers deleted; registration of code-registered profiles stays), `src/config/detection_profile.py`
  (two new fields for item text: the minimum confidence, and whether OCR lines are stored, default as today),
  `scripts/curation/worker/runtime.py:195` and `stage_a.py:130` (item text from the profile),
  `src/services/labeling/vlm_prompt_resolution.py` (no file packs from env), the `prompt_pack_path`,
  `prompt_pack_paths`, `item_text_*` lines of `src/config/curation.py`, the region profile wire model and
  `contracts/`, import handlers (for each live project without an active region profile: the env-built profile
  becomes a document named `deployment-default` and is activated; each pack file becomes a pack document, and
  `OP_PROMPT_PACK_PATH`'s pack is activated where none is), catalog rows, retired entries (including the
  `OP_REGION_DETECTION_<FIELD>` pattern: the refusal checks the prefix, as `reject_legacy_detection_env` does for
  the old prefix), the harness and script senders (`docker/test/compose.yml`,
  `scripts/curation/worker/state.py`, `scripts/curation/requeue_regions.py`,
  `scripts/curation/reclassify_after_registry_growth.py`), and the lines of
  `scripts/release/acceptance_phases_upgrade.sh` that seed and check `OP_REGION_DETECTION_IDENTITY_TEXT` (the
  0.7.0 name is renamed to `OP_REGION_DETECTION_PLATE_TEXT` first, as today, and then imported into the region
  profile document: the check reads the document, not `.env`; E4a edits other lines of that file in the same
  wave, disjoint hunks).
- **Red first:** a project with no active region profile and the env set: after import it has the activated
  document and the worker uses it with no env; item text off in the profile stores no lines.
- **Pending wave run:** `py-offline`, `py-live` (region cascade with the harness profile), `acceptance-upgrade`.

### E9b `v8-settings-ingest-default`: the ingest detector default out of env (Sonnet, effort high; conditional: wave 3 after E9a and E4a merge, or right after the tag; 5 to 6 h; Opus review before merge: ingest)

**Condition (decision 4 of section 7, made exact):** E9b starts in wave 3 only when DS1 (plan 23) runs in
wave 3. Both start when E4a has merged and take the same hours, so E9b then ends inside the time the wave already
has, and the docs lanes Q8a and Q8b start after both. When DS1 does not run in wave 3, E9b would be the only lane
holding the wave open for an ingest change with fifteen docs pages: it is then the first lane after the tag, and
until then the names stay B on the reference page and out of the starter template. It also owns the sentences of
the docs pages that name these variables (the rule above; among them `README.md`, `INSTALLATION.md` and the
ingest guides), which is why Q8a and Q8b wait for it when it runs. When it does not run before the tag, E4a
re-classes its twelve catalog rows from C to B (the one the installer writes, `OP_INGEST_PRIMARY_DETECTOR_MODEL`,
as `managed`), so the released reference page promises no move.

- **Owns:** `src/config/ingest_profiles.py` (`ingest_primary_profile()` and the secondary base are code defaults:
  name `item`, the shipped default detector `yolov11_small_trt_end2end`), `src/services/curation/ingest_detector.py`
  (the `source='env'` fallback becomes `source='default'`), `src/config/detection_profile.py` (`from_env` and
  `env_overrides_present` deleted when no reader is left; the lane checks `rg -n 'from_env' src scripts`), the
  readers of `INGEST_PRIMARY_ENV_PREFIX`, `src/routers/curation/class_seed.py:62` (the message names the screen),
  `setup-openprocessor.sh` (the `env_set_default OP_INGEST_PRIMARY_DETECTOR_MODEL` line removed),
  `docker/test/compose.yml` and `docker/test/compose.real-engine.yml` (the harness activates an ingest profile
  in its seed step instead of `OP_INGEST_SECONDARY_DETECTOR_MODEL`), the lines of
  `scripts/release/acceptance_phases_upgrade.sh` that name these variables, import handler (env overrides that
  differ from the code default become an
  ingest profile document `deployment-default`, activated in projects without one), catalog rows, retired entries
  (both patterns).
- **Red first:** a fresh project ingests with the built-in default and no env; a 0.7.0 install with a secondary
  detector set keeps using it after the import.
- **Pending wave run:** `py-offline`, `py-live` (ingest with one and two detectors), `acceptance`,
  `acceptance-upgrade`.

### E10 `v8-env-fixed-prefix`: the API prefix and tag become constants (Sonnet, effort medium; wave 3, after A1-2, F16a and F19c merge; 3 to 4 h)

- **Owns:** `src/config/curation.py` (`api_prefix`, `api_tag` fields go; one constant `CURATION_PREFIX = '/curation'`
  in `src/config/curation.py`), the Python readers (35 lines in 26 files at `8ebd5cdbe5`:
  `rg -n '\.api_prefix\b|\.api_tag\b' src scripts`), the
  compose lines that pass `OP_API_PREFIX` or `PUBLIC_API_PREFIX` (the root compose files, the harness overlays
  `docker/test/compose.yml`, `compose.edge.yml` and `compose.docs-shots.yml`, and
  `deploy/helm/openprocessor/templates/cropwright.yaml`), Cropwright's reader of `PUBLIC_API_PREFIX`
  (`frontend/src/lib/api.ts` and its tests, `frontend/docker-entrypoint.sh`, `frontend/nginx.conf`,
  `scripts/release/smoke_cropwright_nginx.sh`), the scripts that read the prefix (found by the rule above; among
  them `scripts/examples/wheel_example_live.py`, after F16a, and the bench clients, after F19c), `contracts/`
  (tags), catalog rows, retired entries (`OP_API_PREFIX` stripped when it equals `/curation`, refused otherwise).
- **Red first:** a guard that no `OP_API_PREFIX` read is left (red today).
- **Pending wave run:** `py-offline`, `fe-e2e`, `py-live`.

## 6. Waves, and where these cards slot into plan 21

The cards are in the wave tables of plan 21 section 5, and every file they share with another lane is ordered in
plan 23 section 4 (the one table; this plan keeps no second copy). The chain on the installer files is
LD1 (wave 1), F17b (wave 2), **E4b, then E4a** (wave 3), then DS1 and E9b when they run, then Q8b.

| Wave | Cards | Hours | Starts after |
|---|---|---|---|
| 1 | E1a, E2 | 6, 5 to 6 | the layout lane (plan 26) and the cleanup lanes merged (both Python only; no Rust slot) |
| 2 | E1b, E3 | 3 to 4 each | E1a merged |
| 2 | E5 | 4 to 5 | E1a and E2 merged |
| 2 | E6 | 5 | E2, E3 and LD3 merged |
| 2 | E7 | 5 to 6 | E2 and LD1 merged |
| 2 | E8 | 5 to 6 | E2 merged (its import handlers) and A0's list committed |
| 3 | E4b, then E4a | 4, then 5 to 6 | F17b, E2 and E5 merged |
| 3 | E11, E8b | 4 to 5, 3 | E6 and E7 (E11), E8 (E8b), and PD3 merged |
| 3 | E9a | 5 to 6 | PD2, F7a and F19a merged |
| 3 | E10 | 3 to 4 | A1-2, F16a and F19c merged |
| 3 or after the tag | E9b | 5 to 6 | E9a and E4a merged, and only when DS1 runs in wave 3 (its card) |

All of it but E9b lands before gate G0, so round R tests the merged tree once: `py-offline`, `py-db`, `py-live`,
`fe-unit`, `fe-e2e`, `install-trt` (a fresh install from the short template), `acceptance` and
`acceptance-upgrade` (a 0.7.0 install with moved settings, secrets and person-set B values upgrades with no manual
step and keeps every value: the phase E4a extends), and the C6 install. No card runs a stack.

Critical path added: the installer chain of wave 3 (E4b 4 h, E4a 5 to 6 h, each with an Opus review) sits between
F17b and Q8b, and between F17b and DS1 when DS1 runs. Plan 21 section 6 carries the hours: the coding window grows
by about 6 hours without DS1 and DS1 starts about 10 hours later than before.

## 7. Decisions (each with a recommendation; **the recommendations of 1 to 6 are accepted**, coordinator, 15 Dec 2026)

Decision 4 is made exact in card E9b (E9b runs in wave 3 only when DS1 does, else right after the tag).

1. **Sign-in settings in the app (E7).** Password sign-in, the minimum length and the single sign-on provider move
   to Settings > Server settings, as in Immich; the client secret stays a file. Risk: authentication code and an
   admin lockout. Mitigation: the save refuses "password off" without a working provider, and
   `./openprocessor user password-sign-in on` is the escape hatch. **Recommended: yes**, with the Opus review.
2. **Secrets as files (E5).** `HF_TOKEN`, `GF_SECURITY_ADMIN_PASSWORD`, `OP_VLM_API_KEY`, `OP_TRANSCRIBE_PASSWORD`
   become files under `secrets/`; the upgrade moves the values without printing them. Your own `.env`'s
   `HF_TOKEN` moves to `secrets/huggingface/token` on the next upgrade of an install; a checkout gets the refusal
   with the path to use. **Recommended: yes** (the repo's own rule: secrets are files).
3. **Installer values in `.install/managed.env` (E4a)** rather than a "managed by the installer" block at the end
   of `.env`. Compose reads both (documented `--env-file` order; `.env` wins). **Recommended: managed.env**, so
   the person's `.env` is the 24 lines plus what they chose to change.
4. **Detector, region profile and prompt pack defaults out of env (E9a, E9b).** They duplicate the config store,
   which already has screens. They touch ingest and labelling late in the round. **Recommended: E9a in wave 3;
   E9b in wave 3 only when DS1 runs in wave 3 (card E9b), otherwise right after the tag** (until
   then the names stay B on the reference page and never appear in the starter template).
5. **Slot of the installer cards (coordinator, tell the owner).** Recommended: E4b and E4a in wave 3 after F17b,
   before DS1. Alternative: an exception to plan 23's one-lane-per-file rule, letting E4b's few call lines merge
   hunk by hunk beside F17b in wave 2. **Recommended: no exception.**
6. **The `/curation` prefix becomes fixed (E10).** If any install of yours sets `OP_API_PREFIX` to something else,
   say so; otherwise the upgrade strips it. **Recommended: fix it.**
7. **Not decided here, recorded:** `OP_MAP_TILE_URL` stays env because Cropwright's content security policy needs
   the tile origin at start; serving the CSP from the API to move it into the app is a later change (GitHub issue
   at the close-out, owner's yes).

## 8. Changelog and upgrade notes (for Q9)

- Changed: `env.template` lists 24 settings; every other setting is on the configuration reference page with its
  default; the installer keeps the values it computes in `.install/managed.env`.
- Changed: sign-in, single sign-on, the mail server, phone hints and title drafts, the video transcode switch and
  export retention are set in Settings > Server settings; curation feature switches and labelling words are set
  per project in Settings > Features; the deployment's default region profile, prompt packs and ingest detectors
  are config documents (Region profiles, Prompt packs, Ingest profiles).
- Removed: `GPU_ID`, `OP_PE_TEXT_TRITON_MODEL` (use `PE_TEXT_MODEL`), `OP_EMBEDDING_DIM`,
  `OP_ENCODER_EMBEDDING_DIM`, `OP_API_PREFIX`, `OP_API_TAG`, `PUBLIC_API_PREFIX`. (The refusals of the five
  0.6.0 `CROPWRIGHT_*` names went earlier, with lane `v8-c2-config`; Q9 has that sentence from its hand-back.)
- Security: the Hugging Face token, the Grafana admin password, the built-in VLM endpoint key and the
  OpenTranscribe password are files under `secrets/`; a fresh install gets a random Grafana admin password.
- Upgrade note: the upgrade moves each moved setting's value into the app, each secret into its file, rewrites
  `.env` to the short form with your own changes kept, and keeps the old file as `.env.pre-0.8.0`. A checkout runs
  `python -m src.services.settings_import .env` once and deletes the moved lines; the start names any left.

## 9. Appendix: every variable, its class and its reader

Classes as in section 3. "Reader" is the first production line that reads the name (a compose `${VAR}`, an
`env_*` read, an `op_config::Env` read, an installer `read_env_var`, or for dataclass fields the `from_env` line
that builds the name). "Installer writes" marks names the installer or CLI writes with `env_set`,
`env_set_default` or `upsert_env_var` (the GPU plan and footprint keys are written through `env_set_key` in
`scripts/lib/config.sh`, `cli_gpu.sh`, `cli_footprint.sh` and `host_sizing.sh` and are marked managed in the Class
column). C and D rows name their card.

| Variable | Class | Target or reason | Reader (file:line) | Installer writes | In env.template today |
|---|---|---|---|---|---|
| `API_GPU_ID` | A | A, gpu | `docker-compose.home.yml:220` |  | yes |
| `API_PORT` | A | A, network | `docker-compose.yml:379` |  | yes |
| `COMPOSE_PROFILES` | A | A, install | `scripts/lib/image_keys.sh:88` | yes | no |
| `COMPOSE_PROJECT_NAME` | A | A, install | `src/services/labeling/vlm_url_policy.py:264` | yes | yes |
| `FRAME_ENGINE_GPU_ID` | A | A, gpu | `src/services/system_capabilities.py:359` |  | yes |
| `MEDIA_GPU_ID` | A | A, gpu | `docker-compose.yml:1826` | yes | yes |
| `OP_BIND_ADDRESS` | A | A, network | `src/config/accounts.py:34` | yes | yes |
| `OP_CORE_ENCODER` | A | A, models | `src/config/settings.py:56` | yes | yes |
| `OP_CROPWRIGHT_BIND_ADDRESS` | A | A, network | `docker-compose.yml:696` | yes | yes |
| `OP_CROPWRIGHT_PORT` | A | A, network | `src/config/library_secrets.py:37` | yes | yes |
| `OP_DATA_DIR` | A | A, storage | `docker-compose.data-dir.yml:22` | yes | yes |
| `OP_FACES_ENABLED` | A | A, models | `src/config/faces.py:22` | yes | yes |
| `OP_FOOTPRINT` | A | A, install | `src/config/footprint.py:74` | yes | yes |
| `OP_IMAGE_TAG` | A | A, install | `docker-compose.home.yml:70` | yes | yes |
| `OP_LAYOUT` | A | A, install | `src/config/footprint.py:88` | yes | yes |
| `OP_MODEL_CACHE_DIR` | A | A, storage | `docker-compose.home.yml:194` | yes | yes |
| `OP_PUBLIC_URL` | A | A, network | `src/config/accounts.py:33` | yes | yes |
| `OP_SOURCE_EXTRA_ROOTS` | A | A, storage | `setup-openprocessor.sh:3550` | yes | yes |
| `OP_SOURCE_ROOT_HOST` | A | A, storage | `docker-compose.home.yml:200` | yes | yes |
| `OP_STORAGE_URL` | A | A, storage | `src/config/storage.py:34` |  | yes |
| `OP_TIERS` | A | A, install | `src/config/installed_tiers.py:19` | yes | yes |
| `PHONE_UPLOAD_PORT` | A | A, network | `src/config/phone.py:38` |  | yes |
| `SEGMENTER_GPU_ID` | A | A, gpu | `docker-compose.yml:2895` |  | yes |
| `VLM_GPU_ID` | A | A, gpu | `docker-compose.yml:3139` |  | yes |
| `OP_PROMPT_PACK_PATH` | C | config store: prompt packs (E9a) | `src/config/curation.py:299` |  | yes |
| `OP_PROMPT_PACK_PATHS` | C | config store: prompt packs (E9a) | `src/config/curation.py:302` |  | yes |
| `OP_ITEM_TEXT_ENABLED` | C | config store: region profile (E9a) | `src/config/curation.py:342` |  | yes |
| `OP_ITEM_TEXT_MIN_CONFIDENCE` | C | config store: region profile (E9a) | `src/config/curation.py:344` |  | yes |
| `OP_REGION_PROFILE` | C | config store: region profile (E9a) | `src/config/detection_profile.py:327` |  | yes |
| `OP_REGION_PROFILE_PATH` | C | config store: region profile (E9a) | `src/services/detection/profile_registry.py:175` |  | yes |
| `OP_INGEST_PRIMARY_ASSIGNS_CLASS` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_PRIMARY_CONFIDENCE_FLOOR` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_PRIMARY_DETECTOR_MODEL` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` | yes | yes |
| `OP_INGEST_PRIMARY_INPUT_SIZE` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_PRIMARY_LABELS_PATH` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_PRIMARY_NAME` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_SECONDARY_CONFIDENCE_FLOOR` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_SECONDARY_DETECTOR_MODEL` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_SECONDARY_DETECTOR_VERSION` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_SECONDARY_INPUT_SIZE` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_INGEST_SECONDARY_NAME` | C | built-in default ingest profile, then the config store (E9b) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_DETECTOR_MODEL` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_NAME` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_SECONDARY_SHAPE_GROUPS` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_BORDER_MARGIN` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_CHARSET` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_CONFUSABLES` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_FORMAT` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_MIN_HEIGHT_RATIO` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_PLACEHOLDERS` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_READER` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_REJECT_SEQUENCES` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_REGION_DETECTION_TEXT_STOPWORDS` | C | config store: region profile (E9a) | `src/config/detection_profile.py:228 (from_env, by field name)` |  | yes |
| `OP_SCORES_ENABLED` | C | project Features (E8) | `src/routers/curation/scores.py:35` |  | yes |
| `OP_SCORES_SHADOW` | C | project Features (E8) | `src/services/curation/strategy_flags.py:27` |  | yes |
| `OP_SELECT_DIVERSE_ENABLED` | C | project Features (E8) | `src/services/curation/strategy_flags.py:34` |  | yes |
| `OP_SEMANTIC_SEARCH_ENABLED` | C | project Features (E8) | `src/routers/curation/_search_params.py:26` |  | yes |
| `OP_VIZ_PROJECTION_ENABLED` | C | project Features (E8) | `src/routers/curation/viz.py:54` |  | yes |
| `OP_NEW_CLASS_GENERIC_TERMS` | C | project Features, labelling words (E8) | `src/services/curation/new_class_terms.py:53` |  | yes |
| `OP_NEW_CLASS_NON_OBJECT_TERMS` | C | project Features, labelling words (E8) | `src/services/curation/new_class_terms.py:54` |  | yes |
| `OP_PROBE_ACTIONABLE_MIN_CONFIDENCE` | C | project Features, labelling words (E8) | `src/config/curation.py:347` |  | yes |
| `OP_SMTP_FROM` | C | server settings, Email (E6) | `src/config/smtp.py:31` |  | yes |
| `OP_SMTP_HOST` | C | server settings, Email (E6) | `src/config/smtp.py:27` |  | yes |
| `OP_SMTP_PORT` | C | server settings, Email (E6) | `src/config/smtp.py:28` |  | yes |
| `OP_SMTP_SECURITY` | C | server settings, Email (E6) | `src/config/smtp.py:29` |  | yes |
| `OP_SMTP_USERNAME` | C | server settings, Email (E6) | `src/config/smtp.py:30` |  | yes |
| `OP_EXPORT_KEEP_LAST` | C | server settings, Exports (E6) | `src/config/curation.py:307` |  | yes |
| `OP_PHONE_HINTS` | C | server settings, Phones (E6) | `src/config/phone.py:53` |  | yes |
| `OP_PHONE_TITLE_DRAFTS` | C | server settings, Phones (E6) | `src/config/phone.py:54` |  | yes |
| `OP_OIDC_ADMIN_GROUP` | C | server settings, Sign-in (E7) | `src/config/accounts.py:176` |  | yes |
| `OP_OIDC_ALLOW_HTTP` | C | server settings, Sign-in (E7) | `src/config/accounts.py:177` |  | yes |
| `OP_OIDC_AUTO_CREATE` | C | server settings, Sign-in (E7) | `src/config/accounts.py:174` |  | yes |
| `OP_OIDC_BUTTON_TEXT` | C | server settings, Sign-in (E7) | `src/config/accounts.py:175` |  | yes |
| `OP_OIDC_CLIENT_ID` | C | server settings, Sign-in (E7) | `src/config/accounts.py:167` |  | yes |
| `OP_OIDC_ISSUER` | C | server settings, Sign-in (E7) | `src/config/accounts.py:166` |  | yes |
| `OP_OIDC_QUOTA_CLAIM` | C | server settings, Sign-in (E7) | `src/config/accounts.py:173` |  | yes |
| `OP_OIDC_ROLE_CLAIM` | C | server settings, Sign-in (E7) | `src/config/accounts.py:172` |  | yes |
| `OP_OIDC_SCOPES` | C | server settings, Sign-in (E7) | `src/config/accounts.py:109` |  | yes |
| `OP_PASSWORD_MIN_LENGTH` | C | server settings, Sign-in (E7) | `src/config/accounts.py:35` |  | yes |
| `OP_PASSWORD_SIGN_IN` | C | server settings, Sign-in (E7) | `src/config/accounts.py:165` |  | yes |
| `OP_MEDIA_TRANSCODE` | C | server settings, Videos (E6) | `src/config/media.py:28` |  | yes |
| `AFFINE_CACHE_SIZE` | D | same (E3) | `src/config/settings.py:114` |  | no |
| `API_DESCRIPTION` | D | same (E3) | `src/config/settings.py:123` |  | no |
| `API_TITLE` | D | same (E3) | `src/config/settings.py:121` |  | no |
| `API_VERSION` | D | env override of the served version; duplicates OP_BUILD_VERSION (E3) | `src/config/settings.py:128` |  | no |
| `DEFAULT_MAX_RESIZE` | D | pydantic Settings field read by nothing (E3) | `src/config/settings.py:97` |  | no |
| `EMBEDDING_CACHE_SIZE` | D | same (E3) | `src/config/settings.py:108` |  | no |
| `EMBEDDING_CACHE_TTL` | D | same (E3) | `src/config/settings.py:112` |  | no |
| `GF_SECURITY_ADMIN_PASSWORD` | D | a secret as an env value; becomes GF_SECURITY_ADMIN_PASSWORD__FILE (E5) | `docker-compose.yml:46` |  | yes |
| `GPU_ID` | D | written by scripts/lib/config.sh:314, read from .env by nothing; upgrade strips it (E3) | `scripts/lib/setup_prereq.sh:115` |  | yes |
| `HF_TOKEN` | D | a secret as an env value; becomes the file secrets/huggingface/token through HF_TOKEN_PATH (E5) | `docker-compose.yml:3085` |  | yes |
| `MIN_MODEL_SIZE` | D | same (E3) | `src/config/settings.py:101` |  | no |
| `OP_API_PREFIX` | D | the template itself says it is not a place to set a prefix; /curation is fixed in contracts (E10) | `src/config/curation.py:329` |  | yes |
| `OP_API_TAG` | D | OpenAPI tag text; constant (E10) | `src/config/curation.py:330` |  | yes |
| `OP_EMBEDDING_DIM` | D | changes only the dims label of GET model choices, not any vector (src/services/curation/model_choices.py:252); constant (E3) | `src/config/curation.py:340` |  | yes |
| `OP_ENCODER_EMBEDDING_DIM` | D | same, model_choices.py:240; constant PE_EMBEDDING_DIM (E3) | `src/config/curation.py:341` |  | yes |
| `OP_PE_TEXT_TRITON_MODEL` | D | second override of PE_TEXT_MODEL (src/clients/pe_text_backends.py:26 aliases it); renamed to PE_TEXT_MODEL (E3) | `src/clients/pe_encoder.py:118` |  | yes |
| `OP_TRANSCRIBE_PASSWORD` | D | a secret as an env value; becomes OP_TRANSCRIBE_PASSWORD_FILE (E5) | `src/config/opentranscribe.py:31` |  | yes |
| `OP_VLM_API_KEY` | D | a secret as an env value; the env endpoint key becomes secrets/op_vlm/<slug> like every stored endpoint (E5) | `src/services/labeling/vlm_endpoints.py:261` |  | yes |
| `PUBLIC_API_PREFIX` | D | Cropwright twin of OP_API_PREFIX (E10) | `docker-compose.yml:2283` |  | yes |
| `API_WORKERS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:111` | yes | yes |
| `EVALUATOR_GPU_ID` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:2834` |  | yes |
| `GPU_PROFILE` | B | B managed (installer-computed; moves to `.install/managed.env`) | `setup-openprocessor.sh:3526` |  | yes |
| `HF_HUB_OFFLINE` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/library/outbound.py:244` | yes | yes |
| `OP_BACKUP_DIR` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:1364` | yes | yes |
| `OP_DB_API_CONNECTIONS_TOTAL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/database.py:119` |  | yes |
| `OP_FRAME_ENGINE_BUDGET_MIB` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/settings.rs:232` |  | yes |
| `OP_FRAME_ENGINE_EXECUTOR` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/models/config.rs:28` | yes | yes |
| `OP_FRAME_ENGINE_INPUT_MIB` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/settings.rs:224` |  | yes |
| `OP_FRAME_ENGINE_LANES` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/settings.rs:221` |  | yes |
| `OP_FRAME_ENGINE_POOL_MIB` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/settings.rs:231` |  | yes |
| `OP_FRAME_ENGINE_WORKERS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `engine/crates/frame_engine/src/settings.rs:227` |  | yes |
| `OP_GPU_LABELS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/gpu_arbiter.py:224` | yes | yes |
| `OP_HOME_APP_MEM_LIMIT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:214` |  | yes |
| `OP_HOME_BACKUP_MEM_LIMIT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:278` |  | yes |
| `OP_HOME_BULK_CONCURRENCY` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker/app/s6-rc.d/worker/run:25` |  | yes |
| `OP_HOME_ENGINE_MEM_RESERVATION` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:270` |  | yes |
| `OP_HOME_FAST_CONCURRENCY` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker/app/s6-rc.d/worker-fast/run:16` |  | yes |
| `OP_HOME_MAX_MEMORY_PER_CHILD_KB` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker/app/s6-rc.d/worker/run:26` |  | yes |
| `OP_IMAGE_REPO` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:70` | yes | yes |
| `OP_LOCAL_VLM_ENDPOINT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/routers/curation/vlm_catalog.py:41` | yes | yes |
| `OP_LOOPBACK_PORTS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/accounts.py:36` | yes | yes |
| `OP_MODEL_IDLE_UNLOAD_S` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/clients/model_residency.py:102` |  | yes |
| `OP_MODEL_ON_DEMAND` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/footprint.py:102` |  | yes |
| `OP_MODEL_PRELOAD` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/clients/model_residency.py:108` |  | yes |
| `OP_PG_EFFECTIVE_CACHE_SIZE` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:763` |  | yes |
| `OP_PG_MAINTENANCE_WORK_MEM` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:767` |  | yes |
| `OP_PG_MAX_CONNECTIONS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:754` |  | yes |
| `OP_PG_MEM_LIMIT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:821` |  | yes |
| `OP_PG_SHARED_BUFFERS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:761` |  | yes |
| `OP_PG_WORK_MEM` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:765` |  | yes |
| `OP_QUARANTINE_OVERLAY` | B | B managed (installer-computed; moves to `.install/managed.env`) | `scripts/lib/compose_files.sh:347` | yes | yes |
| `OP_REQUIRED_MODELS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/models/model_readiness.py:72` | yes | yes |
| `OP_SEGMENTER_URL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/detection/segmenter_health.py:118` | yes | yes |
| `OP_STAGED_INGEST` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/footprint.py:116` |  | yes |
| `OP_STORAGE_S3_PUBLIC_ENDPOINT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/direct_upload.py:15` | yes | yes |
| `OP_TLS_HSTS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:2299` | yes | yes |
| `OP_TLS_LOCAL_CA` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/phone.py:55` | yes | yes |
| `OP_TLS_PIN_SHA256` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/phone.py:56` | yes | yes |
| `OP_TRAIN_GPU_ORDER` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/training/trainer_reachability.py:76` |  | yes |
| `OP_TRANSCRIBE_URL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/opentranscribe.py:29` | yes | yes |
| `OP_VALKEY_MAXMEMORY` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:848` |  | yes |
| `OP_VALKEY_MEM_LIMIT` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:864` |  | yes |
| `OP_VIDEO_ANALYSE` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/video_engine.py:43` | yes | yes |
| `OP_VIDEO_ENGINE_URLS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/config/video_engine.py:46` | yes | yes |
| `OP_VLM_MAX_IMAGES_PER_CALL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/labeling/vlm_endpoints.py:337` | yes | yes |
| `OP_VLM_MODEL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/labeling/vlm_endpoints.py:335` | yes | yes |
| `OP_VLM_URL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `src/services/labeling/vlm_endpoints.py:323` | yes | yes |
| `VIDEO_ENGINE_0_GPU_ID` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:283` |  | yes |
| `VIDEO_ENGINE_1_GPU_ID` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:304` |  | yes |
| `VLM_CATALOG_ID` | B | B managed (installer-computed; moves to `.install/managed.env`) | `setup-openprocessor.sh:4632` | yes | yes |
| `VLM_CHAT_TEMPLATE` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3104` | yes | yes |
| `VLM_EXTRA_ARGS` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3105` | yes | yes |
| `VLM_GPU_MEMORY_UTILIZATION` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3098` | yes | yes |
| `VLM_GPU_TOTAL_MIB` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.home.yml:152` | yes | yes |
| `VLM_LIMIT_MM_IMAGES` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3100` | yes | yes |
| `VLM_MAX_MODEL_LEN` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3094` | yes | yes |
| `VLM_MODEL` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3087` | yes | yes |
| `VLM_REASONING_PARSER` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3103` | yes | yes |
| `VLM_REVISION` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3091` | yes | yes |
| `VLM_SERVED_MODEL_NAME` | B | B managed (installer-computed; moves to `.install/managed.env`) | `docker-compose.yml:3092` | yes | yes |
| `API_UPSTREAM` | B | B wiring (compose or helm sets it) | `docker-compose.yml:2284` |  | yes |
| `MLFLOW_TRACKING_URI` | B | B wiring (compose or helm sets it) | `src/config/curation.py:160` |  | yes |
| `OP_API_BASE_URL` | B | B wiring (compose or helm sets it) | `docker/trainer/campaign.py:43` |  | yes |
| `OP_API_INTERNAL_LISTEN` | B | B wiring (compose or helm sets it) | `engine/crates/op_api/src/settings.rs:60` |  | yes |
| `OP_API_LISTEN` | B | B wiring (compose or helm sets it) | `engine/crates/op_api/src/settings.rs:37` |  | yes |
| `OP_API_LOOPBACK_URL` | B | B wiring (compose or helm sets it) | `src/services/curation/bulk_ingest/limits.py:56` |  | yes |
| `OP_API_METRICS_URL` | B | B wiring (compose or helm sets it) | `src/services/curation/bulk_ingest/limits.py:62` |  | yes |
| `OP_DB_APP_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/database.py:105` |  | yes |
| `OP_DB_APP_USER` | B | B wiring (compose or helm sets it) | `src/config/database.py:102` |  | yes |
| `OP_DB_DIRECT_HOST` | B | B wiring (compose or helm sets it) | `src/config/database.py:99` |  | yes |
| `OP_DB_HOST` | B | B wiring (compose or helm sets it) | `src/config/database.py:95` |  | yes |
| `OP_DB_NAME` | B | B wiring (compose or helm sets it) | `src/config/database.py:101` |  | yes |
| `OP_DB_OWNER_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/database.py:108` |  | yes |
| `OP_DB_OWNER_USER` | B | B wiring (compose or helm sets it) | `src/config/database.py:103` |  | yes |
| `OP_DB_PORT` | B | B wiring (compose or helm sets it) | `src/config/database.py:100` |  | yes |
| `OP_DB_SUPER_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/database.py:111` |  | yes |
| `OP_DB_VECTOR_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/database.py:114` |  | yes |
| `OP_DOCKER_GID` | B | B wiring (compose or helm sets it) | `docker-compose.gpu-arbiter.yml:51` |  | yes |
| `OP_FRAME_ENGINE_CROP_MAX_SIDE` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:261` |  | yes |
| `OP_FRAME_ENGINE_LANDING_ROOT` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:30` |  | yes |
| `OP_FRAME_ENGINE_METRICS_PORT` | B | B wiring (compose or helm sets it) | `src/services/models/precision_accuracy.py:41` |  | yes |
| `OP_FRAME_ENGINE_MODEL_DIR` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:931` |  | yes |
| `OP_FRAME_ENGINE_PORT` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:263` |  | yes |
| `OP_FRAME_ENGINE_PRELOAD` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:930` |  | yes |
| `OP_FRAME_ENGINE_SOURCE_ROOT` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/settings.rs:32` |  | yes |
| `OP_FRAME_ENGINE_TRT_LIB_DIR` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/models/config.rs:30` |  | yes |
| `OP_FRAME_ENGINE_URL` | B | B wiring (compose or helm sets it) | `src/config/frame_engine.py:19` |  | yes |
| `OP_GID` | B | B wiring (compose or helm sets it) | `docker-compose.yml:655` |  | yes |
| `OP_GRAFANA_PORT` | B | B wiring (compose or helm sets it) | `src/config/curation.py:336` |  | yes |
| `OP_HEARTBEAT_DIR` | B | B wiring (compose or helm sets it) | `src/services/curation/worker_liveness.py:48` |  | yes |
| `OP_HOME_CURATION` | B | B wiring (compose or helm sets it) | `docker-compose.home.yml:110` |  | yes |
| `OP_LANDING_ROOT` | B | B wiring (compose or helm sets it) | `engine/crates/op_storage/src/local.rs:24` |  | yes |
| `OP_LIBRARY_SECRETS_DIR` | B | B wiring (compose or helm sets it) | `src/config/library_secrets.py:23` |  | yes |
| `OP_LOCAL_VLM_GPU_TOTAL_MIB` | B | B wiring (compose or helm sets it) | `src/routers/curation/vlm_catalog.py:57` |  | no |
| `OP_LOG_SOURCE` | B | B wiring (compose or helm sets it) | `src/core/logging.py:63` |  | no |
| `OP_MAINTENANCE_FILE` | B | B wiring (compose or helm sets it) | `engine/crates/op_api/src/middleware/maintenance.rs:44` |  | yes |
| `OP_MLFLOW_PORT` | B | B wiring (compose or helm sets it) | `src/config/curation.py:338` |  | yes |
| `OP_MODEL_REPO` | B | B wiring (compose or helm sets it) | `src/config/model_repo.py:17` |  | yes |
| `OP_OIDC_CLIENT_SECRET_FILE` | B | B wiring (compose or helm sets it) | `src/config/accounts.py:169` |  | yes |
| `OP_PHONE_UPLOAD_PUBLISH_ADDRESS` | B | B wiring (compose or helm sets it) | `docker-compose.yml:671` |  | no |
| `OP_PHONE_UPLOAD_ROOT` | B | B wiring (compose or helm sets it) | `src/config/phone.py:49` |  | yes |
| `OP_PHOTO_PATH_URL` | B | B wiring (compose or helm sets it) | `src/config/curation.py:311` |  | yes |
| `OP_PROJECTS_DATA_ROOT` | B | B wiring (compose or helm sets it) | `src/config/projects.py:123` |  | yes |
| `OP_PROMETHEUS_PORT` | B | B wiring (compose or helm sets it) | `src/config/curation.py:337` |  | yes |
| `OP_PY_API_URL` | B | B wiring (compose or helm sets it) | `engine/crates/op_api/src/settings.rs:35` |  | yes |
| `OP_QUARANTINE_SOURCE_TARGET` | B | B wiring (compose or helm sets it) | `docker-compose.quarantine.yml:51` |  | yes |
| `OP_QUEUE_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/queue.py:129` |  | yes |
| `OP_QUEUE_URL` | B | B wiring (compose or helm sets it) | `src/config/queue.py:117` |  | yes |
| `OP_REGION_WORKER_METRICS_PORT` | B | B wiring (compose or helm sets it) | `scripts/curation/worker/runner.py:517` |  | yes |
| `OP_SERVICE_KEY_FILE` | B | B wiring (compose or helm sets it) | `src/services/accounts/service_keys.py:42` |  | no |
| `OP_SMTP_PASSWORD_FILE` | B | B wiring (compose or helm sets it) | `src/config/smtp.py:32` |  | yes |
| `OP_SOURCE_PATH_ALIASES` | B | B wiring (compose or helm sets it) | `src/config/curation.py:309` |  | yes |
| `OP_SOURCE_ROOT` | B | B wiring (compose or helm sets it) | `src/config/curation.py:306` |  | yes |
| `OP_STATE_DIR` | B | B wiring (compose or helm sets it) | `src/config/curation.py:312` |  | yes |
| `OP_STORAGE_CACHE_ROOT` | B | B wiring (compose or helm sets it) | `engine/crates/op_storage/src/derived.rs:34` |  | yes |
| `OP_STORAGE_S3_ACCESS_KEY_ID_FILE` | B | B wiring (compose or helm sets it) | `src/config/storage.py:38` |  | yes |
| `OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE` | B | B wiring (compose or helm sets it) | `src/config/storage.py:39` |  | yes |
| `OP_STORAGE_SCRATCH_ROOT` | B | B wiring (compose or helm sets it) | `src/config/storage.py:40` |  | yes |
| `OP_TRAIN_RUNS_ROOT` | B | B wiring (compose or helm sets it) | `src/services/curation/bakeoff_resolve.py:48` |  | yes |
| `OP_TRAIN_STAGING` | B | B wiring (compose or helm sets it) | `src/services/training/preflight_checks.py:312` |  | yes |
| `OP_TRAIN_TMP_ROOT` | B | B wiring (compose or helm sets it) | `docker/trainer/job_spec.py:34` |  | yes |
| `OP_TRANSCRIBE_TOKEN_FILE` | B | B wiring (compose or helm sets it) | `src/config/opentranscribe.py:32` | yes | yes |
| `OP_UID` | B | B wiring (compose or helm sets it) | `docker-compose.yml:655` |  | yes |
| `OP_UI_PUBLISH_ADDRESS` | B | B wiring (compose or helm sets it) | `docker-compose.yml:40` |  | no |
| `OP_VIDEO_ENGINE_PORT` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/video/settings/tests.rs:32` |  | yes |
| `OP_VIDEO_MEDIA_ROOTS` | B | B wiring (compose or helm sets it) | `engine/crates/frame_engine/src/video/settings/tests.rs:71` |  | yes |
| `OP_VLM_SECRETS_DIR` | B | B wiring (compose or helm sets it) | `src/services/labeling/vlm_endpoints.py:216` |  | yes |
| `OP_VLM_WORKER_METRICS_PORT` | B | B wiring (compose or helm sets it) | `scripts/curation/vlm_worker.py:506` |  | yes |
| `OP_WORKER_METRICS_PORT` | B | B wiring (compose or helm sets it) | `src/tasks/worker_metrics.py:38` |  | yes |
| `PROMETHEUS_MULTIPROC_DIR` | B | B wiring (compose or helm sets it) | `src/tasks/worker_metrics.py:41` |  | no |
| `WEB_CONCURRENCY` | B | B wiring (compose or helm sets it) | `src/config/api_pools.py:31` |  | no |
| `ARCFACE_MODEL` | B | B tuning | `src/config/settings.py:49` |  | yes |
| `CLIP_IMAGE_MODEL` | B | B tuning | `src/config/settings.py:60` |  | yes |
| `CLIP_TEXT_MODEL` | B | B tuning | `src/config/settings.py:61` |  | yes |
| `FACE_DETECT_MODEL` | B | B tuning | `src/config/settings.py:48` |  | yes |
| `JSON_LOGS` | B | B tuning | `src/config/settings.py:137` |  | no |
| `LOG_LEVEL` | B | B tuning | `src/config/settings.py:133` |  | no |
| `MAX_FILE_SIZE_MB` | B | B tuning | `src/config/settings.py:90` |  | yes |
| `MKL_NUM_THREADS` | B | B tuning | `docker-compose.yml:2572` |  | yes |
| `MLFLOW_ALLOWED_HOSTS` | B | B tuning | `docker-compose.yml:3037` |  | yes |
| `MLFLOW_EXPERIMENT_NAME` | B | B tuning | `docker-compose.yml:2812` |  | yes |
| `OCR_DET_MODEL` | B | B tuning | `src/config/settings.py:64` |  | yes |
| `OCR_REC_MODEL` | B | B tuning | `src/config/settings.py:65` |  | yes |
| `OMP_NUM_THREADS` | B | B tuning | `docker-compose.yml:2570` |  | yes |
| `OPENBLAS_NUM_THREADS` | B | B tuning | `docker-compose.yml:2571` |  | yes |
| `OP_API_CONCURRENCY_LIMIT` | B | B tuning | `engine/crates/op_api/src/settings.rs:40` |  | yes |
| `OP_API_KEEP_ALIVE_S` | B | B tuning | `engine/crates/op_api/src/settings.rs:45` |  | yes |
| `OP_API_MAX_CONNECTIONS` | B | B tuning | `engine/crates/op_api/src/settings.rs:42` |  | yes |
| `OP_API_REPLICAS` | B | B tuning | `src/config/database.py:118` |  | yes |
| `OP_API_SHUTDOWN_GRACE_S` | B | B tuning | `engine/crates/op_api/src/settings.rs:47` |  | yes |
| `OP_API_TRUSTED_FRONTS` | B | B tuning | `engine/crates/op_api/src/settings.rs:54` |  | yes |
| `OP_API_UPSTREAM_CONNECT_TIMEOUT_S` | B | B tuning | `engine/crates/op_api/src/settings.rs:49` |  | yes |
| `OP_BACKUP_NAS_DIR` | B | B tuning | `docker-compose.backup-nas.yml:20` |  | yes |
| `OP_BATCH_MAX_ITEMS_PER_REQUEST` | B | B tuning | `src/config/curation.py:326` |  | yes |
| `OP_BATCH_SYNC_MAX` | B | B tuning | `src/config/batch_sync.py:15` |  | yes |
| `OP_BEAT_MEM_LIMIT` | B | B tuning | `docker-compose.yml:2041` |  | yes |
| `OP_CLUSTER_REFRESH_INTERVAL_S` | B | B tuning | `src/config/cluster_profile.py:14` |  | yes |
| `OP_COMBINE_PAGE_SIZE` | B | B tuning | `src/services/projects/combine/execute.py:127` |  | yes |
| `OP_CONFIG_POLL_S` | B | B tuning | `src/services/config_store/documents.py:68` |  | yes |
| `OP_CPU_POOL_THREADS` | B | B tuning | `src/utils/cpu_pool.py:51` |  | yes |
| `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` | B | B tuning | `docker-compose.yml:2290` |  | yes |
| `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` | B | B tuning | `docker-compose.yml:2289` |  | yes |
| `OP_CROP_MAX_SIDE` | B | B tuning | `src/config/curation.py:313` |  | yes |
| `OP_DATASET_IMPORT_CHUNK` | B | B tuning | `src/services/curation/dataset_import/limits.py:10` |  | yes |
| `OP_DATASET_IMPORT_MAX_FAILED_CHUNKS` | B | B tuning | `src/services/curation/dataset_import/limits.py:18` |  | yes |
| `OP_DATASET_IMPORT_MAX_PENDING` | B | B tuning | `src/services/curation/dataset_import/limits.py:14` |  | yes |
| `OP_DATASET_PREVIEW_MAX_FILES` | B | B tuning | `src/services/curation/dataset_import/limits.py:22` |  | yes |
| `OP_DATASET_UPLOAD_MAX_BYTES` | B | B tuning | `src/services/curation/dataset_import/limits.py:26` |  | yes |
| `OP_DATASET_UPLOAD_MAX_FILES` | B | B tuning | `src/services/curation/dataset_import/limits.py:30` |  | yes |
| `OP_DATASET_UPLOAD_TTL_H` | B | B tuning | `src/services/curation/dataset_import/limits.py:34` |  | yes |
| `OP_DB_POOLER` | B | B tuning | `src/config/database.py:117` |  | yes |
| `OP_DB_SSLMODE` | B | B tuning | `src/config/database.py:116` |  | yes |
| `OP_DISK_CRITICAL_PCT` | B | B tuning | `src/core/disk_space.py:43` |  | yes |
| `OP_DISK_LOW_PCT` | B | B tuning | `src/core/disk_space.py:42` |  | yes |
| `OP_EMBEDDING_BACKFILL_S` | B | B tuning | `src/tasks/beat_schedule.py:29` |  | yes |
| `OP_EXIFTOOL_BIN` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:9` |  | yes |
| `OP_EXIFTOOL_MAX_WAITING` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:17` |  | yes |
| `OP_EXIFTOOL_POOL_SIZE` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:11` |  | yes |
| `OP_EXIFTOOL_QUEUE_WAIT_S` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:15` |  | yes |
| `OP_EXIFTOOL_READ_TIMEOUT_S` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:13` |  | yes |
| `OP_EXIFTOOL_TRACKS_POOL_SIZE` | B | B tuning | `engine/crates/op_media/src/exiftool/settings.rs:20` |  | yes |
| `OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S` | B | B tuning | `src/clients/photo_path_answers.py:35` |  | yes |
| `OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S` | B | B tuning | `src/clients/photo_path_answers.py:36` |  | yes |
| `OP_EXTRA_ORIGINS` | B | B tuning | `src/config/accounts.py:37` |  | yes |
| `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:234` |  | yes |
| `OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:300` |  | yes |
| `OP_FRAME_ENGINE_COLOUR_TABLES` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:245` |  | yes |
| `OP_FRAME_ENGINE_DRAIN_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:273` |  | yes |
| `OP_FRAME_ENGINE_ENCODER_PRECISION` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:23` |  | yes |
| `OP_FRAME_ENGINE_ENCODE_THREADS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:229` |  | yes |
| `OP_FRAME_ENGINE_EXECUTOR_FAMILIES` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:29` |  | yes |
| `OP_FRAME_ENGINE_EXPECT_BUS_ID` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:316` |  | yes |
| `OP_FRAME_ENGINE_FACES_PRECISION` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:21` |  | yes |
| `OP_FRAME_ENGINE_HEALTH_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:279` |  | yes |
| `OP_FRAME_ENGINE_HOST_DECODE_MIB` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:405` |  | yes |
| `OP_FRAME_ENGINE_JPEG_QUALITY` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:260` |  | yes |
| `OP_FRAME_ENGINE_MAX_IN_FLIGHT` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:230` |  | yes |
| `OP_FRAME_ENGINE_MAX_MEGAPIXELS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:253` |  | yes |
| `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` | B | B tuning | `src/config/frame_engine.py:28` |  | yes |
| `OP_FRAME_ENGINE_MIN_MEGAPIXELS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:247` |  | yes |
| `OP_FRAME_ENGINE_OCR_PRECISION` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:24` |  | yes |
| `OP_FRAME_ENGINE_PE_PRECISION` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:22` |  | yes |
| `OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:306` |  | yes |
| `OP_FRAME_ENGINE_SLAB_WAIT_SECONDS` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:240` |  | yes |
| `OP_FRAME_ENGINE_STAGE_SYNC` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:262` |  | yes |
| `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` | B | B tuning | `engine/crates/frame_engine/src/models/config.rs:27` |  | yes |
| `OP_FRAME_ENGINE_YOLO_PRECISION` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:945` |  | yes |
| `OP_GATEWAY_SUBPATHS` | B | B tuning | `src/config/curation.py:339` |  | yes |
| `OP_GPU_ALLOWED_IDS` | B | B tuning | `src/config/gpu_arbiter.py:206` |  | yes |
| `OP_GPU_ARBITER_CONTAINERS` | B | B tuning | `src/config/gpu_arbiter.py:134` |  | yes |
| `OP_GPU_CLAIM_WAIT_S` | B | B tuning | `src/tasks/runtime/gpu_claim.py:37` |  | yes |
| `OP_GRAFANA_URL` | B | B tuning | `src/config/curation.py:334` |  | yes |
| `OP_INGEST_DISPATCH_S` | B | B tuning | `src/tasks/beat_schedule.py:123` |  | yes |
| `OP_INGEST_MAX_DETECTORS` | B | B tuning | `src/config/curation.py:236` |  | yes |
| `OP_INTERACTIVE_CONCURRENCY` | B | B tuning | `docker-compose.yml:1129` |  | yes |
| `OP_INTERACTIVE_MEM_LIMIT` | B | B tuning | `docker-compose.yml:1177` |  | yes |
| `OP_JOBS_CONCURRENCY` | B | B tuning | `docker-compose.yml:961` |  | yes |
| `OP_JOBS_MAX_MEMORY_PER_CHILD_KB` | B | B tuning | `docker-compose.yml:961` |  | yes |
| `OP_JOBS_MEM_LIMIT` | B | B tuning | `docker-compose.yml:1020` |  | yes |
| `OP_JOBS_REPLICAS` | B | B tuning | `docker-compose.yml:1017` |  | yes |
| `OP_JOB_FENCE_MARGIN_S` | B | B tuning | `src/domain/job_timing.py:21` |  | yes |
| `OP_JOB_HEARTBEAT_TICK_S` | B | B tuning | `src/domain/job_timing.py:18` |  | yes |
| `OP_JOB_LEASE_TTL_S` | B | B tuning | `src/domain/job_timing.py:15` |  | yes |
| `OP_MAP_TILE_ATTRIBUTION` | B | B tuning | `src/config/curation.py:332` |  | yes |
| `OP_MAP_TILE_URL` | B | B tuning | `src/config/curation.py:331` |  | yes |
| `OP_MAX_INGEST_CONCURRENCY` | B | B tuning | `src/services/curation/ingest_helpers.py:16` |  | yes |
| `OP_MEDIA_ANALYSE_CONCURRENCY` | B | B tuning | `docker-compose.yml:1894` |  | yes |
| `OP_MEDIA_CACHE_MAX_GB` | B | B tuning | `src/config/media.py:29` |  | yes |
| `OP_MEDIA_REMUX_CONCURRENCY` | B | B tuning | `docker-compose.yml:1803` |  | yes |
| `OP_MEDIA_TRANSCODE_CONCURRENCY` | B | B tuning | `docker-compose.yml:1838` |  | yes |
| `OP_METRICS_MAX_PROJECT_LABELS` | B | B tuning | `src/services/curation/ops_metrics.py:147` |  | yes |
| `OP_METRICS_REFRESH_INTERVAL_S` | B | B tuning | `src/services/curation/ops_metrics_refresh.py:92` |  | yes |
| `OP_MLFLOW_CONFUSION_MATRIX_EVERY` | B | B tuning | `docker/trainer/mlflow_callbacks.py:45` |  | yes |
| `OP_MLFLOW_MODEL_NAME` | B | B tuning | `docker/trainer/mlflow_callbacks.py:42` |  | yes |
| `OP_MLFLOW_PUBLIC_URL` | B | B tuning | `src/config/curation.py:333` |  | yes |
| `OP_OPEN_VOCAB_CONCURRENCY` | B | B tuning | `src/services/curation/dataset_import/limits.py:44` |  | yes |
| `OP_OPEN_VOCAB_SWEEP_S` | B | B tuning | `src/tasks/beat_schedule.py:126` |  | yes |
| `OP_OUTLIER_CACHE_TTL_S` | B | B tuning | `src/services/curation/clustering/outliers.py:46` |  | yes |
| `OP_OUTLIER_MAX_MEMBERS` | B | B tuning | `src/services/curation/clustering/outliers.py:45` |  | yes |
| `OP_PERIODIC_MEM_LIMIT` | B | B tuning | `docker-compose.yml:1279` |  | yes |
| `OP_PGBOUNCER_MAX_CLIENT_CONN` | B | B tuning | `docker-compose.pgbouncer.yml:57` |  | yes |
| `OP_PGBOUNCER_MAX_PREPARED` | B | B tuning | `docker-compose.pgbouncer.yml:61` |  | yes |
| `OP_PGBOUNCER_POOL_SIZE` | B | B tuning | `docker-compose.pgbouncer.yml:58` |  | yes |
| `OP_PHONE_INGEST_CONCURRENCY` | B | B tuning | `docker-compose.yml:1054` |  | yes |
| `OP_PHONE_INGEST_MAX_MEMORY_PER_CHILD_KB` | B | B tuning | `docker-compose.yml:1054` |  | yes |
| `OP_PHONE_INGEST_MEM_LIMIT` | B | B tuning | `docker-compose.yml:1101` |  | yes |
| `OP_PHONE_PROCESSING_MAX_PENDING` | B | B tuning | `src/config/phone.py:50` |  | yes |
| `OP_PHONE_SYNC_PAGE` | B | B tuning | `src/config/phone.py:42` |  | yes |
| `OP_PHONE_TOMBSTONE_DAYS` | B | B tuning | `src/config/phone.py:44` |  | yes |
| `OP_PHONE_UPLOAD_EXPIRE_H` | B | B tuning | `src/config/phone.py:48` |  | yes |
| `OP_PHONE_UPLOAD_MAX_BYTES` | B | B tuning | `src/config/phone.py:46` |  | yes |
| `OP_PHONE_UPLOAD_PUBLIC_URL` | B | B tuning | `src/config/phone.py:37` |  | yes |
| `OP_PHOTO_PATH_BLOCKING` | B | B tuning | `engine/crates/op_api/src/settings.rs:63` |  | yes |
| `OP_PLATE_TEXT_MAX_MODE` | B | B tuning | `src/config/plate_text.py:22` |  | yes |
| `OP_POSE_MODEL` | B | B tuning | `src/config/settings.py:45` |  | yes |
| `OP_PREFLIGHT_SCAN_CAP` | B | B tuning | `src/services/training/preflight_scan.py:46` |  | yes |
| `OP_PROMETHEUS_URL` | B | B tuning | `src/config/curation.py:335` |  | yes |
| `OP_QUARANTINE_SOURCE_HOST` | B | B tuning | `docker-compose.quarantine.yml:50` |  | yes |
| `OP_REAPER_INTERVAL_S` | B | B tuning | `src/tasks/beat_schedule.py:26` |  | yes |
| `OP_REGION_DRAIN_POLL_INTERVAL_S` | B | B tuning | `src/services/curation/region_drain.py:40` |  | yes |
| `OP_REGION_DRAIN_STABLE_POLLS` | B | B tuning | `src/services/curation/region_drain.py:44` |  | yes |
| `OP_REGION_EMBED_ENABLED` | B | B tuning | `scripts/curation/worker/runner.py:100` |  | yes |
| `OP_REGION_MAX_BOXES_PER_WRITE` | B | B tuning | `src/config/curation.py:350` |  | yes |
| `OP_REGION_WORKER_MAX_NO_VERDICT_ATTEMPTS` | B | B tuning | `scripts/curation/worker/no_verdict.py:39` |  | yes |
| `OP_REGION_WORKER_VLM_CONCURRENCY` | B | B tuning | `scripts/curation/worker/runner.py:363` |  | yes |
| `OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY` | B | B tuning | `scripts/curation/worker/runner.py:369` |  | yes |
| `OP_REPROCESS_SYNC_MAX` | B | B tuning | `src/services/curation/dataset_import/limits.py:38` |  | yes |
| `OP_S3_ALLOWED` | B | B tuning | `src/services/curation/bulk_ingest/object_store.py:167` |  | yes |
| `OP_S3_ENDPOINT_URL` | B | B tuning | `src/services/curation/bulk_ingest/object_store.py:175` |  | yes |
| `OP_S3_FETCH_WORKERS` | B | B tuning | `engine/crates/op_api/src/photo_path/land.rs:61` |  | yes |
| `OP_S3_INFLIGHT_MB` | B | B tuning | `engine/crates/op_api/src/photo_path/land.rs:59` |  | yes |
| `OP_S3_LIST_WORKERS` | B | B tuning | `src/services/curation/bulk_ingest/object_store.py:178` |  | yes |
| `OP_S3_MAX_OBJECT_MB` | B | B tuning | `src/config/direct_upload.py:16` |  | yes |
| `OP_S3_PATH_STYLE` | B | B tuning | `src/services/curation/bulk_ingest/object_store.py:177` |  | yes |
| `OP_S3_REGION` | B | B tuning | `src/services/curation/bulk_ingest/object_store.py:176` |  | yes |
| `OP_SCORES_KNN_K` | B | B tuning | `src/services/curation/item_scores/uniqueness.py:43` |  | yes |
| `OP_SCORES_NPROBE` | B | B tuning | `src/services/curation/item_scores/uniqueness.py:50` |  | yes |
| `OP_SEARCH_IMAGE_MAX_BYTES` | B | B tuning | `src/config/curation.py:328` |  | yes |
| `OP_SEGMENTER_HTTPX_KEEPALIVE` | B | B tuning | `scripts/curation/worker/client.py:148` |  | yes |
| `OP_SEGMENTER_HTTPX_MAX_CONNECTIONS` | B | B tuning | `scripts/curation/worker/client.py:147` |  | yes |
| `OP_SEGMENTER_SKIP_VERIFY_SCORE` | B | B tuning | `scripts/curation/worker/verify.py:63` |  | yes |
| `OP_SEGMENTER_URLS` | B | B tuning | `docker-compose.home.yml:161` |  | yes |
| `OP_SELECT_CACHE_TTL_S` | B | B tuning | `src/services/curation/diverse_order.py:152` |  | yes |
| `OP_SELECT_JOB_MAX_N` | B | B tuning | `src/services/curation/diverse_order.py:139` |  | yes |
| `OP_SELECT_MAX_N` | B | B tuning | `src/services/curation/diverse_order.py:125` |  | yes |
| `OP_SELECT_SYNC_MAX_OPS` | B | B tuning | `src/services/curation/diverse_order.py:132` |  | yes |
| `OP_STOP_GRACE_ASSIST_LOOP` | B | B tuning | `docker-compose.yml:2627` |  | yes |
| `OP_STOP_GRACE_AUTOLABEL` | B | B tuning | `docker-compose.yml:2544` |  | yes |
| `OP_STOP_GRACE_EVAL` | B | B tuning | `docker-compose.yml:2789` |  | yes |
| `OP_STOP_GRACE_EXPORT` | B | B tuning | `docker-compose.yml:2201` |  | yes |
| `OP_STOP_GRACE_JOBS` | B | B tuning | `docker-compose.gpu-arbiter.yml:54` |  | yes |
| `OP_STOP_GRACE_TRAIN` | B | B tuning | `docker-compose.yml:2921` |  | yes |
| `OP_STORAGE_CACHE_MAX_AGE_S` | B | B tuning | `engine/crates/op_storage/src/derived.rs:31` |  | yes |
| `OP_STORAGE_CACHE_MAX_BYTES` | B | B tuning | `engine/crates/op_storage/src/derived.rs:28` |  | yes |
| `OP_STORAGE_S3_ALLOW_HTTP` | B | B tuning | `src/config/storage.py:36` |  | yes |
| `OP_STORAGE_S3_ENDPOINT` | B | B tuning | `src/config/storage.py:35` |  | yes |
| `OP_STORAGE_S3_REGION` | B | B tuning | `src/config/storage.py:37` |  | yes |
| `OP_TRAIN_COMPARE_INPUT_SIZE` | B | B tuning | `docker/trainer/incumbent_compare.py:62` |  | yes |
| `OP_TRAIN_COMPARE_MAX_IMAGES` | B | B tuning | `docker/trainer/incumbent_compare.py:61` |  | yes |
| `OP_TRAIN_DEFAULT_GPUS` | B | B tuning | `src/config/gpu_arbiter.py:225` |  | yes |
| `OP_TRAIN_INCUMBENT_MODELS` | B | B tuning | `docker/trainer/incumbent_compare.py:56` |  | yes |
| `OP_TRAIN_PRESETS_PATH` | B | B tuning | `src/services/training/profiles.py:215` |  | yes |
| `OP_TRAIN_TEXT_CLASS_NAMES` | B | B tuning | `docker/trainer/dataset_prep.py:41` |  | yes |
| `OP_TRANSCRIBE_USERNAME` | B | B tuning | `src/config/opentranscribe.py:30` |  | yes |
| `OP_TRUSTED_PROXIES` | B | B tuning | `src/config/accounts.py:38` |  | yes |
| `OP_UI_BIND_ADDRESS` | B | B tuning | `docker-compose.yml:696` |  | yes |
| `OP_UPLOAD_ACCEPTED_EXTENSIONS` | B | B tuning | `src/config/curation.py:323` |  | yes |
| `OP_UPLOAD_ADMISSION_WAIT_S` | B | B tuning | `engine/crates/op_ingest/src/settings.rs:33` |  | yes |
| `OP_UPLOAD_BODY_IDLE_TIMEOUT_S` | B | B tuning | `engine/crates/op_ingest/src/settings.rs:35` |  | yes |
| `OP_UPLOAD_BYTES_IN_FLIGHT` | B | B tuning | `engine/crates/op_ingest/src/settings.rs:29` |  | yes |
| `OP_UPLOAD_COMMIT_TIMEOUT_S` | B | B tuning | `engine/crates/op_api/src/upload/mod.rs:41` |  | yes |
| `OP_UPLOAD_DIRECT` | B | B tuning | `src/config/direct_upload.py:14` |  | yes |
| `OP_UPLOAD_HANDOFF_QUEUE` | B | B tuning | `engine/crates/op_ingest/src/settings.rs:31` |  | yes |
| `OP_UPLOAD_MAX_BYTES_PER_REQUEST` | B | B tuning | `src/config/curation.py:319` |  | yes |
| `OP_UPLOAD_MAX_IMAGES_PER_REQUEST` | B | B tuning | `src/config/curation.py:316` |  | yes |
| `OP_UPLOAD_PHOTOS_IN_WORK` | B | B tuning | `engine/crates/op_ingest/src/settings.rs:27` |  | yes |
| `OP_VECTOR_PROBES_PERCENT` | B | B tuning | `src/services/vector_index/paths.py:35` |  | yes |
| `OP_VIDEO_DECODE_AHEAD` | B | B tuning | `engine/crates/frame_engine/src/video/settings/tests.rs:225` |  | yes |
| `OP_VIDEO_DETECTOR_PRECISION` | B | B tuning | `docker-compose.yml:256` |  | yes |
| `OP_VIDEO_DETECTOR_SHAPES` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:603` |  | yes |
| `OP_VIDEO_ENGINE_FRESH_SLOTS` | B | B tuning | `engine/crates/frame_engine/src/video/settings/tests.rs:51` |  | yes |
| `OP_VIDEO_ENGINE_SLOTS` | B | B tuning | `engine/crates/frame_engine/src/video/settings/tests.rs:50` |  | yes |
| `OP_VIDEO_FACE_INPUT` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:604` |  | yes |
| `OP_VIDEO_FACE_MODEL` | B | B tuning | `engine/crates/frame_engine/src/video/settings/tests.rs:90` |  | yes |
| `OP_VIDEO_OBJECT_INTERVAL` | B | B tuning | `engine/crates/frame_engine/src/video/settings/tests.rs:110` |  | yes |
| `OP_VIDEO_OBJECT_MODEL` | B | B tuning | `src/config/video_engine.py:73` |  | yes |
| `OP_VIDEO_TRACKER_PROFILE` | B | B tuning | `engine/crates/frame_engine/src/settings.rs:870` |  | yes |
| `OP_VIZ_MAX_N` | B | B tuning | `src/routers/curation/viz.py:59` |  | yes |
| `OP_VLM_CROP_MAX_SIDE` | B | B tuning | `src/config/curation.py:314` |  | yes |
| `OP_VLM_EXTERNAL_POLICY` | B | B tuning | `src/services/config_store/vlm_validation.py:52` |  | yes |
| `OP_VLM_HTTPX_KEEPALIVE` | B | B tuning | `src/services/labeling/vlm_client.py:171` |  | yes |
| `OP_VLM_HTTPX_MAX_CONNECTIONS` | B | B tuning | `src/services/labeling/vlm_client.py:170` |  | yes |
| `OP_VLM_JSON_MODE` | B | B tuning | `src/services/labeling/vlm_endpoints.py:293` |  | yes |
| `OP_VLM_OPEN_IMAGES_PER_CALL` | B | B tuning | `src/services/labeling/vlm_endpoints.py:338` |  | yes |
| `OP_VLM_PROVIDER` | B | B tuning | `src/services/labeling/vlm_endpoints.py:341` |  | yes |
| `OP_VLM_TEMPERATURE` | B | B tuning | `src/services/labeling/vlm_endpoints.py:295` |  | yes |
| `PE_CROP_MODEL` | B | B tuning | `src/config/settings.py:72` |  | yes |
| `PE_CROP_SIZE` | B | B tuning | `src/config/settings.py:69` |  | yes |
| `PE_IMAGE_MODEL` | B | B tuning | `src/config/settings.py:71` |  | yes |
| `PE_TEXT_MODEL` | B | B tuning | `src/config/settings.py:76` |  | yes |
| `SEGMENTER_LOG_LEVEL` | B | B tuning | `engine/crates/op_segmenter/src/settings.rs:14` |  | yes |
| `SEGMENTER_PRECISION` | B | B tuning | `engine/crates/op_segmenter/src/settings.rs:18` |  | yes |
| `SLOW_REQUEST_THRESHOLD_MS` | B | B tuning | `src/config/settings.py:92` |  | no |
| `VLM_DTYPE` | B | B tuning | `docker-compose.yml:3093` |  | yes |
| `YOLO_MODEL` | B | B tuning | `src/config/settings.py:36` |  | yes |
| `DCGM_PORT` | B | B port (optional profile) | `docker-compose.yml:3186` |  | yes |
| `FLOWER_PORT` | B | B port (optional profile) | `docker-compose.yml:2082` |  | yes |
| `FRAME_ENGINE_METRICS_PORT` | B | B port (optional profile) | `docker-compose.yml:142` |  | yes |
| `GRAFANA_PORT` | B | B port (optional profile) | `src/config/curation.py:336` |  | yes |
| `LOKI_PORT` | B | B port (optional profile) | `docker-compose.yml:3315` |  | yes |
| `MLFLOW_PORT` | B | B port (optional profile) | `src/config/curation.py:338` |  | yes |
| `PROMETHEUS_PORT` | B | B port (optional profile) | `src/config/curation.py:337` |  | yes |
| `S3_LOCAL_PORT` | B | B port (optional profile) | `docker-compose.yml:3385` |  | yes |
| `SEGMENTER_PORT` | B | B port (optional profile) | `docker-compose.yml:2866` |  | yes |
| `VIDEO_ENGINE_0_METRICS_PORT` | B | B port (optional profile) | `docker-compose.yml:250` |  | yes |
| `VIDEO_ENGINE_1_METRICS_PORT` | B | B port (optional profile) | `docker-compose.yml:297` |  | yes |
| `VLM_PORT` | B | B port (optional profile) | `docker-compose.yml:3081` |  | yes |
| `ALLOY_IMAGE` | B | B image pin | `docker-compose.yml:3325` |  | yes |
| `DCGM_EXPORTER_IMAGE` | B | B image pin | `docker-compose.yml:3172` |  | yes |
| `GRAFANA_IMAGE` | B | B image pin | `docker-compose.yml:3261` |  | yes |
| `LOKI_IMAGE` | B | B image pin | `docker-compose.yml:3308` |  | yes |
| `MLFLOW_IMAGE` | B | B image pin | `docker-compose.yml:3005` |  | yes |
| `NODE_EXPORTER_IMAGE` | B | B image pin | `docker-compose.yml:3146` |  | yes |
| `OP_API_IMAGE` | B | B image pin | `docker-compose.home.yml:70` |  | yes |
| `OP_CROPWRIGHT_IMAGE` | B | B image pin | `docker-compose.yml:2267` |  | yes |
| `OP_EXPORT_IMAGE` | B | B image pin | `docker-compose.yml:2109` |  | yes |
| `OP_FRAME_ENGINE_IMAGE` | B | B image pin | `docker-compose.yml:132` |  | yes |
| `OP_LIBRARY_RENDER_IMAGE` | B | B image pin | `docker-compose.yml:1964` |  | yes |
| `OP_ML_IMAGE` | B | B image pin | `docker-compose.yml:2697` |  | yes |
| `OP_PGBOUNCER_IMAGE` | B | B image pin | `docker-compose.pgbouncer.yml:32` |  | yes |
| `OP_POSTGRES_IMAGE` | B | B image pin | `docker-compose.yml:736` |  | yes |
| `OP_SEGMENTER_IMAGE` | B | B image pin | `docker-compose.yml:2860` |  | yes |
| `OP_SERVER_IMAGE` | B | B image pin | `docker-compose.yml:315` |  | yes |
| `OP_TRAINER_IMAGE` | B | B image pin | `docker-compose.yml:2912` |  | yes |
| `OP_VIDEO_ENGINE_IMAGE` | B | B image pin | `docker-compose.yml:236` |  | yes |
| `PROMETHEUS_IMAGE` | B | B image pin | `docker-compose.yml:3223` |  | yes |
| `S3_LOCAL_IMAGE` | B | B image pin | `docker-compose.yml:3359` |  | yes |
| `TUSD_IMAGE` | B | B image pin | `docker-compose.yml:650` |  | yes |
| `VALKEY_EXPORTER_IMAGE` | B | B image pin | `docker-compose.yml:3201` |  | yes |
| `VALKEY_IMAGE` | B | B image pin | `docker-compose.yml:828` |  | yes |
| `VLM_IMAGE` | B | B image pin | `docker-compose.yml:3070` | yes | yes |
| `CARGO_CACHE_SCOPE` | B | B developer (scripts, tests, build) | `docker-compose.dev.yml:46` |  | yes |
| `DEBUG` | B | B developer (scripts, tests, build) | `src/config/settings.py:84` |  | yes |
| `DOCS_PORT` | B | B developer (scripts, tests, build) | `setup-openprocessor.sh:1848` |  | yes |
| `DOCS_UPSTREAM` | B | B developer (scripts, tests, build) | `docker-compose.yml:2292` |  | yes |
| `OP_API` | B | B developer (scripts, tests, build) | `scripts/curation/vlm_cli.py:11` |  | yes |
| `OP_API_KEY` | B | B developer (scripts, tests, build) | `scripts/lib/api_auth.py:24` |  | yes |
| `OP_BAKEOFF_BASELINES_PATH` | B | B developer (scripts, tests, build) | `src/services/curation/bakeoff_resolve.py:54` |  | yes |
| `OP_BAKEOFF_CONCURRENCY` | B | B developer (scripts, tests, build) | `scripts/curation/bakeoff/bakeoff_runner.py:90` |  | yes |
| `OP_BAKEOFF_GPUS` | B | B developer (scripts, tests, build) | `scripts/curation/bakeoff/bakeoff_runner.py:92` |  | yes |
| `OP_BAKEOFF_HOST_GPUS` | B | B developer (scripts, tests, build) | `src/config/gpu_arbiter.py:226` |  | yes |
| `OP_BAKEOFF_PROFILE` | B | B developer (scripts, tests, build) | `scripts/curation/bakeoff/profile.py:199` |  | yes |
| `OP_BAKEOFF_PROFILE_CLASS_FILTER` | B | B developer (scripts, tests, build) | `scripts/curation/bakeoff/profile.py:148 (from_env, by field name)` |  | yes |
| `OP_BAKEOFF_PROFILE_CONTEXT_CLASS_IDS` | B | B developer (scripts, tests, build) | `scripts/curation/bakeoff/profile.py:148 (from_env, by field name)` |  | yes |
| `OP_BUILD_DATE` | B | B developer (scripts, tests, build) | `src/services/about.py:38` |  | yes |
| `OP_BUILD_SHA` | B | B developer (scripts, tests, build) | `src/services/about.py:33` |  | yes |
| `OP_BUILD_VERSION` | B | B developer (scripts, tests, build) | `src/config/settings.py:20` |  | yes |
| `OP_CLUSTER_GPU_DEVICE` | B | B developer (scripts, tests, build) | `docker-compose.gpu-clustering.yml:34` |  | yes |
| `OP_CURATION_PROJECT` | B | B developer (scripts, tests, build) | `src/services/projects/script_binding.py:46` |  | yes |
| `OP_DOCS_IMAGE` | B | B developer (scripts, tests, build) | `docker-compose.docs.yml:9` |  | yes |
| `OP_EVENT_API_URL` | B | B developer (scripts, tests, build) | `scripts/curation/worker/bulk_writer.py:576` |  | yes |
| `OP_GATE_STRICT` | B | B developer (scripts, tests, build) | `frontend/e2e/live/conftest.py:186` |  | yes |
| `OP_KNN_BACKEND` | B | B developer (scripts, tests, build) | `scripts/research/gpu_methods.py:156` |  | yes |
| `OP_NVML_INDEX` | B | B developer (scripts, tests, build) | `scripts/research/gpu_methods.py:126` |  | yes |
| `OP_SECRETS_DIR` | B | B developer (scripts, tests, build) | `src/config/library_secrets.py:3` |  | yes |
| `OP_SEGMENTER_WEIGHTS_SOURCE` | B | B developer (scripts, tests, build) | `setup-openprocessor.sh:1828` |  | yes |
| `OP_VLM_POLL_S` | B | B developer (scripts, tests, build) | `scripts/lib/vlm_switch.sh:188` |  | yes |
| `OP_VLM_WAIT_S` | B | B developer (scripts, tests, build) | `scripts/lib/vlm_switch.sh:188` |  | yes |
| `PUBLIC_TRITON_API_URL` | B | B developer (scripts, tests, build) | `docker-compose.yml:2287` |  | yes |
