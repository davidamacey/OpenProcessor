"""Which modules may open a deployment-wide transaction, rebind a project, or act as the system.

``project_tx`` needs no permission: it narrows access. ``deployment_tx`` sees every project's
rows, so only modules that must are listed. Entries are ``fnmatch`` patterns on the importing
module's name. A module that needs a new entry adds one line here with its reason; a test module under ``tests/`` is always
allowed because it is never imported by production code.
"""

from __future__ import annotations


DEPLOYMENT_TX_MODULES: tuple[str, ...] = (
    'src.tasks.reaper',  # stuck-job recovery runs across all projects
    'src.tasks.periodic',  # beat tasks (cache prune, retention, ingest dispatch)
    'src.tasks.beat_schedule',
    'src.tasks.queue_liveness',  # the cluster consumer's liveness row belongs to no project
    'src.tasks.runtime',  # the job wrapper claims a job by id before it knows the project
    'src.services.events',  # event publish and the global event stream read across projects
    'src.services.periodic',  # the beat tick bodies read the projects they act on
    'src.services.jobs',  # job start and status across scopes, reaper rules
    'src.services.projects',  # the project registry, create, patch, delete and its job
    'src.services.core_library',  # creates the built-in core library and checks its spaces at start
    'src.services.embedding_spaces',  # the model catalog sync and the project lookup of the space resolver
    'src.services.models.suppression',  # the per-model suppression settings are deployment data
    'src.services.classes',  # slug to project id before a project-scoped class registry read
    'src.services.training.model_registry',  # who owns, shares and serves a served model name crosses projects
    'src.services.training.trainer_reachability',  # reads worker_capabilities and gpu_devices, which belong to no project
    'src.services.training.bakeoff_pins',  # retention pins what any project's queued bake-off still scores
    'src.services.config_store',  # resolves a slug to its id; deployment-wide endpoints and profiles
    'src.services.models.model_export_jobs',  # deployment-wide export jobs (no project) and the models they build
    'src.services.models.card_claim',  # whether a job of any project holds the card
    'src.services.models.detector_catalogue',  # the deployment-wide model rows (uploaded and built-in) belong to no project
    'scripts.db',  # migration runner and db verify
    'scripts.admin',  # admin command-line tools
    'src.services.serving_router',  # which models each frame engine reports ready belongs to no project
    'src.services.system_capabilities',  # the serving inventory and the card belong to no project
    'src.services.curation.ops_metrics_refresh',  # the queue gauges read every active project's summaries in one statement
    'src.services.library.places*',  # loads geo_places, deployment reference data
    'src.services.library.points*',  # loads geo_points, deployment reference data
    'src.services.face_privacy',  # the faces-off report counts the face data of every project
    'src.services.erasure*',  # finds the copies of an erased photo in other projects
    'src.services.library.calendar.grants',  # before a Google revoke: does another project's account hold the same person
    'src.services.backup*',  # the backup targets and runs are deployment-wide tables
    'src.services.library.video.cache*',  # evicts prepared video copies across projects to keep the cache bound
    'src.services.accounts.device_connect',  # the device token route finds a connect code by its hash before it knows the person (chapter 16)
    'src.services.accounts.device_pairing',  # the phone's preview, claim and key collection find a pairing by its code hash before the person is known (chapter 16)
    'src.services.accounts.credentials',  # a session, key or sign-in lookup, and the audit row of a refusal, run before any project is known
    'src.services.accounts.deletion',  # removing a person's data after the grace spans every project
    'src.services.accounts.admin',  # the admin lists read every person
    'src.services.accounts.source_roots',  # a person's own grants at each bind; the admin lists and sets everyone's
    'src.services.sharing.credentials',  # a link, a visitor's session, an album or partner share is found by its key before any library is bound
    'src.services.sharing.groups',  # a person's own groups: user tables, which a person's actor sees only as their own rows
    'src.services.sharing.directory',  # the people directory reads display names and public ids of other people's accounts
    'src.services.sharing.partners',  # the libraries shared whole with a person span libraries: read before any library is bound
    'src.services.server_settings*',  # the server settings are one deployment-wide row; a worker without a request reads it by itself
    'src.services.settings_import*',  # the upgrade imports moved values into that row
    'src.services.models.model_catalog',  # models are deployment-wide: every project's active profiles, exports and the card
)

REBIND_PROJECT_MODULES: tuple[str, ...] = (
    'src.services.projects.combine.runs',  # a send's job is the library's, its combine run row is the target's
)

SYSTEM_ACTOR_MODULES: tuple[str, ...] = (
    'src.app.lifespan',  # startup work and the tasks the API starts belong to no person
    'src.tasks',  # the job runtime claims a job before it knows its person; ticks, reaper and liveness
    'src.services.periodic*',  # the beat tick bodies act on every project for no one person
    'src.services.erasure.redrive',  # finishes a stopped erasure that no person started, whoever retried the job
    'src.services.library.region_chain',  # the hook after a pass ends starts the other pass of the group once the job's own scope is gone
    'src.routers.health',  # /ready has no caller: its core-library and face-data probes read as the system
    'src.core.auth',  # a service key (the detection worker's event publish) acts as the system: no person owns it
    'src.services.accounts.credentials',  # a session or key lookup runs before the person is known
    'src.services.accounts.device_connect',  # the phone has no session: its one-time code is found and spent before the person is known (chapter 16)
    'src.services.accounts.device_pairing',  # the phone has no session: its pairing is found by the code's hash before the person is known (chapter 16)
    'src.services.accounts.deletion',  # removing a person's data after the grace runs for no person
    'src.services.accounts.admin',  # admin lists read other people's rows; the admin route class is the permission
    'src.services.accounts.source_roots',  # the admin reads and sets other people's source folders; the route class is the permission
    'src.services.sharing.credentials',  # the same lookups run before the share, and so the person or the library, is known
    'src.services.sharing.people',  # a share is bound to the owner's library only: the recipient's own names for linked persons are read in the recipient's, by the guard's library id
    'src.services.sharing.directory',  # a person's own actor sees no other person's account row; the route class `user` is the permission and the statements return a name, a public id and an address only
    'src.services.sharing.partners',  # a person's partner shares across libraries: the statement names the person's own key and returns share facts only
    'src.services.projects.counter_watch',  # the counter read runs during API-key sign-in, before an actor is bound; it is deployment-wide and names no person
    'src.services.projects.script_binding',  # a script or stream worker binds the system once per process
    'scripts.db',  # migration runner and db verify
    'scripts.admin',  # admin command-line tools
)
"""Who may bind the system actor (``system_actor``): every row a project allows is visible to it, and the
account tables' deployment-wide branch opens only to it. A person's actor (``bind_user_actor``) narrows and
needs no entry."""

PROCESS_ACTOR_MODULES: tuple[str, ...] = (
    'src.services.projects.script_binding',  # bind_script_actor: a script binds the system once per process
)
"""Who may set the process-level system actor (a script's, which its threads see). Never the API or a worker:
their actor is set per request and per task."""
