"""Postgres advisory-lock classes: the first key of ``pg_advisory_lock(class, obj)``.

One place so two sections never pick the same number. ``BEAT`` and ``MIGRATE`` are session
locks on a direct connection (``BEAT`` on the cluster's ``postgres`` database, its object the live
database's ``hashtext`` name, so a restore's swap of the live database does not end beat); the others are ``pg_try_advisory_xact_lock(class, obj)`` taken
by a periodic task body, ``obj`` being the project's ``lock_key`` or 0.
"""

from __future__ import annotations


BEAT = 1
MIGRATE = 2
INGEST_DISPATCH = 10
OPEN_VOCAB_SWEEP = 11
GPU_ARBITER = 13
CLUSTER_REFRESH = 14
REAPER = 16
NEAR_DUP_RESCORE = 17
UPLOAD_SWEEP = 18
BACKUP_SCHEDULE = 20
PROJECT_SIZE_RECONCILE = 21
# 30 to 39 are chapter 4's (the library), 60 to 69 chapter 5's.
LIBRARY_TRASH_EXPIRE = 30
LIBRARY_PERSON_ASSIGN = 31
LIBRARY_SOURCE_SCAN = 32
LIBRARY_KEYWORD_IMPORT = 34
LIBRARY_PLACES = 35
# pg_advisory_xact_lock(36, 0): the start of every server process checks the built-in core library's
# spaces against OP_CORE_ENCODER; one at a time, so two never retire and register the same spaces.
LIBRARY_CORE_ENSURE = 36
# pg_advisory_xact_lock(33, hashtext(<project lock_key>:<sha256 hex>)): every writer that records a
# row naming a stored original, and the erasure of that original, so a removal never races a new row.
LIBRARY_ORIGINAL_HASH = 33
LIBRARY_EVENTS = 64
# pg_try_advisory_xact_lock(63, <project lock_key>): the daily meanings tick of one library project.
LIBRARY_MEANINGS_BUILD = 63
# pg_try_advisory_xact_lock(65, <project lock_key>): the ten-minute tick that starts the render sweep of one library project.
LIBRARY_RENDER_SWEEP = 65
# pg_try_advisory_xact_lock(62, <project lock_key>): the nightly memories tick of one library project.
LIBRARY_MEMORIES_NIGHTLY = 62
# pg_try_advisory_xact_lock(68, <project lock_key>): the nightly tick that starts the knowledge graph build of one library
# project (the job itself is one at a time per project by its exclusive group).
LIBRARY_GRAPH_NIGHTLY = 68
# pg_try_advisory_xact_lock(61, <project lock_key>): the 15-minute calendar tick of one library project.
LIBRARY_CALENDAR_SYNC = 61
# pg_advisory_xact_lock(60, hashtext(<project id>)): every write of a library's exclusion rules and
# every switch of its location policy, taken first in the transaction, so the 200-rule cap and the
# "no place rule under drop" refusal hold against a concurrent writer.
LIBRARY_EXCLUSION_RULES = 60
# pg_try_advisory_xact_lock(66, <project lock_key>): the nightly check of one library's person rules (the
# card's 60 was taken by the rule lock above).
LIBRARY_EXCLUSION_NIGHTLY = 66
# pg_try_advisory_xact_lock(67, <project lock_key>): the minute tick that starts the vote over the
# frames of one object once a project's readings have settled.
REGION_TEXT_VOTE_SWEEP = 67
# pg_advisory_xact_lock(82, hashtext(<project id>)): every suggestion of calendar albums of one library, so two
# syncs, or a sync and an events run, never race the cap of 50 suggested albums.
LIBRARY_CALENDAR_ALBUMS = 82
# pg_advisory_xact_lock(83, hashtext(<project id>)): every pin of a person in one library, so the count of
# pinned people and the pin's claim are one step and two pins never pass the limit of 50.
LIBRARY_PEOPLE_PINS = 83
# pg_advisory_xact_lock_shared(84, hashtext(<project id>)): every write of a position or a place, held from its
# read of the location policy to its commit; a change of the policy takes it exclusively, so no write made under
# the policy before commits after the change.
LIBRARY_LOCATION_POLICY = 84
# pg_advisory_xact_lock(80, hashtext(<project id>)): the daily pick of one library, so two pickers never
# choose the same day at once.
LIBRARY_TODAY_PICK = 80
# pg_advisory_xact_lock(81, hashtext(<project id>)): every write of one library's learned-ranking document (a fit and
# the person's switch), so the second writer reads the first's result.
LIBRARY_RANKING_FIT = 81
# pg_try_advisory_xact_lock(91, <project lock_key>): the hourly tick that starts the nightly statistics job of one
# library project (chapter 9; the job itself is one at a time by its exclusive group).
LIBRARY_STATISTICS_NIGHTLY = 91
# pg_try_advisory_xact_lock(92, <project lock_key>): the five-minute tick that starts the rule run of one library
# project (chapter 9; the run itself is one at a time by its exclusive group, and this lock is held only for the tick).
LIBRARY_AUTOMATION_TICK = 92
# pg_try_advisory_xact_lock(93, <project lock_key>): the hourly tick that removes the zips of one library project
# that are past their 72 hours (chapter 9; the zip job itself is one at a time by its exclusive group).
LIBRARY_ZIP_EXPIRE = 93
# pg_try_advisory_xact_lock(94, <project lock_key>): the ten-minute tick that starts the print sweep of one library
# project (chapter 12; the sweep itself is one at a time by its exclusive group).
LIBRARY_PRINT_SWEEP = 94
# pg_try_advisory_xact_lock(95, 0): the daily tick that deletes expired sessions and sign-in flows and the audit rows past
# their 400 days (chapter 13); one tick at a time on the whole deployment.
# 94 is chapter 12's LIBRARY_PRINT_SWEEP on its own line; the classes stay unique when the chapter lines join.
ACCOUNTS_PRUNE = 95
# pg_try_advisory_xact_lock(96, 0): the daily tick that carries out the deletion of people whose seven days have
# ended (chapter 13); one tick at a time on the whole deployment.
ACCOUNT_DELETE = 96
# pg_try_advisory_xact_lock(90, <project lock_key>): the hourly tick that starts the nightly health check of one
# library project (chapter 9; the job itself is one at a time by its exclusive group).
LIBRARY_HEALTH_NIGHTLY = 90
# pg_advisory_xact_lock(98, hashtext(<user key>)): every check of a person's quota in the transaction that stores their
# uploaded originals (chapter 13), so two uploads of one owner never both pass the same bytes. An advisory lock, not a
# lock of the person's row, because a project transaction of a service key cannot see that row and a row lock would
# block the person's sign-in for the length of the transaction.
ACCOUNT_QUOTA = 98
# pg_try_advisory_lock(110, hashtext(<live database name>)), a session lock on the cluster's ``postgres`` database (the one database a restore never
# renames, so the lock outlives the swap): one restore executor per install at a time across every worker, host and the command line
# (chapter 11). It ends with the executor's connection, also when the worker is killed.
RESTORE_SWAP = 110
# pg_try_advisory_xact_lock(97, 0): the ten-minute tick that starts the prepare-ahead job of videos (chapter 14,
# lane L-TP; the job itself is one at a time by its exclusive group). 94 to 96 and 110 are taken by the other
# chapters' lines; 97 is the first free number above them, and 100 is left unused.
LIBRARY_VIDEO_PREPARE = 97
# pg_try_advisory_xact_lock(101, <project lock_key>): the daily prune of one library's phone sync tombstones
# (chapter 16, lane L-SF).
PHONE_SYNC_PRUNE = 101
# pg_try_advisory_xact_lock(102, <project lock_key>): the daily tick that starts the phone marks reconcile of one
# library (chapter 16, lane L-SF; the job itself is one per library per day by its idempotency key).
PHONE_MARKS_RECONCILE = 102
# pg_advisory_xact_lock(99, hashtext(<project id>:<parent key>:<name key>)): a keyword's rename or move, taken
# before its name check, so of two writers that give one name under one parent the second reads the first's
# committed keyword and is told which keyword holds the name (chapter 9).
LIBRARY_KEYWORD_NAME = 99
# pg_try_advisory_xact_lock(103, 0): the one-minute tick that queues the video analysis jobs the engines can take
# (chapter 14, lane L-VI2; the jobs themselves are one at a time per video by their exclusive group).
LIBRARY_VIDEO_DISPATCH = 103
# pg_try_advisory_xact_lock(104, 0): the two-minute tick that starts the sweep of the connection to the person's
# OpenTranscribe server, and the daily one that also reads the week-old transcripts again (chapter 14, lane L-OT;
# the sweep itself is one at a time by its exclusive group).
LIBRARY_VIDEO_TRANSCRIPT = 104
# pg_try_advisory_xact_lock(105, 0): the one-minute tick that sends the emails of sharing (chapter 15, lane L-EM); one
# tick at a time on the whole deployment, so no email is sent twice by two ticks.
SHARE_NOTIFY = 105
# pg_try_advisory_xact_lock(106, 0) and, for the zip files of each library, (106, <project lock_key>): the hourly sweep of
# a link's visitor sessions and share zip files (chapter 15, lane L-SL).
SHARE_SWEEP = 106
# pg_try_advisory_xact_lock(107, <project lock_key>): the ten-minute tick that starts the backfill of each ready space
# that is not primary and has a hole in one library or workspace project (the job itself is one at a time per space by
# its exclusive scope).
EMBEDDING_BACKFILL = 107
# pg_try_advisory_xact_lock(108, <project lock_key>): the ten-minute tick that starts the purge of plate text in a library
# whose effective mode is off while it still holds a reading (the job itself is one at a time per project by its
# exclusive group).
PLATE_TEXT_PURGE_SWEEP = 108
# pg_try_advisory_xact_lock(109, 0): the one-minute tick that unloads the base models of the frame engine that have been idle
# past OP_MODEL_IDLE_UNLOAD_S; one pass at a time on the whole deployment. 108 is the plate-text
# purge sweep's and 110 the restore swap's.
MODEL_IDLE_UNLOAD = 109
# pg_try_advisory_xact_lock(111, <project lock_key>): the ten-minute tick that starts the follow-up of a staged ingest (the
# faces and ocr scopes of the reprocess) in a library that still holds pending face or text analysis; at most a few projects
# per tick (the job itself is one at a time per project by the reprocess exclusive group).
STAGED_ANALYSIS_SWEEP = 111
# pg_try_advisory_xact_lock(112, <project lock_key>): the daily tick that starts the purge of readings older than the
# project's "keep for N days" setting (plate text policy, raw_retention_days); the job itself is one at a time per
# project by its exclusive group.
PLATE_TEXT_RETENTION = 112
# pg_advisory_xact_lock(113, hashtext(<project id>)): every write of a library's camera clocks (an edit and an undo), taken
# first in the transaction, so two writers of one body's clock run one after the other and the second reads the first's
# revision.
LIBRARY_CAMERA_CLOCKS = 113
# pg_try_advisory_xact_lock(114, <project lock_key>): the daily tick that starts the sweep of one library's burned copies
# (plan 15 section 4.10; the sweep itself is one at a time per project by its exclusive group).
OUTBOUND_SWEEP = 114
# pg_try_advisory_xact_lock(113, <project lock_key>): the one-minute tick that starts the drain of a library's phone uploads
# when a row is due or left processing and no drain is live (the job itself is one at a time per project by its
# exclusive group; the hook that ends an upload starts it on the main path).
PHONE_UPLOAD_DRAIN = 115
# pg_try_advisory_xact_lock(116, <project lock_key>): the hourly tick that starts a run of the photo-caption job of one
# library project (plan 23 card F18a; the job itself is one at a time per project by its exclusive group).
LIBRARY_CAPTIONS_TICK = 116
# pg_advisory_xact_lock(117, 0) when the server settings turn models off, pg_advisory_xact_lock_shared(117, 0) when an
# ingest or region profile is activated, each held from its check to its commit: a model is never turned off under a
# profile that is being activated, nor a profile activated over a model that is being turned off.
MODEL_CHOICE = 117
# pg_try_advisory_xact_lock(118, 0): the one-minute tick that finishes reading for the repair of old class renames; then
# pg_try_advisory_xact_lock(118, <project lock_key>) while it queues one project's rebuild.
CLASS_RENAME_REPAIR = 118
