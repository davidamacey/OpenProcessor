# Phone uploads answered at once, analysed as job work (0.8.0)

Status: **built and merged; the wave run is open** (checked 14 Dec 2026, `int/v080` at `b426208575`): lanes L1, L2, L4, L5, L6 and L7 are merged (`v8-phone-async*`, migration `0091_phone_uploads`). Open, in the test round (plan 21): the database tier and the live harness run with the scripted phone (section 9.4.1), the owner's phone check (9.4.2) and the section 10 measurement. Kept because tests and code cite it.

Plan, 12 Dec 2026. Planning only: no code was changed. Base: `int/v080` at `17f01df035`, plus
the finished lane `lane/v8-e2e-backend` (head `e2f068e9f9`). Every existing name below was checked
with `rg` against those two trees; a name marked **NEW** does not exist yet and is created by the
lane named. This plan goes to `docs/design/phone_async_ingest_plan.md`; delete it once its lanes
have merged and the wave is green.

## 0. Why, in one paragraph

What the person is doing: they back up the phone so their photos get into their own library. The
library then finds the objects in each photo, and they label them in their own classes, cluster by
cluster (`docs/VISION_AND_GOALS.md`). A backup is the way photos get in, so it has to be fast and
it must not lie. On 12 Dec the owner backed up 28 resources from a real iPhone (15 stills, 13 of
them Live, so 13 clips). Each still's last request waited 8–12 s. The reason: tusd's `pre-finish`
hook (`/internal/phone/v1/upload_hooks`) runs the whole ingest before it answers. That means the
adopt, the SHA check, the keep, the frame-engine decode (HEIC on the CPU), every model branch and
the database writes, 15 uploads at once
(`.claude/work/phone_backup_diag_2026-12-12.md` §3). tusd's docs say `pre-finish` blocks the client
and that long post-processing belongs in "another task management system". The repo's own rule is
the same. The plan:

- `pre-finish` keeps the bytes safely and records that the upload was accepted;
- it answers within a fraction of a second;
- a queued job does the analysis;
- the phone and the web are told the truth at each step: **uploaded** (the bytes are safe), then
  **processing on the server**, then **done**, or **not stored** with a reason.

## 1. Read first (the implementation agent)

1. This plan, whole.
2. `.claude/work/phone_backup_diag_2026-12-12.md` §2a, §2b, §2c and §3 (the evidence).
3. `CLAUDE.md` of the worktree (0.8.0 layout; Rust crates live under `engine/crates/`).
4. `docs-site/docs/architecture/frame-engine-and-ingest.mdx`, sections "The ingest flow" and "Rules a
   change must keep". The rules: each photo moves on its own, at most three commit groups, a photo is
   stored whole or not at all, and transient kinds wait without using an attempt.
5. Code: `src/services/phone/upload_hooks.py`, `upload_finish.py`, `upload_admission.py`,
   `upload_refusal.py`, `upload_facts.py`, `backup.py`, `devices.py` (read the lane versions with
   `git show lane/v8-e2e-backend:<path>` until that lane is merged);
   `src/services/curation/uploaded_ingest.py`, `src/services/curation/ingest_dedup.py`
   (`resolve_stored_contents`), `src/services/near_duplicates/content_key.py` (`content_image_id`),
   `src/services/erasure/files.py` (`_remove_originals`), `src/db/repos/erasure.py`
   (`count_rows_naming_original`), `src/db/repos/photos.py` (`lock_original_hashes`),
   `src/services/curation/ingest_index.py` (around `lock_original_hashes` and `_originals_gone`).
6. The job system: `src/db/repos/jobs.py`, `src/services/jobs/service.py` (`start_job`, `Outbox`,
   `insert_job`), `src/config/job_kinds/kind.py`, `src/config/job_kinds/phone.py`,
   `src/config/task_routes/phone.py`, `src/tasks/runtime/register.py`, `src/tasks/runtime/context.py`
   (`JobContext.slice_due`, `Yield`), `src/tasks/jobs_a_support.py` (`WorkerIngest`, `bound_project`),
   `src/tasks/library_send.py` (an ingest job with `client_factories`), `src/services/models/model_wait.py`
   (`retry_while_models_load`), `src/services/curation/bulk_ingest/source_queue.py` (`RETRY_PAUSE_S`,
   `retry_pause_s`, `TERMINAL_ERROR_KINDS`), `docs/design/v070_rebuild/02b_jobs_locking_events.md`.
7. Official docs (cite them in commits):
   - tusd hooks, https://tus.github.io/tusd/advanced-topics/hooks/:
     - `pre-finish` is blocking: it runs "after all upload data has been received but before a response
       is sent", and its `HTTPResponse` (status, headers, body) shapes the answer;
     - `post-finish` "is a non-blocking one and is therefore invoked once tusd already responded to the
       client", "has no ability to customize the response", its errors are only logged, and "hooks are
       usually not retried";
     - "You should use another task management system if you have long-running, volatile
       post-processing steps";
     - the HTTP hook timeout is set by `-hooks-http-timeout`, and the retries by `-hooks-http-retry`
       (compose sets `90s` and `0`).
   - Celery tasks, https://docs.celeryq.dev/en/stable/userguide/tasks.html (`Task.acks_late`): with late
     ack "messages for this task will be acknowledged after the task has been executed"; "Make sure your
     tasks are idempotent"; "Ideally task functions should be idempotent".
   - Celery configuration, https://docs.celeryq.dev/en/stable/userguide/configuration.html:
     `task_acks_late`; `task_reject_on_worker_lost` ("can cause message loops"); `task_retry_on_worker_lost`
     (added in 5.7, set in `src/tasks/runtime/gpu_app.py`).
   - PostgreSQL 18:
     - `SELECT ... FOR UPDATE SKIP LOCKED`, https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE;
     - `INSERT ... ON CONFLICT`, https://www.postgresql.org/docs/18/sql-insert.html#SQL-ON-CONFLICT;
     - savepoints, https://www.postgresql.org/docs/18/sql-savepoint.html.
   - RFC 9110 §15.6.4 (503) and §10.2.3 (`Retry-After`), https://www.rfc-editor.org/rfc/rfc9110.
   - Apple `URLSessionTaskMetrics` / `URLSessionTaskTransactionMetrics`
     (https://developer.apple.com/documentation/foundation/urlsessiontaskmetrics), for the measurement.

## 2. Decisions (what changes and why)

**D1. `pre-finish` keeps the bytes, makes the dedup decision, records a durable accepted-upload row and
answers. All other work moves to a job.** What stays in the hook:

1. the credential re-check (`admit`);
2. `adopt_upload` with the SHA-256 match (the integrity proof);
3. `quota.precheck_project` (as `ingest_uploaded` does today, before the keep);
4. `keep` (a hard link into `originals/` under the content key);
5. one transaction that does all of these:
   - takes the original's hash lock;
   - confirms the kept object is there;
   - makes the dedup decision;
   - inserts the accepted-upload row;
   - inserts or joins the processing job (outbox);
6. the answer: `OP-Image-Id` and `OP-Result`.

The decode, the models, every derived write, a Live clip's stream facts (ExifTool `tracks`) and a
video's registration (which reads ExifTool too) move to the job.

**D2. Post-finish is not used.** It cannot change the answer, its failures are only logged, and it is
not retried (tusd docs). So it cannot be the durable hand-off: a crash after tusd answered but before
the job existed would lose the photo while the phone believes it is safe. The job row and the
accepted-upload row are committed before `pre-finish` returns. `-hooks-enabled-events` stays
`pre-create,pre-finish,post-terminate`.

**D3. The unit of work is one accepted upload. Its idempotency key is content plus project. One job
per library drains them.**

- The **NEW** table `phone_uploads` holds one row per accepted upload, unique on
  `(project_id, content_sha256, role)`. That is the "keyed on content SHA plus project" identity.
- A repeated hook, a phone retry after a lost answer, a second device with the same bytes, a Celery
  redelivery or a worker crash never doubles anything:
  - the row is unique;
  - the job claims rows with `FOR UPDATE SKIP LOCKED` and stamps them with its job id;
  - the ingest dedups by SHA-256 under the imohash and original-hash locks
    (`ingest_index.commit_group`), so a re-run after a crash answers `duplicate` and the row closes.
- The **NEW** job kind `phone_upload_process` has one active job per library
  (`exclusive_group='phone_upload_process'`). It claims up to `MAX_INGEST_CONCURRENCY` rows at a time
  and runs them through the existing ingest pipeline: K stage workers and at most three commit groups.

  *Why not one Celery job per photo?*
  - A 30,000-photo first backup would make 30,000 `jobs` rows, about 90,000 `job.state` events and a
    jobs page full of noise.
  - Each run would build its own `WorkerIngest`: Triton pool, frame-engine pool, profile reads.
  - Parallelism would be the worker's process count instead of the ingest's own K workers.
  - The per-row design keeps the same guarantees and leaves one job with one progress bar per burst
    ("Processing phone uploads: 12 of 28").
  - If the owner prefers one job per photo, only the job wrapper changes: `process_rows` (§6.3) takes a
    list of one.

**D4. The new queue `phone_ingest` gets its own worker service, `phone-ingest-worker`.** The `jobs`
queue (concurrency 4) also carries `reprocess` and `bulk_ingest_run`, which run up to 24 h. A phone
backup behind them would wait hours. The new service copies `jobs-worker`'s environment, secrets,
mounts and hardening. It has no compose profile (like `phone-upload`) and depends on `frame-engine`
being healthy. Its concurrency is `${OP_PHONE_INGEST_CONCURRENCY:-2}`: two libraries drain at once.
Celery is already late-ack (`task_acks_late`, `worker_prefetch_multiplier=1`,
`task_retry_on_worker_lost` in `gpu_app.static_config`). The job runtime's fenced claim refuses a
redelivered message for a job whose lease is alive, and reaper rule a recovers a lost one.

**D5. What the 201 guarantees (the new contract).** A 2xx on the final request means all of this:

- the bytes are durable in the store under their content key;
- their SHA-256 equals `OP-Sha256`;
- the server holds an accepted-upload record under `OP-Image-Id`;
- processing is queued.

From that moment:

- a member naming `OP-Image-Id` in `OP-Of` is admitted (`pre-create` and `pre-finish`);
- verify answers `processing` for it until it is stored;
- then verify answers `kept`, or `not_stored` with a reason.

A 2xx does **not** mean the photo is in the library or analysed. The phone deletes nothing on a 2xx, and
nothing on `processing`; only on `kept` (unchanged).

**D6. The image id is decided in the hook.**

- If a photo already holds these bytes, the answer is `duplicate` with that photo's id, and no row and no
  job are made.
- Otherwise the id is `content_image_id(imohash)`. If a stored photo, or a live accepted original, holds
  that id with other bytes, the id is `content_image_id(sha256)`. This is `resolve_stored_contents` plus
  the new unique index on live originals.
- Rare case: a folder ingest stores another file with the same imohash between the answer and the job,
  so the job stores the photo under the SHA id. The job writes the final id on nothing (the row is
  deleted on success). Verify by the answered id then finds no photo and answers `different`. The phone
  uploads again, and the hook answers `duplicate` with the true id, which `record_uploaded` stores. This
  heals itself at the cost of one re-upload, in a race that needs an imohash collision. It is accepted
  and documented.

**D7. Members (Live clips, edits, recipes) are accepted while their original is processing.** A member
row whose original is not stored yet waits in state `waiting`. In the same transaction that closes the
original, the job sets that original's waiting members to `queued`, and the same drain picks them up on
its next loop. A row lock on the original's `phone_uploads` row orders the member insert against that
close (§6.4). No poll is involved.

**D8. Back-pressure is a bound on the library's live accepted uploads, checked at `pre-create`, before a
byte is sent.** At or above `OP_PHONE_PROCESSING_MAX_PENDING` (**NEW**, default 2,000) the upload is
refused with 503 `processing_backlog` and `Retry-After`.

- 503, not 429: the server's capacity is the limit, not the client's rate (RFC 9110 §15.6.4).
- `pre-finish` does not refuse for backlog. The bytes have arrived, and keeping them is cheap. So the
  bound can be exceeded only by the uploads already in flight, which the phone caps at its session
  concurrency.

**D9. A database that is busy in `pre-finish` is a 503 with `Retry-After`, not a 500.** Today an
exception in the hook makes tusd answer 500 (`-hooks-http-retry=0`). The hook catches the pool timeout
and the operational errors around its one transaction and answers `storage_unavailable` (503,
`Retry-After: 30`). The phone sends the file again; the keep is content-addressed, so nothing doubles.

**D10. Out of scope** (0.8.0 scope is frozen; these are fixes to current work): push notifications to
the phone; a placeholder tile for processing photos on the web timeline (photos appear on the
`library.changed` frame of their commit group); the `counter_watch` actor fix (diag §1b, separate
lane). The store's orphan reconcile (plan 18 §4.2 step 6, R1c) is not written yet. When it is, it must
count live `phone_uploads` rows as references; this plan adds them to `count_rows_naming_original`,
which the erasure already uses.

## 3. The state of one upload

```
                     pre-finish (one tx)
 tus bytes ──► adopt+SHA ──► keep ──► [lock original hash, present?, dedup] ──┬─► duplicate: answer, no row
                                                                               ├─► row queued  + drain job (outbox) ──► 201 accepted
                                                                               └─► member: row queued|waiting      ──► 201 member

 phone_uploads.state:   queued ──claim──► processing ──stored──► (row deleted; photo row is the truth)
                          ▲                    │
                          │ transient (engine down, db busy, tracks busy): due_at = now + pause, no attempt spent
                          └────────────────────┤
                                               └─terminal──► failed (code + sentence; kept for verify and the Phones page)
                        waiting (members only) ──original stored──► queued
                                               ──original failed──► failed upload_original_not_stored
```

There is no `stored` state. On success the row is deleted in the same transaction that releases its
waiting members. From then on the `photos` row (and the `photo_files` and `motion_clips` rows of a
member) answer every question. A later upload of the same bytes is a `duplicate`.

## 4. Contract changes (server wire, phone core, web)

All server wire changes are in `src/schemas/curation/phone.py` and `src/schemas/curation/config_common.py`.
Run `make contracts` and commit `contracts/` with them.

### 4.1 The upload answer (tusd hook headers, not in OpenAPI)

| Case | Status | `OP-Image-Id` | `OP-Result` |
|---|---|---|---|
| New original accepted | 2xx | the decided id (D6) | `accepted` (**NEW**; replaces `ingested`, which is removed) |
| Bytes already a stored photo | 2xx | the holder's id | `duplicate` |
| Same bytes already accepted (row live) | 2xx | the row's id | `accepted` |
| Same bytes, row `failed` with a content refusal (`format_undetected`, `photo_too_large`) | 4xx | none | that refusal (same body as today) |
| Same bytes, row `failed` otherwise (`quota_exceeded`, `processing_failed`) | 2xx | the row's id | `accepted` (row back to `queued`, job joined) |
| Member accepted (original stored, live or waiting) | 2xx | `OP-Of` | `member` |
| Member whose original's row is `failed` | 409 | none | `upload_original_not_stored` (**NEW** code) |
| Member whose original is unknown | 409 | none | `upload_original_unknown` (unchanged) |

The answer vocabulary becomes a tuple in `src/domain/phone_words.py`:
`UPLOAD_RESULTS = ('accepted', 'duplicate', 'member')` (**NEW**). Update the doc comments of
`engine/crates/op_phone_core/src/upload_answer.rs` (`Verdict::Accepted.result`) and `client/tus.rs`.

### 4.2 New refusal codes (`ErrorCode` literal, `phone_words.REFUSAL_WORDS`, `upload_refusal._STATUS`)

| Code | Status | Words (the served sentence) |
|---|---|---|
| `processing_backlog` | 503 + `Retry-After` | "The server is still processing earlier photos. The phone will send this one shortly." |
| `upload_original_not_stored` | 409 | "This part belongs to a photo the server could not store, so it was not kept." |
| `processing_failed` (stored on a row, served in verify and on the Phones page) | n/a | "The server could not process this file. It is safe on the server, which tries it again every day." |

`Retry-After` for `processing_backlog`: `PROCESSING_BACKLOG_RETRY_S = 60` (**NEW**, `upload_refusal.py`).
The existing 503 path adds the header for every 503; make the value come from the code
(`storage_unavailable` stays 30).

### 4.3 Verify (`POST .../phone/backup/verify`)

- `VerifyResult = Literal['kept', 'missing', 'different', 'not_stored', 'processing']`. The **NEW**
  value means the server holds the bytes safely and has not finished them: do not upload again, do not
  delete, ask again later.
- `VerifyOutcome.reason: str | None` (**NEW**, max 500 chars). The served sentence for `not_stored`
  (the stored refusal), and for `processing` while it is held up (an engine that is down, a busy
  database). Otherwise null.
- `VerifyAnswer.recheck_after_s: int | None` (**NEW**, 1–600). Null when no item is `processing`;
  otherwise the time the phone should wait before verifying again: `RECHECK_MOVING_S = 10` while the
  rows are moving, `RECHECK_HELD_S = 60` when any of them carries a transient note.

### 4.4 Presence check (`POST .../phone/backup/check`)

`present` also covers an original whose accepted row is live (`queued` or `processing`). "Present is a
plan, never a proof" holds, and the phone does not re-send bytes the server already holds.

### 4.5 Device row (`PhoneDevice`, served by `GET .../phones` and the device `PUT`)

- `processing: int` (**NEW**, ≥ 0): this device's accepted uploads in `queued`, `waiting` or
  `processing`, counted by the server.
- `processing_note: str | None` (**NEW**): the latest transient sentence among them ("The server's photo
  engine is not running. Your photos are safe and will be processed when it is back."), else null.
- `not_stored: int` (**NEW**, ≥ 0): this device's rows in `failed`.
- `not_stored_note: str | None` (**NEW**): the latest failure sentence.
- `DeviceState` gains `processing` (`phone_words.DEVICE_STATES`, `DEVICE_STATE_WORDS['processing']` =
  "Processing on the server"). Precedence in `devices.as_wire`: `not_seen` > `failing` (phone
  `failed > 0`, `last_error`, or server `not_stored > 0`) > `waiting` > `processing` > `backed_up`.
- `DeviceReport` (what the phone sends) is unchanged. The phone-side meaning of `waiting` narrows (§7.1).

### 4.6 Events

- `library.changed` is already published per commit group (`src/services/library/changes.py`, from
  `ingest_index`); it is unchanged. Photos appear on the web as their group commits.
- `job.state` and `job.progress` of kind `phone_upload_process` are emitted by the job runtime already.
  The Phones page refetches on them (§8). No new event type.

## 5. Database (lane L1)

### 5.1 Table `phone_uploads` (**NEW**, migration `0082_phone_uploads`, or the next free number at merge time; one head)

Model in `src/db/models/phone.py` (class `PhoneUpload`); DDL in **NEW** `src/db/migrations/schema_0082/`
(`tables.py`, `apply.py`, the same shape as `schema_0048`: `ddl.create`, `security.create_policies`,
foreign-key indexes); revision file `src/db/migrations/versions/0082_phone_uploads.py`
(`down_revision = '0081_phone_pass_progress'`).

| Column | Type | Notes |
|---|---|---|
| `upload_key` | `bigint GENERATED ALWAYS AS IDENTITY` PK | never leaves the backend |
| `project_id` | `uuid NOT NULL` | `project_column()` (cascade), forced RLS policy of `schema_0010` |
| `device_key` | `bigint NULL` FK `phone_devices.device_key ON DELETE SET NULL` | the uploader; a forgotten phone's live rows still finish |
| `role` | `text NOT NULL` | check `in_list('role', upload_facts.ROLES)` (`original`, `edited`, `recipe`, `motion`) |
| `content_sha256` | `bytea NOT NULL` | check `octet_length = 32` |
| `imohash` | `text NOT NULL` | 32 hex |
| `size_bytes` | `bigint NOT NULL` | check `> 0` |
| `kept_key` | `text NOT NULL` | `KeptFile.key` (python key) |
| `extension` | `text NOT NULL DEFAULT ''` | `AdoptAnswer.video_extension or ''` |
| `image_id` | `uuid NULL` | the answered id; check `(role = 'original') = (image_id IS NOT NULL)` |
| `of_image_id` | `uuid NULL` | check `(role <> 'original') = (of_image_id IS NOT NULL)` |
| `local_ref` | `text NULL` | `UploadFacts.local_ref` (becomes the photo's identifier, as today) |
| `client_name` | `text NULL` | `UploadFacts.name` (`OP-Name`), ≤ 255 |
| `state` | `text NOT NULL` | check in `('queued','waiting','processing','failed')`; check `state <> 'waiting' OR role <> 'original'` |
| `due_at` | `timestamptz NOT NULL DEFAULT now()` | a transient wait moves it forward |
| `job_id` | `uuid NULL` | the claiming drain; **no FK** (reaper rule f deletes old terminal jobs) |
| `crashes` | `smallint NOT NULL DEFAULT 0` | claims that ended with no outcome; at 3 the row fails `processing_failed` |
| `last_error_code` | `text NULL` | check `state <> 'failed' OR last_error_code IS NOT NULL` |
| `last_error_message` | `text NULL` | ≤ 500 |
| `created_at`, `updated_at` | `timestamptz NOT NULL DEFAULT now()` | |

Indexes, each named for its query (put the query in a migration comment):

| Index | Columns / where | Query |
|---|---|---|
| `uq_phone_uploads_content` | unique `(project_id, content_sha256, role)` | Q1 insert/lookup by content; Q7 verify by SHA (prefix `project_id, content_sha256`); also serves the `project_id` FK |
| `uq_phone_uploads_original_id` | unique `(project_id, image_id) WHERE role = 'original'` | Q2 live original by id (member admission, check, id reservation) |
| `ix_phone_uploads_due` | `(project_id, due_at, upload_key) WHERE state = 'queued'` | Q3 drain claim; tick "has due rows" |
| `ix_phone_uploads_waiting` | `(project_id, of_image_id) WHERE state = 'waiting'` | Q4 release / fail waiting members |
| `ix_phone_uploads_device` | `(project_id, device_key, state, updated_at DESC)` | Q5 device counts and notes for a page of devices; Q6 backlog count |
| `ix_phone_uploads_processing` | `(project_id, job_id) WHERE state = 'processing'` | Q8 reset rows of a dead drain |
| `ix_phone_uploads_device_key` | `fk_index('phone_uploads', 'device_key', partial=True)` | FK `ON DELETE SET NULL` from a device forget |

Also update:

- `src/db/table_use.py` (a `phone_uploads` entry: writers are the upload hooks and the
  `phone_upload_process` job; readers are verify, check, the Phones list and the erasure);
- `tests/db/_schema_head.py`, `tests/db/test_schema_matches_plan.py`;
- `src/db/scope_allowlist.py`, only if the tick needs a system-actor entry (it runs under
  `for_each_project`'s `system_actor`; check what `tests/db` demands).

### 5.2 Repository `src/db/repos/phone_uploads.py` (**NEW**, the only module that writes the table)

All functions take an `AsyncSession` inside the caller's `project_tx` and never commit. Reads go by set
(`= ANY(:…)`), never one query per row.

| Function | SQL shape | Index |
|---|---|---|
| `accept(session, project, row: NewUpload) -> Accepted` | in a savepoint: `INSERT … ON CONFLICT (project_id, content_sha256, role) DO NOTHING RETURNING …`; nothing returned → select the existing row. A `uq_phone_uploads_original_id` violation raises `ImageIdTakenError` (**NEW**) so the caller retries with the SHA id (pattern of `jobs.insert_queued`) | Q1 |
| `by_content(session, project, shas: Sequence[bytes]) -> dict[bytes, list[UploadRow]]` | `WHERE project_id = :p AND content_sha256 = ANY(:shas)` | Q7 |
| `lock_live_original(session, project, image_id) -> UploadRow \| None` | `WHERE project_id = :p AND role = 'original' AND image_id = :id FOR SHARE` | Q2 |
| `live_original_ids(session, project, ids) -> set[uuid]` | `WHERE … role = 'original' AND image_id = ANY(:ids) AND state IN ('queued','processing')` | Q2 |
| `requeue_failed(session, project, upload_key) -> UploadRow` | `failed → queued`, clear the error, `due_at = now()` | PK |
| `reset_dead_claims(session, project, live_job: uuid) -> int` | `UPDATE … SET state = CASE WHEN crashes + 1 >= 3 THEN 'failed' ELSE 'queued' END, crashes = crashes + 1, job_id = NULL, last_error_code = CASE … 'processing_failed' … END WHERE project_id = :p AND state = 'processing' AND job_id IS DISTINCT FROM :live_job` | Q8 |
| `claim_due(session, project, job_id, limit) -> list[UploadRow]` | `UPDATE … SET state = 'processing', job_id = :job, updated_at = now() WHERE upload_key IN (SELECT upload_key … WHERE project_id = :p AND state = 'queued' AND due_at <= now() ORDER BY due_at, upload_key LIMIT :n FOR UPDATE SKIP LOCKED) RETURNING …` | Q3 |
| `finish_stored(session, project, job_id, keys) -> list[uuid]` | `DELETE … WHERE upload_key = ANY(:keys) AND job_id = :job AND state = 'processing' RETURNING image_id` (the image ids of stored originals) | PK |
| `release_members(session, project, original_ids) -> int` | `UPDATE … SET state = 'queued', due_at = now() WHERE project_id = :p AND state = 'waiting' AND of_image_id = ANY(:ids)` | Q4 |
| `fail_members_of(session, project, original_ids, code, message) -> int` | as above, to `failed` | Q4 |
| `defer(session, project, job_id, keys, due_at, code, message)` | `processing → queued`, `due_at`, transient note; fenced on `job_id` | PK |
| `fail(session, project, job_id, rows: Sequence[(key, code, message)])` | `processing → failed`; fenced on `job_id` | PK |
| `has_due(session, project) -> bool` | `SELECT EXISTS (… state = 'queued' AND due_at <= now())`, plus `EXISTS (… state = 'processing')` for the tick | Q3, Q8 |
| `live_count(session, project, cap) -> int` | `SELECT count(*) FROM (SELECT 1 … WHERE project_id = :p AND state IN ('queued','waiting','processing') LIMIT :cap) s` | Q6 (index-only on `ix_phone_uploads_device`) |
| `device_summaries(session, project, device_keys) -> dict[int, DeviceUploads]` | one grouped count by `(device_key, state)` plus one `DISTINCT ON (device_key, failed?) … ORDER BY device_key, updated_at DESC` for the notes, both `device_key = ANY(:keys)` | Q5 |
| `delete_failed_of_device(session, project, device_key) -> int` | `DELETE … WHERE project_id = :p AND device_key = :d AND state = 'failed'` | Q5 |

### 5.3 Erasure counts live uploads as references

`src/db/repos/erasure.py` `_ROWS_NAMING_ORIGINAL` adds a `UNION ALL` branch counting `phone_uploads` rows
in `('queued','waiting','processing')` with `encode(content_sha256, 'hex') = ANY(:hexes)`. Follow the
statement's existing hex comparison and check its plan. The erasure takes
`lock_original_hashes` before it counts (`_remove_originals`), and the hook takes the same lock before
it inserts its row (§6.1). So an original is never removed under a queued upload, and a queued upload
never names a removed original (15a §7, `docs/design/v070_rebuild/15a_storage_schema.md`).

### 5.4 Plan tests (DB tier, pending wave)

**NEW** `tests/db/_phone_uploads_plan.py` and `tests/db/test_phone_uploads_plans.py`. They follow
`tests/db/test_phone_plans.py` and run as `op_app` through `tests/db/_app_plan.py`. There is one
`EXPLAIN` per Q1–Q8, against a table seeded at product size: 2,000 live rows per library, 50,000 rows
over 20 libraries, 500 failed. Each test asserts the named index and no sequential scan. Also add the
updated `_ROWS_NAMING_ORIGINAL` plan.

## 6. Server behaviour

### 6.1 `pre-finish` (lane L2): `src/services/phone/upload_hooks.py` and `upload_finish.py` become the accept step

Rename `upload_finish.py` to **NEW** `upload_accept.py` (`git mv`; the function is `accept_upload`).
Delete everything of the ingest path from it: `_ingest_original`, `_refusal_of_failed`, `_record_clip`,
`_tracks_when_a_slot_is_free`, `_keep_member`. The member and refusal mapping move to the job (L1, §6.3).

`accept_upload(admitted, path) -> UploadOutcome`, in this order:

1. If `facts.of` is set: `pre_member = await member_admission(admitted)` (**NEW** in
   `upload_admission.py`, replacing `original_key`). It returns `stored(photo_key)`, `pending` or a
   refusal (`upload_original_unknown`, `upload_original_not_stored`). Do this before the file moves, as
   today.
2. `adopted = await _adopt(admitted, path)` (unchanged; `digest_mismatch` stays a 422).
3. `await quota.precheck_project(admitted.project_id, adopted.size)`. It raises `AccountRefusalError`
   (413 `quota_exceeded`); map it to `UploadRefusedError('quota_exceeded')`.
4. `kept = keep(project_key, [adopted.landing_key])[0]`. A `PhotoPathUnavailableError` or a
   `PhotoPathError` becomes `storage_unavailable` (as today).
5. One transaction, `async with async_session_factory()() as session, project_tx(session, project_id)`:
   1. `lock_original_hashes(session, project_key, [sha])`.
   2. `originals_present(project_key, [kept.key])`. On `False`: call `keep` once more outside the
      transaction and redo step 5. On a second `False`: `storage_unavailable`. This is the recorder side
      of the erasure protocol, the same as `ingest_index._originals_gone`.
   3. For an original:
      - `resolve_stored_contents([ContentRef(size, imohash, sha256)])`. If it holds the bytes, the
        outcome is `duplicate`: no row, no job.
      - Otherwise `phone_uploads.accept(...)` with `image_id = content_image_id(resolved.key)`, state
        `queued`. On `ImageIdTakenError`, retry once with `content_image_id(sha256)`.
      - An existing row: live means `accepted` with its id. `failed` with `format_undetected` or
        `photo_too_large` means raise that refusal again (4xx). Any other `failed` means
        `requeue_failed` and `accepted`.
   4. For a member:
      - If the original photo exists and one of its files already has this SHA (the
        `backup._file_of` rule over `phone_devices.verify_rows` for that one id), the outcome is
        `member`: no row.
      - Otherwise `lock_live_original` decides the state: photo stored means `queued`; original row
        `queued`/`processing` means `waiting`; original row `failed` means raise
        `upload_original_not_stored`; neither means raise `upload_original_unknown`.
      - Then `accept(...)` with `of_image_id`.
   5. If a row is `queued`: `start_job(session, 'phone_upload_process', project_id, outbox=outbox,
      requested_by='phone')`. Catch the 409 `job_busy` `RequestRejectedError`: a drain is active and the
      row is its work. `start_job` with an outbox runs in a savepoint, so the transaction stays usable.
6. After the commit, `await outbox.send(session, project_id)`. A broker that refuses leaves the job
   `queued` for reaper rule c; the answer is still 201, because the rows are committed.
7. Wrap step 5 so that `sqlalchemy.exc.TimeoutError` (pool wait) and `OperationalError` become
   `UploadRefusedError('storage_unavailable')` (D9).

`pre_finish` in `upload_hooks.py`:

- keeps `FINISH_BUDGET_S = 80` as the outer bound (a 4 GB video's SHA read during adopt is the only long
  step);
- logs `phone_upload_finished` with `role`, `result` and **NEW** `elapsed_ms` (monotonic, from hook
  entry); this is the server half of the measurement (§10);
- sets the headers from `UploadOutcome` (results from `UPLOAD_RESULTS`).

Update the module docstrings of both files. They must no longer say the hook ingests.

### 6.2 `pre-create` (lane L2)

- A member is admitted when `member_admission` answers `stored` or `pending`. Today it is admitted only
  when `original_key` finds a photo.
- Back-pressure: after `admit`, `phone_uploads.live_count(session, project, cap=max_pending)` in its own
  short transaction. At or over `OP_PHONE_PROCESSING_MAX_PENDING`, raise
  `UploadRefusedError('processing_backlog')` (503, `Retry-After: 60`, `reject_upload=True`).
- `max_pending` is read once in `src/config/phone.py` (**NEW** `PROCESSING_MAX_PENDING_VAR =
  'OP_PHONE_PROCESSING_MAX_PENDING'`, `processing_max_pending()`, default 2000, bounds 50–100000). Add
  it to `env.template` (phone block) and to `docs/PHONE.md`. `scripts/docs/check_docs_vs_code.py`
  checks the name.

### 6.3 The job (lane L1)

Files:

- `src/config/queue.py`: `TaskQueues.PHONE_INGEST = 'phone_ingest'`, added to `ALL`.
- `src/config/job_kinds/phone.py`: a second `JobKind`:
  ```python
  JobKind(
      name='phone_upload_process',
      task_name='op.phone.upload_process',
      queue=TaskQueues.PHONE_INGEST,
      project_scope='project',
      soft_limit_s=30 * 60,
      hard_limit_s=35 * 60,
      max_queue_wait_s=6 * 3600,
      exclusive_group='phone_upload_process',
      auto_resume=True,
      pausable=True,
      slice_s=300,
  )
  ```
  `slice_s` yields every 5 min, so two libraries share the worker fairly. `queue_yield` keeps the
  attempt budget (`src/db/repos/jobs.py`).
- `src/config/task_routes/phone.py`: `'op.phone.upload_process': TaskQueues.PHONE_INGEST`. The task
  decorator never sets `queue=`: `register_job` reads the route table.
- `src/tasks/phone.py`: `register_job('phone_upload_process', upload_process.run_job,
  client_factories={upload_process.INGEST_CLIENT: _ingest})`, where `_ingest` returns
  `jobs_a_support.worker_ingest()` (as in `src/tasks/library_send.py`).
- **NEW** `src/services/phone/upload_process.py`: the handler and `process_rows`.
- **NEW** `src/domain/phone_processing.py`: pure rules. They map an `IngestResult.error_kind` to
  `transient(pause_s)` or `terminal(code, sentence)`, and hold the sentences of the transient notes and
  of `processing_failed` and `upload_original_not_stored`. It reuses `source_queue.RETRY_PAUSE_S` and
  `retry_pause_s` (move them into this domain module if the import would cross the layering;
  `scripts/codegen/check_layering.py` decides). `TERMINAL_ERROR_KINDS` is reused the same way.

Handler `run_job(ctx)`:

```
async with bound_project(ctx):                                  # jobs_a_support.bound_project
    reset_dead_claims(project, ctx.job_id)                       # own short tx
    service = await (await ctx.client(INGEST_CLIENT)).service()  # once per run
    done = 0
    while True:
        if ctx.cancelled() or ctx.lost(): return result
        if ctx.slice_due() and has_due(): return Yield()
        rows = claim_due(project, ctx.job_id, MAX_INGEST_CONCURRENCY)   # own short tx
        if not rows: return {'processed': done, ...}
        await ctx.progress(done, done + len(rows) + queued_estimate, 'processing')
        outcomes = await process_rows(rows, service)             # no session open
        close_batch(outcomes)                                    # one tx, below
        done += len(rows)
```

`process_rows(rows, service)` runs with no database session open across the front or the engine.

- **Originals that are photos** (`extension == ''`), all in one call. Build `UploadedRequest(project_key,
  source='phone', photos=[UploadedPhoto(index, key=row.kept_key, identifier=row.local_ref, extension='',
  size, imohash, sha256)])` and `KeptFile(row.kept_key, row.size_bytes, created=False)` per row, then
  call **NEW** `ingest_kept_files(request, kept, registry=get_class_registry(),
  client_metadata_of=[{CLIENT_NAME_KEY: name} or None], service_factory=lambda: service)`. Wrap it in
  `retry_while_models_load(work, ctx)`, so a model that is loading waits with progress and does not
  fail.
- **Originals that are videos** (`extension != ''`): the same call (`ingest_kept_files` registers them
  through `register_landed_videos`).
- **Motion members**: per row, the front's `tracks` read with a bounded busy-wait. Move
  `_tracks_when_a_slot_is_free` here from `upload_finish.py` (tenacity `stop_after_delay`,
  `wait_exponential_jitter`; keep `TRACKS_WAIT_S`, `TRACKS_RETRY_BASE_S`, `TRACKS_RETRY_MAX_S`). Then
  `record_motion_members` in a short `project_tx`. Busy past the bound is transient. A `failed` read is
  terminal `format_undetected` with `phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS`.
- **`edited` and `recipe` members**: `record_photo_files` in a short `project_tx`.
- A member whose original photo is gone (erased meanwhile) is terminal `upload_original_unknown`.

`ingest_kept_files` (**NEW**, lane L1, `src/services/curation/uploaded_ingest.py`) is the part of
`ingest_uploaded` that runs after `_keep`: building files, paths and identifiers, the video split,
`_ingest_kept`, `register_landed_videos`, `_merge`. `ingest_uploaded` becomes `_recipes_for` plus the
`quota.precheck_project`, then `_keep`, then `ingest_kept_files`, with no behaviour change for its
callers (`src/routers/internal/ingest.py`, `src/services/sharing/uploads.py`,
`src/services/sharing/copy.py`, `src/services/library/video/send_stills.py`). This is a refactor
commit with its own tests: the existing `tests/curation` uploaded-ingest tests must stay green
unchanged.

The outcome per row, from `IngestResult`:

| `IngestResult` | Row |
|---|---|
| `success`, `duplicate` | stored: delete the row; its image id goes to member release |
| `failed`, kind in `TRANSIENT_ERROR_KINDS` (`engine_unavailable`, `database_busy`, `busy`, `incomplete_write`, `changed_meanwhile`) | `defer(due_at = now + retry_pause_s(kind))`, note = the transient sentence; no attempt spent |
| `failed`, `too_large` | `failed`, `photo_too_large`, `phone_words.photo_too_large_words(frame_engine.max_message_mib())` |
| `failed`, `quota_exceeded` | `failed`, `quota_exceeded`, `REFUSAL_WORDS['quota_exceeded']` |
| `failed`, `keep_failed` (`ERROR_KIND_KEEP_FAILED`; not expected, the file is kept) | transient (`busy` pause) |
| `failed`, any other kind (`decode_failed`, `unsupported_type`, `undecodable_picture`, `detector_infer`, `bulk_index`, …) | `failed`, `format_undetected`, `UPLOAD_UNREADABLE_WORDS` or `…_VIDEO_WORDS` |
| `ingest_kept_files` raises `EngineUnavailableError` after the model wait | all rows of the call `defer` (engine note) |
| an unexpected exception | not caught: the job fails, the next drain's `reset_dead_claims` counts a crash, and 3 crashes give `processing_failed`. A row that was in a crash is claimed alone, so its neighbours are stored; the drain tick queues a `processing_failed` row again once a day, for one claim |

`close_batch(outcomes)`: one `project_tx`, all fenced on `job_id = ctx.job_id`, in this order:

1. `ids = finish_stored(stored_keys)`;
2. `release_members(ids)`;
3. `fail_members_of(failed_original_ids, 'upload_original_not_stored', …)`;
4. `defer(...)`;
5. `fail(...)`.

The order is fixed, so that two drains (never at once, but a zombie) cannot deadlock. A drain whose
lease was lost matches no row (its `job_id` was replaced) and writes nothing.

The drain ends when `claim_due` returns nothing. Rows deferred into the future are picked up by the
tick (§6.5) when they come due. The drain does not sleep for them.

### 6.4 Members and the original's close: why no member is stranded

- The member transaction in the hook takes `FOR SHARE` on the original's row (`lock_live_original`).
- The close transaction deletes or updates that row, which takes `FOR UPDATE`, and then runs
  `release_members`.
- If the hook locks first, the close waits for the hook's commit. Its next statement then sees the
  `waiting` member (READ COMMITTED: each statement sees rows committed before it starts), and releases
  it.
- If the close goes first, the hook waits. When it resumes, the original's row is gone (stored) or
  `failed`. The hook then reads `photo_keys_by_image_id` (stored means a `queued` member and a job
  start) or raises `upload_original_not_stored`.
- Check this with the DB-tier race test in §9.3.

### 6.5 The tick: recovery, not the main path (lane L1)

**NEW** `src/services/periodic/phone_upload_drain.py`, task `op.periodic.phone_upload_drain`, every
60 s.

- Files: `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`, `src/config/task_routes/periodic.py`
  (queue `periodic`), and **NEW** advisory lock class `PHONE_UPLOAD_DRAIN` in
  `src/config/advisory_locks.py` (next free number; check with `rg`).
- Per library under `for_each_project`: if `has_due` (due `queued` rows, or `processing` rows) and no
  active drain, call `start_job('phone_upload_process')`. A `job_busy` answer is fine.
- It covers:
  - the narrow window where a drain finds no rows and ends just as the hook's start gets `job_busy`;
  - deferred rows coming due;
  - a drain that failed or ran out of queue wait (reaper rule d);
  - rows left `processing` by a dead worker.
- The main path stays the signal from the hook. Every wait is bounded: the worst case is about 60 s
  after the rare race.
- It also deletes `failed` rows whose `device_key IS NULL` and that are older than 30 days.
  `devices.forget_device` deletes a forgotten device's failed rows at once (`delete_failed_of_device`,
  lane L2).

### 6.6 Verify, check and the device row (lane L2)

- `backup.verify`:
  1. after the existing photo pass, collect items that ended `missing`, plus `different` where the
     photo exists but the SHA is neither the original's nor a clip's;
  2. one `phone_uploads.by_content(shas)` read: a live row gives `processing` (reason = its transient
     note, if any); a `failed` row gives `not_stored` (reason = its message); no row leaves the result
     as it was;
  3. set `recheck_after_s`.
  This is one extra set read and no N+1.
- `backup.check`: `held | live_original_ids(asked)` gives `present`.
- `devices.as_wire(row, now, uploads: DeviceUploads)` fills the four new fields and the state
  precedence. `list_devices` and `report_device` read `device_summaries` for the page's or the one
  device's key in the same `project_tx` (one grouped read per page).
- `devices.forget_device` calls `delete_failed_of_device` in its delete transaction.

### 6.7 Ordering with the frame engine's three commit groups

- One drain batch is one `ingest_kept_files` call. Its photos go through the pipeline described in
  `frame-engine-and-ingest.mdx`: K stage workers, one committer, at most three commit groups, each group
  one transaction of the bound project, each photo whole or not at all.
- The `phone_uploads` close for the batch is a **separate** transaction after the ingest returns. It is
  never inside a commit group, so the ingest keeps its own failure table and retry by photo.
- A crash after group 1 commits and before the close: those rows are still `processing`. The next drain
  resets them (one crash counted) and runs them again. `commit_group` finds the SHA held, the result is
  `duplicate`, and the row is deleted. Exactly-once in effect.
- `library.changed` is published inside each commit group (lane `v8-e2e-backend`), so the web shows
  photos group by group.
- Verify reads `photos` first, so the phone sees `kept` as soon as the photo's group commits, before the
  close.
- The device row's `processing` count lags by at most one batch (seconds). This is accepted and
  documented in the code.
- Members are released at the close, after their original's group commit. So `record_photo_files` always
  finds the original's `photo_key` and takes `lock_original_hashes` as it does today.

## 7. Phone (lanes L4 core, L6 shell)

### 7.1 Core, `engine/crates/op_phone_core` and `engine/crates/op_phone_ffi` (lane L4)

1. `wire.rs`: `VerifyResult::Processing`; `VerifyOutcome.reason: Option<String>`;
   `VerifyAnswer.recheck_after_s: Option<u32>`; `PhoneDevice` gains `processing`, `processing_note`,
   `not_stored`, `not_stored_note`, and the `processing` state where the phone names the closed state
   list. The `wire_contract.rs` test compares them with `contracts/openapi/curation.json`. It is red in
   the lane until L2's contracts merge: **pending wave**.
2. `planner.rs` `apply_verify`:
   - `Processing` keeps the resource's state (`uploaded` or `present`), records `reason` when given, and
     is neither requeued nor offered for deletion;
   - `NotStored` records the served `reason`, not the fixed sentence.
3. `backup.rs` `verify`: `VerifySummary` gains `processing` and `recheck_after_s` (the largest asked).
   Export them through `op_phone_ffi`.
4. `store/counts.rs`: `BackupCounts` gains `on_server` (`state IN ('uploaded','present') AND
   local_deleted_ms IS NULL`); `waiting` excludes them. The device report's `waiting` therefore means
   "not on the server yet", and the server's `processing` says the rest.
5. `store/uploads.rs` `DUE_SQL` (diag §2a; skip if a lane already merged it, check with
   `rg "o.state IN" engine/crates/op_phone_core/src/store/uploads.rs`): list a member only when its
   original is on the server. Replace `o.image_id IS NOT NULL` with `o.state IN
   ('uploaded','verified','present')`, and fix the doc comment. With D5 the original's 201 now comes
   within about a second, so the clip follows almost at once.
6. `backup.rs` `upload_answered`: a 409 `upload_original_unknown` for a member is "wait for the
   original" (re-plan the member after the original's answer), not a counted failure. A 503 refusal
   (`processing_backlog`, `storage_unavailable`) schedules the next attempt at `Retry-After`, capped by
   the existing back-off ladder (`uploads.rs:9-19`). Read the header in `upload_answer::parse`, which
   today passes `retry_after: None`.
7. `backup.rs` `describe` / `original_image_id`: send an import item only when its original is
   `verified` or `present`. Otherwise count it `skipped` and leave it for the next pass. A photo still
   processing would be refused `NOT_IN_LIBRARY` (`src/domain/import_words.py`). Check that the shell's
   `DescribeQueue.swift` keeps skipped items; if not, that is lane L6's fix.
8. Docs: the comments of `upload_answer.rs`/`tus.rs` (`accepted`, no `ingested`); the test fakes in
   `tests/net/upload_answer.rs` and `tests/net/tus.rs` use `accepted`.

Checks in the lane:

- `cargo fmt`, `cargo clippy -D warnings`, and `cargo test -p op_phone_core -p op_phone_ffi`, with the
  `wire_contract` test pending wave;
- the pre-commit hooks on touched files.

Red-first tests:

- `apply_verify` with `processing` leaves an `uploaded` resource `uploaded` and out of `due()`;
- counts split `on_server` from `waiting`;
- `due()` lists a motion member only after `record_uploaded(original)` (diag §2a test);
- a 503 with `Retry-After: 60` sets `next_attempt_at = now + 60`;
- `describe` skips an `uploaded`, unverified original.

### 7.2 Shell, `phone/ios/Cropwright` (lane L6, after L4 merged)

1. **Commit 1, the measurement, independent of the server change.** `Backup/UploadSession.swift`
   implements `urlSession(_:task:didFinishCollecting:)`. For the final request it logs, through
   `os.Logger` (category `upload`, no file names), `serverWaitMs = responseStartDate − requestEndDate`
   of the last `URLSessionTaskTransactionMetrics`. This build measures the "before".
2. `Backup/BackupController.swift`:
   - after `UploadSession` reports that its last task finished (and on `urlSessionDidFinishEvents` in the
     background), run a verify-only step (`parts.backup.verify`) and then `refreshStatus()` (debounced;
     this also closes diag §2d's "status only at pass end");
   - while `summary.processing > 0` and the app is active, schedule one more verify-only step after
     `recheck_after_s`. It is one `Task` that is cancelled on pause, on going to the background and on a
     new pass, and it stops after 30 min or when `processing == 0`;
   - in the background, set the refresh task's `earliestBeginDate` to `recheck_after_s`
     (`Backup/BackgroundTasks.swift`).
3. `Status/StatusScreen.swift` and `Backup/BackupWords.swift`:
   - a row "N on the server, processing", from `counts.onServer`;
   - a reason row from the verify reasons (the latest held-up note);
   - `Backup/BackupReason.swift` "Waiting for iOS" only when `waiting > 0` (now without `on_server`);
   - `Text(date, style: .relative)` (diag §2d).
4. Fakes and tests: `CropwrightTests/…` use `OP-Result: accepted`. Unit tests:
   - a verify answer with `processing` keeps the status at "processing", not "waiting";
   - a scheduled recheck is cancelled on pause.
   Add a UI test in stub mode: an accepted upload shows "processing", then "backed up" after a stub
   `kept`.
5. Android (`phone/android`): only where it shows counts (`ui/root/AppModel.kt`), add `onServer`, so
   the core change does not hide it. Keep it to that.

Checks:

- iOS: the project's `xcodebuild test` scheme (see `docs/phone_device_testing.md`) on the simulator,
  plus SwiftLint/SwiftFormat if configured;
- Android: `./gradlew testDebugUnitTest` for the touched module;
- hooks on touched files.

## 8. Web (lane L5, after L2 merged)

1. `frontend/src/lib/components/library/phones/PhoneRow.svelte`: rows "Processing on the server: N"
   (with `processing_note` as help text when present) and "Not stored: N" (with `not_stored_note`).
   Add the state badge `processing` (`info` tone) to the existing map. Use the generated types from
   `contracts/ts` (never hand-written).
2. `frontend/src/lib/components/library/phones/PhoneList.svelte`:
   - subscribe through `subscribeCurationEvents` (`$lib/sse`). On `library.changed`, and on
     `job.state`/`job.progress` with `kind === 'phone_upload_process'`, refetch `getPhoneDevices`,
     debounced 1 s;
   - also refetch when `document.visibilityState` becomes visible;
   - close the subscription on unmount.
   Add `library.changed` and `job.state` to `knownEventTypes()` in `frontend/src/lib/sse.ts` if they are
   not there yet (check first: the library live-update lane may have added `library.changed`).
3. Tests (vitest, `phones.test.ts`):
   - a mocked `library.changed` frame makes the list read devices again;
   - a row with `processing: 3` renders the line and the badge;
   - an unrelated `job.state` kind does not refetch.
4. Checks: `npm run check`, `npm run build`, `npx vitest run` on the touched tests, Prettier.
   **Open the Phones page in a browser** (`DISPLAY=:11`, desktop and 430 px). Take full-page
   screenshots and look at them, against a stack where an upload is processing.

## 9. Tests (red first)

Every new test is seen failing before the code that makes it pass. The lane notes the failing run
(test id and the assertion) in its commit message.

### 9.1 Unit (offline, no DB; in the lanes)

L2, `tests/phone/test_upload_accept_offline.py` (**NEW**). It replaces the ingest cases of
`tests/phone/test_upload_finish_offline.py`, which is deleted with `upload_finish.py`. Extend the fakes
in `tests/phone/_upload_world.py`.

- `test_pre_finish_answers_before_any_engine_work`: the fake ingest sleeps 10 s and records calls. The
  hook answers in < 1 s, the ingest was never called, and one job start reached the outbox fake. (The
  diag §3 test, made stronger: the hook must not call the ingest at all.)
- A new original answers `accepted` with `content_image_id(imohash)`. When the imohash id is taken by
  other bytes, it answers with the SHA id.
- Bytes already stored answer `duplicate` with the holder's id: no row, no job.
- A repeat of a live row answers the same id: no second row, and the job start gets `job_busy`, which
  is fine.
- A repeat of a row failed `format_undetected` answers that 422 again. A repeat of a row failed
  `processing_failed` is requeued and answered `accepted`.
- A member with a stored original answers `member` with a `queued` row. With a live original, `member`
  with a `waiting` row. With a failed original, 409 `upload_original_not_stored`.
- A pool timeout in the accept transaction answers 503 `storage_unavailable` with `Retry-After`, not an
  exception.
- `quota.precheck_project` refusing answers 413 `quota_exceeded` before the keep.
- An original missing after the lock is kept again once, then refused `storage_unavailable`.
- `pre-create`:
  - a member of a live original is admitted;
  - a member of an unknown original is refused 409;
  - at the backlog cap: 503 `processing_backlog`, `Retry-After: 60`, `RejectUpload`.
- Keep `test_the_finish_budget_is_inside_the_hook_timeout_of_the_compose_service` and
  `test_no_database_session_is_open_across_the_front_or_the_engine`, adapted.
- Move the busy-wait cases of `tests/phone/test_upload_tracks_wait.py` into L1's process tests. L2
  deletes the old file together with the functions.

L2:

- `tests/phone/test_verify_offline.py` (**NEW**, or extend the existing offline verify tests):
  - `processing` for a live row;
  - `not_stored` with its reason for a failed row;
  - `recheck_after_s` is 10 when moving and 60 when held up, and null when nothing is processing;
  - a member clip while its row is live answers `processing`, not `different`.
- Device wire: the state precedence with `processing` and `not_stored`.

L1, `tests/phone/test_upload_process_offline.py` (**NEW**), with fakes for the repo, the ingest and the
front:

- success and duplicate delete the row and release waiting members in the same close;
- `engine_unavailable` defers by 30 s with no crash counted; `database_busy` by 10 s;
- `decode_failed` gives `format_undetected` with the photo words, a video gives the video words, and
  `too_large` gives `photo_too_large` with the cap in the words;
- a motion member with a busy `tracks` past `TRACKS_WAIT_S` is deferred; a failed `tracks` read is a
  terminal failure;
- the members of a failed original fail `upload_original_not_stored`;
- a lost lease (`ctx.lost()`) writes nothing;
- `slice_due` with rows left returns `Yield`;
- the batch is bounded by `MAX_INGEST_CONCURRENCY`;
- no session is open while the fake engine runs.

L1, `tests/curation/test_ingest_kept_files.py` (**NEW**): `ingest_uploaded` equals keep plus
`ingest_kept_files` on the existing fixtures (the split changes no result).

L1: `tests/periodic/test_beat_schedule.py` names the new tick; the queue tests
(`tests/library/test_queues.py`, `tests/test_worker_metrics.py`) know `phone_ingest`.

### 9.2 Contract and gates (in the lanes)

- `make contracts-check` (L2).
- `tests/curation/test_wire_contract.py` (L2).
- Rust `wire_contract` (L4, pending wave until L2 merges).
- The job-kind and task-route tests that check every kind has a route and no decorator sets `queue=`
  (they run in the offline suite).
- `scripts/codegen/check_file_locks.py` (no file lock).
- `rg -n "revoke\(" src` finds nothing new.
- Compose tests (L1): `tests/compose/test_new_service_hardening.py`,
  `tests/compose/test_worker_healthchecks.py`, `tests/compose/test_store_volume.py`,
  `tests/compose/test_app_member_env.py`, `tests/compose/test_db_secret_mounts.py`,
  `tests/compose/test_mounts_and_env_wiring.py`, `tests/compose/test_control_plane_services.py` and the
  store-write-policy test (`writes_store=False` for the kind).

### 9.3 DB tier (pending wave; written by L1 and L2, run only by the coordinator)

- `tests/db/test_phone_uploads_plans.py`: Q1–Q8 and `_ROWS_NAMING_ORIGINAL`, as `op_app`.
- `tests/db/test_migrations.py`: one head, 0082 up and down.
- **NEW** `tests/phone/test_upload_accept_db.py`:
  - two concurrent accepts of the same SHA (two sessions) make one row and one active job;
  - the member insert races the original's close in both orders, and each time the member ends
    `queued` exactly once (two connections, an explicit lock order);
  - an erasure of an original while a `phone_uploads` row names its SHA does not call `forget_originals`
    for it.
- **NEW** `tests/phone/test_upload_process_db.py`:
  - a drain against real Postgres with a fake engine: rows claimed with `SKIP LOCKED`, closed, members
    released;
  - `reset_dead_claims` counts crashes, and the third gives `processing_failed`;
  - the tick starts a drain for a stranded `queued` row and none when a drain is active.
- `tests/phone/test_verify.py` and `tests/phone/test_devices.py` (existing DB files): add `processing`,
  `not_stored` and the device summaries.
- Adapt `tests/phone/test_upload_hooks.py` (DB): a finished member is recorded by the drain, not the hook.

### 9.4 Live (wave, coordinator)

1. Scripted phone (public COCO set, `scripts/bench/phone_eval.py --row upload`), lane L7:
   - `scripts/bench/_phone_rows_upload.py` waits for verify `kept` per file. The bound is
     `recheck_after_s` paced and at most 10 min. Then its "stored equals source" checks run as before;
   - **NEW** bars in `ROW_BARS['upload']`: `upload_answer_p95_seconds` ≤ 1.0 for files ≤ 20 MB, and
     `upload_processing_left_after_wait` = 0;
   - the fakes in `tests/scripts/_phone_fakes_upload.py` and `tests/scripts/test_phone_eval_upload.py`
     follow.
2. The owner's iPhone (needs the owner): the same album of 15 stills and 13 Live clips on the same
   install type. Pass when all of these hold:
   - every still's and clip's server wait is < 1 s (p95), and none is above 2 s;
   - all 15 photos and 13 clips are stored;
   - no `upload_original_unknown`;
   - no clip is uploaded twice: the api log shows 13 `role=motion result=member` total;
   - the Phones page shows `processing` falling to 0 without a reload;
   - the phone shows "on the server, processing" and then "backed up", with no "Waiting for iOS" while
     nothing waits;
   - `phone_devices`: `waiting 0`, `processing 0`.

## 10. Measurement: phone-perceived time per photo, before and after, on the same 28 files

| What | Before | After |
|---|---|---|
| Phone-perceived wait after the last byte (`serverWaitMs`, shell log from L6 commit 1) | a build with L6 commit 1 against the server as it is now | the same build plus L4/L6 against the merged server |
| Hook time (`phone_upload_finished elapsed_ms`) | 12 Dec api log: 8–12 s per still (diag §2 timeline; no field yet) | the new field |
| Time to all 28 stored (first `pre-create` to the last `library.changed`) | 20:28:54 → 20:29:07 for the 15 stills; clips only at 20:34–20:42 (diag) | from the logs |
| Uploads repeated | 13 × 409 + 4 × 503 + 9 + 4 clip re-uploads (diag) | must be 0 |

Write the numbers into the wave's result note (`.claude/work/`), and the product numbers into
`docs/benchmarks/` only if public data was used. The owner's photos and file names stay private.
Record host load (`uptime`) with every run.

## 11. Lanes

Each lane is one Sonnet agent in its own worktree, `<repo>/.claude/worktrees/<lane>`, on branch
`lane/<lane>`. It shares the main checkout's `.venv` and `node_modules` and runs light checks only (unit,
contract, hooks on touched files). No DB, compose, live or GPU runs. One commit per concern, hooks on.
Every brief carries the corner-cut checklist. The brief also tells the lane to read the official docs
of the packages it touches and cite them in commits: tusd hooks, Celery tasks and configuration,
PostgreSQL locking and `ON CONFLICT`, tenacity, Apple `URLSession` metrics, Svelte 5 runes and `$lib/sse`.

| Lane | Model / effort | Starts | Files (disjoint) |
|---|---|---|---|
| **L1 `phone-async-store`** (DB, job, worker) | sonnet / high | now | `src/db/models/phone.py` (add `PhoneUpload`), `src/db/migrations/schema_0082/*` (new), `src/db/migrations/versions/0082_phone_uploads.py` (new), `src/db/repos/phone_uploads.py` (new), `src/db/repos/erasure.py` (`_ROWS_NAMING_ORIGINAL`), `src/db/table_use.py`, `src/domain/phone_processing.py` (new), `src/services/curation/uploaded_ingest.py` (split), `src/services/phone/upload_process.py` (new), `src/services/periodic/phone_upload_drain.py` (new), `src/config/queue.py`, `src/config/job_kinds/phone.py`, `src/config/task_routes/phone.py`, `src/config/task_routes/periodic.py`, `src/config/advisory_locks.py`, `src/tasks/phone.py`, `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`, `docker-compose.yml` (service `phone-ingest-worker`), `docker-compose.dev.yml`, `docker-compose.home.yml` if it lists workers, `docker/test/compose*.yml` (the harness gets the worker), `env.template` (`OP_PHONE_INGEST_CONCURRENCY`), `CLAUDE.md` (services table row), `docs/ARCHITECTURE.md` (the worker), the tests named in §5.4, §9.1 (L1 rows), §9.2 compose, §9.3 process DB tests |
| **L2 `phone-async-hooks`** (accept, wire, verify, devices) | sonnet / high | after L1 commit 1 (schema and repo, reviewed by the coordinator); branch from that commit | `src/services/phone/upload_hooks.py`, `upload_finish.py` → `upload_accept.py` (`git mv`), `upload_admission.py`, `upload_refusal.py`, `backup.py`, `devices.py`, `src/config/phone.py` (`OP_PHONE_PROCESSING_MAX_PENDING`), `src/schemas/curation/phone.py`, `src/schemas/curation/config_common.py` (`ErrorCode`), `src/domain/phone_words.py`, `contracts/**` (generated), `env.template` (phone block only, after L1's line: the coordinator resolves the one-line overlap), `docs/PHONE.md`, `docs-site/docs/developer-guide/phone-dev.mdx` (the Upload row: "accepted, then processed by `phone_upload_process`"), `docs-site/docs/architecture/frame-engine-and-ingest.mdx` ("The ingest flow": the phone's hook keeps and queues; a job ingests), `docs-site/docs/guides/phone-app.mdx` (user words: uploaded, processing on the server, backed up, not stored), `CHANGELOG.md`, the tests named in §9.1 (L2 rows), §9.3 accept/verify/devices DB tests |
| **L4 `phone-async-core`** (Rust core and FFI) | sonnet / high | now (from §4 of this plan) | `engine/crates/op_phone_core/src/{wire.rs,planner.rs,backup.rs,upload_answer.rs,client/tus.rs,store/counts.rs,store/uploads.rs}`, `engine/crates/op_phone_ffi/src/**` (the exported summary and counts), their tests under `engine/crates/op_phone_core/tests/**` |
| **L5 `phone-async-web`** | sonnet / medium | after L2 merged (generated types) | `frontend/src/lib/components/library/phones/{PhoneRow.svelte,PhoneList.svelte,phones.test.ts}`, `frontend/src/lib/sse.ts` (only `knownEventTypes`), `frontend/src/lib/api_libraryPhones.ts` if it re-exports types |
| **L6 `phone-async-shell`** | sonnet / medium | commit 1 now (metrics); the rest after L4 merged | `phone/ios/Cropwright/Backup/{UploadSession.swift,BackupController.swift,BackgroundTasks.swift,BackupReason.swift,BackupWords.swift,DescribeQueue.swift}`, `phone/ios/Cropwright/Status/StatusScreen.swift`, `phone/ios/CropwrightTests/**` (touched fakes and new tests), `phone/android/app/src/main/java/.../ui/root/AppModel.kt` and its test |
| **L7 `phone-async-kit`** | sonnet / medium | after L2 merged | `scripts/bench/_phone_rows_upload.py`, `scripts/bench/phone_eval.py` (`ROW_BARS['upload']`), `tests/scripts/_phone_fakes_upload.py`, `tests/scripts/test_phone_eval_upload.py` |

Commit sequence inside L1:

1. table, model, migration, repo, plan tests (the interface L2 branches from);
2. erasure counts uploads;
3. the `uploaded_ingest` split;
4. queue, kind, route, task, worker service;
5. drain service and its tests;
6. tick.

Inside L2:

1. words, codes, schemas, contracts;
2. admission and the `pre-create` bound;
3. accept and `pre-finish`;
4. verify, check and devices;
5. docs and changelog.

Inside L4:

1. wire and contract;
2. verify and counts;
3. `DUE_SQL` and members;
4. `Retry-After`;
5. describe gating.

**Wave.** The coordinator merges L1, L2 and L4 together, `--no-ff`, so the contract tests meet. L5, L6
(rest) and L7 merge in the same wave if ready, otherwise in the next. Then one sweep on the
integration branch:

- the offline suite;
- `make test-db`;
- the Rust workspace tests;
- `npm run check`, `npm run build`, vitest;
- `--all-files` pre-commit and pre-push;
- one live harness run with the scripted phone (§9.4.1).

Then the owner's phone check (§9.4.2). A red goes back to the one lane that owns the file.

## 12. Standing rules: which apply and how each is checked

| Rule | How it is met | Check |
|---|---|---|
| API: thin handlers | The route `/internal/phone/v1/upload_hooks` stays parse-and-call; the logic is in `services/phone`. | Review; `tests/phone/test_upload_hooks_route.py`; `check_layering.py` |
| API: handlers never block; long work to a job queue | `pre-finish` does bounded I/O only; the ingest is the `phone_upload_process` job. | `test_pre_finish_answers_before_any_engine_work` (10 s fake engine); `elapsed_ms` in the live run |
| API: timeouts everywhere | `FINISH_BUDGET_S` under tusd's 90 s; the front client's timeouts (`LAND_READ_TIMEOUT_SECONDS` for adopt); the tracks wait `TRACKS_WAIT_S`; the job's soft and hard limits; `max_queue_wait_s`; the model wait budget | The existing budget test; the kind table's `__post_init__` checks |
| API: bounded queues answer 429/503 with `Retry-After` | Pending bound at `pre-create` (503 `processing_backlog`, `Retry-After: 60`); batch bound `MAX_INGEST_CONCURRENCY`; worker concurrency; one active drain per library | The offline backlog test; Q6 plan test |
| API: contract generated, frontend types from it | `make contracts`; `contracts/ts` used by the web lane; the Rust `wire_contract` test | `make contracts-check` hook; `wire_contract` |
| API: no shims | `ingested` is removed; `upload_finish.py` is renamed, not kept; the old member path is deleted. | Review; `scripts/codegen` unused-code ratchet |
| DB: integer keys inside, public ids outside | `upload_key` bigint identity; only `image_id` / `of_image_id` on the wire and in logs | Review; `test_schema_matches_plan` |
| DB: SQL only in the repo layer | `src/db/repos/phone_uploads.py` is the only writer (plus `_ROWS_NAMING_ORIGINAL` in the erasure repo). | `check_layering.py`; a single-writer test like `tests/test_jobs_single_entry.py` (**NEW** `tests/phone/test_phone_uploads_single_writer.py`, rg-based) |
| DB: no query per row | verify, check and the device page read by set (`ANY`) | Unit tests count repo calls (one per request) |
| DB: index and plan test per query | §5.1, §5.4 | `tests/db/test_phone_uploads_plans.py` (wave) |
| DB: no session across network calls | Every front and engine call outside a session. One documented exception: the `originals_present` check under `lock_original_hashes`, the existing protocol of `ingest_index._originals_gone` (15a §7). | `test_no_database_session_is_open_across_the_front_or_the_engine` and the drain's equivalent |
| DB: correctness from constraints, row locks, idempotency keys, leases | Unique content key; `FOR SHARE` / `FOR UPDATE` ordering for members; `SKIP LOCKED` claims fenced by `job_id`; the jobs table's exclusive group and fencing token | DB-tier race tests (§9.3) |
| DB: one revision, explicit down, RLS, one head | `0082_phone_uploads` with `security.create_policies` | `tests/db/test_migrations.py` |
| Jobs: no file locks, never `revoke`, no `queue=` on a decorator, no I/O in `worker_process_init`, project queries in `project_tx` | `register_job` + `task_routes`; cancel and pause are DB writes; `bound_project(ctx)` | `check_file_locks.py`; the task-route tests; `rg "revoke\("` |
| Frame-engine rules | Decode once (the engine only); no API decode; each photo whole or not at all; transient kinds wait without an attempt | §6.3 outcome table tests; the existing ingest tests stay green |
| Fail closed | An unbound project, a missing original after the lock, a lost lease and an unknown member are refusals or no-writes, never guesses. | Offline tests above |
| Docker | `phone-ingest-worker`: no-new-privileges, `cap_drop: ALL`, healthcheck `celery_pool_healthcheck.py phone_ingest`, memory limit (`${OP_PHONE_INGEST_MEM_LIMIT:-8g}`, reservation 512m; measure in the wave) | `tests/compose/test_new_service_hardening.py`, `test_worker_healthchecks.py` |
| Python / Rust / Svelte gates | ruff, mypy, bandit, ratchets; cargo fmt/clippy/test/deny; svelte-check, build, vitest, Prettier | Hooks on touched files in lanes; `--all-files` in the wave |
| Docs vs code | Every `OP_*` variable, route and link named in docs exists | `scripts/docs/check_docs_vs_code.py` |

## 13. Risks and points for the owner

1. **One job per library, not per photo (D3).** This is the recommendation; the owner may flip it.
   Flipping changes only the wrapper.
2. **A new always-on worker service (D4).** It costs one more container. The alternative was a 24 h wait
   behind `reprocess` on the `jobs` queue.
3. **The rare imohash race (D6)** costs one re-upload. Reserving the id inside the ingest would mean
   changing `commit_group`, which is not worth it.
4. **The device's `processing` count lags its photos by up to one batch** (§6.7).
5. **The phone and the server must ship together.** An old phone fails to parse `processing` in verify
   (a closed enum in `wire.rs`). 0.8.0 has no back-compat (standing decision), and the app and server
   are released as a pair. Say so in `CHANGELOG.md`.
6. **A refused file's kept bytes stay in the store**, as today. They are removed when the store
   reconcile lands, and it must honour `phone_uploads` (§2 D10).

## 14. Cleanup when done

- Remove the lane worktrees and branches, and check that `git worktree list` shows only the main
  checkout.
- Delete this plan from `docs/design/` after the wave is green and the live check passed. The lasting
  description lives in `docs/PHONE.md` and the docs-site pages.
- Delete the before/after scratch logs once the numbers are in the result note.
