# Review: a label follows its class through a rename

Reviewed: `class_rename_resolution_plan.md`, branch `fix/class-rename-resolve`, against the code at `83582a63d1`.

**Verdict: ready after the listed fixes.** The design is right. Do not code the plan as written. R1 can stop an
upgraded install from starting. R2 and R3 let a label land on a class the person did not choose. R4 leaves the
damage in place on installs that the repair could heal.

How each finding was checked is stated with it: "read" means read in the code, "ran" means run offline.

## Verdict per plan section

| Section | Verdict | Problems |
|---|---|---|
| 1 The defect | Right. All five bullets match the code. | none |
| 2 The design, what is stored | Right. | none |
| 3 Resolver and fold | Right for a reference with a hint. One hole without a hint. "Unresolved" is not set for frozen and machine classes. | R3, R5 |
| 4 Readers and writers | The four extra finds are real. Two fixes are wrong or incomplete. Several readers are missing. | R2, R6, R7, R8, R10 |
| 5 Repair | The idea is sound. The time rule is wrong. The queueing step does not work. | R1, R4, R9 |
| 6 Migration | Names, head, keys and index are right. The lock text is wrong. | R9, R12 |
| 7 Old tests and text | Right. The frozen fold oracle is not mentioned and still passes. | none |
| 8 Tests | Good list. It lacks the cases of R1 to R8. Some helper names are refused by a hook. | R11 |
| 9 Wire and docs | Right. The upgrade note must say more. | R5, R12 |
| 10 Commits | Two hooks refuse the order as written. | R11 |
| 11 Not determined | Five of six are settled below. | see "Settled" |

## Problems, most serious first

### R1. The queueing step fails `db-migrate`, and then nothing starts

**Evidence.**
- `post_upgrade` in `scripts/db/migrate.py:65` runs inside the `db-migrate` container.
- That service has only the database secrets (`docker-compose.yml:897`). It has no `OP_QUEUE_PASSWORD_FILE` and no
  mount of the queue secret.
- `start_job` without `outbox` sends to the broker. If the send fails it marks the row `failed` and raises 503
  (`_dispatch_after_commit`, `src/services/jobs/service.py:306-335`).
- Ran: `dispatch('fold_rebuild', ...)` with no queue settings raises `QueueUnavailableError`.
- The API and the workers wait for `db-migrate` with `service_completed_successfully`.

**Sequence.** An install has one repaired project. Upgrade. The step raises. `db-migrate` exits with an error. The
API and the workers do not start. On the next start the idempotency key finds the `failed` row, so the rebuild
never runs.

The plan says the reaper sends the row later. That is true only for a row left `queued`, and a plain `start_job`
does not leave it so.

**Change to the plan (section 5).**
- Open `project_tx` and call `start_job(..., outbox=Outbox())`. Do not call `send`. The row stays `queued` and
  reaper rule c sends it when the workers are up (`select_undispatched`, `src/db/repos/jobs_reaper.py:161`).
- Catch the 409 `job_busy`. An active `fold_rebuild` of the project is an accepted answer only if it started after
  the repair. Otherwise log it and let the next `db-migrate` run try again.
- An error in this step is logged. It never fails the upgrade.
- Finished jobs are deleted after 90 days (`src/config/retention.py:13`), and the key goes with them. Then the next
  `db-migrate` run queues a full rebuild again. It is harmless but heavy. Either accept it in the text or keep a
  lasting mark, for example a deployment setting.
- Test: `queue_class_rename_refolds` runs with no queue settings, leaves one `queued` row, and raises nothing.

### R2. Combine turns an unresolved label into a definite wrong one

**Evidence.** Section 4, `renamer`: "An unresolved name is looked up as stored." The mapping is keyed by the
source's current names (`item_copy.py:62-72`).

**Sequence.** Source: class 1 `automobile` (former `car`), class 9 `car`. An old freeze says `car` with no hint. The
source shows it as unresolved (table row 4). Combine looks up `car`, finds the mapping of class 9, and writes the
target class with a real id. The guess is now permanent and looks proven.

**Change to the plan.**
- If any source class has or had the name and the resolver returns nothing, `renamer` returns `None`. The label is
  not carried.
- Look the name up as stored only when no source class has or ever had it.
- `_moved_as_class_set` in `claim_builders_combine.py` passes the class id of the item's state as the hint.
- Test in `tests/domain/test_claim_carry.py`: the sequence above gives no class.

### R3. With no hint, a label still jumps when the old class was merged or deprecated

**Evidence.** In section 3, `F` holds only classes with the name in `former_keys`. A merged or deprecated class
keeps its name as its **current** name, so it is not in `F`. Ran the plan's rule as a prototype:

| Registry | `(car, none)` under the plan | Must be |
|---|---|---|
| 1 `car` merged into 2 `truck`, then new class 9 `car` | 9 | unresolved |
| 1 `car` deprecated, then new class 9 `car` | 9 | unresolved |
| 1 `car` deprecated, then class 9 `van` renamed `car` | 9 | unresolved |

These are old frozen test items. The person's class was 1.

**Change to the plan.** When `C` is an active class, `F` also holds the chain ends of every **other** class whose
current key is `key`. Add the three rows to the table in section 3 and to the tests. Ran with this rule: all rows of
the plan's table that I tried keep their answers, and `test_fold_recorded.py`, `test_claim_match.py`,
`test_fold_properties.py` and `test_claim_carry.py` pass.

### R4. The repair skips cases it can prove, and its time test is not reliable

**Evidence.** Rule R3 of the plan asks that every other class with the name was added after the **newest** evidence row.

- One late row blocks a whole class. A label job that read the registry before the rename and wrote after it is
  enough. The person's labels then stay in the wrong class.
- A class added early and renamed to `car` later has an old `added_at`. The repair is skipped although the proof is good.
- `class_opinions.created_at` is not the time of the content. The row is replaced in place, key
  `(item_key, source)`, and `created_at` moves only when the writer sends it. Only `vlm_rows.py:78` does. A combine
  also copies the time from another project.

**What proves a rename.** I read every writer of `class_set` claims and of opinions, now and at v0.7.0. Each takes
the name and the id from one registry entry. The one exception is `combined_opinion`, which the plan already leaves
out. So a stored pair whose id has another name today can only come from a rename. The time adds nothing.

**Change to the plan (section 5).**
- Drop rule R3 for claims and opinions. Keep R1, R2 and the exclusion of `via = 'combined'`.
- Drop the "Not recovered (R3)" row, and `max(at)` as a condition. Keep the newest spelling.
- Change the migration test: "a reused name with a newer row" is recorded, not skipped.
- Say in the "recovered" table that a class known only from the region worker's combined replies is not repaired.
- Say in the upgrade note that labels move. A person who made a new `car` to get the labels back will see the old
  labels return to `automobile` after the upgrade. The changelog must not call this only a gain.

### R5. "Shown as unresolved" is not true for frozen and machine classes

**Evidence.** `_frozen` and `machine_class` in `src/domain/fold_class.py` return a decision without `unresolved`.
Only `_from_claim` sets it. Ran: table row 4 with an old freeze gives `class_id = None` and
`class_unresolved = False`. The flag is also on no wire model, review tab or screen. Outside the fold only
`label_ops/undo.py:75` reads it.

**Effect.** The item just has no class. The person is not told why. That breaks the owner's rule, "the item is shown
as unresolved".

**Change to the plan.**
- `_frozen` and the opinion path set `unresolved=True` when a class name is stored and `resolve` returns nothing. Add
  this to section 3 and to the property test. Check the undo path, which reads the flag.
- Serve it. The smallest honest step is the existing column on the item's wire record plus a count in the log of the
  rebuild. If the owner wants no wire change now, then summary line 10 and the upgrade note must say "the item has no
  class" and give the by-hand fix.
- Optional, better: resolve an old freeze by the item's own opinion of the same source and the same name. That row
  has the id. It would make most old freezes certain.

### R6. The review queue change hides real disagreements when the old name is in use again

**Evidence.** Section 4, `review.py`: a label is not a disagreement when it is a former name of the item's class.

**Sequence.** Class 1 `automobile` (former `car`), class 9 `car`. An item is in class 1. The detector now says `car`
and means class 9. The item is wrongly labelled, and the queue hides it.

**Change to the plan.** The former name counts only when no active class has that key. Add
`AND NOT EXISTS (active class of the project with name_key = <slug>)` inside the exception. For the probe, compare
its `class_id_hint` with the item's class id when it has one. Add the sequence to `test_review_disagreements.py`.

### R7. Readers of stored names that the plan does not list

All read in the code.

| Place | What happens after a rename |
|---|---|
| `photo_provenance.negative_for` (names, no id), read by `export_negatives.py:92` and `export_single_class_rows.py:264` | A reviewed negative for `car` no longer counts for `automobile`, so the export loses it. If a new `car` exists it becomes a negative for the **wrong class**. That is training data. |
| Audit: `fold._audit`, `src/domain/audit_math.py:29-41`, `VERDICTS_SQL` in `src/db/repos/audit_reads.py:38` | Ran: detector `car`, class `automobile` gives `detector_wrong`. 30 correct items give precision 0.0. |
| Python twins of the review rule: `wire_record.py:259-275`, `item_scores/mistakenness.py:111-115` | The item page and the mistakenness score still say "disagrees" after `review.py` is fixed. |
| `probe_predictions.py:209-224` | A probe trained on the old name is counted as out of scope. |
| `_target_suggestion` in `fold_class.py:134` | Ran: target `car`, VLM `automobile`, same class. A suggestion appears that is no suggestion. |
| `open_vocab_run.py:191-203` | The stored target name is created again as a new class at the next pass. This is the ingest defect again. |

**Change to the plan.** Add these to section 4. Negatives and open vocabulary belong in this fix. For open
vocabulary, pass `accept_former=True`. For negatives, resolve the stored names with the same resolver at export, and
leave a frame out when a name is unresolved. Put the audit, the two twins, the probe scope and the suggestion in one
commit of their own, through one shared function "same class by current or former name". If any is left out, name it
in the plan as left out.

### R8. After rename and merge, the detector brings the old class back

**Evidence.** `former_name_index` counts only an **active** owner. Today a detector label that names a deprecated
class is known, and is never created again (`plan_seed` and `plan_adoption`).

**Sequence.** 1 `car` is renamed `automobile`, then merged into 2 `truck`, or deprecated. The next ingest does not
know `car` and creates it as a new class. The person had retired it.

**Change to the plan.** The owner of a former name is the end of its merge chain. If that is active, the label goes
to it. If it is deprecated, the name is known and blocked, as a deprecated current name is today. Apply the same rule
in `ensure_class(accept_former=True)`. Add both cases to the tests.

### R9. The backfill holds locks for the whole read

**Evidence.** Section 6 says the lock is held "for the moment of the statement". PostgreSQL holds a table lock until
the transaction ends. The revision is one transaction (`transaction_per_migration=True` in
`src/db/migrations/env.py`). `CREATE TABLE` with the foreign keys locks `projects` and `project_classes`. The scans
of `claims` and `class_opinions` then run under that lock.

**Effect.** If the old API still runs, every class or project write waits, for as long as the scans take.

**Change to the plan.** Read the evidence first. Then create the table. Then read `project_classes` and insert.
Correct the lock text. Also say this: a rename made by the old API after the revision commits is not recorded, so
the old API must be stopped or the rename repaired by hand.

### R10. Combine: the mapping is by name and the names can change during the run

**Evidence.** The mapping is stored by source class name at the start (`execute.py`). Items look it up with the
name of the moment the page is read (`source.py:303`, `page_plan.py:168`). A rename in a source during a run
already makes `item_actions` skip every later item of that class. The plan's `renamer` has the same weakness, with
names loaded once at the start.

**Change to the plan.** When `source_registries` is loaded, resolve each mapping name to a source class id once, and
look up by id from then on, in `renamer` and in `item_actions`. If a mapping name does not resolve, stop the run with
a clear error. If this is out of scope, write it down as a known limit. It is not caused by this fix.

### R11. The commit order and some test names are refused by the hooks

- `scripts/codegen/check_vulture.py` counts only production callers. `unique_active_owner` (used in commit 3) and
  `repaired_projects` (used in commit 6) must arrive with their callers.
- `scripts/codegen/check_plan_coverage.py` wants a plan test for each SQL function in the same commit. It also refuses
  a direct call of `_app_plan.app_explain`. Section 8 must name `explain` and `plan_of` of `tests/db/_site_plan.py`.
- The new index goes with its query. Either both are in commit 1 or say why not.
- Files the plan does not name and that must change in commit 1: `tests/db/_schema_head.py` (`HEAD`),
  `tests/db/test_schema_matches_plan.py` with a small plan helper, and `src/db/table_use.py`. For the last, revision
  0102 is the example to copy. It also touched `tests/curation/cross_project_leak/_pg_rows.py` and added an offline
  migration test.
- Commit 6 adds the backfill to revision 0112, which exists since commit 1. A database already at 0112 never runs it.
  Put the backfill in commit 1, or write that no database may be upgraded between the two.
- `tests/unit` does not exist. Name a real file for the `former_name_index` tests.
- `combined_opinion` is a separate defect. Give it its own commit, not the review queue commit.

### R12. Small corrections

- **Downgrade.** "No other data changes" is wrong. Ran: the old `MachineClass` refuses an unknown field. After a
  downgrade, a freeze written with `class_id_hint` cannot be read. Say so in the revision's docstring.
- **Row 10, accepted limit.** Agreed. It holds because no writer stores a foreign id. Combine rewrites both values,
  and a class clone is refused when the target has items (`clone_validate.py:96-100`).
- **"Skipped in offline SQL mode."** `env.py` refuses offline mode, so the sentence has no effect.
- **Region class.** `ensure_region_class` creates the profile's class name again after a rename. The plan keeps that.
  It is right, because the export looks the class up by the profile's name. Say it in the user guide.

## Settled

- **Names.** Every existing file and symbol the plan names exists, apart from `tests/unit`. The other unknown names
  are the ones it creates.
- **Head.** `0111_person_successor` is the single head.
- **Id-hint safety.** With a hint, I found no sequence that gives a class the person did not choose. Rename, chain,
  rename back, swap of two names, reuse, merge and deprecation all hold in the prototype.
- **Hintless references.** Only frozen classes written before the fix reach the fold without an id. After the fix,
  a combined reply whose name is not in the registry also has none.
- **Behaviour change of table row 4.** Right, and small for that reason.
- **The planner's four extra finds** (combine drops labels, review queues, list index stored as id, freeze without
  id). All real. The first is in scope with R2. The second is in scope with R6. The third is right but separate. The
  fourth is needed.
- **Grant.** None needed. `apply_grants` in `src/db/roles.py:245` covers all tables after the upgrade.
- **Row security in the backfill.** The owner role has `BYPASSRLS` (`src/db/roles.py:158`), so it reads every project.
- **Foreign key index.** The guard is `tests/db/test_foreign_key_indexes.py`. It asks for an index whose first column
  is the key's first column. The primary key passes. No extra index.
- **`start_job` from `post_upgrade`.** Not as written. See R1.
- **Long jobs.** `apply` loads the registry again for each chunk, so a rename during a fold job is seen.
- **Backfill in the migration or not.** It may stay in the revision, in the order of R9.
- **The design.** I agree with it. The id is the stable key inside a project, and the former name proves that the id
  is local. Rewriting stored names would break the append-only log. A separate table fits set behaviour, the lookup by
  name and the record of the source.

## Not checked

- No database was used. These need one:
  - the time of the two evidence reads on the release dump, and how long 0112 holds its locks
  - the plans of the new queries as the application role
  - row security on the new table
  - deleting a project and `copy_registry` with the new foreign key, which has no cascade
  - the reaper picking up the queued rebuild, and the rebuild healing a repaired project
- Whether a rebuild of a very large project ends inside its 30 minute limit and its three attempts.
- The new domain tests do not exist yet. The prototype replaced only `RegistryClass` and `resolve`.
- The Rust code in `engine/` and the phone app were searched only for `class_id_hint` and `name_key`. Neither uses them.
  They were not read further.
- The web pages the plan cites were not opened again.
