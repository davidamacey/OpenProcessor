# Plan: a label follows its class through a rename

Status: plan, not built, revised after an independent review (last section). Branch
`fix/class-rename-resolve`, cut from `int/v080` at `83582a63d1`.

## Summary

1. **What goes wrong.** You label objects as `car`. Later you rename the class to `automobile`.
2. The screens look right at first. The next time an item is recomputed, its class is gone.
3. This happens to your own labels, imported labels, detector and VLM classes, and frozen test items.
4. Worse: if a class named `car` exists again, your labels silently move into that other class.
5. By default the next ingest creates such a class, because the detector still says `car`.
6. Nothing is deleted. The decisions are intact, but the product can no longer read them.
7. **What the fix does.** The product remembers every name a class has had. A stored label finds its class
   through the class's own id first, then its current name, then a former name.
8. A detector that says `car` now feeds the renamed class, unless you made a new class called `car`.
9. **What changes for you.** Rename freely: labels stay. Installs that renamed a class before this fix are
   repaired after the upgrade where the stored labels prove the old name. A repaired project is recomputed, and
   again when the second reading finds another name.
10. Where the product cannot know which class was meant, the item has no class, is marked `class_unresolved` in
    the API, and is counted in the log. It never guesses. No screen names the reason yet (section 9).

## 1. The defect, as the code has it

A claim (a person's or an import's decision) and an opinion (a machine result) store the class **name** and
the class id of that moment as a **hint** (`ClassSet` in `src/domain/claim_payloads.py`, the
`class_opinions` row). `item_state` stores the class id. The fold turns name and hint into a class with
`RegistrySnapshot.resolve` in `src/domain/results.py`. The hint counts only when the hinted class still has
that name, or the named class was merged into it.

`update_class` in `src/db/repos/classes.py` writes `name`, `name_key` and `updated_at`. Nothing records the old
name. So after a rename `resolve('car', 1)` finds class 1 named `automobile`, rejects the hint, finds no class
named `car`, and returns nothing.

Confirmed by running the real fold with no database: six sources lose the class (human claim, import claim,
adopted detector opinion, VLM opinion, import suggestion, frozen holdout class). By reading:

- `run_class_merge` in `src/services/classes/merge_job.py` folds every item of the source class. After a
  rename and a merge every source folds to no class, the count of items left is zero, and the job succeeds.
- `_missing_classes` in `src/services/curation/ingest_items.py` does not know `car` after the rename, so
  ingest creates a new class `car`. Then every old `car` label resolves to that new class.
- Every place that compares a stored label with the class's current name goes wrong: the review queues, the
  audit outcome, the probe scope, reviewed negatives in an export (section 4).
- A combine drops a carried label whose stored name is a former name of the source class.

The same code is in the released v0.7.0, so installs may hold renamed classes today.

## 2. The design chosen

**A class keeps a list of its former names, in its own table. The resolver trusts the id hint when the hinted
class has, or had, the stored name. A reference with no usable hint resolves by name only when exactly one
class can be meant.**

### Why this one

- **The claim log is append only.** A rename that rewrites stored names would update claims, opinions and
  frozen payloads in place. That breaks the rule the record rests on, and costs a write per labelled item.
- **Ids are local to a project.** Claims travel between projects by combine, import and export, and the
  class id means nothing on the other side. So identity at a boundary is the name, and it cannot be dropped.
- **Inside one project the id is the stable key.** Ids come from `next_class_id` and are never reused. Every
  writer stores the name and the id of one registry entry (the reviewer read every writer, now and at v0.7.0).
  The one exception is `combined_opinion` in `vlm_rows.py`, fixed here.
- **The former name is the proof.** "Class 1 is or was called `car`" is the evidence the present rule asks for,
  extended over time. A hint at a class that never had the name is still ignored.

Established practice agrees.

- A reference should point at a key that does not change, with the name as an attribute. PostgreSQL requires
  a foreign key to reference a primary key or unique columns
  (https://www.postgresql.org/docs/18/ddl-constraints.html, "Foreign Keys"). The hint plays that part.
- Systems that keep old names working record the former name and point it at the renamed thing. MediaWiki
  stores one row per redirect (https://www.mediawiki.org/wiki/Manual:Redirect_table). GitHub redirects an old
  repository name, and the redirect breaks when the old name is reused
  (https://docs.github.com/en/repositories/creating-and-managing-repositories/renaming-a-repository).
  We do better than that because the stored id still names the class the person chose.

### Designs weighed

| Design | Verdict | Reason |
|---|---|---|
| Rename rewrites stored names | Rejected | Breaks append only. One write per item. Frozen payloads and copies in other projects stay stale. |
| Resolve by local id alone | Rejected alone | Nothing proves a hint is local. Old frozen classes have no hint. Kept as step 1, with the former name as proof. |
| Former names as an array column | Rejected | PostgreSQL: "Arrays are not sets ... Consider using a separate table with a row for each item" (https://www.postgresql.org/docs/18/arrays.html, 8.15.5). We need set behaviour, the old spelling and the source of each row. |
| **Former names in their own table** | **Chosen** | The primary key gives set behaviour. Each row has the spelling and its source. The repair is a plain insert. |

### What is stored

Table `project_class_former_names`, one row per name a class had and no longer has.

| Column | Type | Note |
|---|---|---|
| `project_id` | `uuid NOT NULL` | to `projects(id)`, cascade (the `PROJECT` line of `schema_0010/ddl.py`) |
| `class_id` | `integer NOT NULL` | with `project_id`, to `project_classes(project_id, class_id)`, no action |
| `name_key` | `text NOT NULL` | the normalised former name |
| `name` | `text NOT NULL` | the spelling it had |
| `source` | `text NOT NULL` | `rename` (written by a rename) or `repair` (written by the repair) |
| `renamed_at` | `timestamptz NOT NULL DEFAULT now()` | when the row was written |

Rules, inside the transaction of `update_class`, under the registry lock it already takes:

- A rename whose key changes inserts the old key and spelling, `source = 'rename'`, `ON CONFLICT DO NOTHING`.
- It deletes the row of the new key for this class, if any. A current name is never also a former name.
- A change of spelling only (same key) writes no row.
- Two classes may hold the same former name. A new class may take a former name. The resolver handles both.

## 3. The resolver and the fold

`RegistryClass` gains `former_keys: tuple[str, ...] = ()`, filled by `load_registry` in
`src/db/repos/fold_load.py` with a second select. `RegistrySnapshot` gets two functions.

### `resolve(name, hint)`: a stored reference (claim, opinion, frozen class)

1. **Hint.** Take the class with id `hint`. It is accepted when its current key is `key`, or `key` is in its
   `former_keys`, or a class that has or had `key` reaches it through `merged_into`. The answer is the end of
   its merge chain. A hint that fails this is ignored.
2. **Name, with no usable hint.** Collect the chain end of every class that has `key` as current key and of
   every class that has `key` in `former_keys`. Exactly one end: that class. Otherwise unresolved, whether the
   classes are active or retired.

### `class_of_label(name)`: a bare label from outside (detector, probe, prompt)

A label from a model's own vocabulary names what the registry calls that today. The active class with that
current name wins. Else the chain end of a deprecated class with that current name. Else the one chain end of
the classes that had the name. Else nothing. Section 4 uses it for ingest and for every comparison.

### Who passes what

| Reference | Call |
|---|---|
| Human or import claim (`_from_claim`) | `resolve(name, hint)`, unchanged call |
| Opinion (`machine_class`) | `resolve(name, hint)`, unchanged call |
| Frozen holdout class (`_frozen`) | `resolve(mc.class_name, hint)`. `MachineClass` gains `class_id_hint: int \| None = None`. `freeze_machine_class` sets it. `_frozen_class` in combine sets the target's id. For a freeze written before the fix the hint is borrowed (`borrowed_hint`): if the item's opinions with the same name key, written no later than the freeze and not carrying the id of the class that holds the name now, carry exactly one distinct hint, and that hint's class is the one class besides the present holder that has or had the name, it is used. Else none: a second such class may be a later one that has since let the name go (retired, renamed or merged). Combine borrows by the same rule, from the source item's own opinions in the source registry. |

**The flag.** `_frozen` and `machine_class` set `unresolved=True` when a name is stored and `resolve` returns
nothing (today only `_from_claim` does). `_outcome_of` in `label_ops/undo.py` reads the flag: check that an
unresolved machine class without the operation's claims still gives `kept_stale_class` only where a class is
truly gone, and add the case to its tests.

### Expected results

Class 1 is the class the person labelled as `car`. "Hint" is `(car, 1)`. "No hint" is `(car, none)`.

| # | Registry after the edits | Hint | No hint |
|---|---|---|---|
| 1 | Rename: 1 `automobile` (former `car`) | 1 | 1 |
| 2 | Chain: 1 `c` (former `a`, `b`). Claims `(a, 1)`, `(b, 1)` | 1, 1 | 1, 1 |
| 3 | Rename back: 1 `car` (former `automobile`). Claims `(car, 1)`, `(automobile, 1)` | 1, 1 | 1, 1 |
| 4 | Name reused: 1 `automobile` (former `car`), 9 `car` | 1. `(car, 9)` gives 9 | unresolved |
| 5 | Two share a former name: 1 `automobile`, 9 `vehicle`, both former `car` | 1. `(car, 9)` gives 9 | unresolved |
| 6 | Rename then merge: 1 `automobile` (former `car`) merged into 2 `truck` | 2 | 2 |
| 7 | Merge then rename: 1 `car` merged into 2. 2 renamed `lorry` (former `truck`). `(car, 1)`, `(truck, 2)` | 2, 2 | 2, 2 |
| 8 | Renamed class deprecated, no merge: 1 `automobile` (former `car`) | 1 | 1 |
| 9 | Class row deleted (only `copy_registry` deletes rows) | unresolved | unresolved |
| 10 | Foreign hint: `(car, 5)`. 5 is `truck`, never `car`. 1 `automobile` (former `car`) | 1 (hint ignored, step 2) | 1 |
| 11 | Unknown name `(boat, 5)` | unresolved | unresolved |
| 12 | Renamed away, nothing recorded (old install, not repaired) | unresolved | unresolved |
| 13 | Merged, then name reused: 1 `car` merged into 2 `truck`, new 9 `car` | 2 | unresolved |
| 14 | Deprecated, then name reused: 1 `car` deprecated, new 9 `car` | 1 | unresolved |
| 15 | Deprecated, then another class renamed to the name: 1 `car` deprecated, 9 `van` renamed `car` | 1 | unresolved |
| 16 | Swap: 1 `truck` (former `car`), 2 `car` (former `truck`). `(car, 1)`, `(truck, 2)` | 1, 2 | unresolved, unresolved |
| 17 | Renamed class merged into the class that took the name: 1 `automobile` (former `car`) merged into 9 `car` | 9 | 9 |
| 18 | Old freeze `car`, no hint, rows 4 and 13 to 15, and the item still has an opinion `(car, 1)` from no later than the freeze | n/a | the class of the hint case (borrowed) |
| 19 | 1 `car` merged into 2 `truck`, 3 `car` deprecated | by its id | unresolved |
| 20 | 1 `car` and 3 `car`, both merged into 2 `truck` | 2 | 2 |
| 21 | Renamed, merged, name reused: 1 `automobile` (former `car`) merged into 2 `truck`, new 9 `car` | 2 | unresolved |

Rows 4, 5 and 13 to 16 without a hint change today's answer (the newer class) to unresolved. That is the
owner's rule. Only freezes written before the fix, and a combined VLM reply whose name is not in the registry,
reach the fold without an id.

Known limit, opinions written before the fix: one writer put a list position where the class id goes
(`combined_opinion`, a combined VLM reply). Such a number is used only if it happens to equal the id of
a class that has or had the reply's name, so it is a chance match that needs a second class at exactly
that position. Nothing tells an old stored position from an id, so it is not filtered.

Accepted limit, row 10: if class 5 had itself once been called `car`, the hint is accepted. No writer stores a
foreign id: combine rewrites name and id, and a class clone is refused when the target has items
(`clone_validate.py`).

A rename queues no fold and needs none. The property test in section 8 holds this.

## 4. Readers and writers of class names outside the fold

### Changes

| Place | Change |
|---|---|
| `src/db/repos/classes.py` `update_class` | Records and removes former names (section 2). Docstring corrected. |
| `classes.py` `read_registry`, `ClassRow`, `_row` | `ClassRow` gains `former_names` (spellings, oldest first). |
| `classes.py` `copy_registry` | Deletes the target's former names before its classes (no cascade, like `merged_into`). Copies the source's rows after `_insert_many`. |
| `classes.py` `ensure_class` | New keyword `accept_former: bool = False`. With it, after the registry lock, it loads the registry (`load_registry`) and asks `class_of_label`. An answer is returned and nothing is created. No answer: it creates, as today. This closes the race of a rename during an ingest batch. |
| `src/db/repos/fold_load.py` `load_registry` | Fills `former_keys`. |
| `src/domain/class_registry.py` | `RegistryClassEntry` gains `former_names: list[str] = []` (wire, section 9). New `snapshot_of(classes) -> RegistrySnapshot` builds the fold's registry from entries, so ingest and the fold share one rule. |
| `src/services/curation/ingest_policy.py` `registry_name_index` | Each name a class has or had resolves through `class_of_label`, when that gives an active item class. A detector's `car` is assigned to `automobile`. A current `car` wins. |
| `src/services/curation/ingest_items.py` `_missing_classes` | A label is known when `class_of_label` gives a class, active or deprecated. A deprecated end blocks the name, as a deprecated current name does today. So a class renamed and then merged or retired is not created again. |
| `src/services/curation/detector_adoption.py` `plan_adoption`, `src/routers/curation/class_seed.py` | Same rule through `snapshot_of`: active end is `existing`, deprecated end is `blocked`. |
| `src/services/classes/registry.py` `ensure_entries`, `src/services/classes/resolve.py` `ensure_class_by_name` and `ensure_classes_by_name` | Pass `accept_former` through. |
| `src/services/curation/detector_class_map.py` `ensure_detector_classes` | Passes `accept_former=True`. Leaves out an entry that came back deprecated, so its items stay without a class. |
| `src/services/curation/open_vocab_run.py` `resolve_target_classes` | Passes `accept_former=True`, so a stored target name does not recreate a renamed class. Same handling of a deprecated answer. |
| Region class (`ensure_region_class`) | No change, on purpose: the export looks the region class up by the profile's name, so a renamed region class is created again under that name. Said in the user guide. |
| `src/domain/claim_payloads.py` `MachineClass`, `src/domain/fold_class.py` | The hint on a frozen class, the borrowed hint, the `unresolved` flag (section 3). |
| `fold_class.py` `_target_suggestion` | Takes the registry. No suggestion when the VLM answer and the target are the same class by `class_of_label`. |
| `src/domain/fold.py` `_audit`, `src/domain/audit_math.py` `audit_outcome` | `_audit` takes the registry. Truth is `resolve` of the person's claim. The detector label and the sampled label are right when `class_of_label` gives that class. `audit_outcome` takes `detector_ok` and `label_ok`. The stored `audit_outcome` is healed by the rebuild. |
| `src/db/queries/item_filter/review.py` | Detector: a label that differs from the class's key is not a disagreement when it is a former name of the item's class **and** no active class of the project has that key now. Two `EXISTS` by primary key and by `uq_project_classes_active_name`. Probe: when the probe row has a `class_id_hint`, disagreement is `hint <> s.class_id`. Without one, the name rule above. |
| `src/services/curation/wire_record.py` (probe disagreement), `src/services/curation/item_scores/mistakenness.py` (agreement) | No comparison of their own: both read the answer of the review tab's SQL (`PROBE_DISAGREES`), served by `item_records` and `score_reads`. |
| `src/services/curation/probe_predictions.py` (`out_of_scope`) | An item is in scope when its class's current key or one of its former keys is in `probe_classes`. The caller that builds `class_ids` from the registry passes the keys per class. |
| `src/services/curation/export_negatives.py`, `export_single_class_rows.py` | `negative_for` holds names without an id. Each stored name goes through `resolve(name)` and is replaced by the current name. A frame that holds a name some class has or had and that does not resolve is left out and counted in `skipped_partial`. Never a negative for the wrong class. |
| `src/services/projects/combine/item_copy.py` `map_negative_for` | Same resolution in the source before mapping. An unresolved name is dropped from the list. |
| `claim_builders_combine.py`, `item_copy.py` `renamer` | `Rename` becomes `Callable[[str, int \| None], ...]` (name, source hint). `renamer` takes the source's `RegistrySnapshot`. It resolves the stored name in the source and maps the current name. If it does not resolve and some source class has or had the name, it returns `None`: the label is not carried. Only a name no source class ever had is looked up as stored. |
| `claim_builders_combine.py` `_moved_as_class_set` | Gains the class id of the item's state and stores it as the hint. |
| `combine/record_copy.py`, `execute.py` | `PageContext` gains `source_registries`, loaded once in `execute.py` beside `target_ids` with `load_registry` in each source's `project_tx`. `_Writer.__init__` passes it to `renamer`. |
| `src/services/curation/vlm_rows.py` `combined_opinion` | `class_id_hint=name_to_id.get(name)`. Today it falls back to the reply's list index. |
| Item wire record (`wire.py`, `wire_record.py`) | Serves the stored `class_unresolved` (section 9). |
| `src/services/record/rebuild.py` | The job result counts the items left `class_unresolved`. The job runs in slices (`slice_s` 600): it yields at a chunk boundary and resumes from its checkpoint, so its 30 minute limit bounds a delivery, not a project. |
| `src/services/classes/merge_job.py`, `classes.py` `class_item_chunk` | A merge can leave a name that two classes had meaning one class, so the job ends by folding the project's `class_unresolved` items in the same chunks, by `ix_item_state_class_updated`. No index tells which classes such an item could mean, so it folds all of them; one whose class is still unknown is not written. |

### Checked, no change

| Place | Why |
|---|---|
| Label operations and record writers (`label_ops/*`, `image_item_write.py`, `new_class_resolve.py`, `registry_reclassify.py`, `assist_loop/*`, `dataset_import/item_labels.py`) | Each writes the current name with the id of the same class. |
| VLM allowed-class list and answer matching | The model is shown current names and answers from that list. |
| Dataset import mapping | A person confirms the mapping first. A label equal to a former name is offered as a new name. |
| Clusters, counts, search, filters, export rows, training sets | They read `item_state.class_id` and join the current name. |
| SQL twins of the lock rules (`rerun_locks.py`, `rerun_reads.py`) | They read folded columns, never a name. |
| Backup and restore | A whole-database dump. `backup_rules.py` reads current names only. |
| Registry cache (`ClassRegistry._cache`) | Keyed by the revision, which `update_class` bumps. |
| Long fold jobs | `apply` loads the registry for each chunk, so a rename during a job is seen. |
| Probe dismissal (`probe_dismissed_class`) | After a rename and a new probe run a dismissed suggestion may show once more. No label involved. Left as is. |
| Combine mapping by name during a run | Known limit, not caused by this fix: a rename in a source while a combine runs makes `item_actions` skip later items of that class. Left as is, named in the upgrade note. |

## 5. Repair of installs that renamed a class before the fix

### What counts as proof

No event or audit row records a class edit. The proof is a stored pair of name and id.

- **Counts:** a `class_set` claim with a `class_id_hint`, withdrawn or not. A `class_opinions` row with name and
  hint whose `via` is not `combined`.
- **Refused:** a row with no hint. A hint at a class that does not exist. A name with an empty key. A
  `class_opinions` row with `via = 'combined'`: its writer could store a list index as the hint, and the stored
  `via` column tells those rows apart. Probe rows, assist rows and frozen payloads are not read.
- A pair whose class has another current key today can only come from a rename, because every counted writer
  took name and id from one registry entry. No time test is used.
- One exclusion: when a class with that name as current name reaches the hinted class through `merged_into`,
  the pair is explained by a merge and no row is written.

So a class known only from combined VLM replies is not repaired.

### The repair step

It is not in the migration. It is `repair_renamed_classes()` in a new module
`src/services/classes/rename_repair.py`, called last in `post_upgrade` (`scripts/db/migrate.py`), so the schema
revision holds no lock while it scans.

- **It can never fail an upgrade.** The call is wrapped: any error is logged with its traceback, the mark is
  left as it was, and `db-migrate` ends normally. The beat tick (below) continues.
- **Lasting mark.** `deployment_settings('class_rename_repair')` holds
  `{claims_after, opinions_after, passes_done}`. Revision 0112 adds the key to the closed list.
- **Batches.** Claims are read in `claim_id` ranges of 50,000, opinions in `item_key` ranges of 50,000, on the
  owner connection (`owner_connection`, which has `BYPASSRLS`). Each batch is one short transaction: read the
  grouped pairs of the range, read the classes of the projects seen, insert the proven former names with
  `source = 'repair'` and the spelling of the newest row, `ON CONFLICT DO NOTHING`, raise the registry revision
  of each project that got a name, advance the mark. A statement waits at most 5 s for a lock and runs at most
  60 s.
- **Bounded and resumable.** A run reads for 120 s at most and leaves the mark, so with one statement at its
  limit it ends inside the 5 minutes `helm upgrade` waits by default (the chart's job allows 1800 s). A killed
  run repeats one batch.
- **Two passes.** An old process still serving during an upgrade may rename a class after the first pass read
  past it. The second pass begins only an hour after the first ended (the age of the mark, by the database's
  clock), whichever begins it: a second `db-migrate` inside that hour (`--no-start`, then a start) reads nothing.
  After the second pass nothing is read again.
- **Logged.** At the end: batches read, former names recorded per project, pairs explained by a merge, rows
  refused.
- SQL lives in a new repository `src/db/repos/class_rename_repair.py`.

### Recomputing the repaired projects

`db-migrate` queues nothing: a worker of the previous version may still be up and would run the job without the
recorded names. The beat tick `op.periodic.class_rename_repair` (every minute, queue `periodic`,
`src/services/periodic/class_rename_repair.py`) does it, so the installer, plain compose and Helm need no
further step.

- **What waits.** `project_class_former_names.rebuilt_at` is empty on a name the repair recorded until a rebuild
  has read it. A partial index on those rows holds nothing once every project is done.
- **Who marks.** Only the body of `fold_rebuild` of this version, after a finished walk, and only the names that
  waited when the walk began. The job's checkpoint carries them. A checkpoint without them was written by a
  process that does not know them, so a walk with names waiting starts over.
- **The tick.** It reads what is due (30 s of reading at most, over every project, in the deployment scope), then
  starts `fold_rebuild` for each project one statement answers: a waiting name, active, not paused, no rebuild
  live, none failed or cancelled in the last 24 hours. The key carries the hour, so a project gets one start an
  hour at most (a run by a worker of the previous version is repeated in a later hour).
- **After a failure or a cancel.** The next start waits 24 hours. There is no limit on the number of tries: no
  route starts or cancels this job for a person, pausing the project holds it, and a try a day costs little.
- **Quiet.** With no project due and both passes done, a tick reads the mark by its key, asks for the due
  projects once (the partial index is empty when every name is read) and does nothing else.

### What is recovered, and what is not

| Case | Result |
|---|---|
| Renamed class with at least one counted pair under the old name | Recovered for every source, frozen items included. |
| Old name reused by a newer class, labels already moved to it | Recovered. The labels with the old id return to the renamed class. Labels made in the newer class stay there. |
| Renamed class with no counted pair under the old name | Nothing refers to it, so nothing is lost. A detector's old label creates a new class at the next ingest. To fix: merge that class into the renamed one. |
| Class known only from combined VLM replies | Not repaired. Run the VLM again for those items. |
| Old freeze with no hint on a reused name, no opinion left to borrow from | No class, `class_unresolved`. To fix: label the item again, or merge the two classes if they are the same thing (the merge job folds unresolved items). A merge is refused while the class merged away holds frozen test items. Renaming either class does not fix it: two classes then had the name. |
| Old name not reused, by hand | Renaming the class back shows the old name again; an item left without a class gets it when it is next computed. Renaming forward again is then safe. |

## 6. Migration

- **Head.** `0111_person_successor` is the single head. New revision `0112_class_former_names`.
- **Side branch.** `int/engine-speed` plans a revision after the same head and has none yet. It renumbers to
  `0113` on top of this one.
- **Shape.** As revision 0079: the revision file calls `src/db/migrations/schema_0112/apply.py`, and
  `changes.py` holds the frozen literals. DDL only, no data step.
- **Expand only.** One new table, and one more allowed key on `deployment_settings`.

| Object | Name |
|---|---|
| Primary key `(project_id, class_id, name_key)` | `pk_project_class_former_names` |
| Foreign key to `projects(id)`, cascade | `fk_project_class_former_names_project_id_projects` |
| Foreign key `(project_id, class_id)` to `project_classes` (`ddl.fk`, no action) | `fk_project_class_former_names_project_id_project_classes` |
| Check `name_key ~ '^[a-z0-9_]+$'` | `ck_project_class_former_names_name_key` |
| Check `length(name) BETWEEN 1 AND 200 AND name = btrim(name)` | `ck_project_class_former_names_name` |
| Check `source IN ('rename', 'repair')` | `ck_project_class_former_names_source` |
| Check on `deployment_settings.key`, dropped and added with the new key | its present name, read from the model |
| Partial index `(project_id) WHERE source = 'repair' AND rebuilt_at IS NULL` | `ix_project_class_former_names_to_rebuild` |

- **Indexes.** The primary key serves the registry load, the rename insert and delete, the review predicate and
  both foreign keys (`tests/db/test_foreign_key_indexes.py` accepts it). No lookup by name runs in SQL. The
  partial index serves the beat tick's read of the projects that wait for a rebuild (section 5); it is empty once
  they are done.
- **Locks.** `CREATE TABLE` with foreign keys takes `SHARE ROW EXCLUSIVE` on `projects` and `project_classes`
  (https://www.postgresql.org/docs/18/sql-createtable.html). The lock is held until the revision's transaction
  ends. The revision holds nothing but short DDL, so that is brief. `SET LOCAL lock_timeout = '60s'` first.
- **Old API during the upgrade.** A rename made by an old API after the revision commits is not recorded. Stop
  the old API first, as the upgrade does. Otherwise the repair's second pass, an hour after the first, finds it. A
  rename an old API makes after the second pass is not found.
- **Downgrade.** Drops the table and restores the old key list. Former names are lost. A freeze written with
  `class_id_hint` can no longer be read by the old code, whose payload model refuses unknown fields. The
  revision's docstring says so.
- **Row security and grants.** Project table: `security.create_policies`. No grant needed (`apply_grants` in
  `src/db/roles.py` covers all tables after the upgrade).
- **Model.** `ProjectClassFormerName` in `src/db/models/classes.py`, same constraint names, same commit. The
  new key joins `DEPLOYMENT_SETTING_KEYS`.

## 7. The old rule's tests and texts, replaced in the resolver commit

- `tests/domain/test_fold_properties.py`, `test_class_resolution_follows_merge_and_rename_m20`: the rename half
  becomes row 4 of the table (expects **1**) and the case of a class that never had the name (expects 5).
- `tests/domain/test_claim_match.py`, `test_registry_resolution_follows_the_hint_merges_and_names`: the last
  assertion uses `RegistryClass(5, 'lorry', former_keys=('truck',))` and expects 5. One line is added for the
  class without a former key.
- `tests/domain/test_fold_recorded.py` (the recorded fold oracle): must still pass unchanged. Run it.
- `docs/design/v070_rebuild/15a_storage_schema.md`: section 3.3 "Class in a claim" (new order), the
  `holdout_frozen` payload row, the line on registry edits, line 795 (`kept_stale_class`: deleted), line 1010
  (the new test file).
- The `kept_stale_class` text in `src/routers/curation/label_ops.py` and in
  `docs-site/docs/guides/label-operations-and-undo.mdx`.

## 8. Tests

Each is written first and seen to fail on today's code.

### Offline

| File | What it holds |
|---|---|
| `tests/domain/test_class_rename_resolution.py` (new) | The six confirmed sources through the real fold. Every row of the table in section 3, hint and no hint. The flag: an unresolved frozen or machine class sets `class_unresolved`. The borrowed hint (row 18). Rename then merge for all six sources. `class_of_label` for active, deprecated end, unique former owner, two owners. |
| same file | Property test, 120 seeds, generators of `test_fold_properties.py`: a rename alone (and a chain, and a rename back) leaves `class_id`, `class_validated`, `class_unresolved` and `label_locked` of every item unchanged. |
| `tests/domain/test_fold_properties.py`, `test_claim_match.py` | The replaced tests. |
| `tests/domain/test_claim_carry.py` | A carried label under a former name of the source maps to the target. The sequence of an old hintless freeze on a reused name gives no class in the target. `_moved_as_class_set` carries the id. |
| `tests/curation/test_ingest_former_names.py` (new) | With the fakes of `tests/curation/ingest_fakes.py` (give the fake entry `former_names` and `merged_into`): no class is created for `car` after a rename. The item gets the renamed class. A current `car` wins. Renamed then merged: the label goes to the merge target. Renamed then deprecated: blocked, nothing created. Two former owners: created as today. |
| the existing tests of `plan_adoption` and `class_seed` | Active end is existing, deprecated end is blocked. |
| the existing tests of `audit_math.py` and of the fold's audit | Detector `car`, class `automobile` (former `car`): `agree`. With a new active `car`: `detector_wrong`. |
| the existing offline tests of `export_negatives.py`, `probe_predictions.py`, `wire_record.py`, `mistakenness.py`, `vlm_rows.py`, `open_vocab_run.py` | A negative for `car` counts for `automobile`. With a reused name the frame is left out. Probe scope holds through a rename. The probe badge and score are the database's answer. No hint from a list index. A stored target name does not recreate a class. |
| `tests/db/` offline migration test (as revision 0102 added) | The revision's statements and names. |

### Database wave (`db` marker), written by the lane, run by the coordinator

| File | What it holds |
|---|---|
| `tests/db/test_class_former_names.py` (new) | Rename, rename back, spelling only, chain, rollback. `copy_registry`. Deleting a project. Another project's scope sees no row. `ensure_class(accept_former=True)` cases. End to end: label, rename, fold with `apply`, class unchanged. Rename, merge with `run_class_merge`, every item in the target. Plan test of the registry load with `explain` and `plan_of` of `tests/db/_site_plan.py`. |
| `tests/db/test_review_disagreements.py` | A renamed class's items are not listed. With the old name reused by an active class, an item of the renamed class whose detector says the old name **is** listed. Plan test of the two `EXISTS`. |
| `tests/db/test_migrations.py`, `tests/db/_schema_head.py` (`HEAD`), `tests/db/test_schema_matches_plan.py` with its plan helper | 0112 up, twice, down. |
| `tests/db/test_class_rename_repair.py` (new) | Seeds: renamed class with claims (recorded), merged class (not recorded), reused name with rows before and after the new class (recorded), a `via = 'combined'` row with an index as hint (refused). A run stopped mid-way resumes. A second run changes nothing. With no queue settings the step leaves one `queued` rebuild per repaired project and raises nothing. An active rebuild is not marked. After the job the items show the renamed class. Plan tests of the two batch reads. |
| `tests/curation/cross_project_leak/_pg_rows.py`, `src/db/table_use.py` | The new table, as revision 0102 did for its tables. |

## 9. Wire, docs, changelog, upgrade note

- **Wire, additive.** `former_names: list[str]` on `RegistryClassEntry` (class routes, export snapshot
  `class_registry.json`). `class_unresolved: bool` on the item record. `make contracts` in the same commits.
  `npm run check` in `frontend/`, whose types are generated.
- **What the user sees for an unresolved item.** No class, and the item stays locked. The API says
  `class_unresolved`. The rebuild and the repair log the count. **No screen shows the reason in this fix**: a
  badge is a new screen element and the release scope is frozen. The user guide and the upgrade note say so
  and give the by-hand fix. A local note for the next release asks for the badge.
- **Import of an export snapshot.** Former names in a snapshot are read and not used.
- **Claim payload.** `holdout_frozen.machine_class` gains the optional `class_id_hint`. Old rows parse.
- **User guide.** `docs-site/docs/cropwright/user-guide/classes.md`, "Renaming a class": labels stay. A
  detector's old label feeds the renamed class unless a class with the old name exists. A new class may take
  the old name and old labels do not move to it. A renamed region class is created again under the profile's
  name. An item whose class cannot be known shows no class.
- **Developer docs.** `docs-site/docs/developer-guide/data-model.mdx`, `storage-record.mdx`.
- **Changelog**, `### Fixed` of the top release: renaming a class no longer loses the class of its items, and
  labels no longer move to a new class that takes the old name. Under `### Changed`: after the upgrade, labels
  that had moved to a class that reused an old name return to the renamed class.
- **Upgrade note** (`docs/releases/upgrade_0.7.0_to_0.8.0.md`): the repair runs after the schema upgrade, in
  batches, and never stops an upgrade. It queues one recompute per repaired project. Labels may move back as
  above. The table of section 5 in user words. The combine limit of section 4.
- Run `.venv/bin/python scripts/docs/check_docs_vs_code.py` after the doc edits.

## 10. Lane, commits, checks

**One lane**, one worktree, one agent (Sonnet). About 45 files, 1,500 to 1,800 changed lines with tests. The
parts share the resolver, so splitting would only add merges.

New files: `src/db/repos/class_former_names.py` (`record_rename`, `former_names`, `delete_for_project`,
`copy`), `src/db/repos/class_rename_repair.py`, `src/services/classes/rename_repair.py`,
`src/db/migrations/schema_0112/`, `versions/0112_class_former_names.py`, and the new test files.

Every function arrives with its production caller and its plan test, because `check_vulture.py` and
`check_plan_coverage.py` refuse otherwise.

1. `fix(db): record former class names`. Revision 0112, model, setting key, `class_former_names.py`,
   `update_class`, `read_registry`, `copy_registry`, `load_registry`, `former_keys`, and the resolver with it
   (`resolve`, `MachineClass` hint, borrowed hint, flag, old tests, 15a text), so no field is unread. Schema
   test files, `table_use.py`, leak rows, `class_unresolved` on the wire, contracts.
2. `fix(curation): a detector label feeds the renamed class`. `class_of_label`, `snapshot_of`, ingest,
   adoption, seed, `ensure_class(accept_former)`, open vocabulary, `former_names` on the wire, contracts.
3. `fix(curation): combine reads source labels by their class`. `Rename`, `renamer`, `PageContext`,
   `_moved_as_class_set`, `map_negative_for`.
4. `fix(curation): compare labels by class, not by name`. `review.py`, audit, the two twins, probe scope,
   `_target_suggestion`.
5. `fix(curation): reviewed negatives follow a renamed class`. The two export files.
6. `fix(curation): no list index as a class id hint`. `combined_opinion`.
7. `fix(db): repair classes renamed before the fix`. The repair step, its repository, `post_upgrade`, the
   rebuild's count.
8. `docs: class rename keeps labels`.

Light checks the lane runs: `.venv/bin/pre-commit run --files <touched files>` per commit. Single offline
test files with `nice -n 19 .venv/bin/python -m pytest <file> -q --no-cov`. `make contracts-check` after
commits 1 and 2. The docs checker after commit 8. No database, no compose, no full suite.

Standards and their checks: SQL only in repositories (layering hook). No query per row. An index and a plan
test per query. Expand only, one head, round trip. `project_tx` for project queries. No dead code or shim.
Contracts in the same commit. Fail closed (rows 4, 5, 9, 11 to 16).

## 11. Not determined

| Open point | How to find out |
|---|---|
| How long a rebuild of a very large project takes | It runs in 600 s slices, which spend no attempt. Measure on the release dump. |
| The name of the check constraint on `deployment_settings.key` | Read the model and the revision that last changed the list. |
| The caller of `_moved_as_class_set` and of the probe row builder, for the new arguments | `rg -n "_moved_as_class_set\|probe_classes" src`. |
| Whether vulture flags a dataclass field or a wire field read only by tests | Run the hook on commit 1. |

## 12. Checks only a database run can settle (the coordinator's wave)

1. The `db` tests of section 8, then the rest of the `db` tier once, the offline suite once, the guard tests.
2. Time of revision 0112 and of the repair's batch reads on the database dumped from the last release.
3. Plans of the new queries as the application role.
4. Row security on the new table.
5. Deleting a project and `copy_registry` with the foreign key that has no cascade.
6. `db-migrate` with no queue settings: ends normally, leaves the rebuild `queued`.
7. The reaper sends the queued rebuild, and the rebuild heals a repaired project.
8. A rebuild of the largest project inside its limits.
9. One live check on a test stack: label, rename, re-detect, merge, export with a negative. The class holds.
10. `npm run check` and `npm run build`. `.venv/bin/pre-commit run --all-files` before the merge.

## 13. Review applied

| Item | Outcome |
|---|---|
| R1 queueing fails `db-migrate` | Applied (section 5): outbox start with no send, errors logged and never raised, busy case, a lasting mark in `deployment_settings`. |
| R2 combine guesses | Applied (section 4, `renamer`, `_moved_as_class_set`, test in section 8). Extended to `map_negative_for`. |
| R3 hintless jump after merge or deprecation | Applied (section 3 step 2, rows 13 to 15). Rows 16 to 18 added. |
| R4 time test | Applied (section 5): dropped. Proof and refusals listed. Combined rows told apart by `via`. Changelog and upgrade note say labels move. |
| R5 "shown as unresolved" | Applied differently: the flag is set and served on the wire and counted in logs, and the reviewer's optional borrowed hint is taken. No screen in this fix, said plainly in the summary and section 9. |
| R6 review queue hides real disagreements | Applied (section 4, test in section 8). |
| R7 missed readers | Applied, all six, in commits 2, 4 and 5 through `class_of_label` and `resolve`. |
| R8 detector recreates a merged class | Applied (`class_of_label` follows the merge chain. Deprecated end blocks). |
| R9 locks during the scan | Applied differently: the backfill left the revision and runs after it, in batches, bounded, resumable, logged. Lock text corrected. Old API note added. |
| R10 combine mapping by name during a run | Not applied: not caused by this fix and it reaches into planning code. Written as a known limit (section 4, upgrade note). |
| R11 commit order and hooks | Applied (section 10): callers arrive with functions, `explain` and `plan_of` named, schema test files listed, the index point is moot (no second index), `tests/unit` removed, `combined_opinion` has its own commit, the backfill is no longer in the revision. |
| R12 small corrections | Applied: downgrade text, row 10 reason, offline sentence removed, region class in the user guide. |
| Code review of the built fix | Applied: the borrowed hint (section 3), the two passes, the time budget and the revision bump (section 5), one disagreement rule in SQL, two retired holders unresolved. Not applied: stopping the old services when `openprocessor start` finishes an interrupted upgrade; instead only a rebuild of this version marks a repaired name read (section 5). |
