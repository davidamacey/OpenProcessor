# Fold oracle

The verified behaviour of the Python fold (storage step 1, `int/storage` at `0d9412024`), frozen as data
so the Rust fold can be tested against it. Do not edit by hand. The files are frozen: the exporter and the
document world it ran are gone, and the full 2,000 seeds are not kept. `manifest.json` holds the sha256
of every file and the counts, and `tests/domain/test_fold_recorded.py` checks them.

21 November 2026: 35 steps of `sequences_000.json` and `sequences_001.json` were re-recorded by hand (script, not exporter): `vlm_suggestion_name`
and the derived `vlm_suggestion_dismissed`, where a VLM answer on an `open_vocab_target` item differs from the target class (a suggestion) or agrees with it (none).
The fold had lost that rule; it was restored in `fold_class.machine_class`. No other value changed.

22 November 2026: `state.region_label_source` was re-recorded (script, not exporter) in every step of `sequences_000.json`, `sequences_001.json` and the
truth-table files: `human` or `import` once a person's or an import's region claim exists, else `null` (it was `null` everywhere because the fold had lost
the rule; `training_candidates` reads `region_label_source IS NOT NULL` as "a person labeled the region"). It is derived in `fold_boxes.fold_boxes`. No other value changed.

## Encoding (the same in every file)

* Every dataclass or payload is a JSON object with **all** its fields present. `None` is `null`.
  A field is never left out, so "missing" has no meaning.
* An enum is its string value. A tuple, list, set and frozenset is an array (sets are sorted by their
  JSON text). A Python dict is an object (keys are strings).
* A datetime is UTC, text `YYYY-MM-DDTHH:MM:SS.ffffffZ` (always six fractional digits).
* A box is `[x1, y1, x2, y2]`, floats in `[0, 1]`. Floats are shortest round-trip decimals; compare
  with `==` after parsing as f64.
* Ids are as on the wire: `crop_id` and `box_id` strings, `photo_key`, `claim_id`, `class_id` integers.
* An act is `[name, arg, ...]` exactly as `tests/domain/world_acts.py` builds it (nested boxes and
  lists are arrays).
* Files with many records have one record per line inside `"records":[...]`, and are split into
  `name_000.json`, `name_001.json`, ... below 9 MB each (`part`, `parts` in the header).

## Files

| File | Content |
|---|---|
| `sequences_NNN.json` | Act sequences of the differential test and the fold after every step. **A covering subset** (`manifest.json` `complete: false`): 387 of the 2,000 seeds; the full set (all 2,000) is outside the repository. |
| `truth_table_NNN.json` | Every history of up to three acts of the 15-act alphabet of `test_fold_truth_table.py`, for both classifier starts (7,230 rows), with the fold and every lock predicate after the last act. |
| `claim_match.json` | The calls `match_items`, `match_boxes` and `RegistrySnapshot.resolve` make in `tests/domain/test_claim_match.py`, with inputs and results. |
| `result_tables.json` | Every table of `RESULT_SPECS`: upsert key, order, and whether a write to it can change an item's rank. |
| `apply_outcomes.json` | The calls of `tests/storage/test_apply_offline.py` as data: inputs and the fields of `ApplyOutcome`, the order of repository calls, the lock key lists and the ranks stored. |
| `0010_storage_record.sql` | Revision `0010_storage_record` (down revision `0009_ingest_retry_at`) rendered offline for PostgreSQL. |
| `manifest.json` | sha256 and size of every file, counts, source commit. |

## `sequences_NNN.json` and `truth_table_NNN.json`

Header (first keys of the file object): `schema` (one line), `settings`, `registry`, `subset` or
`predicates`, `part`, `parts`, then `records`.

* `settings`: `{primary_detector_name, precedence: [string], human_detector_name, human_detector_version,
  confusables: [[string, string]]}`, the `FoldSettings` every step is folded with.
* `registry`: `{classes: [{class_id, name, active, merged_into}]}`, the class registry of every step.

A **sequence record**: `{seed, classifier, stopped, steps}`. `classifier` is `null` or `"van"`: the
sequence starts with a classifier opinion of that class (`confidence 0.9`, outcome `model`), or none.
`stopped` is `null`, or `"refusal_mismatch"` when the last step is one the Python document world
refused and the fold did not (or the reverse): the sequence ends there, as in the differential test.
A **step**: `{act, applied_act, refused, inputs, state, boxes, conflicts}`.

* `act`: the act as the generator made it. `applied_act`: the act as the fold was given it: a person
  points at a box on the screen, so the box index was translated to the index of the box drawn there.
* `refused`: the fold refused the act (a route would answer 422); the state is that of before.
* `inputs`: **everything the fold read after this act**, complete, so a test needs no driver:
  `ItemInputs` = `{item: {crop_id, photo_key, created_at, box_seq, geometry_seq, region_seq}, frame,
  detections: [{analyser_kind, analyser_name, analyser_version, bbox, created_at, class_name,
  confidence, proposal_name, import_id, analyser_id}], opinions: [{source, analyser_name, outcome,
  created_at, class_name, class_id_hint, confidence, confidence_cat, proposed_class, raw_class,
  empty_reason, op_id, import_id, analyser_id}], region: null | {status, verifier, set_complete,
  detected_at}, boxes: [{box_id, bbox, state, region_seq, score, detector, detector_version, source,
  bbox_correct, confidence, rejection_reason, detected_at, text: null | {text, source, choice,
  disagreement, confidence, fold}}], claims: [Claim]}`.
* `Claim`: `{claim_id, at, actor_kind (human|import|combine), actor, op_id, kind, subject, payload,
  withdraws_claim_id}`; `subject`: `{kind, photo_key, crop_id, box_id, bbox, machine_bbox, frame,
  pair_id}`; `payload`: the fields of the kind's model in `src/domain/claim_payloads.py`
  (`PAYLOAD_MODELS[kind]`), extra keys forbidden. `claims` is the whole claim log of the item, withdraws
  included, in `claim_id` order.
* `state`: the `ItemState` the fold produced (`src/domain/fold_state.py`: every field, the
  class name resolved from the registry, `import_ids` an array, times as above).
* `boxes`: `[BoxState]` in order (`ordinal`); `conflicts`: `[{crop_id, kind (locked_conflict|
  combine_conflict), claim_id}]`.

**The oracle is `fold_item(inputs, registry, settings) == (state, boxes, conflicts)`** for every step.

A **truth-table row**: `{row, classifier, acts, stopped, step}`. `acts` is the whole history (1 to 3
acts), `step` is the step after the last act, with one more key `predicates`: `p_is_locked_class,
p_is_human_deleted, p_has_human_geometry, p_has_import_geometry, p_is_locked_geometry, p_is_locked_item,
p_is_human_owned_item, p_pinned` (booleans) and `p_is_locked_box` (one boolean per box of `boxes`),
read off the folded state as `tests/domain/fold_recorded.py: fold_predicates` does. Rows of shorter
histories are the earlier steps of longer ones, so each step is stored once.

## `claim_match.json`

`{cases: [...]}`; each case has `case` (index), `test` (the step-1 test that made the call), `function`
and `result`:

* `match_items`: `photo_frame`, `detections: [{crop_id, bbox}]`, `claims: [Claim]`;
  result `{matched: {group_id: detection_id}, created: [id], dormant: [id], frame_mismatch: [id],
  new_detections: [id]}`.
* `match_boxes`: `claimed: {box_id: [bbox or null]}`, `machine: [{box_id, bbox}]`;
  result `{claimed_box_id: machine_box_id}`.
* `registry_resolve`: `registry`, `name`, `hint` (int or null); result `{class_id, name}` or `null`.

## `result_tables.json`

`tables: [{table, order, key: [column], model, rank_changing, rank_neutral}]`. `order` is the parents-
first order an upsert writes in. Exactly one of `rank_changing`, `rank_neutral` is true.

## `apply_outcomes.json`

`cases: [{case, runs: [run]}]`; a run: the state of the recorded repository before (`existing_items`,
`stored_ranks` as `{item_key: rank}`, `loaded` as `{item_key: ItemInputs}`), the call (`claims`: claim
drafts `{actor_kind, actor, op_id, kind, subject, payload, withdraws_claim_id}` (a Claim without
`claim_id` and `at`); `results: [{table, rows}]`; `item_keys`;
`photo_scope`) and what happened: `outcome` (`appended, locked, missing, vanished, state_rows_written,
conflicts, ranked_together`), `calls` (the repository calls in order), `locked_with` (the key lists of
each `lock_items`), `state_ranks` (rank of each stored item state), `deleted`.

## `0010_storage_record.sql`

`alembic upgrade 0009_ingest_retry_at:0010_storage_record --sql`, rendered for PostgreSQL in Alembic's
offline mode (`MigrationContext.configure(as_sql=True)`), inside `BEGIN; ... COMMIT;`. The repository's
`src/db/migrations/env.py` refuses `--sql` on purpose, so the revision's own `upgrade()` is run
against the offline context by the exporter. The offline renderer escapes `%` as `%%` for the driver;
the file has them restored to `%` (the PL/pgSQL `RAISE` placeholders).

## What is not here

`claim_kind` values the generators never produce: `item_drawn`, `class_moved`, `needs_new_class`,
`audit_sampled`, `combine_conflict`, `duplicate_verdict`. The sequences never contain them, so this oracle
does not test them (it is frozen, not extended).
