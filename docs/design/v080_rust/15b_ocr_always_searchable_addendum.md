# Plan 15b: copy text is whole-photo text, always kept and always searchable (addendum to plan 15)

Status: **built with plan 15, merged. Open: none of its own; the open items are plan 15's.** Written 12 Dec 2026 against `int/v080` at `d42f7fa2f6` (worktree
`.claude/worktrees/int-v080`), while PV0 (`lane/v8-pv-schema`, revisions `0081` and `0082`) was merging. Read plan 15
(`15_plates_vehicles_privacy_plan.md`) first; this file changes it where section 5 says, and adds one lane (section 6).
Marks: **[E]** read in the code at that commit (file:line given), **[P]** this plan's design, **[U]** unknown until the
lane reads it (the lane runs the `rg` given and stops if the answer changes the card). Lines move: the lane re-finds
every site with the `rg` of section 3 before it edits.

---

## 0. The user's job, and the owner's decision of 12 Dec (binding)

A detector finds the objects in a person's photos; the person searches, labels and trains on them. The text reader
reads the **whole photo**; a plate reader reads the plates the plate detector finds on vehicles. The owner, 12 Dec:
"just run all the models by default and the user can disable models that they do not want to run on the future
imports and processing ... we want all the models working, we want the data searchable and we want the user to have
power to turn on or off the details, and the whole OCR on plates limitation is stupid, the OCR will do the whole image
and if we have license plate who cares, it is only when we sort and display it is when it gets classified in the plate
search and sort feature."

## 1. The new rule, in plain words [P]

1. **Every model runs by default.** Each one has a per-library switch that turns it off for *future* imports and
   processing (the processing choice of plan 10, and the plate switch of plan 15 section 4.1). Faces, plates, text and
   objects are separate switches; no switch turns another on or off.
2. **Copy text is whole-photo text.** The text reader's lines (`text_lines` with no item) are always stored, always
   served by copy text (`GET {L}/photos/{image_id}/text` and the info panel), and always part of the photo's word-search
   document, **including a line that lies on a plate box**. No plate setting removes, hides or filters a line, in a
   library or in a workspace, at write, read, search, purge or retention time.
3. **The general word search reads every text of the photo**: title, caption, keywords, copy text, and the text the
   plate reader stored on the photo's boxes. It is one document under one weight, with one query function and no
   plate argument. The plate mode does not narrow it.
4. **"Plate text" settings govern only the plate feature and the display:**
   - the plate mode (`plate_mode` `raw` / `off` of the privacy row, with the ceiling `OP_PLATE_TEXT_MAX_MODE`) is the
     plate switch: `off` means the plate models do not run on new photos and videos, and the plate feature is off: the
     Vehicles analyst, the Plate text filter and the plate part of the typed search (`plate_text_filter`), the plate
     groups, the readings route and the reading edits refuse or answer empty, as they do today;
   - the display actions (`show`, `blur`, `hide` per surface, plan 15 section 4.2) decide how plate pixels and the
     plate reading overlay are drawn in the app, and what the burned copies of plan 15 sections 4.10 to 4.12 cover.
     They never remove or hide copy text and never change search results;
   - shares and exports keep their own `include_plate_text` switch for plate *readings*. Shares serve no copy text at
     all today [E: `src/services/sharing/views.py:402`, only `shared_plate_text`], so nothing changes there.
5. **Purge and retention of plate text** remove what the plate models stored (readings, box text, reading claims,
   crop lines, the fragment copy, and the document positions those readings made). They never delete a copy-text line.
6. **What "off" does to readings already stored** is plan 15's rule (the purge on a turn to `off`) until the owner
   answers question 1 (section 9). Either way, between `off` and the purge the stored readings are word-searchable:
   the word search is not plate-gated any more.

Not changed: plan 15's burned-in blur for shares and files that leave (sections 4.10 to 4.12, approved), the display
actions, the look-alike keys, the analyst, following, `include_plate_text`, and workspace dataset exports.

---

## 2. What implements the old limitation today [E]

Two chapter-18 lanes (released in v0.7.0, so their revisions are history and are not edited in place):

- **Lane c-ceilsearch, revision `0067_plate_search_weight`** (commit `b727a208cf`, merge `f081916fee`): the box text is
  stored in `photo_search.doc` under tsvector weight `C`; `op_photos_matching(query, plates)`, `op_search_query` and
  `op_search_doc` drop weight `C` while the effective plate mode is `off`; every word-search reader passes a `plates`
  flag read from the mode.
- **Lane c-ceilsearch2, revision `0068_plate_line_search`** (commits `e58bd2aa52`, `c79c10c7ab`, `ee2edc3264`, merge
  `70a29a3622`): a copy-text line that lies at least half inside any stored box (`src/db/repos/line_on_box.py`,
  `LINE_OVERLAP = 0.5`) is left out of the document in every mode; a moved box rebuilds the document.
- **Older (chapter 5), still live:** the purge's sink S5 deletes copy-text lines on a box (in a library too), and so
  does every retention run (it calls the same chunk); a workspace whose profile marks plate text, while `off`, has the
  lines on its boxes deleted at every box write (`plate_text_scrub.scrub_marked_lines`) and hidden from copy text
  (`lines_hidden`).

---

## 3. Inventory (file:line at `d42f7fa2f6`)

Find them again with:

```bash
rg -n "plate_text_searchable|lines_hidden|scrub_marked_lines|remove_lines_on_boxes|drop_overlapping_lines|DROP_OVERLAPPING_LINES|line_on_box|LINE_ON_BOX|LINE_OVERLAP|PLATE_TEXT_WEIGHT|op_search_doc|op_search_query|search_plates|:plates|hide_marked|WHERE_LINE_ON_BOX|WHERE_OBJECT_TEXT|lines_removed|plate_text_scrub" src scripts tests docs docs-site CHANGELOG.md SECURITY.md
```

### 3.1 Code (19 files in the lane, 2 of them deleted; 1 more handed to PV1)

| # | Site | What it does now | Change |
|---|---|---|---|
| C1 | `src/db/queries/item_filter/scope.py:57-60` | field `plate_text_searchable: bool = False` | delete the field |
| C2 | `src/db/queries/library_filter/text.py:9-10, 33-39, 48` | `matches(words, scope, b)` binds `scope.plate_text_searchable` as a second argument | `matches(words, b)` with the one-argument call; `condition` does `del scope` again; module docstring loses the weight sentence |
| C3 | `src/db/queries/library_filter/exclusions.py:555-557` | text exclusion rule binds the flag | one-argument call |
| C4 | `src/db/repos/core_reads.py:94-97, 107, 112, 125, 346, 351, 361, 376, 388` | `_MATCHES` with `:plates`, `_DOC = op_search_doc(...)`, `plates` parameter of `ocr_hits` / `ocr_total` | `_MATCHES` one argument, ranks read `ps.doc`, drop the parameter and bind |
| C5 | `src/db/repos/library_search_reads.py:35-48, 60, 66` | `:search_plates` in match and `ts_rank_cd(op_search_doc(...))` | one-argument match, rank over `ps.doc`, drop `plates` |
| C6 | `src/services/core_search.py:46, 398-405` | reads `plate_text_searchable`, passes `plates=` | delete the import, the read and both arguments |
| C7 | `src/services/library/query.py:90, 286` | fills `plate_text_searchable` per request | delete |
| C8 | `src/services/library/search.py:311` | `plates=scope.plate_text_searchable` | delete the argument |
| C9 | `src/services/curation/plate_text_mode.py:10, 75-84, 110-115, 147, 149` | `lines_hidden`, `plate_text_searchable` and their `__all__` rows | delete both functions and rows; docstring line 10 says copy text is never held back |
| C10 | `src/db/repos/search_copy.py:1-24, 33, 44-55, 62-87, 94-120, 123-135, 138-149` | weight `C` on box text, `_LINE_ON_STORED_BOX` exclusion, `WHERE_LINE_ON_BOX`, `WHERE_OBJECT_TEXT`, `PLATE_TEXT_WEIGHT` | one `to_tsvector` over `concat_ws(' ', title, caption, kw.names, tx.body, bx.body)`; the `tx` lateral is `tl.item_key IS NULL` only; delete `PLATE_TEXT_WEIGHT`, `_LINE_ON_STORED_BOX`, the `.replace` hack and the `weight`/`line_on_box` format keys; **move** `WHERE_OBJECT_TEXT` and `WHERE_LINE_ON_BOX` byte for byte into the migration modules that use them (M2, M3); docstring states rule 3 |
| C11 | `src/db/repos/line_on_box.py` (whole file) | the line-on-box predicate | **delete** once C10, C12, C13 are done |
| C12 | `src/db/repos/library_photo_reads.py:19, 95-106, 293-311` | `TEXT_LINES_SQL` hides lines on a box when `:hide`; `photo_text_lines(..., hide_marked=)` | statement without the `NOT (... :hide ...)` clause, no `share` bind, no `hide_marked` parameter; comment names only `ix_text_lines_photo_key` |
| C12b | `src/services/library/photo_text.py:6-9, 18, 57-65` | `_visible_rows` asks `lines_hidden` and passes `hide_marked` | read every line; the docstring says copy text is never held back; `info_text` and `photo_text_lines` keep their signatures (PV2's `photo_detail.py` calls `info_text`) |
| C13 | `src/db/repos/plate_text_purge.py:1-10, 20, 34-55, 132-133, 145-150, 159, 296` | `DROP_OVERLAPPING_LINES`, `drop_overlapping_lines`, the `lines` count in `CHUNK_COUNTS`, sink `'lines'`, `share` bind | delete the statement, the function, the `lines` subquery, the sink and the bind; docstring names S1 to S4 and the document refresh |
| C14 | `src/services/curation/plate_text_scrub.py` (whole file) | `holds_boxes`, `remove_lines_on_boxes`, `scrub_marked_lines` | **delete** |
| C15 | `src/services/record/apply.py:10-13, 50, 151-152` | every box write ends with the scrub | delete the import and the two lines; docstring keeps only the library refresh sentence |
| C16 | `src/services/curation/plate_text_purge.py:26-29, 53, 78, 162` | S5 bullet, `remove_lines_on_boxes`, move `lines_removed` | delete the import, the move and the call; the bullet says the documents are rebuilt without the scoped readings and copy text stays |
| C17 | `src/services/curation/plate_text_gate.py:58-66` | `SEARCH_CLAIMS` holds `BOX_MOVED` (added only because a moved box changed which lines were excluded) | remove `BOX_MOVED`; comment back to "what a photo's boxes read as text" |
| C18 | `scripts/purge_plate_text.py:8-9` | docstring lists "the whole-photo lines on a box" | drop that item; add "copy text is not plate text and stays" |
| C19 | `src/services/curation/plate_text_words.py:21, 99-102, 119-124` | `off` help "No text is read, stored, shown, searched or exported"; switch and turn-off help | **not in this lane**: PV1 owns the words (it moves them to `src/domain/privacy_words.py`); the sentences PV1 must write are in section 5, row S9 |
| — | not changed, checked | `src/services/sharing/views.py:402-411` (share readings gate), `plate_text_filter.py`, `plate_readings.py`, `plate_text_groups.py`, `region_text_search.py`, `region_text_reread.py`, `region_text_vote.py`, `_crop_params.py:237`, `export_source.py`, `export_single_class.py`, `item_records.py:614`, `wire_record.py:160`, `processing_view.py:170`, `plate_job.py`, the erasure catalogue (`PLATE_TEXT_TABLES` holds no copy-text table; `text_lines` rows go only with their photo or video frame) | the plate feature's own gates and the ingest path (the OCR branch has no plate knowledge, `src/services/engine_inference.py`); they stay |

### 3.2 Migration (3 files)

| # | Site | Change |
|---|---|---|
| M1 | new `src/db/migrations/versions/00NN_copy_text_searchable.py` + `src/db/migrations/schema_00NN/{__init__,apply}.py` | NN = the next free number at merge time (`0083` after PV0's `0082`; the coordinator renumbers if plan 14 TK11a lands first; one head, `tests/db/_schema_head.py`). Upgrade: call `schema_0067.apply.downgrade_all()` (restores `op_photos_matching(tsquery)` with 0024's body, revokes it from `PUBLIC`, drops the two-argument form and both helpers: exactly the SQL 0067 already holds, so nothing is duplicated); then `op.execute(rebuild_sql(SEARCH_CONFIG, scope=REBUILD_SCOPE))` where `REBUILD_SCOPE` is `WHERE (<0067 object-text EXISTS>) OR (<0068 line-on-box EXISTS>)`, built from the two moved constants. Downgrade: run 0067's function steps (`QUERY_FUNCTION`, `DOC_FUNCTION`, the two-argument `op_photos_matching`, its revoke, the drop of the one-argument form) without its rebuild; the documents stay as they are (as 0068's downgrade does). `SET LOCAL lock_timeout` as 0079 and 0082 do [U: `rg -n lock_timeout src/db/migrations/schema_0082`] |
| M2 | `src/db/migrations/schema_0067/apply.py:38, 89` | imports `WHERE_OBJECT_TEXT` from `search_copy`; the constant moves here, its SQL text byte-identical |
| M3 | `src/db/migrations/schema_0068/apply.py:16, 21` | imports `WHERE_LINE_ON_BOX`; the constant moves here with the line predicate written out literally (the text `line_on_box(str(LINE_OVERLAP))` produced at `d42f7fa2f6`), byte-identical |

Why a migration and not a backfill job: the repository's mechanism for remaking derived search documents is a
revision that runs the writer's own `search_copy.rebuild_sql` as the owner role over a scope (revisions `0022`,
`0067`, `0068`; the installed-database catch-up of `0040` may replay it, and a document that would not change is
not written, so the step is idempotent). The query functions must change in the same transaction as the documents,
or the restricted query would meet unrestricted documents. Replaying 0067 and 0068 on a catch-up now writes the new
documents through the current `rebuild_sql`, which is the final state, so their replay stays correct.

### 3.3 Tests (27 files)

Red first means: the test fails on `d42f7fa2f6` and passes after the change. Every deleted or renamed test id gets a
row in `tests/parity/ledger/v8-pv-ocr-open.tsv` (format in `tests/parity/ledger/README.md`; the pre-commit hook
`check_parity_ledger.py` enforces it): `python: <new id>` where a new test takes the assertion over, `gone: plate
settings no longer limit copy text or the word search (plan 15b, owner decision 12 Dec 2026)` where the behaviour is
removed on purpose.

| # | File | Pins the old rule at | Change |
|---|---|---|---|
| T1 | `tests/db/test_plate_search_mode_db.py` (DB tier) | 95-178 (weight restriction, 10 tests), 187, 196, 201, 212, 218 | `git mv` to `tests/db/test_word_search_all_text_db.py` and rewrite (**pending wave run**): a typed plate finds its photo by its copy line and by its reading with the mode `raw`, `off` by row and `off` by ceiling; a line on a box with no reading is in the document; a moved box leaves the document unchanged; the revision rebuilds exactly the documents that change (the `xmin` check of line 218 kept); upgrade leaves one `op_photos_matching(tsquery)` and no helper, downgrade restores them. Ledger rows for all 15 old ids |
| T2 | `tests/library/test_plate_text_search_mode.py` | 32-90 (7 tests) | delete; new **red-first** `tests/library/test_word_search_all_text.py`: the writer's statement holds no `setweight(` and no `box_norm`; the text filter and the exclusion rule bind one value and call `op_photos_matching` with one argument; `_ocr_hits_sql` ranks `ps.doc` and binds no `:plates`; `ranked_words_sql` binds no `search_plates`; `FilterScope` has no `plate_text_searchable`. Ledger rows |
| T3 | `tests/services/test_plate_text_scrub.py` | whole file (8 tests) | delete with the module; ledger `gone:` rows |
| T4 | new `tests/test_no_plate_line_rule.py` (**red first**) | | a guard over `src/` outside `src/db/migrations/`: no module names `line_on_box`, `lines_hidden`, `plate_text_searchable`, `op_search_doc`, `op_search_query`, `search_plates` or `PLATE_TEXT_WEIGHT`; `src/db/repos/line_on_box.py` and `src/services/curation/plate_text_scrub.py` do not exist. It keeps rule 2 from coming back by a side door |
| T5 | `tests/library/test_photo_text_lines.py` | 121, 131, 147, 275 | 121 and 131 become one **red-first** test: every line is served, in a library and in a workspace whose profile marks plate text, whatever the row or the ceiling (the fake read is asked with no hide flag); 147 keeps its assertion that the info panel and the route read the same rows, without `admitted`; 275 (DB) becomes "a line on a plate box is served" (**pending wave run**). Ledger rows for the renamed ids |
| T6 | `tests/library/test_search.py` | 76-93, 200-236 | the fake `ranked_words` takes no `plates`; delete the `plate_text_searchable` parametrisation and the `LibraryScope().plate_text_searchable` assertion; lines 228-229 assert the one-argument call and `ts_rank_cd(ps.doc,` |
| T7 | `tests/library/test_search_words_db.py` | 17, 53, 70-87 | no `PLATE_TEXT_WEIGHT`, no `plates=`; the helper document is the writer's own unweighted statement (**pending wave run**) |
| T8 | `tests/services/test_plate_text_gate.py` | 215 | `assert not gate.changes_box_text([], [moved_box()])` (**red first**), comment: a moved box changes no text |
| T9 | `tests/services/test_plate_text_purge.py` | 101, 107-133, 149, 603-620 | no `remove_lines_on_boxes` recorder, no `lines` in the order or the totals, no `lines_removed`; **red first**: `'lines' not in rows.SINKS` and `'lines_removed' not in purge.MOVES`. Test 107 is renamed `..._empties_and_refolds_in_that_order` (ledger `python:` row) |
| T10 | `tests/db/test_plate_text_purge_db.py` | 5, 139 | the whole-photo line on a box is still in `text_lines` after the purge and still finds the photo by word search; no `lines_removed` (**pending wave run**) |
| T11 | `tests/db/test_plate_text_purge_library_db.py` | 9 | same as T10 for the library world (**pending wave run**) |
| T12 | `tests/db/test_plate_text_purge_plans.py` | 24, 180-185, 276 | delete the scrub plan test (180, ledger `gone:`); no `share` bind |
| T13 | `tests/db/test_plate_text_canary.py` | 6, 70-79, 352-375 | the copy-text line on a box carries a second marker of its own (the copy-text control); before and after the purge it is in `text_lines` and `photo_search`, and the plate marker is gone from every table. `STORING` keeps `public.text_lines` only if a crop line carries the plate marker [U: `rg -n "crop" tests/db/test_plate_text_canary.py`] (**pending wave run**) |
| T14 | `tests/db/test_core_library_plans.py` | 293-303 | drop the `plates` parametrisation |
| T15 | `tests/db/test_library_index_plans.py` | 157, 231-241 | one-argument calls; drop the `plates` parametrisation |
| T16 | `tests/db/test_library_photos_plans.py` | 22, 99 | no `LINE_OVERLAP` import, no `share` bind |
| T17 | `tests/db/test_library_places_plans.py` | 111 | no `search_plates` |
| T18 | `tests/db/test_exclusion_plans.py` | 156 | no `plates` |
| T19 | `tests/library/test_core_exclusions.py` | 76, 92 | no `plates=` |
| T20 | `tests/library/test_core_reads.py` | 171, 174 | no `plates=` |
| T21 | `tests/curation/cross_project_leak/test_definer_reads_isolation.py` | 49-50, 137-143 | the case calls `op_photos_matching(to_tsquery(...))`; `LIVE_SIGNATURES` takes the signatures of 0024 less 0047's drops as they are (0067's replacement is undone) (**pending wave run**) |
| T22 | `tests/library/test_plate_text_privacy_closure.py` | 116-131 | stays: it proves the ceiling closes the plate filter and the plate part of the typed search, which is the plate feature. Docstring only: "the plate filter and the plate part of the typed search" |
| T23 | `tests/db/_schema_head.py`, `tests/db/test_migrations.py` | | the new head |
| T24 | new `tests/storage/test_migration_00NN_copy_text_offline.py` (**red first**) | | the revision's upgrade calls 0067's `downgrade_all` and one rebuild whose scope is the union; the moved `WHERE_OBJECT_TEXT` and `WHERE_LINE_ON_BOX` equal their released text (the literals at `d42f7fa2f6`, written in the test) |
| T25 | new `tests/db/test_migration_00NN.py` (**pending wave run**) | | upgrade and downgrade on a seeded library: function signatures, helpers present only after downgrade, documents with a line on a box now hold the line, an untouched document keeps its `xmin` |
| T26 | `scripts/validation/ch5_plan_tests.txt:11` | | lists `test_plate_text_purge_plans.py`, which stays: listed for completeness, no change |

Not changed, checked: `tests/db/_plate_text_world.py:205` (it plants a `box_moved` claim: world data, still valid),
`tests/domain/test_library_rules.py:192` (matches `op_photos_matching\(` only), frontend e2e (no test asserts plate
search while off).

### 3.4 Docs (9 files, plus plan 15)

| # | Site | Change |
|---|---|---|
| D1 | `docs-site/docs/guides/plate-text.mdx:29-32, 51-52` | "Once reading is off, search no longer finds a photo by a plate" becomes: turning plates off stops reading new plates and turns the Vehicles screen and the Plate text filter off; text read from the whole photo stays searchable and in copy text. Limits: copy text is whole-photo text and is never hidden |
| D2 | `docs-site/docs/developer-guide/plate-text-dev.mdx:40-43, 44-49, 51-58` | delete the `lines_hidden` sentence and the weight-`C` bullet; state rules 2 to 5 with their code homes (`search_copy`, the one-argument `op_photos_matching`, the purge sinks S1 to S4) |
| D3 | `docs-site/docs/guides/privacy-and-location.mdx:80-83` | one sentence: plate-text purge never removes copy text |
| D4 | `docs/CURATION.md:642` | drop "and the photo lines on a box" |
| D5 | `SECURITY.md:326-328` | replace the sentence with: copy text is whole-photo text, stored and searchable in every mode; the plate-text purge does not remove it (`./openprocessor ocr purge` empties the core text index) |
| D6 | `CHANGELOG.md`, `## [Unreleased]` / `### Changed` | one entry: copy text and the word search no longer depend on plate settings; lines on a plate box are searchable and shown in every mode; the plate purge and retention keep copy text; revision `00NN_copy_text_searchable` remakes the affected documents; lines an earlier purge deleted come back only when the photo's text is read again |
| D7 | `docs/design/plate_reading_plan.md` 408-436 (section 2.4 "Decided ... both fixes"), 436-477 (section 2.5), 1062-1063 (G-14, G-15), 1068 (question 1) | a dated line at each: "Superseded 12 Dec 2026 by plan 15b (owner decision)"; G-14 and G-15 restated as section 7 says. History stays readable; nothing else is rewritten |
| D8 | `scripts/purge_plate_text.py` docstring | C18 |
| D9 | `docs/design/v080_rust/15_plates_vehicles_privacy_plan.md` | section 5 (applied by the coordinator when committing this file, so PV1 to PV14 read the corrected plan) |

Inventory size: 19 code files in the lane (2 deleted) and 1 handed to PV1, 3 migration places (1 new revision, 2
moved constants), 27 test files listed (26 changed; 4 new tests plus the ledger file, 2 deleted, 1 renamed), 9 doc
files, 12 edits to plan 15.

---

## 4. Order relative to plan 15's waves [P]

**Recommendation: one lane, PV0b `v8-pv-ocr-open`, started as soon as PV0 merges, before PV1 and PV5.** It runs beside
PV2, PV3, PV4a and PV6 (no shared file); **PV1 and PV5 start after it merges.**

Why one lane before them, and not folded into PV1 or PV5:

- PV1 owns `plate_text_mode.py`, `plate_text_purge.py` (service and repository), retention and the tests of the purge.
  PV0b deletes S5 from exactly those files. If PV1 wrote its video sink first and PV0b then removed S5, the purge
  would be edited twice and its tests rewritten twice; in the other order PV1 writes once into a purge with no S5.
- PV5 writes `docs-site/docs/guides/plate-text.mdx` (search kinds) and edits `tests/library/test_search.py`. After
  PV0b it describes the final split (word search reads everything, plate search is the feature) once.
- Folding it into PV1 makes the largest privacy lane larger by a migration, a deletion across the search layer and
  about 25 test files, all unrelated to the privacy routes; a reviewer reads a pure removal more safely on its own.
- Nothing else in waves B to E reads the removed names: `rg` of section 3 finds no reader in PV2, PV3, PV4a, PV4b,
  PV6 or later cards. PV2 owns `photo_detail.py`, which calls `photo_text.info_text`; PV0b changes only
  `photo_text.py` and its signature stays.

Cost: PV1 and PV5 start one short lane later. PV5 also waits on W2a, which runs while PV0 codes, so its delay is
small.

Shared files during PV0b's run: `docs-site/docs/developer-guide/plate-text-dev.mdx` (PV4a writes its own heading;
PV0b edits only "Privacy rules a change must keep"); `contracts/` (PV0b changes no wire model [U: `make contracts`
must report no change; if it does, commit it]); `tests/db/_schema_head.py` (one line; the coordinator resolves).

---

## 5. Exact changes to plan 15 (the coordinator applies them with this file)

| # | Plan 15 place | Change |
|---|---|---|
| S1 | section 0, item 1 (line 31) | "When it is turned off, nothing is read, shown or searched and what was stored is removed." becomes "When it is turned off, plates are not read in new photos and videos and the plate feature (Vehicles, plate search and sort, groups) is off; what was stored is removed by the purge (owner question 1 of plan 15b). Copy text is whole-photo text and stays searchable (plan 15b)." |
| S2 | section 1.5 (lines 154-155) | after "search weight C hidden while off (migrations 0067, 0068)" add "; removed by plan 15b (lane PV0b)" |
| S3 | section 4.2, "Faces on/off" (line 295) | "Turning plates off purges at once, as today." gains "(owner question 1 of plan 15b may change this to the faces rule)" |
| S4 | section 4.2, table row "feature off" (line 304) | the plate half reads: "`plate_mode` `off`: no plate read in new photos and videos; the plate feature is off; stored readings purged (plan 15b question 1); copy text and the word search unchanged" |
| S5 | section 4.2, "Text gate" (lines 317-320) | replace "Plate text in the analyst and in search is the feature itself: it is governed by the plate mode, not by the display action" with "Plate text in the analyst, the plate filter, the plate part of the typed search and the groups is the plate feature: it is governed by the plate mode, not by the display action. The general word search and copy text are governed by neither (plan 15b): a copy-text line on a plate box is served and searchable under every action; `blur` and `hide` cover pixels and drop the plate reading overlay only" |
| S6 | section 4.7, "Purge" (line 580) | add: "Sink S5 (copy-text lines on a box) was removed by PV0b; the purge never deletes a copy-text line." |
| S7 | section 4.7, "Search (PV5)" (lines 593-594) | "the word search weight C rule of 0067 is unchanged" becomes "the word search reads every text with no plate argument (plan 15b, revision `00NN_copy_text_searchable`)" |
| S8 | section 4.1, words of `video_plates` (line 268) | "cannot be searched or followed" becomes "cannot be found in plate search or followed" |
| S9 | PV1 card, Files | add: "the plate words move to `src/domain/privacy_words.py` with these meanings: `off` help 'Plates are not read in new photos and videos, and the Vehicles screen and plate search are off. Text read from the whole photo stays searchable.'; the switch help says plates are read by default and can be turned off for new imports; the turn-off help follows the answer to plan 15b question 1 (frontend fixtures `frontend/src/lib/plateText/wordsFixture.ts`, `frontend/e2e/fixtures/wire.py` and `PlateTextSettings.test.ts` follow in PV10)" |
| S10 | section 8, wave table and start conditions | new row "A2, PV0b `v8-pv-ocr-open`, PV0 merged"; PV1 start "PV0 and PV0b merged"; PV5 start "PV0 and PV0b merged and W2a reported" |
| S11 | section 8, shared files, "docs pages" row | `guides/plate-text.mdx`: "PV0b, then PV5, then PV7"; `plate-text-dev.mdx`: "PV0, PV0b, PV4a, PV4b (separate headings)"; `privacy-and-location.mdx`: "PV0b (one sentence), then PV1" |
| S12 | section 11, answers table | new row 11: "OCR and plates, 12 Dec: every model runs by default; switches act on future processing; copy text is whole-photo text, always stored and searchable; plate settings govern only the plate feature and display; burned-in share blur stays. Where it lands: plan 15b, lane PV0b, S1 to S11" |

Sections 4.9 to 4.12 (redaction serving, burned copies, video burn-in, share video) need no change: they cover pixels
and plate readings, never copy text.

---

## 6. Lane card: PV0b `v8-pv-ocr-open` (wave A2)

- **Model, effort:** Sonnet, high (a migration and a removal across the search layer; privacy-adjacent).
- **Start:** PV0 merged into `int/v080`. Worktree `.claude/worktrees/v8-pv-ocr-open` on `lane/v8-pv-ocr-open`, under
  the wave-7 common rules: light checks only; DB tier, compose, e2e and GPU rows are owed to the coordinator. Python
  through the main checkout's `.venv` by absolute path (or the worktree's link to it); never install anything.
- **First step:** read sections 1 to 3 of this file and plan 15 sections 4.2 and 4.7; run the `rg` of section 3 and
  compare with the inventory; a site that moved is followed, a site that does not exist or a new reader stops the
  lane and is reported.
- **Docs read and cited in the commit bodies:** PostgreSQL 18 "Text Search Types", "Controlling Text Search",
  "Manipulating Documents" (`setweight`), "GIN Extensibility", `CREATE FUNCTION`, `INSERT ... ON CONFLICT`; Alembic
  "Operation Reference" (`op.execute`). Pattern followed: revisions `0022`, `0067`, `0068` (the writer's
  `rebuild_sql` as the owner role over a scope).
- **Commits (one concern each, hooks on, never `--no-verify`):**
  1. `fix(library): copy text is kept and served whatever the plate setting`: C9 (`lines_hidden` only), C12, C12b, C14,
     C15, C13, C16, C18; T3, T5, T9, T12 and their ledger rows. Red first: T5's new offline test, T9's sink and move
     assertions.
  2. `fix(search): the word search reads every text of a photo, with no plate argument`: C1 to C8, C9
     (`plate_text_searchable`), C10, C11, C17; M1 to M3; T1, T2, T4, T6 to T8, T13 to T25 and their ledger rows. Red
     first: T2's new file, T4, T8, T24.
  3. `docs(plates): copy text is whole-photo text and plate settings govern only the plate feature`: D1 to D8.
- **Caller sweep, zero check per removed name** (command and empty output in the commit body):
  `rg -n "plate_text_searchable|lines_hidden|scrub_marked_lines|remove_lines_on_boxes|drop_overlapping_lines|line_on_box|LINE_ON_BOX|PLATE_TEXT_WEIGHT|op_search_doc|op_search_query|search_plates|hide_marked|lines_removed|plate_text_scrub" src scripts tests docs-site`
  finds names only under `src/db/migrations/` and in `tests/parity/ledger/`.
- **Checks:** ruff, mypy and hooks on touched files (the ratchets under `scripts/codegen/` included: unused code,
  layering, file size); the parity-ledger hook; `make contracts-check`; `scripts/docs/check_docs_vs_code.py --only`
  each touched doc; the offline tests touched (`-m 'not live and not families and not db and not native and not
  differential'` on the touched files only).
- **Pending wave run (listed in the report):** T1, T5 (DB test), T7, T10, T11, T13, T14 to T18, T21, T25; the
  migration up and down on a copy of a live-sized database; the rebuild's duration on the owner's library (timing,
  with W7 of plan 15).
- **Report:** commits, the zero checks, the red-then-green output of each red-first test, the ledger file, the
  pending list, and any site found that this inventory missed.

---

## 7. The coordinator's wave run and gate rows

In the wave after B (plan 15 section 9), with everything else merged: the DB tier runs the pending tests above with
PV0 to PV6's. Two rows of the plate-reading plan change meaning:

| Row | New meaning |
|---|---|
| G-14 | A library with plates off stores no reading through the pass; copy-text lines on stored plate boxes **are** in the text route and in `photo_search`; the purge removes plate readings and leaves those lines |
| G-15 | Readings stored, ceiling set to `off` and the API restarted: no plate route, plate filter or plate part of the typed search returns one; the word search still finds the photo by its copy text (and by its stored readings until the periodic purge removes them) |

Verification, done when: (1) `rg` of section 3 finds the removed names only in migrations and the ledger; (2) a
plate's photo is found by word search through its copy line in `raw`, in `off` by row and in `off` by ceiling, in a
library and in a workspace (T1); (3) the copy-text route serves a line on a plate box in every mode (T5); (4) a purge
and a retention run leave every copy-text line (T10, T11, T13); (5) revision `00NN` upgrades and downgrades, and
rewrites only documents that change (T25); (6) the docs pages pass `check_docs_vs_code.py`.

---

## 8. Risks

- **Search results grow.** Typing a plate now also finds photos through copy text while plates are off. That is the
  owner's rule; the plate *feature* stays off. The rank changes slightly: box text no longer carries weight `C`
  (0.2 against 0.1 for `D` under `ts_rank`'s default weights), so a plate read by the plate reader no longer outranks
  a title word. Accepted: one weight for all text, as before 0067.
- **Rebuild cost at upgrade.** The scope is every photo with a reading on a box or a copy line on a box (the plate
  photos of a library). 0067 and 0068 rebuilt the same scopes in the same way; the timing on the owner's library is
  owed with W7. The statement writes only documents that change.
- **Lines deleted earlier do not come back by themselves.** S5 and the workspace scrub deleted copy-text lines in
  libraries that turned plates off or had retention on, between 0.7.0 and this lane. Those rows are gone; reading
  the photo's text again restores them. They were removed at the person's request ("Turn off and remove"), so no
  automatic re-read is planned; the CHANGELOG says so (D6).
- **A released migration module is edited.** M2 and M3 move one constant each into `schema_0067/apply.py` and
  `schema_0068/apply.py`, byte-identical, and T24 pins the text. Their SQL behaviour on replay is unchanged except
  that `rebuild_sql` writes the current document, which is already true of every revision that calls it.
- **Workspaces change too.** A workspace whose profile marks plate text no longer deletes or hides copy text on its
  boxes while `off`. The owner's words name no exception, and one rule for both kinds is simpler and testable; the
  workspace's plate *readings* stay governed by its mode.
- **Plates need vehicles.** The plate pass reads plates on vehicle items, so with objects off it finds nothing
  (`processing_words.py:95` already says so). That is a data need, not a switch coupling: no switch flips another,
  which keeps rule 1.

---

## 9. Owner question (one, with a recommendation)

1. **When a person turns plates off, are the plates already read removed at once, or kept until they press "Remove
   all plate text"?** Plan 15 (approved earlier on 12 Dec) and today's code remove them at once. Your words of
   12 Dec ("disable models ... on the future imports and processing") read like the faces rule: turning faces off
   stops new work, and Purge faces is its own action. *Recommended:* the faces rule. Off stops reading plates in new
   photos and videos and turns the plate feature off; what was read stays (still word-searchable) until "Remove all
   plate text"; turning plates on again brings the feature back with its data. *Until you answer,* plan 15's rule
   stands (purge at once), which is the privacy-safe default. The answer changes only PV1 (`privacy_policy.py`'s
   purge on a turn to `off`, the turn-off words); PV0b is the same either way.

Self-answered here (standards and the owner's words; no input needed): workspaces follow the same rule (section 8);
no re-read of lines removed earlier (section 8); the weight `C` is dropped rather than kept as a dead marker
(section 3.1, C10); "no switch couples to another" holds with plates needing vehicle detections (section 8).
