# Code cleanup plan (consolidation audit, 5 Dec 2026)

Status: **mostly done; the open rest is listed here (checked against the code on 14 Dec 2026, `int/v080` at `b426208575`).** Written as a read-only audit of `int/consolidate`; the body below is the audit as written.

- **Done:** L1 to L4. L5: `scripts/dev/prune_test_durations.py` with its test (`tests/dev/test_prune_test_durations.py`), the `group_photos` entry in `MEDIA_KIND_READS` and the two Chapter-18 plan-list entries. L6: `sha256_file`, `md5_file` and `parse_retry_after` in `src/utils/http_download.py`, `format_bytes` in `src/utils/byte_format.py`, `ffmpeg_version` in `scripts/lib/ffmpeg_run.py`, the frontend count formatter. L7: every file it names is deleted except the two decisions below. L8: `src/config/retired_env.py` drops the 0.6.0 names (owner decision of 15 Nov 2026; plan 21 OQ8 asks whether to cut further, to every name retired before 0.7.0). L9: the `knip` entry, the `op_db` `serde_json` line, the `prost-types` build dependency and the `PLW0603` globals are gone (five remain, in the two registries the item says to keep).
- **Open code work (wave 2 little-details lanes, plan 21):** L5 item 3, the subprocess pytest in `tests/curation/test_vlm_dns_pin.py` (line ~397); L5 item 2, the installer test time, not re-measured; L6, `Retry-After` parsers in `scripts/bench/_eval_api.py`, `_share_world.py` and `_accounts_rows_creds.py`, `run_ffmpeg` in `scripts/bench/video_baseline.py`, `scripts/bench/_video_rubrics.py` and `scripts/datasets/_video_set_v_ffmpeg.py`, `_sha256` in `scripts/research/plates/train_plate_detector.py`; L9, `#[expect(dead_code)]` on `Journal` in `engine/crates/op_api/src/middleware/maintenance.rs`.
- **Owner-run (L10):** the machine hygiene table is the owner's list; not code.
- **L7 decisions:** `docs/FACE_RECOGNITION_IMPLEMENTATION.md` is not a plan: it was rewritten for the native face path and stays as reference. Of the four plans the lane asked about, `gpu_decode_plan`, `sp_gpu_prep_concurrency` and `triton_pipeline_optimization_plan` describe the Triton and Python GPU-prep path that 0.8.0 retired; they stay until `docs/PERFORMANCE.md`, `docs/WHITEPAPER.md` and the code comments that cite their sections are repointed (owner question OQ9 in plan 21); `cluster_search_makemodel_plan` stays as parked research (#346).
Audited tree: `int/consolidate` at `9054c52f0` (the audit started at `a92491001`; later commits only
touched docs and merged lanes).

Rule for every lane below: the lane edits code, runs light checks only (unit and contract tests, ruff,
mypy, the hooks on touched files, the guard named in the lane), commits one concern per commit and
reports. No compose, database, GPU, e2e or full-suite run in a lane. The coordinator runs one wave on
the merged result (offline suite, database tier, stubbed e2e, `--all-files` hooks).

Standards every lane applies (CONTRIBUTING.md, "Guards and baselines"): no dead code, no duplicate of
something that exists, no compatibility shims, baselines only shrink, a reason on every `noqa`. Before
writing a helper, the lane checks the standard library or a pinned dependency for it; each lane that
adds a helper names the page it read.

## 0. How this was measured (reproducible)

| Evidence | Command or source | Result |
|---|---|---|
| Unused code, production only | `.venv/bin/python -m vulture src scripts export docker --min-confidence 60 --exclude src/clients/_video_engine_pb --ignore-decorators '<the list in scripts/codegen/check_vulture.py>'`, then drop class-body fields as the guard does | 448 findings without the whitelist |
| Unused even when tests count | same plus `tests` as a scan target | 147 findings, of which about 20 are real dead code and the rest are Alembic, `http.server`, protobuf and string-dispatch false positives |
| Whitelist drift | the same run with `--exclude scripts/codegen/vulture_whitelist.py`; a whitelist name that vulture no longer reports is stale | 278 of 409 entries are stale (see lane L1) |
| Unused test helpers | `vulture tests frontend/e2e --ignore-names 'test_*,Test*,pytest_*'`, then per name `rg -c` | about 60 helper functions and 5 classes with no caller (lane L4) |
| Unused frontend code | `frontend/node_modules/.bin/knip` | clean; one configuration hint (`pgrep` in `ignoreBinaries`) |
| Rust dead code | `#[allow]` is denied workspace-wide and `cargo clippy -D warnings` is a hook, so private dead code cannot exist. Public-but-unused needs a build; not run (host load 70 to 100, no `cargo-udeps` installed). Unused dependencies were checked by a name scan of each `Cargo.toml` against its sources | 2 candidates (lane L9) |
| Unreferenced scripts | name scan of 738 tracked scripts against every tracked text file | 4 unreferenced; all four are standalone tools, none removable on this evidence |
| Env keys | `env.template` against `src/config/curation.py` (`from_env` builds `OP_` plus the upper-cased field name), compose files and scripts | no key is advertised and read by nothing; every "unread" key resolves through `CurationConfig.from_env` |
| Guards | `check_noqa_ratchet.py`, `check_process_state.py`, `check_ruff_ratchet.py`, `check_rls_leakproof.py` run clean at HEAD | baselines have no slack; entries need a real fix, not a `--tighten` |
| Test time | `.test_durations`; `artifacts_local/reports/gates/combined/logs/w26/{offline,db,e2e_stubbed}.log` | offline 37,519 passed in 60:15, database tier 5,812 in 52:19, stubbed e2e 2,138 in 16:54; no `--durations` in the logs |
| Flaky and red tests, waves 23 to 26 | `FAILED` lines of `w23` to `w26` logs, compared across waves | two ids red in both w25 and w26, rest are new-feature fallout (lane L5) |
| Repo hygiene | `git ls-files -z | xargs -0 du -b`, `git branch -vv`, `git tag`, `git worktree list`, `du -s` | lane L10 |

Scratch for this audit lives in `.claude/tmp/audit-cleanup/` of the main checkout and is deleted when the
plan merges.

## 1. Ranked items (value order)

| # | Item | Lane | Size | Risk removed |
|---|---|---|---|---|
| 1 | One strict parser for public ids; 35 near-identical `_parse` helpers and 98 `try: uuid.UUID(x) except ValueError` sites; 12 direct `.hex` renders beside `to_wire` | L2 | about -450 lines, 70 files | the dashed-versus-hex id bug class (w26 red `test_map_routes`) |
| 2 | `.rowcount` helper: 92 `# type: ignore[attr-defined]` plus 6 `getattr(result, 'rowcount', 0) or 0` | L3 | -92 ignores, 62 files | silent zero on a wrong result type |
| 3 | Vulture whitelist: 278 stale lines of 409 | L1 | -278 lines | a guard whose allow-list hides nothing it claims to |
| 4 | Dead production symbols (zero callers) and test-only symbols whose "first caller" never came | L1 | about -600 lines with tests | dead, unmaintained API surface |
| 5 | OpenSearch-era test scaffolding: four unused fakes and vacuous assertions on fakes the service never receives | L4 | -700 lines, 8 files | tests that cannot fail |
| 6 | `.test_durations`: 3,094 ids of deleted tests, 25,000 of 37,500 tests unknown | L5 | file regenerated | unbalanced CI shards |
| 7 | Test fake duplicates (six `FakeClock`, two `FakeValkey`, two `FakeIndicesApi`, two ingest fake sets, five `FakeFront`, eight `FakeCtx`) | L4 | -900 lines | drift between copies |
| 8 | Small utility duplicates: `sha256_file` x11, `md5_file` x2, `Retry-After` parsers x5, `run_ffmpeg` x3 | L6 | -250 lines | divergent parsing |
| 9 | Installer tests are 42 percent of recorded test time (1,524 s of 3,641 s) | L5 | CI minutes | slow wave |
| 10 | Planning docs whose work shipped (docs/design lifecycle rule) | L7 | about -550 KB | stale reading material |

Ranking uses bug risk first, then lines, then CI time.

## 2. Lanes

Order: L1 last among the Python lanes that delete code (each deletion shrinks the whitelist, so L1
finishes by re-deriving it), but L1 step 1 (stale entries) is independent and can go first. L2 and L3
touch many repo and service files; run them in separate worktrees and merge L3 before L2 only if both
touch the same file (the coordinator resolves hunk by hunk, never `--ours`).

### L1. Vulture whitelist and dead production code

Files: `scripts/codegen/vulture_whitelist.py`, the symbol files named below, their tests,
`contracts/` (regenerated by `make contracts` when a wire model goes).

Step 1, delete stale whitelist lines. Regenerate the list, do not copy it:

```bash
.venv/bin/python -m vulture src scripts export docker --min-confidence 60 \
  --exclude src/clients/_video_engine_pb,scripts/codegen/vulture_whitelist.py \
  --ignore-decorators '@*router.*,@app.*,@application.*,@*.on_event,@field_validator,@model_validator,@validator,@computed_field,@asynccontextmanager,@pytest.fixture,@abstractmethod,@*.setter' > /tmp/v.txt
# a whitelist line `_.name  # reason` is stale when `name` is not in any "unused ... 'name'" line of /tmp/v.txt
```

Delete every stale line, then run `.venv/bin/python scripts/codegen/check_vulture.py`; it must stay
green. Result at the audit: 131 lines stay, 278 go (273 of them under the heading "Called by tests only,
or generated", which is the heading that names lanes (L-C1, L-AU, L-VI2 and so on) whose first caller has
since landed and whose "entry removed by that lane" step was never done). Two entries name symbols that
no longer exist (`exc_text`, `bind_index_inventory_read`); both go in the same step.

Step 2, delete production symbols with no caller anywhere (zero hits in `src`, `scripts`, `tests`,
`frontend`). Verified with `rg -n "\bname\b"` over the tree:

| Symbol | File:line | Action |
|---|---|---|
| `require_scope` | `src/core/auth.py:505` | delete; also drop it from the module docstring (line 7) |
| `clear_link_cookie` | `src/core/auth.py:166` | delete unless the sharing lane in flight needs it (grep the open lane worktrees first) |
| `documents_holding` | `src/db/repos/print_documents.py:320` | delete |
| `disagreement_reason` | `src/services/curation/review_reasons.py:41` | delete with its imports |
| `MetadataErrorDetail` | `src/schemas/curation/library_metadata.py:553` | delete; `make contracts` drops it from `contracts/openapi/library_models.json` and `contracts/ts/libraryWire.ts` |
| `PrintSourceKind` | `src/schemas/curation/library_prints.py:41` | delete |
| `DOCUMENT_REFERENCES`, `NOT_ERASED` | `src/services/erasure/catalogue.py:245`, `:238` | delete (only a docstring in `runner.py` mentions `NOT_ERASED`; reword it) |
| `skip_or_fail` | `scripts/dev/gate_pytest.py:50` | delete (named in its own module docstring only) |

Step 3, production symbols whose only callers are tests, from the "first caller lane" group. Each has a
chapter lane that was meant to call it. Chapters 14 to 17 are open, so for each symbol the lane greps the
open lane worktrees and the chapter plan before deleting; delete what no plan still needs and ask the
coordinator about the rest. Confirmed no production caller:
`AskRequest`, `AskAnswer` (`src/schemas/curation/library_understand.py:216,224`; the look-up question
route they were for is documented as not built), `RenderStaleDetail`
(`src/schemas/curation/library_create.py:798`), `ROUTE_CLASSES` (`src/domain/access.py:124`),
`SESSION_REVOKED_LABELS` (`src/domain/account_words.py`), `DEFAULT_INCLUDE_SOURCES`
(`src/domain/backup_policy.py`), `to_mm` and `trim_box` (`src/domain/print_geometry.py:81,223`),
`CLIP_SOURCE_WORDS`, `MEDIA_KIND_WORDS` (`src/domain/video_words.py`), `WINDOW_MAX_FRAMES`,
`CORRUPT_WINDOW_SHARE`, `FACE_CROPS_PER_FRAME`, `FACE_CROP_WIDTH_PX` (`src/domain/video_analysis.py`),
`end_all` (`src/services/sharing/link_sessions.py:63`), `digest_due`
(`src/services/sharing/email/outbox.py:55`), `cascade_tables` (`src/services/erasure/catalogue.py:267`),
`moved_placement` (`src/domain/fold.py:375`), `without_replays` (`src/domain/claims.py:209`),
`import_item` (`src/domain/claim_builders_import.py:83`).
Deleting each means deleting its test; a test that only pins the unused symbol is not evidence of
behavior. Keep the ones a guard test enumerates on purpose (`CHOICE_SOURCES`, `ALL_STEPS`,
`QUEUE_PROFILE`, `TABLE_USE`, `RANK_NEUTRAL_TABLES`, `trigger_tables`, `READ_TIME_ONLY`,
`named_modules`, `CLIENT_CALLS`: read by a catalogue test so a new table or route must be declared).

Test that proves it: `check_vulture.py` green with the shorter whitelist; `make contracts-check` green;
the touched modules' unit tests; `tests/codegen/test_check_vulture.py`.
Expected size: -278 whitelist lines, about -600 source and test lines, 20 files.

### L2. One parser for public ids, one renderer

Problem (evidence). `src/domain/wire_ids.py` has `to_uuid` (strict 32 lowercase hex) and `to_wire`
(`.hex`). Around them: 98 `try: uuid.UUID(raw) except ValueError` sites in `src` (found by a regex over
`src/**/*.py`), of which about 35 are named one-line wrappers that differ only in the exception they
raise:

```
src/routers/curation/_library_ids.py:21 wire_uuid        src/services/sharing/links.py:211 _parse
src/routers/curation/account_passkeys.py:91 _passkey_id  src/services/sharing/uploads.py:326 _parse
src/routers/curation/admin_users.py:294 _uuid            src/services/sharing/guard.py:133 _parse
src/routers/curation/crops_list.py:35 _crop_uuid         src/services/sharing/partners.py:83 _wire_id
src/routers/curation/sharing/link.py:56 _link_uuid       src/services/accounts/passkeys.py:160 _flow_id
src/services/library/exclusion_review.py:54 _rule_uuid   src/services/accounts/api_keys.py:79 (inline)
src/services/library/people/listing.py:98 person_uuid    src/services/library/people/faces.py:129 face_uuid
src/services/library/automations.py:81 _rule_id          src/services/library/renders.py:50 _render_uuid
src/services/library/music_tracks.py:99 _track_uuid      src/services/library/neighbours.py:61 _track_uuid
src/services/library/prints/documents.py:328 print_uuid  src/services/library/prints/exports.py:41 _wanted
src/services/library/calendar/accounts.py:81 account_uuid  src/services/library/calendar/albums.py:222 _album_id
src/services/library/stacks.py:92 _lineage               src/services/library/place_list.py:130 _point_id
src/services/library/video/motion_play.py:34 _wanted     src/services/training/jobs.py:55 parse_run_id
src/services/curation/label_ops/store.py:81 parse_op_id  src/services/curation/assist_loop/views.py:63 parse_loop_id
src/services/curation/bulk_ingest/runs.py:21 parse_run_id  src/services/curation/bulk_ingest/sources.py:136 parse_source_id
src/services/curation/assist/job.py:114 _parse           src/services/projects/combine/service.py:165 _parse
src/services/backup/targets.py:314 _target_id            src/services/backup/verify.py:638 _wire_id
src/services/phone/backup.py:69 _uuid_of                src/services/phone/titles.py:91 _uuid
src/domain/video_keys.py:61 image_id_of                  src/domain/place_keys.py:62 parse_point_key
src/db/repos/core_reads.py:195 _content_id  (len == 32 guess then UUID(hex=...))
```

`uuid.UUID(raw)` also accepts `{...}`, `urn:uuid:...`, upper case and the hyphen-free form, so one
route can see the same id spelled three ways and several callers then compare strings
(`src/services/library/query.py:335` rebuilds `str(uuid.UUID(given))` to recover a canonical key).
Direct renders that bypass `to_wire`: `src/routers/curation/regions_fp.py:199`,
`src/db/repos/erasure.py:71`, `src/services/erasure/files.py:123,139`,
`src/services/library/storage_tree.py:163`, `src/db/repos/video_frames.py:224,231`,
`src/services/curation/ingest_library.py:375,382`, `src/services/library/imports.py:259`,
`src/services/library/video/analyse_stills.py:75,179`, `src/services/phone/upload_facts.py:80`. The
w26 red `tests/library/test_map_routes.py::test_a_gpx_track_is_one_line_and_a_video_track_is_a_line_and_a_marker`
is this bug class exactly (the marker served `0f0f0f0f-0f0f-4f0f-...` where the wire is hex).

Replacement. Add to `src/domain/wire_ids.py`:

```python
def parse_dashed(raw: str) -> uuid.UUID | None:
    """The uuid of a canonical lowercase dashed id (36 characters), else None. Nothing else is accepted."""
def to_dashed(value: uuid.UUID) -> str  # str(value), the one renderer of the dashed form
```

and keep `to_uuid`/`to_wire` for the hex form. Every wrapper above becomes
`parse_dashed(raw) or <raise the site's own refusal>`; wrappers that only wrap collapse into the call
site. Strictness is a deliberate behavior change: lower-case canonical only. Check the front end sends
ids exactly as served (`rg "toLowerCase|toUpperCase" frontend/src` on id paths) and that no route takes
an upper-case or hyphen-free id from a client before narrowing. Replace the `.hex` sites with `to_wire`.

Guard so the pattern cannot return: extend `tests/domain/test_wire_ids.py` (or add
`tests/test_no_adhoc_id_parse.py`) with an AST scan of `src` that fails on
`uuid.UUID(<Name or Attribute>)` inside a `try` whose handler catches `ValueError`, outside
`src/domain/wire_ids.py`, and on `.hex` of a `uuid.UUID`-typed name in a route or service return. Use a
baseline of zero.

Test that proves it (red first): a table test in `tests/domain/test_wire_ids.py` feeding `parse_dashed`
upper case, braces, `urn:uuid:`, hyphen-free and 35/37-character strings (all `None`) and one canonical
id; a route-level test per refusing site family that a malformed id still gets the same status and code
it got before (the existing tests for those routes are the proof; run them). Expected size: about -450
lines, 70 files, one commit per package (`src/services/sharing`, `src/services/library`,
`src/services/accounts`, `src/services/backup`, `src/routers`, `src/db`, the rest).

### L3. `rowcount` helper

Problem. SQLAlchemy 2.1.9 types `session.execute(text(...))` as `Result`, which has no `rowcount`; 92
lines silence mypy with `# type: ignore[attr-defined]  # CursorResult of a DML statement`
(for example `src/db/repos/share_links.py:362,372,412,422`, eight in that file alone; `erasure.py` 7,
`calendar_matches.py` 7, `vectors.py` 6, `upserts.py` 6, `library_health.py` 6). Six more sites write
`int(getattr(result, 'rowcount', 0) or 0)` (`src/db/repos/memory_surfaced.py:205,216`,
`combine_writes.py:51`, `library_places.py:393,400`), which turns a wrong result type into a silent
zero; two modules keep a private `_rowcount` (`backup_accounts.py:81`, `backup_runs.py:767`).

Replacement. One function in `src/db/rowcount.py`:

```python
def rows_affected(result: Result[Any]) -> int:
    """The rows a DML statement changed; refuses a result that is not a CursorResult."""
    if not isinstance(result, CursorResult):
        raise TypeError(...)
    return result.rowcount
```

Read the SQLAlchemy 2.1 pages for `CursorResult.rowcount` and the `preserve_rowcount` execution option
first (`vectors.py:109,191` and `calendar_birthdays.py:70` already set it; a helper must not change
that). Replace all 98 sites, delete the two private copies, then confirm mypy no longer needs any of the
92 ignores (`.venv/bin/pre-commit run mypy --files <touched>`).

Test that proves it: `tests/db/test_rowcount.py` (unit, with a stub that is not a `CursorResult` and
must raise; a real `CursorResult` built from SQLite in memory for the value); the touched repos' unit
tests. Expected size: -92 ignores and -6 `getattr` fallbacks, 62 files.

### L4. Test scaffolding: dead fakes, vacuous assertions, duplicate fakes

A. Dead after the move to PostgreSQL (no `src` module takes an OpenSearch client any more; the five
`src` hits for the word are the retired-env guard and migrations):

- `tests/clustering/_fake_opensearch.py` (`FakeOpenSearch`, never referenced): delete the file.
- `tests/curation/occ_fakes.py`: `FakeOccOpenSearch` (line 98, never referenced) delete; and
  `FakeIngestOpenSearch` (161) with `FakeIndicesApi` (144): the service is built without it
  (`tests/curation/ingest_fakes.py:_make_service` returns it but never passes it to
  `CurationIngestService`), so `assert not os_fake.images` / `os_fake.items`
  (`tests/curation/test_ingest_blur_failure.py:28,29`, `tests/curation/test_ingest_host_stage_gone.py:57`)
  are assertions on an object nothing writes to. Replace each by an assertion on what the service can
  write now (the repository fake the test already uses, or the returned record), then delete the fake,
  `tests/curation/index_fakes.py` and the second element of the `_make_service` return tuple.
  `tests/curation/test_class_resolution_by_name.py:163-184` returns `os_fake` the same way.
- `tests/curation/test_region_meta_text_disabled.py`: the `app_client` fixture takes `fake_os` but never
  installs it into the app, so `assert fake_os.update_calls == []`, `bulk_calls == []` and
  `_docs['crop-1'] == before` (lines 79 to 81, 96 to 98) cannot fail. Drop `_FakeRegionOS` use here and
  assert on the write seam the route now uses (see `src/services/curation/region_writes.py`). The status
  and `region_text_disabled` assertions are real; keep them.
- `_FilteringOpenSearch` (`tests/curation/test_export_per_image.py:58`) and `_NoVlmRunOpenSearch`
  (`tests/curation/activation/test_start_job_resolves_requested_activation.py:154`) are classes never
  instantiated: delete.
- `tests/detection_comparison_utils.py` (283 lines, no importer), `tests/_image_helpers.py:png_bytes`,
  `tests/_project_paths.py:default_export_root`, `tests/_engine_fake.py:install_scripted`,
  `tests/_ocr_fakes.py:EmptyOcrResponse`, `tests/live/_record.py:listed_crops`,
  `tests/gpu/scrfd.py:plan_passes`, `tests/db/_library_media_trash_seed.py:age_photo_trash`: one
  definition, no caller. Nine helpers in `tests/auth/_world.py` (`user_by_email`, `count_passkeys`,
  `mark_signed_in`, `set_password`, `store_rehash`, `set_profile`, `insert_session`,
  `revoke_user_sessions`, `touch_key`) and eleven in `tests/auth/test_passkeys.py:185-258` are defined
  and never called. For each name `rg -c "\bname\b" tests frontend/e2e` must be 1 before deleting.
  `frontend/e2e/fixtures/wire.py` has eleven unused builders (`video_people` to `shared_photo_detail`,
  lines 769 to 837): delete after the same check. The vulture run lists about 360 more candidates
  (route-handler closures and parametrize tables are false positives); only delete a name that `rg`
  shows with a single hit.

B. Duplicates to fold into the existing shared modules (`tests/fake_clock.py`, `tests/fixtures/`,
`tests/_object_front_fake.py`, `tests/_fake_object_store.py`):

| Fake | Copies | Target |
|---|---|---|
| `FakeClock` / `_FakeClock` | `tests/fake_clock.py:23` (frame-engine specific), `tests/scripts/_backup_eval_fakes.py:37`, `tests/core/test_startup_requires_dependencies.py:24`, `tests/integration/test_segmenter_circuit_breaker.py:63`, `tests/db/test_schema_check.py:65` | one `ManualClock` in `tests/fake_clock.py` with `now`, `monotonic`, `sleep`, `advance`, `slept`, `clock()` (a `src.utils` `Clock`); keep the tenacity installer as a method |
| `FakeValkey` | `tests/fixtures/fake_valkey.py:6` (`set`/`get`), `tests/library/_calendar_fakes.py:243` (`set`/`getdel`/`down`) | one class with both |
| `FakeIndicesApi` | `tests/curation/index_fakes.py:9`, `tests/curation/occ_fakes.py:144` | goes with L4 A |
| `FakeTritonPool`, `FakePEEncoder` | `tests/integration/ingest_fakes.py:54,98`, `tests/curation/ingest_fakes.py:42,54` | one module; the `integration` copy answers one detection per image, the `curation` copy answers a list: make the list the constructor argument |
| `FakeFront` | `tests/scripts/_share_fakes.py:26`, `tests/library/test_quarantine.py:266`, `tests/library/test_storage_tree.py:62`, `tests/curation/test_raw_preview.py:39`, `tests/projects/combine/test_combine_storage.py:49` | `tests/_object_front_fake.py` (read it first; extend, do not add a sixth) |
| `FakeCtx` / `FakeJobContext` | `tests/families_b/test_class_merge_job.py:89`, `tests/backup/test_verify.py:692`, `tests/services/test_identity_text_purge.py:177`, `tests/library/_calendar_sync_fakes.py:289`, `tests/region_text/test_vote_job_mode.py:23`, `tests/curation/jobs_a/ctx.py:21`, `tests/trainer/test_train_handler.py:38`, `tests/library/_video_analyse_fakes.py:206`, `tests/projects/combine/world.py:334`, `tests/library/_playables.py:128` | one `FakeJobContext` in `tests/jobs_fakes.py`, mirroring `src/tasks/runtime/context.py` |

`FakeApi` (14 copies under `tests/scripts`, `tests/bench`, `tests/validation`) and `FakeSession` (7)
stand in for different interfaces; leave them unless a pair shows identical method sets.

C. `tests/pending_rust.py`, `tests/test_pending_rust.py`, `tests/_pending_fake.py` (337 lines) and the
two conftest hooks (`tests/conftest.py:77-80`, `frontend/e2e/conftest.py:89-110`) implement an empty list
(`tests/pending_rust.txt` has no entry). The mechanism belongs to the parked Rust server rewrite
(`docs/design/v070_rebuild/18a_backend_rust_port_slices.md`). Owner decision: delete now and restore from
history if the rewrite resumes, or keep. The audit recommends deleting (no dead code).

Tests that prove it: for A, a red-first check that each rewritten assertion fails when the production
behavior it names is broken (comment out the guard in `region_writes` locally, see the test fail, restore);
for B, the touched test files' own tests pass unchanged. Expected size: about -1,600 lines, 45 files.

### L5. Test suite time and trust (coordinator wave data, no new runs in the lane)

1. Regenerate `.test_durations` (2.2 MB). Of its 12,143 ids, 3,094 name a file that no longer exists and
   the offline suite has 37,519 tests, so about two thirds are priced at the average and the four CI
   shards (`.github/workflows/ci.yml:83-123`, `--splitting-algorithm least_duration`) are unbalanced. In
   a lane: write `scripts/dev/prune_test_durations.py` (drop ids whose file is gone; `--help`; a unit
   test) and run it. In the next offline wave: run with `--store-durations --durations-path
   .test_durations` and commit the result. pytest-split docs: "Creating the .test_durations file".
2. Installer tests are 1,524 s of 3,641 s of recorded test time (`tests/installer/`:
   `test_cli_project.py` 262 s, `test_lifecycle.py` 243 s, `test_cli_vlm.py` 184 s,
   `test_ownership_and_rerun.py` 178 s, `test_setup_env_and_flags.py` 143 s). Profile one file with
   `pytest --durations=15` in a lane (light: no containers) and decide: fewer bash spawns per test, a
   session-scoped fake release already exists (`tests/installer/conftest.py`), or move the longest to a
   dedicated shard. Target: -30 percent of that directory.
3. `tests/curation/test_vlm_dns_pin.py::test_the_selection_routes_answer_promptly_with_dns_failing`
   re-runs `test_vlm_selection_paths.py` in a subprocess pytest twice (57 s and 54 s recorded) and failed
   in w26 on its own 15 s budget (`max(calls)` 15.82 under load). Replace the subprocess with an
   in-process fixture that patches `socket.getaddrinfo`, measure with the existing `CALL_BUDGET_S` on a
   monotonic fake clock, not wall time. Also look at `tests/test_person_grouping.py::test_200k_vectors_fit_without_dense_matrix`
   (70 s) and `tests/test_docs_vs_code.py::test_real_docs_match_the_code[template]` (63 s).
4. Wave 25 and 26 reds that persisted: `tests/library/test_media_kind_reads.py::test_every_statement_over_photos_is_classified_and_every_photo_only_one_keeps_its_predicate`
   (a new repo function `group_photos` in `src/db/repos/library_memory_person_reads.py` is not classified in
   `MEDIA_KIND_READS`) and `tests/validation/test_ch2_gate_scripts.py::test_the_shipped_plan_list_is_valid`
   (`tests/db/test_graph_fact_plans.py` and `tests/db/test_graph_trigger_plans.py` missing from the shipped
   plan list). Both are real registry omissions, fixed by adding the entries. The other w23 to w26 reds
   are each a feature lane's fallout and appear once. Only e2e timing candidates for flakiness:
   `frontend/e2e/stubbed/library/test_places_tracks.py::test_escape_in_the_viewer_returns_focus_to_the_pin_it_opened_from`,
   `test_back_button.py::test_search_to_a_photo_and_back_returns_to_the_same_place` and
   `test_viewer_return_scroll.py::test_back_returns_the_search_results_to_the_photo_that_was_opened`
   (red in w24 or w26 once each; rerun them 20 times in a wave before deciding).
5. The stubbed e2e suite: 284 files, 1,707 test functions, 2,139 cases, 16:54 on the w26 run, 950
   functions under `stubbed/library/`. Nothing to remove on this evidence; the hint is the single
   directory that holds 56 percent.

### L6. Small utilities that exist more than once

| Helper | Copies | Replacement |
|---|---|---|
| `sha256_file` | `src/utils/http_download.py:41` (the keeper), `scripts/research/near_dup/hashes.py:23`, `scripts/research/near_dup/build_sets.py:45`, `scripts/research/gpu_pipeline/set_p_sample.py:28`, `scripts/bench/frame_engine_sets.py:215`, `scripts/bench/library_source_manifest.py:21`, `scripts/bench/sample_copy.py:37`, `scripts/library/import_apple.py:112`, `scripts/library/_import_common.py:131`, `scripts/curation/bakeoff/quantize.py:63` | import the keeper; rewrite its body with `hashlib.file_digest(handle, 'sha256')` (Python 3.11 and later, repo is 3.12; read the `hashlib` page) |
| `md5_file` | `scripts/datasets/fetch_pet_reid.py:42`, `scripts/datasets/prepare_labelled_benchmark.py:211` | one in the same module (`hashlib.file_digest(..., 'md5')`) |
| `Retry-After` parsing | `src/utils/http_download.py:49` (seconds or HTTP date), `src/services/curation/bulk_ingest/sender.py:96` (float only), `scripts/bench/_eval_api.py:115` (digits, 503 only), `scripts/bench/_accounts_rows_creds.py:219` (digits, default 1), `scripts/bench/_share_world.py:107`, `scripts/datasets/fetch_hires_set.py:92`, `scripts/datasets/commons_faces.py:108` | one parser per RFC 9110 section 10.2.3 in `src/utils/http_download.py` (or `urllib3.util.Retry.parse_retry_after`, already installed through `requests`; read its docs page and prefer it); callers keep their own cap and default |
| `run_ffmpeg` | `scripts/bench/_video_rubrics.py:39`, `scripts/datasets/_video_set_v_ffmpeg.py:158`, `scripts/bench/video_baseline.py:156`; `ffmpeg_version` `scripts/datasets/_video_set_v_fetch.py:546`, `scripts/bench/video_baseline.py:209` | one `scripts/lib/ffmpeg_run.py`; keep the product's argv builder `src/services/library/video/ffmpeg.py` separate (it owns production flags) |
| byte formatters | `src/services/core_query.py:53 format_bytes`, `scripts/curation/bulk_ingest.py:181 _fmt_bytes`, `scripts/bench/final/report.py:173 _fmt_bytes` | import `format_bytes` |
| front end `fmt` | `frontend/src/lib/datasetStats.ts:184 fmt` renders null as `0`; `frontend/src/lib/format/count.ts:10 formatCount` renders `—`. Two components define `const fmt = ...` locally (`DetectionsSummaryPanel.svelte:26`, `TrainingCohortsPanel.svelte:54`) | use `formatCount`; decide the null rule once (a missing count is not zero) |

Tests that prove it: one unit test per shared helper (table of inputs; for `Retry-After` the digit,
float, date and garbage forms), and `.venv/bin/python -m pytest tests/utils tests/scripts -q --no-cov`
on the touched modules. Expected size: about -250 lines, 30 files.

### L7. Docs and plan files

Per `docs/design/README.md` "Plan lifecycle" a plan file is deleted when its work is done and the lasting
knowledge has moved to the reference docs; only three files stay. Files whose own header says shipped:
`auto_label_loop_plan.md` (implemented), `cq3_label_operations.md` (implemented),
`generic_detector_and_selective_embedding_plan.md` (implemented, waves W0 to W9),
`sam3_full_image_detection_plan.md` (implemented for v0.4.0), `selectable_assist_plan.md` (implemented),
`task_queue_plan.md` (92 KB, "plan only"; the job runtime it describes is `src/tasks/`),
`codebase_audit_plan.md` (98 KB; its B0 items are done and the rest moved to the decision register),
and the single-purpose root notes `docs/MIGRATION_TRITON_26.md`, `docs/FACE_RECOGNITION_IMPLEMENTATION.md`,
`docs/image_size_audit.md` (historical snapshot). Together about 550 KB. Lane steps: for each file, move
anything a reader still needs into `docs/ARCHITECTURE.md`, `docs/CURATION.md` or a reference doc, delete the
file, fix the links (`.venv/bin/python scripts/docs/check_docs_vs_code.py`), and remove its row from
`docs/design/README.md`. Check `tests/test_docs_vs_code.py` and `scripts/codegen/check_cited_paths.py`
for citations of the deleted files (grep each deleted name; `docs/design/task_queue_plan.md` is named by the architecture diagram sources). Ask the owner before deleting
`docs/design/cluster_search_makemodel_plan.md`, `processing_plans_plan.md`, `gpu_decode_plan.md`,
`sp_gpu_prep_concurrency.md` and `triton_pipeline_optimization_plan.md`: their headers say they are
partly open and name where the remaining work lives (`v070_rebuild/06b`, `06d`); the lifecycle rule says
delete when that wave merges.

Not removed: `docs/benchmarks/` (10 MB, kept for the research paper), `docs/research/`, the manifests in
`scripts/datasets/manifests/` (27 MB of dataset pins), `docs-site/static/architecture/*.html` (11 MB,
generated by `scripts/generate-architecture-diagrams.sh` from checked-in specs and served at
`/architecture`; they are build artifacts that could be generated in the docs build instead of tracked,
which is an owner call, not part of this lane).

### L8. Retired-environment guard

`src/config/retired_env.py` (271 lines, 93 retired names) is mirrored in `engine/crates/op_config/src/retired.rs`
(225), `scripts/lib/retired_env.sh` (77), `tests/config/test_retired_env.py` (240) and
`scripts/codegen/retired_env_contract.py` (90): 900 lines to keep four copies in step. Many names belong to
the 0.6.0 stack (OpenSearch, job-file directories, IVF/HNSW tuning, `OP_REGION_FIELD_*`). The owner
decision of 15 Nov 2026 is to delete the 0.6.0 upgrade code. Lane: list the names whose replacement text
says the OpenSearch or file-job era (`rg -n "removed:" src/config/retired_env.py`), remove those from all
five files in one commit, keep names retired inside the 0.7.0 cycle (an install exists at the head
migration), run `tests/config/test_retired_env.py` and the retired-env contract
(`scripts/codegen/retired_env_contract.py`). Needs an owner yes on the cut line; default is "every name
retired before the first PostgreSQL release".

### L9. Frontend, Rust and config trims (small)

- `frontend/knip.json`: remove `"pgrep"` from `ignoreBinaries` (knip prints it as unneeded). Run
  `frontend/node_modules/.bin/knip` and expect no output.
- `engine/crates/op_db/Cargo.toml:21`: `serde_json` is not used by any `op_db` source and the `tokio-postgres`
  `with-serde_json-1` feature brings its own copy. Remove the line, `cargo check -p op_db --locked`,
  `cargo deny check` (via `scripts/dev/native_cargo.sh`). Also confirm `engine/crates/frame_engine/Cargo.toml:93`
  `prost-types = "=0.14.6"` in `[build-dependencies]` is needed by the pinned `protox`/`tonic-prost-build`
  graph (install `cargo-udeps` or run `cargo +nightly udeps`; no name of it appears in `build.rs`). The
  `tonic-prost` hits in four crates are used by generated code: keep.
- `#[expect(dead_code)]` appears twice outside tests: `engine/crates/op_api/src/middleware/maintenance.rs:103`
  ("read to be validated, never used"): decide read it or delete the field.
- 26 `# noqa: PLW0603` lazy-singleton `global` statements (`src/utils/cache.py:174,195,224`,
  `src/config/curation_accessors.py:100`, `src/config/gpu_arbiter.py:236`, `src/services/projects/registry.py:198,206`,
  `src/services/detection/profile_registry.py:70,199,363`, `src/services/labeling/vlm_url_policy.py:300,316,328`,
  `src/services/events/listener.py:312,323` and others) are the same pattern; the per-process ones are
  baselined with reasons in `process_state.txt`. Where the value never changes after first build, use
  `functools.cache` and delete the `global` and the `noqa`. Not for `profile_registry` or `registry`,
  which tests reset on purpose.
- `docs/design/engineering_standards.md` already records the port rules; no change.

### L10. Repo hygiene (list only; the owner runs deletes)

Nothing here is deleted by a lane. `feedback-deletes-are-run-by-the-owner`: measure, verify, the owner asks.

| Item | Fact | Suggestion |
|---|---|---|
| `.git/native-target/` | 29 GB of Cargo build output outside every worktree | the existing cleanup script owns it |
| `.claude/tmp/` in the main checkout | 141 GB, of which `op-combined` 111 GB, `ch6-gate` 24 GB, `bake-w2` 6 GB | owner cleanup after gates close |
| `.claude/worktrees/` | 16 worktree folders, 11 GB; `c14-kit13` and `s-b2` are folders that `git worktree list` no longer knows (stale) | `git worktree prune` plus delete the two folders when the owner says |
| Merged local branches (into `int/consolidate`) | `lane/c-cli-ops`, `lane/c-graphstall`, `lane/c-kg-follow`, `lane/c-motionplan`, `lane/c14-people`; also `baseline/python-before-rust` (keep) | remove after their worktrees go |
| Remote branches | `origin/dependabot/*` 9 (4 npm, 4 pip, 1 docker), `origin/int/b4-stateless`, `origin/int/native` | triage Dependabot against the pins; the two `int/*` are history |
| Tags | 26 local tags: releases `v0.2.0` to `v0.6.0`, `cropwright-v0.1.0/1`, `baseline-python-before-rust`, `chapter-*`, `gate-26b63308f`, `gate-430452b7e`, `wave/c1-b`, `wave/c1-d`, `wave/c2-b..e`, `wf-wave2-green` | keep release and baseline tags; the `gate-*`, `wave/*` and `wf-*` tags are working marks, candidates once the chapters are closed |
| Main checkout is dirty | untracked `.claude/`, `.svelte-kit/`, `node_modules/` (292 KB), `pytorch_models/video/` (126 MB under `pytorch_models/`) | add `.claude/`, `.svelte-kit/`, `node_modules/` to `.git/info/exclude`; decide whether `pytorch_models/video/` belongs in `.gitignore` |
| Large tracked files | `contracts/json/fold_oracle/` 30 MB (three 8.6 MB files and two smaller), `scripts/datasets/manifests/*.json` 27 MB, `.test_durations` 2.2 MB, `contracts/openapi/curation.json` 4.4 MB, `docs-site/static/architecture/*.html` 11 MB | `fold_oracle` is the recorded Python oracle for the Rust port (`tests/domain/fold_recorded.py`); keep. Others: see L5 and L7 |
| Generated files tracked | `contracts/` (by design, checked by a hook), `docs-site/static/architecture/*.html`, `.test_durations` | by design except the HTML (L7) |

## 3. Baselines and allow-lists, counted

| File | Entries | Verdict |
|---|---|---|
| `baselines/cited_paths.txt`, `complexity.txt`, `duplication.txt`, `file_size.txt`, `frontend_complexity.txt`, `mypy_tests.txt`, `process_ids.txt`, `vulture.txt` | 0 | clean |
| `baselines/broad_except.txt` | 71 files, 106 uses, each with a specific reason | boundaries listed in `docker/trainer`, `export/`, `scripts/curation/worker`, routers; no slack. The `fail-open-audit` skill is the next step, not a baseline edit |
| `baselines/noqa.txt` | 79 files, 109 suppressions; all 79 reasons are the generic "suppressions recorded when the ratchet landed; fix or justify, then lower" | by rule: PLW0603 26, F401 22 (side-effect imports; their inline reasons are fine), N818 13 (exception names without `Error`), ARG002 13, E402 6, UP042 4, PERF401 4. Replace the generic baseline reason with the inline one or fix; see L9 for PLW0603 |
| `baselines/process_state.txt` | 46 entries, 55 uses, all with a per-process reason | keep |
| `baselines/rls_leakproof.txt` | 33 entries, 43 uses, reasoned | keep |
| `vulture_whitelist.py` | 409 lines | 278 stale (L1) |
| `scripts/dev/gate_skips.txt` | 23 lines, each reasoned, enforced by `gate_verdict.py --stale` | keep |
| Suppressions in the tree | `# type: ignore` 202 in `src` (89 of them `rowcount`, L3), 64 in `scripts`, 1,868 in `tests`; frontend: 155 `eslint-disable` / `svelte-ignore` lines with reasons (most `svelte/prefer-svelte-reactivity` on local maps) | L3 removes 89; the 1,868 in tests are `arg-type`/`attr-defined` on fakes (largest: `tests/curation/test_assist_loop_evaluate.py` 27, `tests/services/test_identity_text_purge.py` 21, `tests/library/test_search_text.py` 21); they go as the fakes in L4 gain real protocols |

## 4. Half-wired surface (decide, do not auto-delete)

Routes in `contracts/openapi/curation.json` that no frontend or script reads (name scan over
`frontend/src`, `scripts`, `engine/crates/op_phone_*`, `phone`): `POST /curation/projects/{project}/vlm/region_visible_batch`
and `.../vlm/verify_region_batch` (called only by `tests/live/test_live_vlm.py`; the worker calls the
labeler in process, `scripts/curation/worker/stage_a.py:264`), and the research-config families
`culling_profiles`, `meaning_sets`, `location_policy` (served by the generic
`src/routers/curation/research_configs.py` handlers; check that the settings page reaches them through its
`[kind]` route before calling them unread). Routes used only by operations tooling and correct to keep:
`/curation/auth/admin_check` (`frontend/nginx-gateway.conf`), `train/reload_promoted` (`Makefile:180`,
`scripts/lib/model_setup.sh:598`), `ingest/objects/presign` (`scripts/curation/ingest_upload.py`). Lane for
the VLM batch pair: ask the owner whether they are a public API for external clients; if not, delete the two
handlers, their request models, the live tests and regenerate contracts.

Environment: no key in `env.template` is unread. `docker-compose.yml` reads `OP_UI_PUBLISH_ADDRESS` and
`OP_PHONE_UPLOAD_PUBLISH_ADDRESS`, which `env.template` does not document (add them or note the intent),
and `scripts/bench/*` read `OP_PASSKEY_*`, `OP_EK16_PASSWORD`, `OP_TEST_*` which are bench-only and should
stay undocumented.

Database: `src/db/migrations/versions/` is 77 revisions, 4,926 lines, with `downgrade()` in each. A live
install has applied revision 42 (header of `src/db/migrations/released_revisions.txt`), so they must not be
squashed or edited. Do not touch.

## 5. Must not be removed

- Release tags `v0.2.0` through `v0.6.0`, the `cropwright-v0.1.*` tags, the `chapter-*` tags until the
  owner says otherwise, and `baseline-python-before-rust` (tag and branch `baseline/python-before-rust`,
  the Python return point; `origin/baseline/python-before-rust` too).
- The archived sibling repositories named in the owner's notes (never delete them); `docs/benchmarks/`, `docs/research/` and the benchmark and bake-off
  outputs; `scripts/datasets/manifests/`; the research scripts under `scripts/research/` (they are
  evidence for published methods).
- `contracts/` (generated, never hand edited), `contracts/json/fold_oracle/` (the recorded oracle),
  `engine/crates/frame_engine/tests/golden/` (golden outputs).
- `src/db/migrations/versions/**`, `released_revisions.txt`, `schema_*` snapshots: a live install has
  applied them.
- `scripts/codegen/vulture_whitelist.py` entries for Alembic, `http.server`, protobuf, `torch`/`onnxruntime`
  protocols, string-dispatched `preset_*`, vector-DB bench adapters and `TritonPythonModel`: these are real
  false positives (131 lines remain after L1).
- Guard-enumerated constants (`CHOICE_SOURCES`, `ALL_STEPS`, `QUEUE_PROFILE`, `TABLE_USE`,
  `RANK_NEUTRAL_TABLES`, `trigger_tables`, `READ_TIME_ONLY`, `named_modules`, `CLIENT_CALLS`): catalogue
  tests read them on purpose.
- `src/clients/__init__.py:31 __getattr__` (lazy import hook), route handlers in `research_configs.py`
  (decorator registered), `docker/test/fake_*` server methods (called by name).
- Standalone tools with no referrer but a documented use: `scripts/bench/list_paging_probe.py`,
  `scripts/research/oracle_partition.py`, `scripts/codegen/frame_engine_formats_corpus.py` (the Rust golden
  test regenerates from it), `scripts/dev/gate_pytest.py`'s `skip_unless_seeded`.
- Everything under `.claude/worktrees/` belongs to a running lane or gate until its owner merges it.

## 6. Verification checklist for each lane

1. State the documented pattern or library used and cite the page read.
2. Red first: show the new test failing on the old code (or the guard failing on the old tree).
3. `.venv/bin/pre-commit run --files <touched files>` green; `check_vulture.py`, `check_duplication.py`,
   `make contracts-check` when a wire model changed.
4. One commit per concern, conventional type (`refactor`, `test`, `docs`, `chore`), no `--no-verify`.
5. Report: files changed, lines removed, tests added, anything that did not apply.
6. Cleanup pass: remove the lane's worktree and scratch folders in the same step it merges.
