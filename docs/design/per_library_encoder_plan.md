# Per-library encoder: each library picks PE or MobileCLIP

Status: plan (6 Dec), implemented on the same branch. Owner ask: "Triton can load models; we need a
path to load MobileCLIP and PE and rotate and set that up."

## The job

A person runs one install and keeps several libraries. Each library chooses the model its photos
are embedded with: `pe` (PE-Core L/14-336) or `mobileclip` (MobileCLIP2-S2). Changing the choice
re-embeds that library (no re-ingest, no reinstall, no restart). `OP_CORE_ENCODER` stays: it is
the default a new library takes, the encoder of the built-in `core` library and the core routes
(`/embed`, `/search`, `/analyze`, core `/ingest`), and what the installer builds.

## Today

`core_encoder()` (`src/services/core_encoder.py`) reads `OP_CORE_ENCODER` for every caller, so a
library on the other encoder is `switch_needed` and its only way out is to follow the install.

## Design

1. **The setting.** `encoder` (`pe | mobileclip`) is a key of the library settings JSON
   (`project_settings.library`, read only through `src/services/library/settings.py`). Absent means
   the install's `OP_CORE_ENCODER`. It is revisioned by the settings row's revision. **No
   migration**: the key lives in the existing JSON column, and the `embedding_spaces` rows already
   carry the model key of every space.
2. **The resolver.** `src/services/core_encoder.py` drops `core_encoder()` and offers
   `encoder_of(key)` (pure, cached), `install_encoder()` (the core library and the core routes) and
   `encoder_models(enc)`. `src/services/library/encoder_choice.py` adds
   `library_encoder(project_id)` (the chosen key, or the install's when unset; `core` always the
   install's) and `project_encoder()` (the bound project: the library's encoder, `None` for a
   workspace, which stays PE). Every caller now names which one it means.
3. **Writers follow the choice.** The switch's wanted spaces (`switch._wanted`), the writer guard
   (`encoder_guard.served_build_for(target, encoder)`), the ingest recipe
   (`with_library_settings` puts the library's frame and crop specs in the `IngestRecipe`;
   `curation_recipe` refuses a library without them), the stored-box and reprocess embeds
   (`service.recipe` specs), the re-index job's model check (`reindex_encoder`), the region box
   embeds (`region_embed_stage`), the search by picture (`semantic_search_image`), and video stills
   and posters (`engine_plan(..., encoder=)`, `frame_vector(eng, encoder)`). A writer still refuses
   while the library's primary spaces are not of its chosen encoder ("new photos wait until it
   finishes"); so does the search by picture (422 with the re-embed sentence), as before.
4. **Readers follow the vectors.** Library text search, saved search and ask already embed the
   query with the text tower of each space's own model (`semantic_search.text_vectors`,
   `text_tower_for`), so a library answers with its primary space's encoder, also mid-switch. The
   clustering, near-duplicate, search-floor and edited-copies cuts are keyed by the space's model
   (`floor_key`, `encoder_name_of_space`); nothing there reads the install setting.
5. **Triton.** Changing the choice first reads the repository index (`POST v2/repository/index`).
   An encoder is *built* when its frame, crop and text models are listed loadable
   (`model_readiness.installed_models`); otherwise the change is refused with 409
   `encoder_not_built` and a plain sentence naming the missing models and
   `./openprocessor models install --only <group>`. Then `engine_state.require_loaded` loads them
   through the existing model-control client (`POST v2/repository/models/{name}/load`, Triton user
   guide "Model Management", explicit mode; bounded by `model_residency.LOAD_TIMEOUT_S`). Later
   calls keep using the per-call on-demand load (`ensure_loaded`, `plan_models`), so the idle
   unload (`src/services/models/idle_unload.py`) keeps working unchanged.
6. **Routes and wire.** `PUT /curation/projects/{project}/library/encoder` (owner only:
   `require_project_owner`; body `{encoder, expected_revision}`; optional `Idempotency-Key`): 409
   `encoder_fixed` for `core`, 409 `encoder_not_built`, 409 `revision_conflict`, 503 while the
   models cannot load; it saves the choice and starts the existing switch
   (`switch.start_switch`): 202 when builds were queued, 200 otherwise. `LibraryEncoder` (`GET`
   and both writes) gains `chosen_encoder`, `chosen_label`, `built_encoders`, `revision`; its
   states compare the primary space with the chosen encoder, not the install's.
   `GET /curation/system/capabilities` answers `semantic_search` for any built encoder. Run
   `make contracts`.
7. **Cropwright.** Settings > Library > Search model: a choice of the two encoders (an unbuilt one
   is disabled with the server's reason), showing "Re-embed needed" and the progress of the switch
   job the change started.

## Tests

Offline (lane): resolver per library (a `pe` and a `mobileclip` library in one install, `core` on
the install's); the switch wants the chosen encoder's spaces; the writer guard serves the chosen
encoder; the recipe carries the library's specs and a library recipe without them is refused;
search by picture uses the library's crop spec; the `PUT` refuses an unbuilt encoder (409) and a
stale revision (409), calls the load once, saves and starts the switch; vitest for the settings
control. Pending the wave: the settings write against Postgres, and a live check with two
libraries, one per encoder, on one stack (ingest, text search, switch both ways).
