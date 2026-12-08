# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases 0.2.0, 0.2.1 and 0.3.0 are published on GitHub; their entries below are
the content of those tags. The entry headed `Pre-release 0.1.0` is the earliest private
history of this codebase and was never published. This release is `[0.6.0]`.

## [Unreleased]

### Changed

- **`./openprocessor user setup-link` says so when the owner has already set up.** It used to make a new link for an owner who had a password. It now makes none, says the install owner has already set up and points to `./openprocessor user reset-link EMAIL` for a lost password or passkey (exit status 1), as the installer's closing message already does.

### Added

- **Owner setup requires an email, with a password or a passkey.** A setup link whose email is still editable now refuses a missing email with 422 `email_required` on both `/auth/setup/{token}/password` and `/auth/setup/{token}/passkey/verify` (which takes `display_name` and `email`; an email another person holds answers 409 `email_taken`), and a refused setup no longer spends the link. The terminal setup link (`user create`, `user reset`) names this install's own web app, or `OP_PUBLIC_URL`, and never port 5184 when no web app runs. `backup now` and the other backup commands through the API need an admin-scope API key, now said in the docs.
- **A phone video backs up by default.** `OP_PHONE_UPLOAD_MAX_BYTES` defaulted to the 50 MB ingest limit, so every longer phone video was refused. It now defaults to 4 GiB (tusd's `-max-size` and the served `upload_max_bytes` agree); the upload still resumes after a break and the person's storage quota still bounds the total.

- **People an album is shared with get one email when photos are added to it.** The settings page promised "When photos are added to an album shared with me" but nothing sent it. Photos added by the owner (the route, a large add that runs as a job, an automation rule) or by a contributor, an editor or an upload link's guest now write a `photos_added` row for each person the share reaches (direct grants, group members who have not left, active accounts only; never the person who sent the photos), one row per person for each 2,000 photos, all due at the end of the 15-minute digest window. The tick folds a window's rows into one email whose count is taken at send time under the share rule (no shared photo, no email), with both unsubscribe headers and no file name, place or person. No route or wire model changes.
- **A COCO annotation with only a polygon is imported as its box.** An annotation that has a `segmentation` of polygons and no `bbox` now becomes the tight box around its polygon (it was dropped with the warning `coco_bbox_out_of_image`); a `bbox`, when present, still wins. A run-length mask with no `bbox` is still dropped with that warning.
- **A MobileCLIP library stacks edited copies.** The edited-copy pass refused every MobileCLIP library because only PE-Core had a measured cut. MobileCLIP's is 0.93 (the highest 0.01 step under the lowest of 150 edited copies and 48 burst-frame edits, 0.9357; no pair of different public photos reaches it), recorded with every cosine in `docs/benchmarks/edited_copy_cut.json`. A guard test keeps a cut for every encoder the product serves.
- **The installer adopts an install directory that was moved.** `./setup-openprocessor.sh --dir NEW --adopt-moved-install` (with `--dry-run` for the plan) checks first and changes nothing when anything is unclear: the old directory must no longer hold an install, no container of the project may run or belong to a third directory, every path in `.env`, `.install/managed.env` and the generated overlays must be rewritable at a path boundary, and the data folder must have moved with it. It then saves the originals under `.install/moved-from-<time>/`, removes the project's stopped containers, re-creates the bind store volume that pointed at the old data folder, rewrites the old path and writes the new directory into `state.json` last. A plain re-run or the CLI in a moved directory now says it was moved and names this command.
- **A second backup place on a NAS, mount-checked.** `OP_BACKUP_NAS_DIR` in `.env` names the folder of a mounted share; `docker-compose.backup-nas.yml` (and `docker-compose.home-backup-nas.yml` for the home layout) gives the backup worker that folder at `/backup/nas`, and `./openprocessor backup target add nas --repository /backup/nas/repository --create` adds the place. The installer, `start` and `backup target add` refuse (nothing started or created) while the folder is not on a mount of its own, so an unmounted share never receives a repository on the install's disk.
- **The phone apps can pause a backup, ask before a large one, say why nothing is sending and change library.** "Pause backup" (the Backup tab and Settings) cancels the uploads under way, keeps the queue, stops "Back up now" and the background and scheduled passes until "Resume backup", survives a restart and shows "Paused". "Back up now" asks first, with the count, when it would send a hundred or more. The Backup tab reads what is left to back up, its size, the backed-up and failed counts and the reason nothing is sending ("No network", "Waiting for Wi-Fi", "Cellular data is off") from the phone's own queue and network, with no server; "Waiting" opens the files left with a thumbnail, date and size. The core serves them as `waiting_totals` and `waiting` over the phone FFI. Settings, "Change library" backs the phone up into another library without signing in again.
- Connect a phone by approving it on the computer you are signed in on (RFC 8628 shape). `POST /curation/account/devices/pairings` (session, step-up) makes a five-minute, single-use code for your own library. The phone reads it, shows the account and library (`POST /curation/auth/device/pairing/preview`), and claims it with its name and PKCE challenge (`/claim`). The computer reads the waiting phone (`GET /curation/account/devices/pairings/{pairing_id}`) and approves or turns it away (`/approve`, `/deny`, step-up, audited). The phone then polls `/curation/auth/device/pairing/token` (`authorization_pending`, `slow_down`, `access_denied`, `expired_token`) for the same revocable device key the browser path makes. Revision `0064_phone_pairing`. The system-browser sign-in stays as the fallback.
- **The ONNX files of the default models, and the points-of-interest file, can be staged as release assets.** `scripts/release/publish_onnx_assets.py` now has a row for YOLO26 small (with its labels) beside PE, YOLO11, PP-OCR, SCRFD, ArcFace and the plate detector; `scripts/release/publish_points_asset.py` stages the Overture places file with its manifest, Foursquare's notice, a licence note and `SHA256SUMS`, refusing any manifest the app would refuse. Both only write local folders and upload nothing. The root `Dockerfile` has a new target `engine-builder` that builds TensorRT plans from released ONNX with TensorRT and Polygraphy only (no PyTorch, no ModelOpt); it is not published or started yet. A local build of the target is 6.6 GB with TensorRT 11.5 and Polygraphy, no torch, ModelOpt or ultralytics, and the plate detector, SCRFD, ArcFace and PP-OCR export scripts import in it (the plate detector's head check moved from `src/services/training` to `src/domain/onnx_head.py` so it needs none of the application).
- **The library lists its vehicles, the photos grouped by the plate text read in them.** `GET {L}/vehicles` serves one entry per plate text as the search folds it (`ABC-123` and `ABC123` are one vehicle) with its photo count, first and last time seen and the cover photo with the clearest reading (a person's own text, then both readers agreeing), most photos first or most recently seen first, keyset paged, and `q` with `match` (`exact`, `fragment`, `fuzzy`: up to two wrong characters) narrows it; `GET {L}/vehicles/{vehicle_id}` is one vehicle and `GET {L}/vehicles/{vehicle_id}/photos` its photos in the timeline order, each with its tile and the reading's box. All three answer 400 `identity_text_off` while plate reading is off. It groups text the person's photos hold; nothing is looked up outside the library, and a share never serves these routes.
- **A library's plate readings are shown, corrected, searched and switched in Settings.** `GET {L}/photos/{image_id}/identity_text` serves the photo's readings (box, text, tier, `agree`, `disagree` or `single`, both texts when the readers differ, `machine` or `person`); `PUT .../identity_text/{box_id}?vehicle_item=` types the text, `DELETE` says "not a plate" and `POST .../identity_text` draws a missed plate on a vehicle, each a person's claim a later automatic reading never replaces (400 `identity_text_off` while the mode is `off`, 422 `text_charset`, `text_length` or `box_outside_vehicle`). `PhotoDetail.identity_text` is the info panel's one line (`state`, `count`, `to_check`, never a text). The library filter takes `identity_text` and `identity_text_match` (`exact`, `fragment`, or `fuzzy` with up to two wrong characters through the deletion keys of `txt.near_folds`), and the typed search adds the plates a typed text names (`ABC-123` finds `ABC123`) as one more ranked list. `PUT {P}/identity_text/policy` is open to a library and answers 409 `identity_text_unavailable` when the plate detector is not installed; `LibrarySettings` serves `identity_text_mode`, `identity_text_available`, `identity_text_unavailable_reason` and `identity_text_reader`; the capability document gains the feature `identity_text`.
- **A Helm chart scales the stack out, and a cloud-init file sets up a cloud GPU box.** `deploy/helm/openprocessor` runs the API, one worker Deployment per queue group scaled on queue length by KEDA, Triton with the frame engine in one GPU pod, Postgres and Valkey, with non-root pods and probes on `/live` and `/ready` (`scripts/deploy/validate_helm_chart.sh` is its hook). `deploy/cloud/user-data.yaml` (generated by `scripts/release/render_cloud_init.py`) installs the stack on a fresh cloud GPU server with `--footprint auto`, keeps the owner's setup link in the login banner only and shows the model licences; a Packer template for a DigitalOcean 1-Click and the Vultr vendor data are prepared. Nothing is published and none of it has run on a real cluster or cloud yet. See [Kubernetes](docs-site/docs/deployment/kubernetes.mdx) and [a GPU server in the cloud](docs-site/docs/deployment/cloud.mdx).
- **The Android app zooms, plays video and shows the albums other people share.** In the viewer a pinch zooms a photo up to five times, a double tap zooms in and out, and a zoomed photo can be moved (an unzoomed one still swipes to the next); a video has a Play button and a Live Photo a Play Live Photo button, both through Media3 (`androidx.media3` 1.11.1, Apache-2.0); and the Albums tab lists "Shared with you" albums and opens one read-only, with its photos in the album's own order, a viewer with zoom, and the caption the share lets out (the core's `SharedAlbums`, which the app did not use before).
- **The iPhone app drops queued uploads of albums the person stopped backing up.** Narrowing the scope used to leave the uploads already queued for the dropped albums, which were sent after all; the core's `drop_outside_scope` removes what waits for upload outside the new scope (never a file being sent, a copy the server holds, or an asset the person erased), and widening the scope lists it again.
- **Turning a library's plate text to `off` removes the stored readings.** `PUT .../identity_text/policy` queues the `identity_text_purge` job when a library's effective mode turns to `off` and answers `purge_job_id` (an `Idempotency-Key` is accepted; null while a re-read or a vote runs). A ten-minute beat tick (`op.periodic.identity_text_purge`) starts the same job, at most four per tick, for a library that is `off` through the deployment ceiling or whose start was busy, while its readings or text-search copy still hold a row. Schema `0059_identity_text_count` adds the definer function `txt.box_text_count`, so the purge now counts the fragment copy (`before_txt`, `after_txt`).
- **One setting says which models Triton loads at start, and `/ready` follows it.** New `OP_TRITON_PRELOAD` (a comma list; unset is every model the API can call) and `OP_TRITON_ON_DEMAND` (`true`: a model Triton did not preload loads on its first call). A start script in the Triton image (`docker/triton/start.sh`, copied by `Dockerfile.triton`) turns the list into `--load-model` flags and execs `tritonserver`, so the compose `command` is the script plus the flags that are not `--load-model`, and NVIDIA's entrypoint of the base image still runs first. With `OP_TRITON_ON_DEMAND=true` the models in the list must be READY and every other required model only has to be loadable (in Triton's repository index, loaded or unloaded): `/ready` lists them as `services.models.loadable`, a job that meets an unloaded one loads it and goes on, and `./openprocessor start` does not wait for them. A model missing from the repository or failed to load still fails `/ready`. With faces off the CLI, the installer and the Makefile drop the face models from the default list. Docs: [Triton model management](https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md), [repository extension](https://github.com/triton-inference-server/server/blob/r26.11/docs/protocol/extension_model_repository.md).
- **Idle base models give their card memory back.** New `OP_TRITON_IDLE_UNLOAD_S` (default 300; 0 is off) and the beat tick `op.periodic.model_idle_unload` (every 60 s on `periodic`, only with `OP_TRITON_ON_DEMAND=true`). It unloads, through Triton's model control API, a base model of the installer's list that is READY, not in `OP_TRITON_PRELOAD`, idle past the limit (the later of its `last_inference` and the time a pass first saw it loaded) and quiet since the last pass (`inference_count` unchanged). The marker (when a pass first saw each model loaded) is `deployment_settings('triton_model_residency')`, a key added by schema `0060_triton_model_residency`. Promoted project models are never on the list, and an unload Triton refuses fails the tick instead of being hidden. An engine call that fails because its model was unloaded loads the plan's missing models and runs once more (`model_residency.call_reloading`); a second failure fails the call. The video analysis and the text re-read, which hold only a frame-engine pool, now open a Triton pool of their own for the job when models load on demand (`src/services/models/job_pool.py`), so a still's or a text read's call can load a model and retry too. The plain routes and workers now ask the Triton pool, not the frame engine's, to load a plan's models on demand (the engine answers `ModelReady` for its own model only, so the old check could never load anything). Docs: [Triton model management](https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md), [statistics extension](https://github.com/triton-inference-server/server/blob/r26.11/docs/protocol/extension_statistics.md).
- **Plate text can be searched with two wrong characters, and a share can carry it (schema `0058_identity_text_library`).** The closed lists grow by the values the library's plate reading needs (`analysers.kind`: `identity_text_boxes`, `identity_text_read`; `box_texts.reader`: `line_reader`; `region_text_runs.trigger`: `library_pass`). `txt.item_box_text` gains `del_keys` (the deletion neighbourhood of each fold token of at most 12 characters, SymSpell style), a GIN index `ix_item_box_text_del_keys` over `(project_id, del_keys)`, and the functions `txt.deletion_keys` and `txt.near_folds` (the tokens within two edits of a key, by `levenshtein_less_equal`, capped at 10,001); `txt.put_box_text` keeps the keys. The upgrade fills the keys of stored rows in committed chunks of 5,000 and builds the index concurrently. The bootstrap now installs `fuzzystrmatch` (contrib, trusted). Album shares, links and partner shares gain `include_plate_text` (default false; wire field on create, edit and read): a share carries no plate text unless its owner turns it on, and then `SharedPhotoDetail.identity_text` serves the photo's plate text.
- **Plate text is part of the library screens: the photo's info panel, Settings, search, sharing and a Vehicles page.** The info panel gets a "Plate text" section after "Objects found" (each reading with the served agreement and tier words, "Use this reading" when the readers disagree, an inline edit, "Not a plate" after a confirm) and the viewer a plates toggle that draws the boxes; a list narrowed by a plate opens each photo with the boxes on. Settings gets a Privacy section with the "Plate text" switch (on by default, disabled with the reason while the detector is not installed, a confirm before turning it off because the stored readings are removed). The photo lists take a "Plate text" filter (`?plate=` and `?plate_match=`, shown as a chip) and the link, album and partner shares a "Include plate text" switch (off by default). Vehicles sits beside People in the library sidebar: one card per plate text with its cover, photo count and last seen, a plate search box, a sort by photo count or last seen, and a page of the vehicle's photos in timeline order.
- **A plate the detector missed can be drawn, the plates to check are listed, and a library can count and remove its plate text.** `POST {L}/photos/{image_id}/identity_text` no longer takes `vehicle_item`: the server puts a drawn plate on the smallest vehicle of the photo the box lies inside (422 `box_outside_vehicle` when it lies inside none), so a vehicle with no reading yet takes a plate. The library filter takes `identity_text_to_check` (photos holding a plate the two readers read differently; 400 `identity_text_off` while reading is off). `GET {L}/identity_text/estimate` counts the photos holding a vehicle large enough to read, and `POST {L}/identity_text/purge` (an `Idempotency-Key`; 409 `identity_text_still_on` while reading is on) removes every stored reading of a library. `GET {P}/identity_text/words` is open to a library and also serves the plate states, the reasons plate reading is unavailable and the control labels, so the screens render the server's words. Cropwright adds Add a plate, Settings, Privacy (the estimate, Remove all plate text) and To check on Vehicles and in the browse filters.
- **A footprint says how big a host the stack is sized for.** New `OP_FOOTPRINT` (`tiny`, `small` or `standard`, default `standard`) and one table of per-footprint values in `scripts/lib/footprint.sh`, with `src/config/footprint.py` as its Python twin and a test that keeps them equal. The values are proposals until the measurement wave. The footprint harness in `scripts/bench/footprint/` (one sampler of the stack's working-set memory, card memory per container and the host's `MemAvailable`; latency probes; a run driver; `footprint_bars.tsv` and its gate) and `scripts/bench/vram_ballast.py` measure them. `scripts/bench/scale_run.py` uses that sampler.
- **The home layout runs the whole app in about ten containers.** On a `tiny` or `small` footprint the CLI and installer add `docker-compose.home.yml`: `worker` (the bulk queues, and the curation tier's three when that tier is on) and `worker-fast` (`interactive`, `periodic`, `media_remux`) replace the one-queue workers, which move into the profile `split-workers`. Each queue still has exactly one consumer; each worker starts with `--hostname`, a healthcheck on its own node, `--prefetch-multiplier=1`, `REMAP_SIGTERM=SIGQUIT` and a stop time of the longest member (210 s); the beat stays `jobs-beat`. The overlay sets memory limits for the Python containers, the front and the web services, and lowers Triton's and the frame engine's host-memory reservation. New footprint-table settings: `OP_HOME_BULK_MEM_LIMIT`, `OP_HOME_FAST_MEM_LIMIT`, `OP_HOME_API_MEM_LIMIT`, `OP_HOME_TRITON_MEM_RESERVATION` (and, from the table, `OP_HOME_BULK_CONCURRENCY`, `OP_HOME_FAST_CONCURRENCY`, `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, `OP_STOP_GRACE_HOME`). The merged workers hold the secrets and mounts of the services they replace, the database owner and superuser passwords and the SMTP password among them. A test checks the connection total of each footprint against `max_connections`. Docs: [Celery workers](https://docs.celeryq.dev/en/stable/userguide/workers.html), [optimizing](https://docs.celeryq.dev/en/stable/userguide/optimizing.html#prefetch-limits), [Compose profiles](https://docs.docker.com/compose/how-tos/profiles/), [merge rules](https://docs.docker.com/reference/compose-file/merge/).
- **A phone connects to an install with its own certificate authority by scanning the code.** The connect answer (`GET {L}/phone/connect`) gains `pin`, the base64 SHA-256 of the key of the certificate the web app serves (`OP_TLS_PIN_SHA256`, written with `OP_TLS_LOCAL_CA` by the installer and `network lan`), and `local_ca`, the served steps and the address `/trust/ca.pem` where the web app now serves the public certificate (only `secrets/tls/ca.pem`, a copy the installer makes; never the key). The code carries the pin; the phone core builds its client with a rustls verifier that accepts exactly that key (and a certificate inside its dates), so nothing is installed on the phone; a changed key is refused with "scan the connect code again". The iPhone app answers the same challenge for its directory calls and its background upload session. A certificate the owner supplied (HSTS on) carries no pin. `network lan` and `local` now recreate `phone-upload` with the web app so tusd moves with it and serves the new certificate. The Phones page shows the optional browser-warning steps; the library's empty state offers "Connect a phone"; the installer's closing lines say where the code is.
- **The phone apps are built and tested by CI, and released by one command each.** `.github/workflows/phone-ios.yml` (macOS runner) and `phone-android.yml` (Linux runner with KVM, the Gradle managed emulator) run each app's own `scripts/test.sh` on a change to the app, the phone core, `contracts/` or the workflow; neither signs. `bundle exec fastlane beta` (`phone/ios/fastlane/`, certificates through `match` read-only) uploads a signed build to TestFlight and `bundle exec fastlane internal` (`phone/android/fastlane/`) uploads a release bundle signed with the upload key to the Play internal testing track; each stops at once and names any missing secret. fastlane 2.242.0 is pinned in a `Gemfile.lock` per app. `docs/PHONE.md` is the user guide and the developer notes for both apps, with a page in the docs site for each audience.
- **The database runs our own PostgreSQL image with VectorChord.** `docker/postgres/Dockerfile` builds `openprocessor-postgres` from the pinned `pgvector/pgvector:0.8.7-pg18-trixie` digest plus the maintained VectorChord fork pgsty/vchord 1.5.0 (its `.deb` checked against the release's SHA-256, AGPL-3.0-only, see `ATTRIBUTION.md`), with `vchord` preloaded. Compose runs it as `OP_POSTGRES_IMAGE` (images.lock key `postgres`, built by the dev overlay, scanned and published by the release); the live harness, the bench stack, the db test fixture (`make postgres-image`), the CI db job and the Rust test helper run the same image. The bootstrap creates `vchord` (with pgvector's `vector` through `CASCADE`) and refuses a server that did not preload it, naming `shared_preload_libraries`.
- **PostgreSQL memory is sized from the host.** New `OP_PG_EFFECTIVE_CACHE_SIZE`, `OP_PG_WORK_MEM` and `OP_PG_MAINTENANCE_WORK_MEM` beside `OP_PG_SHARED_BUFFERS` and `OP_PG_MEM_LIMIT`; the installer sets all five from the host's memory (a quarter of it for the container, between 2 and 64 GB; shared buffers a quarter of that, the cache estimate three quarters; `scripts/lib/host_sizing.sh`) and keeps a value you set. The defaults are a 16 GB host's (4 GB container, 1 GB shared buffers, up from 512 MB). `pg_stat_statements.max` is 10,000 and `log_lock_waits` is on.

- **The holiday country and region are picked by name.** New `GET {L}/holiday-countries` serves every country with holidays (`code`, `name`, in name order) and `GET {L}/holiday-countries/{country}/regions` the regions of one with holidays of their own, named from the `holidays` package's own names or ISO 3166-2 (a region the standard does not name is listed by its code; an unknown country is `422 holiday_place_unsupported`). Library settings replaces the two code boxes with searchable pickers over these lists. New package `pycountry` 26.2.16 (LGPL-2.1, unmodified, see `ATTRIBUTION.md`).
- **About says what you are running and under which terms, from the server.** New public `GET {api_prefix}/about` answers the product, release, commit, build time, API version, licence (`AGPL-3.0-or-later`), copyright line, source and documentation links, the paths of the licence text and the third-party notices, and the features that can be off; `GET {api_prefix}/about/license` and `/about/notices` serve `LICENSE` and `ATTRIBUTION.md` as plain text. The routes are public so the sign-in page can offer the source (AGPL-3.0 section 13); the payload holds no secret, host name or path. The api image bakes `OP_BUILD_VERSION` and `OP_BUILD_DATE` (and carries `org.opencontainers.image.version` and `.created`) next to `OP_BUILD_SHA`, and ships `LICENSE` and `ATTRIBUTION.md`; `scripts/release/build_and_publish.sh` passes them. The About dialog describes the Library and the Projects workspace, shows the facts with a "Copy version details" button, the licence, the copyright and the links; it opens from the mark in the top bar, from the account menu and from the project list. Settings, System status shows the same Version block and the sign-in and setup pages carry a footer with the version, the licence and the source link.
- **Ask the library search a question in your own words, with no model running.** `POST {L}/search/ask` queues the job `library_search_ask` (interactive queue) and `GET {L}/search/ask/{job_id}` answers `AskAnswer` with the chips and filter the search takes. The question is read by rules against what the library holds: the new question words file (`examples/understand/question_words/en.json`) gives chips of kind `favourite`, `text` (a quoted phrase read in the photo, exact), `media` (videos) and `colour` (a color of the photo), leaves street addresses and "videos or screenshots" as words, then the sentence parser reads the rest (people, places, dates, cameras, albums, keywords, objects, meanings). The words that only frame a question ("can you show me") leave the query the meaning search ranks by. No request goes to a model whatever the `questions` setting says (`off` answers `off`; `local` and `hosted_text_only` both read by rules), so the outbound page no longer lists typed questions. The answer holds names of the library and is cleared within the hour; no log line holds the question. On the 100 held-out questions of the chapter 10 set, read offline against its vocabulary, 95 have exactly the expected chips (the sentence parser alone: 48). A name cut from the middle of a sentence no longer joins the words around it in the text a translator reads ("a catat the beach").
- **Two photos of one place in another framing are one moment: the look-alike cosine is measured per frame space (PE 0.72, MobileCLIP2-S2 0.765).** On the owner library (build w31, 13 memories) no two picks of any memory were at or above the old 0.80 (the largest pair was 0.799), yet the judge still saw look-alikes in two memories: the 20 look-alike pairs its sheets show lie at 0.716 to 0.797 (median 0.742), against a 99th percentile of 0.76 for the other 2,634 pairs. 0.80 took none of the 20; 0.72 takes 18 of them and 1.9 percent of the other pairs, and an outing's pool keeps about 25 percent fewer moments. The thinning compares a photo with every photo already kept, in the encoder the library serves, so the cause was the number, not the pairing. `selection.lookalike_cosine` is now unset by default (the frame space's measured value; a number set in the profile still wins) and a frame space with no measured value refuses (`LookalikeCutMissingError`). The MobileCLIP2-S2 value is the cut that picks as many pairs as PE at 0.72 on 4,818 photos both encoders hold (0.764), not yet judged. `GENERATOR_VERSION` is `memories/8`: rebuild with `POST {L}/memories/build`.
- **The memories build says why each memory it removed went.** The result of `library_memories_build` gains `removed`: one entry per deleted memory with its `memory_id`, `kind` and `reason` (`too_few_moments`, `shares_photos`, `no_photos`, `duplicate` or `not_made_any_more`), at most 500; `cleaned` still counts every one. A build that cleaned 3 events now names the 3.
- **A memory's "about" serves the key of a place.** `MemoryAboutFact` gains `place` (`locality:<id>`, `admin1:..` or `country:..`, the value the `place` filter takes; null for any other subject and for a frequent place), read from `place_details` in the same statement that names the entity. The memory page can then link a place chip to that place's photos.
- **`./openprocessor quarantine on|off|status` is one command for the quarantine overlay.** It writes `OP_QUARANTINE_OVERLAY` in `.env` through the CLI's own writer (no other value is printed), runs `up -d` so only the services whose configuration changed are recreated, and prints whether `api` mounts the sources folder writable or read-only, read from `docker inspect`; `status` changes nothing. It replaces a hand edit of `.env` plus `./openprocessor start`.
- **`start` and the installer's `up` clear the half-created containers of an interrupted recreate.** Ctrl-C during a recreate left compose's replacement container under a `<12-hex>_<project>-<service>-1` name in state `created`, and the next start failed with "container ... has no healthcheck configured". Before an `up`, the CLI and the installer now remove this project's containers in state `created` whose name has that form; running containers and other projects are never touched.
- **A Live Photo's motion plan serves the probes for its clip.** `GET {L}/photos/{image_id}/motion/playback` answers `probe_types` (the same `ProbeType` list a video serves, built from the clip's stored facts; empty for an unreadable clip and in the POST answer), so the viewer can ask the browser what it plays and send the keys back as `supported`.
- **The library's screens show what the knowledge graph found.** A person page lists who they are often with and their groups, each name a link to that person; a memory page says why it was made and what it is about in the same "Why this memory" block as its reasons, with a link for a person, an event or a trip; Library settings offers the inferred home as "We think home is ... since ..." with a Confirm button while no home is set. The memory kinds "Groups" and "Last time together" are listed by the labels the server serves. A chip (`Chip`) can now be a link (`href`).
- **A video's face tracks are served whether or not a person holds them.** New `GET {L}/videos/{image_id}/face_tracks` (`cursor`, `limit` 1 to 200) lists the tracks of one video by track number: `track_no`, `start_s`, `end_s`, the `exemplar_face_id`, the `person_id` once the exemplar is placed in one (`assigned` or `confirmed`) and its `state`. `GET {L}/videos/{image_id}/people` lists persons only, so a track whose exemplar never reached a person was invisible. A track of a hidden person or of one a hide rule names is left out, and a video the view leaves out is 404.
- **The albums and memories lists filter by typed words on the server.** `GET {L}/albums` and `GET {L}/memories` take `q` (at most 80 characters): only the entries whose title has a word beginning with each typed word are listed, ignoring case and accents, read through the collection word index, and `total` follows it. The print source picker sends it instead of filtering the pages it had loaded.
- **Confirm, reject or move a whole list of faces in one request, with a count first.** `POST {L}/people/{person_id}/faces/confirm` and `/reject` take `face_ids` as before or `select` (a person's faces, optionally in one `state`, or its review band `suggestions`, less `except_face_ids`: "Select all 4,200" without sending an id); `dry_run` writes nothing and answers `n_faces`, `n_photos` and `n_skipped`, and the write over a `select` sends the `n_faces` it saw as `expected_count` (409 `confirm_mismatch` when the list changed; 422 past 5,000 faces). A yes on a face the person already confirmed writes no claim. New `POST {L}/people/{person_id}/faces/move` (`into_person_id`) takes faces the person holds or is suggested to another person for good (a `face_rejected` here, a `face_confirmed` there). A list or a move is one operation with one undo. A list never holds a locked or hidden photo's face or a face another person confirmed.
- **A duplicate group serves its members in plain words and with the facts that decide a keep.** `GET /near_duplicates/groups/{group_id}` gives each member a `similarity` (`band`, `words` such as "Nearly identical" or "Very similar", and a meter `percent`) read against the cut the run grouped at, and at the image level a `photo` with its file name and format, resolution, size, capture time and an `edited` marker. `POST {L}/stacks/{group_id}/keep_top` takes an optional `image_id`: that photo is kept and the others go to the trash (the dry run counts them; 422 for a photo outside the stack).
- **A person's interface preferences are served and follow them to every device.** `GET` and `PATCH /curation/account/ui_preferences` keep the tile size of each family of grids (`tile_size`: timeline, search, collections, people, duplicates, workspace; a rung 0 to 4) and the sidebar groups the person folded (`sidebar.collapsed_groups`) in `users.ui_preferences` (migration `0051_ui_preferences`: one `jsonb` object, at most 4 kB). The wire models are an allow-list of keys with a shape for each value, so a key outside the list or a rung outside 0 to 4 is a 422, and a stored value of the wrong shape reads as its default (`src/domain/ui_preferences.py`). The photo thumbnail route takes `size` up to 1600, the largest stored rendition, so a grid tile can ask for the smallest one that is sharp at its size. New keymap actions `global.tile_bigger` and `global.tile_smaller`.
- **"market or garden" is one rule when one part is an album.** The understood search joined an "or" or a "not" only over parts a rule could hold, and the rule grammar had no album field, so a sentence such as "market or garden" (a keyword and an album) stayed plain words. The rule grammar gains the field `album` (operator `in`, a list of album ids; `GET {L}/rules/schema` serves it), and the sentence parser joins an album into an `any` or `none` rule like any other part.
- **The memories knowledge graph has its tables, its writer and its job.** Migration `0051_knowledge_graph` adds `entity_relations` (typed edges between entities, each with the analyser that wrote it), `place_details`, `group_details` and `holiday_details`, the entity kinds `frequent_place`, `social_group` and `holiday`, the memory kinds `group` and `last_seen`, `event_details.away_evidence`, and the partial index of located photos. The job `library_graph_build` (scope `full` or `people`) runs the registered stages one at a time under a per-project lease; a nightly tick starts it at local hour 2, after the meanings and before the memories. The `graph` section of the memories profile holds the numbers it is built with. Forgetting a person or deleting an event removes their relations in the same transaction. No stage is registered yet, so the build writes nothing and the memories are unchanged.
- **A Live Photo's clip that was stored as a video leaves the videos when a scan pairs it.** The metadata scan paired a clip with its still only when the clip was first read after the still, or in a relink pass that ran after every source had been read; one failed source hid the pass and 2,251 clips of one library stayed in the timeline as videos (and were analysed). A stored clip that a re-read now pairs is removed as a video in the same pass (its analysis rows and derived files go with it), and each source's clips are paired as its own media pass ends.
- **A bundle install can have video analysis: `--tiers ...,video`.** The release bundle now ships the video engine's sources (`docker/video-engine`, `native/video_engine`); the installer asks you to accept NVIDIA's DeepStream licence (`--accept-deepstream-licence` unattended; without it the tier stays off with a message), builds the engine image on your machine from NVIDIA's pinned image, exports its detectors into `pytorch_models/video`, writes `OP_VIDEO_ANALYSE=on` and `OP_VIDEO_ENGINE_URLS`, adds the `video` profile and places the engine on the media card (`VIDEO_ENGINE_0_GPU_ID`, `--gpu-plan video=N`). `./openprocessor models install --only video` exports the detectors alone.
- **`OP_SOURCE_EXTRA_ROOTS` (`--extra-source-root ALIAS=DIR`): one list of extra source roots, mounted into every service that reads sources.** The installer and `./openprocessor start` generate `docker-compose.source-roots.yml` from it and from the merged compose configuration: every service that mounts `/data/source` gets each root at `/data/<alias>` read-only and `OP_SOURCE_PATH_ALIASES`; the front and the frame engine get `/data/keys/<alias>`; the video engines get `VE_MEDIA_ROOTS`. A hand-kept per-service list had missed `library-scan-worker`, whose metadata scan failed with "not under a configured photo root". A test renders the real compose file and fails when any service that mounts the source folder lacks a configured root. Set together with `OP_SOURCE_PATH_ALIASES` it is refused; move a hand-written list into it (INSTALLATION.md, "More than one source root").
- **A memory's slideshow moves in a plan the server serves, not one zoom for every photo.** Each shot is one of `still`, `pan`, `push_in` or `pull_out` (`motion.kind`, read from its rectangles); a pan slides a window toward the subject's box or faces across the room the photo leaves, a push in or pull out is anchored on the subject, and no shot moves the way the one before it did. On the landscape preset two consecutive portrait photos of one chapter may share the frame, and three portrait photos of one burst always do (`split: {slot, of}`; a cell is cropped to its own shape and holds still). A shot is held for its mood's time (about 2 s warm, 2.5 s calm, 1.6 s upbeat, rounded to whole beats of the track; the first shot half as long again, the last twice as long, the outro card 4 s). About two zooms go to each pan and nothing rotates; a crop that is already under half of the photo is not zoomed. Joins are cuts inside a chapter and a fade between chapters (an upbeat memory cuts more, a calm one fades more; the new `slide` serves a cut that cannot be matched, and the render maps it to `xfade=slideleft`). Every number is a named field of `src/domain/motion_style.py`. A chapter's first shot carries `chapter_card_s`, the seconds its title stands over the picture. The plan is seeded by the memory, so a replay is the same. The player draws each motion as one CSS transform and holds every motion still under `prefers-reduced-motion` (a slide becomes a crossfade). The render does not draw shared frames or the chapter card yet: it plays the cells one after another.
- **A video's detail serves its folder.** `GET {L}/videos/{image_id}` answers `folder`, the folder part of the file's name in its source, as the photo detail does, so two videos with the same file name in different folders can be told apart (the video test kit keys by it).
- **A contributor copies photos from their own library into a shared album.** `POST /curation/shared/albums/{share_id}/copy` queues the job `share_copy`: the front streams each photo's kept original or source file into the album library's landing folder (`POST /internal/photo-path/v1/land_copy`, which opens the file without following a symbolic link and refuses one whose SHA-256 is not the photo's recorded one), and the shares' upload commit keeps it and adds it to the album with the contributor's name. A photo whose bytes the album's library already holds is only added to the album, and only when it is shown there; photos the contributor's own rules keep out are counted in `left_out_by_rules`; the result never says why a photo was not added. A library whose location policy keeps no place is refused with 409 `location_forbidden`.
- **A contributor reads the progress and result of their copy.** `GET /curation/shared/albums/{share_id}/copy/{job_id}` answers the job's state and, when it ends, `added`, `not_added`, `left_out_by_rules` and `cancelled` with the sentence to show; anyone but the contributor who started the copy gets the one 404.
- **`./openprocessor network status | lan | local` switches the web app between this computer only and your local network, and the LAN web app serves https.** `status` prints where Cropwright is published, each LAN address (this computer's IPv4 addresses on non-docker interfaces), the sign-in address `OP_PUBLIC_URL`, the certificate and that the backend ports stay on `OP_BIND_ADDRESS`. `lan [--address IPV4] [--url https://HOST[:PORT]] [--tls-cert FILE --tls-key FILE]` and `local` write `OP_CROPWRIGHT_BIND_ADDRESS`, `OP_PUBLIC_URL` and the certificate, force-recreate `cropwright`, `api` and `api-py`, and run the installer's health checks (over https when a certificate is in place); they never write `OP_BIND_ADDRESS`. The installer's `--lan` switches an existing `--local-only` install to the LAN and `--local-only` switches it back (a plain re-run still keeps what is installed); `--tls-cert` and `--tls-key` give your own certificate. On a LAN install the installer and `network lan` make a certificate for every LAN address and the host name, signed by a local authority (`secrets/tls-ca/ca.pem`, key mode 600): trust `ca.pem` once per device. `scripts/tls/make_self_signed.sh --ca` makes it. Before this, a browser on another computer was refused at sign-in (the API accepts only the origin of `OP_PUBLIC_URL`, which a LAN install left empty) and could not keep the `Secure` session cookie over plain http. See INSTALLATION.md, "Use it from other computers on your network".
- **The server knows which photos are HDR and how.** The capture reader (`capture@6`) reads a photo's own tags: a gain map (Adobe's `hdrgm` XMP, Apple's gain map image, a gain map auxiliary image or the `tmap` brand) is `gain_map`, a PQ or HLG transfer characteristic of a HEIC or AVIF still is `pq` or `hlg`, anything else `none`, and a file with no tag table is left unread (null). `PhotoDetail.hdr_kind` and `hdr_label` ("HDR (gain map)") serve it, and every photo already stored is read once more by the capture re-read. No pixel is opened for it.
- **Manage people from the server's terminal: `./openprocessor user list | disable | enable | sessions-revoke EMAIL`, beside `setup-link` and `reset-link`.** They go through the account services, write their audit rows with the system as actor, take no password, refuse the install owner (so the server cannot lock itself out) and exit 1 with a sentence for an unknown email. `docs-site/docs/operations/accounts-and-sign-in.mdx` and INSTALLATION.md say how.
- **The installer asks for `OP_PUBLIC_URL` on a published bind, sets `OP_TLS_HSTS` from the certificate in `secrets/tls`, and prints the install owner's one-time setup link at the end of an install or upgrade while the owner has not set up.** A self-signed certificate keeps HSTS off and the installer says it means a browser warning and no passkeys. The summary no longer says the API has no authentication; SECURITY.md lists what accounts do and do not protect.
- **The upgrade acceptance phase checks that the owner's setup state and the project count are unchanged by an upgrade.**
- **`OP_FRAME_ENGINE_HOST_DECODE_MIB`, the host memory photo decodes on the host may hold together.** Unset, it is the larger of a floor (what one photo of `OP_FRAME_ENGINE_MAX_MEGAPIXELS` with a file of `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` needs on the most expensive path, about 3.04 GiB at the defaults) and the smaller of 8 GiB and a quarter of the engine's memory; a value under the floor refuses the start. Two engine series report it: `op_frame_engine_host_decode_bytes_in_use` and `op_frame_engine_reduced_decodes_total{container}`; the decode route `cpu_over_cap` is new.
- **Picking a colour shows the photos that clearly show it, strongest first.** `GET {L}/colours/{colour}/photos` lists one colour's photos by strength (half the colour's share of the picture, half its share of the picture's centre), the newest added first among equals, paged by cursor and narrowed by the other filter terms; a name no colour has is `422` with the served colours. The Search screen reads it when one colour is the only term, says "Strongest Red first", and the photo viewer walks that list with the new `colour:<name>` neighbours context.
- **A photo you save over in a watched folder stays the same photo.** Ingest used to make a second photo at the same path (the content hash was new) and left a `checksum_mismatch` finding on the old one for ever. A folder file is now known by its key: when its version (`mtime_ns:size`) differs, or, for a photo with no stored version, its time is later than the photo's first ingest, the photo at that key is refreshed. It keeps `photo_key`, `image_id`, albums, favourite, titles, people and its claims, and the thumbnails, embeddings, faces (an old machine face with overlap of 0.5 or more keeps its person), colours, text, place and near-copy stacks are computed again; faces a person drew or imported are never moved and are counted in `human_geometry_kept`. New bytes with the old time and size (bit rot) and videos are refused as `content_changed_in_place` and stay a finding; two present photos at one key are refused as `path_held_twice`; `changed_meanwhile` is retried. An edit that keeps both the modification time and the size is not detected. See `docs/CURATION.md`, "A file edited in place".
- **`scripts/curation/repair_same_path_photos.py` and the job `library_path_repair` repair the duplicates made before that.** Without `--apply` it lists each file that two or more present photos hold, with their times and the decisions on each, and changes nothing; `--apply` keeps the oldest photo of each, removes the newer ones as rows and generated files (never the file; no tombstone, no quarantine move, the sidecar stays) and sends the path through ingest so the kept photo is refreshed. A group with a combine copy is left alone, and a group whose newer photos hold a person's decisions is refused unless `--include-claimed`. The job shares the `bulk_ingest` group, so it never runs beside a source run.
- **The health report words a file still being copied in as waiting to be imported, and a changed file that holds another photo's bytes names that photo.** A file modified within the folder scan's settle window (`SETTLE_S`) is not "in your folder but not in your library" until the next pass; a `checksum_mismatch` whose new bytes are another photo's says so (`same_as`), and nothing is merged or deleted.
- **The ch9 health row plants an edit in place.** The fourth fault, `edited`, saves another app's edit over one stored photo and ingests its path once more; the bars `health_edit_refreshed`, `health_edit_second_photo` and `health_edit_finding` score the same image id, a library no larger and no finding.

- **A sentence search no longer loses photos to a keyword or an object it only guessed.** `GET {L}/search/understand` now marks each chip `applied`: person, place, date, camera and album chips filter as before, while keyword and object chips (and an "or" rule made only of those) are offered and rank through the new `query`, the sentence without the words of the applied chips. `apply` turns an offered chip into a filter; a negation ("without dogs") stays applied, because a text ranking cannot exclude. In the search bar an offered chip is drawn with a dashed outline and a filter icon, named "Only photos with Cat — tap to filter"; a tap asks again with its id in `apply` (kept in the address), and the search runs on `query` and `filter`. On 500 caption searches the sentence path found 309 target photos against 449 for plain search, because every keyword chip and a quarter of the object chips excluded the photo.
- **People an album is shared with can comment on it and like its photos.** `POST /curation/shared/albums/{share_id}/activity` takes a comment (1 to 2,000 characters, Unicode NFC, no control characters but line breaks, no direction overrides; stored and served as plain text) on the album or one of its photos, or a like (one per person and photo, a second answers the first); a photo that is not shared now is the one 404, and the owner's comments-off switch refuses new comments and keeps the old. `DELETE /curation/shared/albums/{share_id}/activity/{activity_id}` removes a line for its author or the library's owner. The album's owner gets one `comment_added` email row per comment.
- **A partner's library lists its months from the month summary.** The months and the undated count of a library shared whole are the summary of the shown photos less the shown photos the share rule leaves out (videos, photos not yet processed, photos a block or hide rule covers), read from those photos only, instead of a pass over every photo of the library.
- **A library shared whole as a partner proposes the same people as a shared album does.** The shared-people match (`POST {L}/people/{person_id}/links/find`) also looks at the persons with a face in a photo of a library shared with you as a partner, and the proposal's picture comes through the partner route.
- **A wrong link password answers 403 `share_password_wrong`.** It was 403 `validation_failed`; the rate limit is unchanged.
- **The owner can take any comment or like out of an album's share.** `DELETE {L}/albums/{album_id}/share/activity/{activity_id}` answers 204 for the library's owner and 404 for anyone else or a line that is not there.
- **An album's activity is a list.** `GET /curation/shared/albums/{share_id}/activity` serves comments, likes and "Sam added 12 photos" (grouped by person and day, from who added what), newest first, as keyset pages of 50; lines about a photo that is not shared now are left out when the list is read, and the page serves the comments-off sentence and the comment length limit.
- **Guests and contributors can upload photos into a shared album, and the owner can take a link's uploads back.** An album link with uploads on takes photos from anyone who holds it (`POST /curation/s/{link_id}/upload`), and a person with a contributor or editor grant uploads with their account (`POST /curation/shared/albums/{share_id}/upload`). Both are the front's one upload receiver: before a byte of the body is read, Python runs the share guard and answers the library and what the share may still take (the link's files and bytes left, or the owner's quota, whichever is smaller; an unknown, revoked or expired share is the one 404, a full link 413 `share_upload_limit`, an owner over quota 413 `quota_exceeded`), and the front stops reading at those bytes. The commit counts the files and bytes against the link in one conditional update before anything is kept, so two uploads at once cannot pass the limit together; the photos go through the ordinary ingest, join the album with who sent them (a guest's typed name, or the person) and appear when processed. The sender's answer is accepted or refused for each file: a duplicate is answered as accepted and is added to the album only when it is shown, so the answer never tells what the owner's library holds. `GET {L}/shares/links/{link_id}/uploads` lists how many photos each guest name added, and `DELETE` on it moves exactly those photos to the trash as one operation that can be undone (`op_id`, or `job_id` above 200 photos); a photo the library already held is never moved.
- **Public links to an album or to chosen photos, for people with no account (chapter 15).** The library's owner makes a link (`POST {L}/shares/links`, `GET` lists, `PATCH`, `POST .../rotate`, `DELETE`): the address is `<OP_PUBLIC_URL>/s/#<key>` (43 characters of `secrets.token_urlsafe`) or `/s/<own-name>` with a password, shown once, only its SHA-256 stored; a non-loopback `http` address is refused. A link has an expiry (1 to 365 days), an optional password, a details choice the library's location rule must allow, a download switch and, for an album, an upload switch. A visitor posts the key once (`POST /curation/s/open`), gets a cookie per link and gives the password through chapter 13's hasher and limiter (30 a minute per address; 10 wrong per link and address in 15 minutes and 100 an hour per link lock it, a limiter that cannot be reached answers 503); an unknown, a revoked and a revoked-and-expired link are one 404. A set, changed or removed password, a rotate and a revoke end every visit in their own transaction. `POST /curation/s/{link_id}/zip` starts the job `share_zip` (the owner's one zip writer with no sidecar, numbered names and a counts-only manifest; one at a time and five a day per link; 24 hours); every read of a zip checks that each packed photo is still shared and withdraws it (410 `share_zip_stale`) if not. `op.periodic.share_sweep` (hourly, advisory lock 106) deletes expired visit records and old zip files; an erasure deletes the library's share zips and a restore deletes every visit record.
- **Share an album with people and groups.** The owner of a library shares an album as viewer, contributor or editor (`GET {L}/shares/choices`, `GET` and `PUT {L}/albums/{album_id}/share`, `POST`, `PATCH` and `DELETE .../share/grants`, `DELETE .../share`), sees what the share leaves out and why, and changes or ends it at once. A person it is shared with finds it under `GET /curation/shared`, browses it through the share read path, and does what the role allows: a contributor takes out the photos they added, an editor any photo, edits the title, description and cover and reorders (the library's own operations, under the editor's name, undoable by the owner), anyone leaves (`DELETE /curation/shared/albums/{share_id}/membership`). Taking photos out never trashes them. A role too weak for an act is `403 share_role_missing` (a new error code, served with a sentence).
- **A Live photo or Android motion photo whose clip a browser cannot open now plays in every browser.** The clip's stream facts are stored once, when it becomes a member of its photo (a scan, an adopted clip, an Android motion photo, a phone upload), in the new table `motion_clips`; `GET /library/photos/{image_id}/motion/playback` reads them instead of asking ExifTool on every request, and the new `POST` on the same path starts a remux or a transcode of the clip. The copy is a prepared copy keyed by the photo (`video_playables.photo_key` replaces `video_key`), counts against `OP_MEDIA_CACHE_MAX_GB`, is served by the video routes under the still's id, goes with the photo when it is erased, and is made ahead for today's Live photos. Revision `0041_motion_clips` adds the table and re-keys the prepared copies: each existing copy is mapped through its video to its photo, so a video's copies keep playing (an install at `0040` upgrades in place).
- **The library map draws the GPS tracks and the videos that have one.** `GET {L}/map/routes` (query `bbox`, `from`, `to`) serves the stored simplified lines of the tracks in view, from video files and GPX files, as GeoJSON (`application/geo+json`), newest first and at most 500, under the exclusion rules and the location policy, plus a Point for each video with a track; `MapMeta.n_tracks` counts them. The Places map shows them as lines and as video markers that open the video beside its route, and a library with tracks but few located photos shows its map.

### Changed

- **Triton preloads only the encoder family that serves.** `OP_TRITON_PRELOAD`'s default held both embedding families and the PE crop encoder, so an install with MobileCLIP built beside PE kept the idle family's engines on the card for nothing (finding F2 of `docs/design/rust_gpu_crates_plan.md`). The CLI, the installer and the Makefile now leave out of the default the models of the family `OP_CORE_ENCODER` does not name (the MobileCLIP image and text models with the default `pe`; the PE models with `mobileclip` unless the curation tier needs them), as they already did for the face models with faces off. The other family loads through Triton's model control API when a call needs it, on every footprint and whatever `OP_TRITON_ON_DEMAND` says: choosing it for a library, or a call of a library already on it, loads it first (a few seconds once; a load that fails fails the call with Triton's error, an engine that was never built is still refused). `/ready` accepts such a model while Triton holds it unloaded and still waits for one that is loading; a model that is missing or failed to load keeps it red. A job that calls the engine now always has the Triton pool a load needs (`triton_pool_for_job`, was `triton_pool_if_on_demand`). A list you set in `.env` or the shell still wins as written. To see it: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before and after `./openprocessor restart triton-server`.
- **A single photo no longer waits 40 to 65 ms in Triton's batching queues.** The detectors (`yolov11_small_trt_end2end`, `yolo26_small_trt`, `identity_text_detector`, and the config a promoted detector is written with) waited up to 25 ms for a batch, MobileCLIP image 25 ms, PE image and crop and ArcFace 15 ms, and the second round of a photo waited behind the first. The delays are now 5 ms for the detectors and ArcFace and 2 ms for the three image encoders; the preferred sizes are unchanged, so a bulk ingest, which keeps 32 to 128 requests in flight, fills its batches as before (finding F5 of `docs/design/rust_gpu_crates_plan.md`; the sweeps in `docs/PERFORMANCE.md` lost nothing at 2 ms for the encoder and 5 ms for the detector). An upgrade refreshes an unedited installed `config.pbtxt`; a config you edited is kept and the shipped one is saved beside it as `config.pbtxt.dist`.
- **The plate detector and reader, the PaddleOCR pair and the MobileCLIP text tower run one Triton instance.** Each instance of a TensorRT plan holds its own activation memory for the profile's largest batch, and a second instance gave no throughput in the measured sweeps, so these five models shipped `count: 2` for nothing (finding F1 of `docs/design/rust_gpu_crates_plan.md`). Their `config.pbtxt` and the exporters now say one; the installer's profile pass (`triton_instance_cap` in `scripts/lib/config.sh`, which now also visits the plate pair) keeps them at one on every GPU profile, so an upgrade that carries an installed count of two brings it down on its next run. The two detectors keep two instances. The larger saving, a smaller `max_batch_size` for ArcFace, SCRFD and MobileCLIP image (128 and 64 to 32), needs the TensorRT engine profiles rebuilt and is left to the native runtime.
- **The plate reader is in the default install.** The model group `identity_text` (Triton model `identity_text_reader`, fast-plate-ocr's line reader) is built by every install that has the core tier and is preloaded by Triton (`OP_TRITON_PRELOAD` default), so a plate is read by both readers and a reading they agree on is `confident`. Like OCR and the plate detector it never holds `/health` red: without it PP-OCR reads alone. Owner decision of 5 December 2026; ATTRIBUTION.md records that the weights' licence and training data are not stated by their publisher.
- **A video's poster is never a frame next to a scene cut.** A cut lies between two sampled stills (a new segment starts at the second), and the two stills on either side of it can show a dissolve, a fade or half of a flash. The poster is now the best usable still of the first third that is neither of them; when every candidate is next to a cut the poster is the best still anywhere, as before. The stored `poster_t_s` is still the second of the frame the poster is cut from. Videos analysed before this keep their poster until they are analysed again (the analysis version is unchanged: a poster alone does not justify opening every video again).
- **The blur limit starts at 60 (was 30) now that sharpness is measured at 1024 px.** The default `blur_max` of the culling profile (and the limit of the `low` quality filter and of the memories score) is fitted on the new scale to flag the share of real photos the old limit flagged (1.5 % of a 4,289-photo phone library, 0.9 % of 1,500 public photos); the memories span (`SHARP_SPAN` 4, full marks at 240) and the print neutral (0.5, a sharpness of 120) keep their values and their quantiles. A saved profile keeps its own number. Photos stored at the old scale are re-analysed to carry the new one. Evidence: `docs/research/sharpness_thresholds.md`.
- **The `media` image is folded into the main image.** The root `Dockerfile` has no `media` target; `openprocessor` (the `api` target) carries the pinned jellyfin-ffmpeg, its GPL licence text and the CUDA kernel cache folder, and `media-remux-worker` and `media-transcode-worker` run it (`OP_API_IMAGE`). `openprocessor-media`, `OP_MEDIA_IMAGE` and the `media` images.lock key are gone. The main image's licence label reads `AGPL-3.0-or-later AND GPL-3.0-or-later`, as the media image's did. Its size bar rises by the ffmpeg layers (109,992,960 bytes, measured on the w34d build): 3,109,992,960.
- **The api and render images take ffmpeg from a pinned image built without libfdk-aac.** The Fraunhofer AAC library is incompatible with the GPL, and the jellyfin-ffmpeg 8.1.3-2 release binary links it. The root `Dockerfile` now reads the build argument `FFMPEG_BASE_IMAGE` (default `davidamacey/ffmpeg-base:8.1.3-2-nofdk`, a from-scratch image holding `ffmpeg` and the GPL-3.0 text, built from jellyfin's own builder with its fdk-aac step removed, so `tonemap_cuda` and `transpose_cuda` stay); the encoder for AAC is ffmpeg's native `aac`. `scripts/release/build_and_publish.sh` passes `FFMPEG_BASE_IMAGE` when it is set. `tests/docker/test_render_image_licence.py` checks the built image.
- **Every language in the tree is formatted and linted by a hook, and the Rust is held to clippy's pedantic group.** New hooks: `shfmt` (every shell script was reformatted once), `yamllint`, `actionlint`, `taplo`, `markdownlint-cli2` (and the findings fixed), `gofmt` through golangci-lint, `cargo shear` (unused dependencies and unlinked sources; also a step of the CI job `native`) and Periphery for unused Swift code on the Mac build host (`phone/ios/scripts/test.sh --dead-code-only`). `native/rustfmt.toml` writes the Rust style out, `native/Cargo.toml` denies `clippy::pedantic` and names the 15 lints it allows, each with its reason, and every pedantic finding was fixed. The table of formatter, linter and dead-code tool per language is in CONTRIBUTING.md. A script that read the old one-line `case` labels of `./openprocessor` now reads them with spaces around the bars.
- **Text on an object (a registration plate) is read by default and is ordinary data of your photos.** A project with no privacy setting now reads as `raw` instead of `off` (`GET identity_text/policy` answers mode `raw`, revision 0); `OP_IDENTITY_TEXT_MAX_MODE=off` still turns it off everywhere and a setting of `off` still stores nothing new. A library no longer hides or scrubs its own copy text on a plate box, and the text read on a photo's objects joins the photo's word-search document, so the library's word search finds a plate. Owner decision of 6 December 2026, replacing the off-by-default rule of the plate plan.
- **Vector search runs on VectorChord instead of pgvector's HNSW.** Every space's index is a `vchordrq` index (`halfvec_cosine_ops`, residual quantization, spherical centroids, the vectors reranked from the table): at 957,196 PE vectors it built in 206 CPU-s against 1,914 for HNSW and takes 0.204 GB against 2.61 GB at the same recall (docs/research/vector_index_vectorchord.md). Its lists follow the row count (Immich's rule) and a search reads a share of them, `OP_VECTOR_PROBES_PERCENT` (default 12.5). A filter that keeps 20,000 to 200,000 rows is evaluated inside the index scan (`vchordrq.prefilter`) with the probes raised to cover the depth, and falls back to the exact read when the probed lists hold too few; the near-duplicate reads use the same probes. A build makes the new index beside the live one and renames it into place, so search keeps an index throughout. The embedding-backfill beat starts a `relist` run (a new run mode, `Resizing the index`) for a ready space that outgrew its lists. Revision `0054_vchord_indexes` rewrites every space's spec and swaps each HNSW index for a `vchordrq` one built concurrently as `op_vector` (about 206 CPU-s per million vectors; the way down rebuilds HNSW). The capacity estimate of a new space is its table plus the index codes.
- **The database answers its hottest statements by index, and a foreign key is never looked up by a scan.** Migration `0055_query_indexes` (built without blocking writes) adds `ix_item_state_project_key`, `ix_photo_capture_project_key` (it replaces `ix_photo_capture_project_id`), `ix_faces_project_key`, `ix_geo_places_admin1`, the job-gauge, pause-sweep and retention indexes of `jobs`, and an index for each of 62 foreign keys that had none (a deleted job scanned `events`, `near_dup_pending`, `ingest_source_files` and `label_operations` once each). The VLM worker keeps a keyset cursor per project instead of restarting at the first item on every poll (its read was 74 percent of database time on a library of many projects) and sweeps the whole range again every five minutes; the pool count of the cluster refresh and the search coverage count probe the vector key index instead of reading the vector table; place and region suggestions start from the library's own places; the class facet reads its items once instead of once per photo; text lines are inserted many to a statement. `tests/db/test_foreign_key_indexes.py` fails on any foreign key, present or future, without a leading index.
- **A vector key probe under row security reads no vector row.** Migration `0057_vector_key_cover` makes every vector table's primary key `PRIMARY KEY (subject_key) INCLUDE (project_id)` (rebuilt concurrently and swapped in per table; a new space's table is made that way): the row security policy tests `project_id`, so the key alone sent the pool count of the cluster refresh and the search coverage count to the heap, about 2 kB per candidate; they are index-only scans now.
- **An API-key lookup and a library's settings are kept per process under a revision counter, so the idle statement rate drops.** The `api_keys` join and the `project_settings` row were read for nearly every request (3.2M and 3.9M statements in 2.3 days). Counter rows in `deployment_counters` (`accounts` and `project_settings:<project id>`) are bumped in the same transaction as every write that revokes a key, ends or changes a person (state, role), or changes the settings; each process reads them in the one statement the project registry already runs, at most once a second. A revoked key, a disabled person or a changed setting therefore shows in every process within about a second (the writer's own process at once). A key that is not found is never kept, and while the counters cannot be read nothing is served from the cache. `tests/auth/test_accounts_bump_guard.py` fails for a repository function that writes `api_keys`, `users` or `project_settings` without the bump.
- **A week of standout days is several memories, not one: a chain is cut at three days.** Consecutive standout days join into one event memory, so in a library without positions (no trips) every busy stretch was one memory: on the owner library (108 events, May to July) an 8-day chain of days judged 3.5 to 4.5 was one memory of 30 photos from 172 distinct moments, and only 6 event memories were made over three months (July had none served). A chain longer than `standout.run_max_days` (new, default 3; 0 never cuts) calendar days is now cut into even pieces of at most that many days, each a memory when it holds a notable day; the events of one day stay in one piece. Measured read-only on that library with the product's own rules: 6 event memories (May 2, June 3, July 1) become 9 (3 a month). The threshold, the routine-day floor (`minimums.day_moments` 24), the monthly cap (5) and every curation rule are unchanged: lowering the threshold to 0.6 adds no memory, and the single days the 24-moment floor keeps out hold 8 and 9 moments and were judged 2.0 and 3.0 of 5. `GENERATOR_VERSION` is `memories/9`: rebuild with `POST {L}/memories/build`.
- **A change of the memory rules reaches the memories already made.** A suggested memory is rebuilt by every build, but a rebuild the rules no longer allow (fewer than eight moments after look-alikes and bursts are thinned, a twin of an earlier kind, no eligible photo) was not written and the memory kept the picks the old rules made, so a one-photo memory and bursts of 18 pairs stayed served. A memory made under an older version of the rules (`memory_details.generator_version`) whose rebuild is not written is now retired and deleted at the end of the build; one a person saved, edited or rendered is never touched.
- **Face tiles are cut before anyone looks.** The job `library_face_thumbs` writes the 160-pixel crop of every face a person holds and every face the review band asks about, one engine call per photo, after a grouping run, after an assignment that placed faces, and once for a library that had faces before the job existed. A first view of the Faces tab reads stored files instead of waiting for the engine on each. The tiles ask for the url as served (its `c=` content key), which the face thumbnail answer already marks `private, max-age=31536000, immutable`; the first screen of tiles loads eagerly with high priority and a failed load is asked again twice, so a face the engine could not cut at once (the next face after a confirm in the review) shows when it can. The tiles used to append `?size=` to a url that already had `?c=`, so the size was never read; the `size` argument is gone from the face picture.
- **Everything a person reads is US English: "Favorites", "color", "canceled", "labeled", "analyze", "license".** The words the server serves to the screens (display names, status and error sentences, memory titles, sort and nav labels, the shortcut list), the OpenAPI descriptions, the installer and CLI output, the `env.template` comments, the example profiles and packs, and the README and user docs now use US spelling. Wire field names, routes, query parameters, enum and stored values, columns, env vars, config keys and service names keep their spelling (`colour` filter, `photo_colours`, `analyse` job words, `OP_ACCEPT_DEEPSTREAM_LICENCE`, `media-analyse-worker`): they are contracts and data. `scripts/codegen/check_us_spelling.py` and `tests/test_us_spelling.py` fail on a UK spelling in user-visible text; `tests/test_served_words_spelling.py` now keeps "labeled" instead of "labelled".
- **Every keyset-paged list takes `cursor` and answers `next_cursor`.** The prints list and its candidates, the auto-label loop's nodes and members, the label operations list, the share links list and the shared album's activity took `after` and answered `next_after` (or a raw id as the marker). They now take the shared `cursor` query and answer an opaque `next_cursor`; a cursor another list served is `400 cursor_invalid`. `after` and `next_after` are gone.
- **The neighbours answer serves each neighbour's preview url.** `GET {L}/photos/{image_id}/neighbours` adds `before_preview_urls` and `after_preview_urls`, parallel to `before` and `after` and carrying the content cache key, so the viewer can load the next and previous photo before a step.
- **A photo's thumbnail or file url that carries its content key (`?c=`) is cached for a year and marked `immutable`.** `GET /images/{image_id}/thumbnail` and `GET /images/{image_id}/file` answered `Cache-Control: public, max-age=3600` for every url, so a browser fetched every grid thumbnail again each hour. A url with `c` names bytes that never change (an edit gives a new `c`), so it now answers `public, max-age=31536000, immutable`, as the photo preview already does; a url without `c` keeps the one-hour rule.
- **A memory holds distinct moments and standout days only, whatever its kind, and no photo is the pick of two memories.** The choice of photos is the same for an event, a trip, a person, a group, a last time together, the rediscovered photos and a month or year. Two photos of one memory are never within `selection.burst_seconds` (new, 10 s) of each other, and never at or above `selection.lookalike_cosine` (0.80); a photo with no frame vector or no look score yet is judged by the clock or kept and no longer switches the thinning and the weak-photo floor off for the whole memory. A memory with fewer than `minimums.event_moments` (8) distinct moments is not made, now for every kind and not only an event or a trip (`minimums.last_seen` default 4 becomes 8 to match); an event of one ordinary day (nothing but its photo count behind it) needs `minimums.day_moments` (new, 24). A small event on the evening of a standout day no longer splits two standout days in a row. The cover shows people, is a favorite or is a clear picture (look score 0.5 or more), never a hazy frame with nobody in it, and is not the cover of another memory (`select` takes `avoid_covers`). A person, a group, a last time together, a trip, the rediscovered photos and a month or year are chosen from the photos the event, calendar and theme memories (and the aggregates before them) do not hold as picks (`yields_to`, statement H1 `held_by_photos`), and a trip holds only the photos of its days away from home. A person or group title says "year by year" or "over the years" only for picks from three years or more, else it names the year or the two years (new title rows `year` and `span`; the plain group title is "Together, {year}"). `GENERATOR_VERSION` is `memories/5`: rebuild with `POST {L}/memories/build`.
- **Memories are curated: an ordinary day is no memory, a day's pieces are one outing, a memory holds distinct moments and a weak match does not title it.** The events job now joins events of one local day within `SAME_DAY_MERGE_GAP` (4 h) and at one place into one event (segmenter version 2, so every photo is regrouped). An event memory is made only when the event stands out (`memories_profile.standout`: an outing away from home or a trip, a stay of several days, six times the library's usual day, a rare place, or many people; the threshold, weights and factors are fields), consecutive notable days are one memory, and a month keeps at most `surfacing.max_events_per_month` (5). `GET /library/events` takes `notable` (default `true`) and the Events screen has a Notable / Every day switch. A memory is chosen from its distinct moments (`selection.lookalike_cosine` 0.80, no time window), holds `min(24, moments)` photos (one more a day for a stay, at most 30), is not made as an event under `minimums.event_moments` (8) moments, drops the weakest 30 percent of its pool by a zero-shot look score of the frame vector (15 percent for a photo with a face) and ranks with that score (`selection.quality_look`). An event kind names an event, sets its mood and feeds the hosted title only with `theme_evidence` (share 0.6, score at the encoder's phrase floor, margin 0.02), and a meaning threshold is never set under the phrase floor. A month memory is chosen from the photos of the standout events that start in it and the best `selection.period_rest_share` (0.25) of its other photos, behind the same look floor and thinning, not from all its photos; the Events list shows no event or trip of fewer photos than `minimums.event_moments`. `GENERATOR_VERSION` is `memories/3`: rebuild with `POST {L}/memories/build` and, after the events job has regrouped, `POST {L}/events/rebuild` with `full`.

- **`OP_FRAME_ENGINE_MAX_MEGAPIXELS` is the largest frame the engine holds, not a refusal limit.** A photo above it (100 MP by default) is decoded once, reduced, on the host (a JPEG by TurboJPEG scaling) and the original file is kept; host decodes wait for the new host decode budget. The refusal words now say what is too large and what to change: `huge` (past 2^30 pixels or a JPEG side over 65,500), `over_budget` (raise `OP_FRAME_ENGINE_BUDGET_MIB` or `OP_FRAME_ENGINE_HOST_DECODE_MIB`) and `too_large` (the file is above `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`). Stated limits: libheif keeps its own 2^30-pixel limit and refuses as `decoder`; the host memory formulas for HEIF, JXL and JP2 are not yet measured on real files.
- **Copy text finds more of a sign's or menu's lines: OCR now runs the PP-OCRv6 medium detector and recogniser** (`PaddlePaddle/PP-OCRv6_medium_det_onnx` and `_rec_onnx`, pinned by commit and SHA-256, Apache-2.0) in place of the small ones. On 400 public photos it found 0.044 more lines (95% confidence interval +0.032 to +0.057) at 1.31 times the time per photo and about 1.2 GB more GPU memory per detector and recogniser pair. The dictionary is unchanged, and the recognition export now refuses to build if the model repo's `character_dict` ever differs from `ppocrv6_dict.txt`. Rebuild the OCR engines with `openprocessor models repair`.
- **Colours are named by lightness, chroma and hue, and a photo's colours are rows with a strength.** The engine's `colour_counts` is INT64 `[2, 12]` (the eleven colours and an unnamed class, for the whole picture and its centre box) under the `lch3` rule of `docs/design/colour_naming_v2_plan.md`; muted, skin-like and beige pixels count toward no colour, and snow is white. `photo_colours` (migration `0047_colour_strengths`) replaces `photo_signals.colours`, and `photo_signals.colours_read` says the colours were counted under this rule. Colours the old rule stored are not kept: ingest a photo again to give it colours (`GET {L}/colours` counts the photos that have none).
- **The health job writes a finding or a check stamp only for a photo whose content is still the one it read.** The statements are conditional on `content_sha256` (the photo rows are locked in key order, the order a refresh locks them in), so a refresh that commits between the job's read and its write is not undone by a stale finding, and a photo stored without a hash is still stamped.
- **`image_id` is derived from the content at first ingest and stays the photo's id when a folder file is edited in place; the content is `content_sha256`.** The wording is changed where the invariant was stated.
- **One rule for the spans of a video.** An object, a person, a picture or text moment and a caption cue that last less than a sample interval are served as one sample interval (2 seconds, `shown_span` in `src/domain/video_analysis.py`); the stored times stay as measured. A one-frame object track was 0.1 seconds long on the wire and is now 2 seconds; a caption cue with no length is served instead of refused.
- **`PhotoDetail.motion_note` is replaced by `PhotoDetail.motion`**: `{code, note}`, the refusal code of a motion photo's clip (`MotionRefusalCode`) and its sentence, null for every other photo. A client that read `motion_note` reads `motion.note`.
- **A search for a class lists each video at the moment the class is seen.** The class chip or the typed name of a class gives the video tile a `moment` with `why: object` at the best track's best second, and the moments of that video list every track of the class; a class that only a hide rule or a smart album names gives none.
- **A transcript from OpenTranscribe is a caption track written by the one caption store and read by the one caption parser.** Its cues keep their speakers (the WebVTT voice span, `Cue.speaker`), a finished transcript with no speech stays a finished, empty transcript, and a language change writes the new file and removes the old after the commit. OpenTranscribe's own statements, parser and key helper are gone; `tests/library/test_caption_writers.py` fails for a second writer of the caption rows or a second importer of webvtt-py.
- **The shortest password is a setting, `OP_PASSWORD_MIN_LENGTH`, 8 to 64 and 8 by default** (it was fixed at 15); a value outside the range refuses the start, and a public install should raise it to 15. The common-password list is optional: with no `src/domain/common_passwords.txt` there is no blocklist and the API logs that once at start, instead of answering 503 `password_list_unavailable` (that code is gone). The gate kits give the people they make one generic password, `OP_TEST_PASSWORD` or `openprocessor-test`.

### Removed

- **`OP_LOAD_PROFILE` and the overlay files `docker-compose.ingest-focus.yml` and `docker-compose.faces-off.yml` are gone.** Each copied the whole Triton `command` and a test kept the copy in step; `OP_TRITON_PRELOAD` and `OP_TRITON_ON_DEMAND` replace them (see Added). The API and the CLI refuse a `.env` that still sets `OP_LOAD_PROFILE` and name the two new settings. Set `OP_TRITON_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder,pe_crop_encoder,pe_text_encoder` and `OP_TRITON_ON_DEMAND=true` for the old `ingest` profile; faces off needs no overlay now.
- **`POST /curation/projects/{project}/vlm/verify_region_batch` and `/vlm/region_visible_batch` are gone.** No screen, script or worker called them (the region worker asks its labeler in process), so the two routes, their request models, the `vlm_verify_region_batch` job kind with its image staging and the periodic staging sweep are deleted. `POST /vlm/label_batch` stays.

### Fixed

- **The recovery sheet names the backup folder on the host.** `backup recovery-sheet` (and the sheet `backup init` prints) showed the worker's `/backup/local/repository`, a path that exists only inside the container. It now names the install's `OP_BACKUP_DIR` (default `./library-backup` in the install folder; `OP_BACKUP_NAS_DIR` for a NAS place), which the CLI hands the worker as `--host-dir`; `s3:` and `rest:` places read as before.
- **A refused offline restore no longer says the library may be only partly restored.** `backup restore --offline` that the restore script refuses before changing anything (an unknown restore point id, `--fresh` over a library that holds photos, no room) now says nothing was changed, that `./openprocessor start` brings the library back as it was, and that PostgreSQL and Valkey keep running; only a restore that fails part way keeps the "may be only partly restored" wording.
- **An install without a web app can still make its first owner.** `./openprocessor user setup-link` (and `reset-link`) on an install with no `cropwright` tier and no `OP_PUBLIC_URL` refused to make any link. It now makes the link and prints its token with the `GET` and `POST /curation/auth/setup/{token}/password` calls that redeem it at this install's own API address (from its `.env` `API_PORT` and `OP_BIND_ADDRESS`), and one line on adding the web app or setting `OP_PUBLIC_URL`; it still never names another install's port. The installer's closing owner step shows the same.
- **A restore onto a new machine finds its backup folder, and a failed offline restore says what to do.** The installer ignored `OP_BACKUP_DIR` given only in its environment, so later `./openprocessor backup ...` commands mounted the empty default `./library-backup` and `backup restore latest --offline --fresh` failed with `repository does not exist`; the installer now takes `--backup-dir DIR` (or `OP_BACKUP_DIR`), writes it to `.env` and keeps it on a re-run. A failed `backup restore --offline` used to start the whole stack on a possibly half-restored library and then refuse a retry until `./openprocessor stop`; it now leaves the stack stopped and says to read `backup maintenance status` and run the same command again, and the refusal while the API answers names `./openprocessor stop`. `backup recovery-sheet` and `backup target list` start only PostgreSQL (60 s limit) instead of every dependency of the backup worker, and a database that does not answer in 30 s is an error, not a hang. The restore docs say the backup holds the library data, not the original photo folders, which must be put back at the same paths (otherwise thumbnails answer `source_missing`).

- **A library with plate reading off no longer finds a photo by its plate in the typed word search.** With the plate-reading ceiling or the library's mode `off`, every plate route refused (400 `identity_text_off`) but readings stored in an earlier `raw` period were still in the word-search document, so the exact plate text found its photo (20 of 20 photos in the live check). The text read on objects is now stored under its own tsvector weight and `op_photos_matching(query, plates)`, `op_search_query` and `op_search_doc` (revision `0067_plate_search_weight`, which also makes the affected documents again) restrict the match and the rank to the other weights while the effective mode is `off`: a plate alone, in a phrase or as `-word` matches nothing, in the library filter, an exclusion rule of kind text, the ranked words and `/search/ocr`. Nothing is rebuilt when the mode changes; the purge that a policy change or the ten-minute check already queues removes the text from the documents afterwards.
- **A plate read as ordinary page text no longer lets the typed word search find a photo while plate reading is off.** The whole-photo text of a photo (the copy-text lines) often holds the plate characters too (27 of 31 photos in the live check), and those lines were ordinary document text, so the plate was still found by its letters. A line that lies on a stored plate box (half of its own area inside the box, a box of any state; the one rule of the purge's line step, now in `src/db/repos/line_on_box.py`) is now left out of the word-search document in every mode; the plate text reaches the search only through the box reading, which is left out while plate reading is off and found while it is `raw`. Revision `0068_plate_line_search` makes the stored documents of the photos that have such a line again (no schema change, safe to replay), and moving a box by hand rebuilds the document too. The photo's text route and info panel still show every line of a library (the owner's answer of 6 December).
- **The segmenter image starts again.** It exited about 15 seconds after start with `ModuleNotFoundError: No module named 'pkg_resources'` from `sam3/model_builder.py`, because setuptools floated to 84.2.1 and setuptools 82.0.0 removed `pkg_resources` ([setuptools history](https://setuptools.pypa.io/en/latest/history.html)); upstream SAM 3 still imports it. `requirements-ml.txt` and the `ml` extra now pin setuptools 81.0.0, the last release that ships it, and the segmenter build stage imports `sam3.model_builder`, so a later slim or upgrade breaks the build, not the start. Measured on the rebuilt image: `/health` loaded true (`sam3`, `cuda:0`) after 77 s cold, then 43 s and 60 s; `POST /segment` with `person` on a COCO val2017 photo returned 4 boxes.
- **An upload longer than the phone limit is answered by tusd in plain text, and that is the documented answer.** A creation with `Upload-Length` above `OP_PHONE_UPLOAD_MAX_BYTES` (4 GiB by default) gets tusd's own `413 ERR_MAX_SIZE_EXCEEDED` instead of the JSON `upload_too_large`: tusd v2.10.4 checks `-max-size` before it runs the `pre-create` hook (`validateMaxSize` in `PostFile` and `PostFileV2`), so the hook cannot answer first. The limit is not loosened and the flag stays the backstop (the hook keeps its own check for a service started with another limit). The phone core already takes any 4xx without a JSON code as a refusal that waiting does not change; a test pins that for tusd's text. `docs/PHONE.md` and the docs-site phone page say so, and describe the video backup and the photo-size refusal.
- **A phone photo the image engine will not read is refused as too large, not as unreadable.** A 349 MB and a 419 MB JPEG passed the 4 GiB phone limit, arrived whole and were then answered `422 format_undetected` "could not be read as a photo", though they are photos: the engine's refusal for size (`too_large`, `huge`, `over_budget`) was filed as a decode failure. The ingest now reports those as error kind `too_large` (it is part of the documented kind list), and the phone upload answers `413 photo_too_large` with the limit in its sentence (`OP_FRAME_ENGINE_MAX_MESSAGE_MIB`, 256 MiB by default, which the API now reads from the same `.env` as the engine; a test keeps its default and range equal to the engine's). A damaged photo is still `format_undetected`. The new code is in `ErrorCode`, in the refusal sentences served to the apps and in `contracts/`.
- **A video a phone backs up is kept as a video.** Every video the phone sent (a 4K HEVC mp4 and a 3.8 MB mp4 alike) was answered `422 format_undetected` "could not be read as a photo", so no video ever reached the library through the phone upload. The finished file's landing name carries no extension and the phone sends no file name, so the ingest could not tell a video and gave it to the photo engine. The front's `adopt_upload` now reads the file's first bytes (an `ftyp` brand of the MP4, QuickTime or 3GP family, or a QuickTime movie's first atom; a HEIC or AVIF photo is not one) and answers `video_extension`; the finish routes such a file to the same registration the folder scan uses (the video becomes a library item at once, its analysis is queued for the media worker, nothing heavy runs inside the finish). The final response is the same as for a photo: `OP-Image-Id` and `OP-Result` `ingested` or `duplicate` (the same bytes already held, by SHA-256). A video that does not read is refused `format_undetected` with words about a video. The Live clip of a photo is unchanged (a member, kept with its stream facts).
- **Config saves and activations name the person who made them.** A prompt pack, region profile, VLM endpoint, settings or activation write stored and served `system` (or null) as its author. Revision `0066_config_person_keys` adds the person as an integer key (`created_by_user_key` on config revisions, `activated_by_user_key` on activations, `by_user_key` on activation events, `updated_by_user_key` on the project settings), filled by the database from the acting person (the stamping trigger of revision 0036 now also covers the settings); the old string column stays as a plain label (`system`, `user` or a script's name). The `updated_by` field of a prompt pack, region profile, VLM endpoint, research config and the settings document answers the person's public id (resolved in one directory read per batch), or the label when no person made the write. Rows written before this revision keep no person. No wire model changes.

- **A fresh install with `--data-dir` starts.** `compose up` stopped on its first run with `invalid mount config for type "bind": bind source path does not exist: <data-dir>/postgres/18/docker/pg_twophase`: `docker-compose.data-dir.yml` and `docker-compose.home-data-dir.yml` bound that folder of the cluster read-only into the backup worker (to read the Postgres disk's free space), but `compose up` creates every container before it starts any, the Docker daemon checks a bind source when the container is created, and `initdb` makes the folder only when postgres first runs (and refuses a data directory that is not empty). The worker now mounts an empty folder `<data-dir>/postgres-free-space` beside the cluster, on the same disk, which the installer and `./openprocessor start` create; no cluster file is readable through it. With plain Compose and an existing data directory, `mkdir <data-dir>/postgres-free-space` once. The named-volume layout is unchanged: a volume subpath is checked when the container starts, after postgres is healthy.
- **The plate reader builds in the default install.** The reader's wrapped graph fed its uint8 planes straight into a transpose, which TensorRT refuses ("first input has type UInt8 but must have type Float, Half, ..."), so `identity_text_reader` never built. The planes are now cast to float32 first (values still 0 to 255, so the source graph's own cast and `1/255` scale are unchanged); the engine input stays uint8 and the Triton config is the same. On five public plate crops the engine's arg-max matches the source ONNX on every slot (largest probability difference 0.0009).
- **The library's plate pass tells a plate too small to read from a photo with no plate.** The reading pass settled a photo whose found plates are all under the read floor (`IDENTITY_TEXT_READ_MIN_PX`, 32 px) as `no_plate` and added it to the box pass's `no_plate` count, so a job result read as plates the detector missed. It now settles `below_read_floor` and counts it in the job's `below_read_floor`; `no_plate` keeps the photos with no plate box to read.
- **The owner's digest of a guest's or contributor's upload was never sent.** The `photos_added` rows named no photo, so the tick counted none and ended every digest as "nothing shared". Every row now names its photos (`tell_photos_added`, one writer for the owner and for the people an album is shared with), written one `INSERT` per 1,000 rows.
- **An install no longer waits for, requires or loads the FP32 face models that nothing calls.** The frame engine runs the uint8 SCRFD and ArcFace builds and Triton already preloads only those, but the installer still loaded the FP32 pair after the build and wrote it into `OP_REQUIRED_MODELS`, so `/health` could stay red after the first restart of Triton. The faces group now loads and requires the uint8 pair only; the FP32 pair is still built and loads on demand (`make load-face-models`).
- **The two-wrong-characters plate search reads its index at any library size (schema `0065_near_folds_key_probe`).** `txt.near_folds` asked `del_keys && ARRAY[~70 keys]`; the planner adds up the keys' frequencies for an overlap, so for plates many photos share it priced a large share of the table and read it in order instead of through `ix_item_box_text_del_keys`. The function now probes one key at a time (`del_keys @> ARRAY[key]`), which is always priced by that key and uses the index; the result is the same. `0063` also adds its column with `IF NOT EXISTS`, so a failed upgrade can be re-run.
- **An upgrade refreshes a shipped model config the release changed, and keeps one you edited.** `export/sync_model_seed.py` only copied a `config.pbtxt` that was missing, so the plate detector kept `max_batch_size: 32` after the release served 8 and its export refused to build. Each model directory now records the hashes of the shipped config it last received (`.shipped_config.json`, as dpkg does for conffiles). When the release's config differs, an unedited installed one is replaced (instance count and GPU ids stay), and an edited one is kept with the shipped file saved beside it as `config.pbtxt.dist` and a notice. Values the profile step rewrites (batch sizes, instance count, GPU ids) do not count as edits. An engine stamp now records the served `max_batch_size` (`batch=`), and an engine is rebuilt when its config serves a larger batch than the one it was built for.
- **A phone reset by the prune is not reset again by its next stream (schema `0063_phone_chain_floor`).** After the prune raised a library's floor, a device that started over acked its first page at a row older than the floor, and the ack statement never moves a checkpoint below the floor, so that checkpoint stayed there and every stream after it was a reset. Each checkpoint now keeps the floor its chain of acks began under (`chain_floor`, `0` before any prune); a checkpoint below the floor is reset or refused a move only when its chain began under a lower floor, so a device that began at the floor moves up to the horizon while a stream that was running when a prune batch committed still ends in a reset. The restore settle clears the column with the acks.
- **The index beat reads a space's newest relist runs by an index made for it (schema `0062_reindex_relist_index`).** `reindex_runs.relist_outcomes` asked for every relist run of the asked spaces and every job, and the planner could walk the primary key of `embedding_reindex_runs` backwards or read the whole `jobs` table. It now reads each space's newest runs in a lateral read over the partial index `ix_embedding_reindex_runs_relist (space_id, id DESC) WHERE mode = 'relist'`, built without blocking writes.
- **A force-quit no longer leaves iPhone backup uploads stuck.** iOS cancels the background session's tasks when the app is force-quit and tells nobody, so the core kept those uploads in flight and no plan listed them again. The core's `reset_stale_uploads` puts every upload the session no longer holds back in the queue (no failure counted), called at the start of each upload step.
- **A search hit in a video opens the right frame when the browser counts the file's leading empty edit.** Every stored video time counts from FFmpeg's `start_time`, the earliest start of the file's audio and video streams. WebKit plays the original MP4 on the container's own timeline, which counts a leading empty edit (an `elst` entry with `media_time` -1, ISO/IEC 14496-12 section 8.6.6), so a time from the API showed that start earlier than its frame; Chrome rebases to the first frame and the remux and HLS copies start at the presentation start, so they never had the problem. The tracks reader (`tracks@9`, so stored videos are read again by the hourly scan) reads the start from the edit lists of the audio and video tracks into the new nullable column `library_videos.start_offset_s` (migration `0061_video_start_offset`, null when the boxes were not read) and the video wire model serves it. The player adds it to a seek and takes it off a time it reads only when the element's own duration says its timeline counts it (the HTML Standard's `duration` is the length on the media timeline), so the same rule is right for direct play, the remux and HLS. A real file with a 0.5 s leading edit (video engine fixture `lead_video_only.mp4`, ffprobe `start_time` 0.5) reads 0.5; one whose sound starts at 0 reads 0.
- **A video's poster thumbnails are JPEG q90 with 4:4:4 chroma.** The photo engine's `derived` input takes an optional `jpeg_class` (`photo`, the default: each thumbnail's own quality at 4:2:0; `poster`: q90 at 4:4:4); the video analysis asks for `poster`, so a poster keeps the colour of the frame it was cut from (at q80 4:2:0 a pixel-exact frame scored SSIM 0.944 against its source, at q90 4:4:4 0.977). The nvJPEG encoder sets the quality and the chroma subsampling before every encode (`nvjpegEncoderParamsSetQuality`, `nvjpegEncoderParamsSetSamplingFactors`). Photo thumbnails are unchanged. `ANALYSIS_VERSION` is `5`, so the nightly check analyses videos made by version 4 again and they get the new poster.
- **A face found in a video frame shows its face crop again.** The photo front's `fingerprint` and the frame engine refused the key of the kept still the crop is cut from (`projects/<n>/derived/video/<32 hex>/stills/<9 digits>.jpg`), so every video face thumbnail answered 404 `source_missing`. One key rule in `op_local_file` (`check_stored_source`) now names the three files a local store is read as a photo from: a kept original, a kept video still and a rendition of a video's poster (`projects/<n>/derived/thumbs/<32 hex>/<grid_360|mid_720|preview_1600>.jpg`); no other derived key is readable. The front and the engine read them from a local store directory only (a bucket store still answers `bad_key` and `root_not_configured`), and the engine refuses a still or poster whose project is not the project of the request's `derived` input (`source_project`). `contracts/json/frame_engine_v1.json` lists the two shapes as `derived_sources`.
- **A failed video storyboard is made again after a backoff, not on the next UTC day.** Prepare-ahead tried each storyboard once per day, so storyboards that failed on a wrong stored duration (770 s for a 30 s video) waited for the day to turn after the scan had fixed it. A failed storyboard now waits 15 minutes, 1 hour, 4 hours and then a day between attempts (at most 10), starts again at once when the scan stores other facts for the video, and is not retried while the same facts fail with `unsupported_input`. The attempts of a source are read in one statement by their idempotency keys.
- **The phone upload service is published where the web app is.** `phone-upload` (tusd) was published on `OP_BIND_ADDRESS`, but `./openprocessor network lan` and the installer's homelab default move only the web app (`OP_CROPWRIGHT_BIND_ADDRESS`), so a phone could sign in and browse and never upload: the served upload address (`OP_PUBLIC_URL`'s host, port `PHONE_UPLOAD_PORT`) answered nothing. The upload port now follows `OP_CROPWRIGHT_BIND_ADDRESS`, then `OP_UI_BIND_ADDRESS`, then `OP_BIND_ADDRESS`, and the no-certificate refusal reads the same address.
- **A failed video storyboard is made again after a backoff, not on the next UTC day.** Prepare-ahead tried each storyboard once per day, so storyboards that failed on a wrong stored duration (770 s for a 30 s video) waited for the day to turn after the scan had fixed it. A failed storyboard now waits 15 minutes, 1 hour, 4 hours and then a day between attempts (at most 10), starts again at once when the scan stores other facts for the video, and is not retried while the same facts fail with `unsupported_input`. The attempts of a source are read in one statement by their idempotency keys. Failed prepared versions (remux, transcode, preview) follow the same rule: the pass makes them again after the same waits, and at once when the video's facts changed (migration `0056_playable_attempts` adds `video_playables.attempts` and `facts_digest`); a person who asks for a version after the facts changed no longer waits for the 10-minute rule.
- **A photo edited in place in a source nobody runs is refreshed too.** A source with the watch and the schedule off never saw an edit: the version comparison ran only inside an ingest run, and the health check flagged only `checksum_mismatch`. The hourly source scan and the health run now read each listed photo file's version, queue the files that show an edit (the stored version differs, or none is stored and the file is newer than the photo) in the source's queue and start its run, so the existing refresh keeps the photo's `image_id` and state. At most 1,000 files are queued per scan, a file changed in the last 5 seconds waits, and a refused edit is not queued again. The job result gains `edited`, `edits_queued` and `edit_runs`.
- **A photo that stops being a motion photo after an edit no longer keeps its old clip and its "Live" flag.** The refresh of a photo edited in place erased its derived folder (and the clip inside it) but left its `motion` member row and clip facts, so the photo still showed as Live and served a clip that was gone. The refresh now deletes the rows of the clip the front derived from an Android motion photo (an Apple Live Photo's own clip file is never touched); the motion job writes them again when the edited file still is a motion photo.
- **A video's times are the times shown in the video.** The engine stamped every frame with the raw buffer time, which runs late by the stream's first negative DTS (the B-frame reorder delay: 0.067 s at 30 fps with two reorder frames, 0.083 s at 24 fps, 3.44 s on one speech clip). Frames, tracks, windows, stills and the poster were all that late, so `poster_t_s` named a frame one to three frames after the one shown. The engine now converts each buffer time to stream time once, where a frame's time is made, with the stream's SEGMENT (`gst_segment_to_stream_time_full`; a resume's seek brings a new segment). The analysis version is `4`, so the nightly check opens the videos analysed with the late times again, and the poster check of the bench compares the frame at the poster's second (within one frame for the rounding of the stored second) instead of the best of seven.
- **A poster is never a mostly black frame.** The poster rule judged a frame dark only by its share of pixels at grey 5 or below, so a dim frame (mean luma 14 of 255, 17% of its pixels that dark, 99.7% of them classed black by the colour counts) was a usable poster and beat a lit frame with less texture. A frame whose black colour strength is 0.70 or more is now unusable, and among frames of the same class the less black one ranks higher. Measured on 240 photos of a gate library: every photo of mean luma under 16 had a black strength of 0.70 or more, and no photo above it had a mean luma over 21. `ANALYSIS_VERSION` is 3, so the nightly re-check picks the posters of version 2 videos again (200 a night).
- **A re-analysed video gets its new poster.** The photo engine leaves a rendition that is already in the store alone (right for a photo, whose renditions hold the same bytes whenever they are made), so a video analysed again kept the poster image of its first analysis while its `poster_t_s`, signals and colours moved to the new pick: on a gate library all 399 re-analysed videos still showed their old, partly dark posters. The analysis now forgets the video's old renditions through the front (`forget_derived`) just before it sends the poster, so the new pick is the one served.
- **The UI acceptance run's screenshots show the whole page.** A project page scrolls inside the shell's `main`, so a full-page screenshot stopped at the first screen and the live walk read the 430 px Export page as half blank (w31 D4; the page itself holds every class and the controls, a new 430 px browser row checks it). `shoot_whole_page` in `frontend/e2e/live/ui_acceptance_api.py` makes the viewport as tall as the content, up to 8000 px, for the shot and puts it back.
- **The UI acceptance run's export waits for current near-duplicates after the holdout freeze.** The freeze makes every near-duplicate level stale again, so the export that followed answered 409 `near_dup_stale` and the apply stage failed (w31 live walk). `freeze_holdout` in `frontend/e2e/live/ui_acceptance_api.py` now runs both levels again and waits, on the served status and not a fixed sleep, until none is stale.
- **A forced project delete no longer comes back.** `DELETE /curation/projects/{project}?confirm=...&force=true` answered 202, but the finish rolled the project back to `active` when a job it had asked to stop (an Auto-label started just before) was still stopping after 60 s. The finish of a forced delete, and one the periodic sweep resumes, now asks every job of the project to stop and waits up to 20 minutes for each to end (a worker that died ends at its lease expiry), telling the `project_delete` job which job it waits for (`stage` `waiting_for_jobs`). A wait that runs out ends that job with 409 `project_busy` naming the job; the project stays `deleting` and the sweep starts the finish again. A delete without `force` keeps the 60 s window and the rollback. `start_project_delete` carries `force` in the job's params.
- **The gate's Dex follows the harness origin, and its single sign-on row can run twice.** The row writes the Dex config with the redirect addresses on the harness's own origin (`--origin`) instead of `https://localhost:5184`, adds a Dex user made for the run so auto-create always meets a person the app has never seen, and lowers the role with a real group change (`staff`) instead of an empty list.
- **The passkeys browser test sends what the contract serves.** It posted a `name` to `POST /curation/account/passkeys`, which the product refuses with 422 `extra_forbidden` (`PasskeyVerifyRequest` has `flow_id` and `credential`); a passkey is named with `PATCH /curation/account/passkeys/{passkey_id}`. The test also read the passkey's id from `id` instead of `passkey_id`.
- **A sign-in with a session cookie ends that session.** `POST /curation/auth/login`, `POST /curation/auth/passkey/sign_in/verify` and the single sign-on callback issued a new token but left the session the request presented live, so two sign-ins on one browser left two working tokens. They now revoke the presented session in the same transaction that issues the new one (`sessions.issue(..., replaces=...)`, one `UPDATE` of `user_sessions`, seen by every replica at once), as the OWASP Session Management Cheat Sheet and ASVS 7.2.4 ask. A failed sign-in leaves the presented session alone, and a cookie that is already dead does not block the sign-in.
- **A person removed from every provider group is demoted at the next single sign-on.** With `OP_OIDC_ROLE_CLAIM` set, a token without that claim was read as "no change", so a person who left every group at a provider that omits the claim for a person in none (Dex does) stayed `admin`. An absent claim now counts as no groups: the person becomes a `user` (the owner is never changed). Without a role claim setting nothing changes.
- **A rule change reaches every suggested memory, a paperwork day is no memory, and a regroup rebuilds the graph (memories/7).** A suggested memory made under older rules whose subject no candidate carries any more (an ordinary day that is no standout event under the current rules) was never rebuilt and kept its old picks until `stale_days`: on a real library 13 memories showed the same picks over three builds, two with 14 and 18 pairs of picks within 10 s. It is now retired at the end of the build (`removed` reason `not_made_any_more`); a saved, edited or rendered one stays. Screenshots, documents and receipts (a utility thing, its keep-out band or the file metadata) no longer count toward an event's volume or the usual day, and a single day at home whose photos are at least `standout.utility_day_share` (0.3) of them makes no event memory and no Events list entry. A grouping run that changed persons, and a merge, a split or a face decision, start the graph build of scope `people`; before, only an events build that changed an event's photos started a graph build, so a regroup followed by a full events rebuild of the same events left the people facts stale. The generator version is `memories/7`, so the next build rebuilds or retires every stored suggested memory.
- **The AI-labeling popover says the built-in model is active.** After "Use the built-in VLM" the popover showed only the Auto-label card. It now reads "The built-in VLM is active." from the served active-VLM source (`env`), on activation and on every later visit.
- **An empty Review queue leaves no item open beside it.** Moving to a queue with nothing in it kept the previous queue's item in the details panel; Review now clears the focus when the queue settles empty, so the panel shows nothing next to the served empty state.
- **A review queue read in a fallback sort lists that sort.** An empty Disagreements queue with no probe run is read in its fallback order, which `sort_options` left out, so the Sort select had nothing to show and read blank. `GET /review/{queue}` now lists the applied sort among `sort_options`.
- **The live label-and-train run names classes that sit on too few photos.** `trainable_classes` reads the served per-class photo coverage (`GET /quality/readiness`) and trains the most spread classes first; a class whose checked objects sit on fewer than `min_photos_per_class` photos (22 crops from one photo that went to the test set) is named in the report as `classes_too_concentrated` and in the failure message, instead of failing at the export.
- **The live label-and-train run says who served the first clusters.** `ensure_clusters` waits for the product to serve the first partition on its own, queues its own run only after that wait (and prints that it did), and records `clusters_served_by` (`product` or `harness`) in the report, so a run no longer credits the product for a partition the harness made.
- **`POST /train/preflight` with no classes judges the classes with a checked object.** The default spec read "every registry class", so the class-coverage row (`export_class_split_coverage`) blocked on every seeded class that had no example in any split (81 of them on a fresh workspace). It now judges the same classes as the class-balance and test-set rows and as Ready to train (`classes_to_judge`): the ones with a checked object, or exactly the ones `include_classes` names. With none to judge the row says there is nothing to split.
- **A project's first cluster partition is served by itself.** A workspace's cluster profile asks a person to activate each partition (`activation: human`), so the periodic run's first partition on a new workspace stayed unserved and the Clusters screen stayed empty until something activated it. A key with nothing serving now takes its first completed partition whatever the activation mode (there is no partition to protect); a human-activation profile still keeps every replacement of a serving partition for a person.
- **A photo's detail says whether it is in the locked folder.** `PhotoAnnotations` gains `locked`, so a viewer opened from the folder knows to offer the move out and a check of the folder reads the state of a video as well as a photo; only a session that unlocked the folder is answered a locked item at all.
- **A video is as long as its video and audio tracks play, not as its movie header says.** The movie header holds the length of the longest track of any kind, so a data or subtitle track longer than the picture stretched it: a clip that plays 30 s was stored as 770 s, its storyboard was laid out for 770 s and could never be written (the previews job failed `unsupported_input` every day, and the previews route answered `playable_not_ready` for good). The tracks reader (`tracks@8`, so stored videos are read again by the hourly scan) asks ExifTool for the `TrackDuration` of each track, takes the longest of a video or audio track and falls back to the header only when a file has none (`tracks@7` took the same rule but never asked ExifTool for the tag, so it still stored 770 s; a test over the real ExifTool and a clip with a subtitle cue longer than the picture holds it).
- **Motion photos, a re-picked poster and the new rules reach the items already stored with no new photo run.** `library_motion_photos` started only after a photo run ended, so photos read before a change of the motion analyser (32 of 32 good motion photos of a gate library) stayed without their clip until a new photo arrived; and a video analysed before the poster rule kept its dark poster. The nightly health check ("Check now" too) now starts the motion job and sends the videos an older analysis method made (`ANALYSIS_VERSION` 2: a poster is never a dark or near-uniform frame) back to the start of their analysis, at most 200 a night, through the same re-check that puts refusable videos back to waiting.
- **One person split by pose or light is one person again.** The batch grouping kept a profile group and a frontal group of the same face as two persons when their average pair cosine stayed under 0.45 (0.432 for an actor of the public video set whose group means are at 0.677). A second merge-only pass now joins first-pass persons whose mean face vectors reach cosine 0.50, under the same same-photo, anchor and refusal rules. On public Commons faces it adds 713 correct face pairs and no wrong one; on the labelled Commons events library pair recall goes from 0.9488 to 0.9704 at pair precision 1.0000 and no identity is split any more. A full run records its grouping configuration, and a library last grouped under another one is grouped again once by the next people tick, with no step for the owner.
- **A person memory's period is the span of its picks.** The candidate of a person is made on the build day, and the memory stored that day as `period_start` and `period_end`, so a memory of picks from many months read as one day. The period is now the first and last day of the picks. The generator version is `memories/6`, so the next build rewrites the period of every stored person memory.
- **A video the library refused is in the health report, and the report serves the refusal word.** A video the library cannot read as one (no `moov`, not a video at all, a truncated file) was refused at registration but never listed when its folder source lists images only, because the check looked at files the source lists. The nightly check now walks the folder for video files no photo holds, reads each one, and lists the unreadable ones as "not imported" with the plain reason. `HealthFinding` gains `refusal` (the word, such as `video_unreadable`; null for any other finding), so a client no longer parses the sentence.
- **A video analysed before a refusal existed is checked again.** A clip of no duration was "analysed" in zero windows and still read done once the analysis began to refuse it from its facts. The nightly health check puts every analysed video the analysis would refuse by its facts (no duration, longer than 6 hours, a frame over 8192 pixels on a side) back to waiting, and the analysis refuses it in plain words.
- **A video the engine cannot read ends refused, in the engine's own words.** A file with a sample size past 2 GiB or sample offsets past the end of the file was sent to the analysis copy; when ffmpeg could not make the copy either, the video was refused `video_codec` ("needs a copy in another format"), or, if the copy job crashed or was lost, stayed "waiting" for good. The failed copy now starts the analysis again, which refuses the video by the engine's word (`video_unreadable` for a damaged file), and the dispatcher lists a video whose copy job is no longer live so its analysis runs again.
- **An Auto-label run you start is never silently empty, and says its count first.** The VLM scope in the project policy now belongs to the background worker only. An `auto_label` run labels with the `vlm_scope` it was started with, and with none it labels the whole project (it took the policy's scope, so the new default `off` selected nothing). The policy's budget, sample and knobs still apply, and an empty VLM stage names its reason. New `GET /pipeline/auto_label/plan` (`AutoLabelPlan`: `scope`, `selected`, `cap`, `empty_reason`) counts what a run with the same options would send, from the selection and cap the run takes.
- **The assist dialog's empty-scope refusal is a plain sentence.** Opening an assist run with nothing in scope answered the developer text "a filter target needs at least one filter field..."; it now says to select objects, open a cluster or set a filter, and that Auto-label labels the whole project.
- **`DELETE /projects/{project}?force=true` cancels the project's running jobs and deletes.** It answered 409 `project_busy` while jobs ran. With `force` the delete now starts past them and its background finish cancels each job through the job system and waits for it to stop before removing anything; without `force` the refusal is unchanged.
- **Switching a VLM on labels nothing by itself.** The project VLM policy defaults to `scope: off` (it was `all`), so activating the built-in VLM no longer made `curation-vlm-worker` label the whole project in the background. Pick a scope in Settings, Models, VLM scope to label in the background; Assist runs and explicit requests are unchanged. `GET`/`PUT .../vlm/policy` answer and default to `off`.
- **Ready to train and the training preflight judge the classes a run trains on.** The "Class balance" and "Test set" rows ran over every class in the registry, so a project seeded with the 80 detector classes showed "Not ready: 3 blocking" for classes nobody labels. They now judge the classes with a checked object (the rule Export and the trainer apply), or exactly the classes a run's `include_classes` names; with no checked object at all the class balance says so. The test-set advice says "Freeze a test set." when no object is held out and "Freeze the test set again." only after one was frozen. One helper, `classes_to_judge`, serves both pages.
- **A photo along a track is served with its picture.** `PhotoAlong` (`GET {L}/tracks/{track_id}` `photos_along`) gains `thumbnail_url`, built from the same cache key as every other photo tile, so the track page can show the photos instead of a list of times.
- **A Live Photo's clip plays the address the server's plan gives.** The viewer's Live button and the grid tile's hover put the member file's address straight into the video element, so a clip in HEVC (iPhones, many Pixel and Samsung phones) failed in a browser without HEVC. They now ask `GET {L}/photos/{image_id}/motion/playback` (the probes it serves, then the browser's answers) through the video player's playback controller and play the url it gives: the clip as it is, a remux, or an HLS transcode. While a copy is prepared, or when none can be made, the viewer shows the served sentence; the tile plays nothing it cannot open as it is.
- **`./openprocessor restart <service>` applies the current configuration.** It ran `docker compose restart`, which keeps the old container, so a key added to `.env` or a changed mount was silently ignored. It now recreates that one service (`up -d --force-recreate --no-deps <service>`). `restart` with no service is still the plain restart of every service.
- **A slideshow render whose video card cannot open is made again on the processor instead of failing.** When NVENC could not open an encoder session, FFmpeg's words (`Could not open encoder before EOF`, `-22 (Invalid argument)`) named neither an encoder nor a file, so the render was stored as `unsupported_input` ("a picture the render needs is not one FFmpeg can read") and the processor encode never ran; every render of a memory failed this way on the live test library. A hardware run that fails for any reason a second run could change is now run once more on the processor, and the failure that is stored is that run's. The worker log keeps the last 4,000 characters of FFmpeg's text instead of 500.
- **A video still being analyzed no longer says no one was found in it.** `GET {L}/videos/{image_id}/people` serves `note` by where the analysis stands: "People will show here when the analysis has finished." while it waits or runs, "No one has been found in this video." only once it is done, and the analysis sentence when it is off or refused. The video page's Back goes to the Videos list when the video has no track.
- **"Why this memory" says what it holds.** The subject chips have an "About" heading, a chip that opens a page ends in an arrow (a static one does not), the help line names all three parts, and a reason sits on one line with its value. The suggestion button reads "Keep this memory" so "Save" is left to the title and the slideshow; the back link of "Shared with me" and the account pages reads "Home", not the product name.
- **Choosing faces leaves one primary act.** While faces are chosen the person page's "Review N suggestions" (and "Name this person") step back to secondary so the bar's "Confirm as ..." is the one primary; at 430 px the bar's two main acts show a short word ("Confirm", "Not Ana") beside their icon, and the bar may take two rows.

- **One library's face tiles no longer hold up every other library's jobs.** The `library_face_thumbs` job opened and closed an image-engine pool for every photo and ran a whole library in one go on the single library worker, so other projects' library jobs (people, places, keywords, events, memories) waited behind it for an hour or more. It now keeps one engine pool for the run, reads the store once per page to find the photos that still need a tile (and asks the photo front once per page for those whose row holds no content), and is pausable and sliced: after 600 seconds it saves its place and goes to the back of the queue.

- **A video the engine refused still gets its captions.** The captions job (the subtitle streams inside a video and the `.srt` and `.vtt` files beside it) was queued only after a finished analysis, so a video the engine refused (six `mov_text` clips refused `video_codec`) never had its embedded tracks read although it plays. A refusal now queues the captions job. Videos refused before stay as they are until they are analysed again.
- **A word spoken or shown in a video puts the video on the first page of a search.** The library search fused the words read in a frame and the words in a caption with the meaning lists at the same weight, so a word only one video says (found at 27th) came behind every video with some picture near the word (0.125 of such words were found in the first 10, against a 0.95 bar). The two exact-word video lists now weigh four ranks (`EXACT_WORD_WEIGHT`).
- **The clip of an Android motion photo is kept as the photo's motion file, so the photo plays.** The library read the stream facts of each kept clip from the clip's key in the derived store, and the tracks call took only landing, source and kept-original keys, so it answered `bad_key` for every clip: 31 of 32 good motion photos of the gate library were left unread and none played. The tracks call now reads a derived file too (copied to a scratch folder for the call, as ExifTool reads files). Photos read before stay `failed` in the ledger, so the next photo run reads them again.
- **Good motion photos refused `location_remains` by an earlier build are taken out again.** `d3d404402` made a clip with no place tag count as kept, but the ledger rows written before it kept the old analyser version, so 31 of 32 good motion photos of the gate library stayed refused. The `motion_photo` analyser is version 3.
- **An AV1 video and an iPhone movie get their `codecs` value, so a browser that can play them plays the original.** The tracks reader (`tracks@6`, so stored videos are read again) built the RFC 6381 value for `avc1` and for an `hvc1` ExifTool listed the `hvcC` box of, so an AV1 `.mp4` probed as a bare `video/mp4` and was sent a transcode, and no 4K HEVC `.mov` of an iPhone had a value at all (ExifTool 13.25 lists none of the boxes inside an Apple movie's video entry, so 158 of 228 videos of one library had none and an HLG clip read as SDR). The reader builds `av01.P.LLT.DD` from the `av1C` box and reads the `hvcC`, `av1C` and `colr` boxes of the first video entry from the file's own boxes (the `mp4-atom` crate) when ExifTool gave none.
- **A video the engine still holds from an earlier call no longer fails its analysis.** When a worker was restarted the engine kept the old call for the video, so the new job was refused "already in the engine" and failed after its backoff. The job now cancels the stale call and starts the video again within seconds (up to five times before the usual backoff), and `Cancel` ends a call that is blocked writing to a client that does not read, so the retry is admitted at once.
- **An action camera's HEVC video is analysed through the analysis copy instead of being refused unreadable.** The engine refused every 8 bit HEVC `mp4` from an action camera (4K and 5.3K at 60 or 120 frames a second, with timecode and telemetry tracks) as `video_unreadable`; the job now asks for the H.264 analysis copy, as it does for a codec the decoder lacks, and refuses the video only when the copy cannot be read either. The engine's refusal text is logged. To run the videos refused earlier, send them to `POST {L}/videos/analyse` by image id.
- **A QuickTime movie with no `ftyp` box gets its storyboard.** A `.mov` that opens with `wide` and `mdat` has no major brand, so the tracks reader stored no container and the storyboard job refused the video as an unsupported input. The reader (`tracks@5`, so stored videos are read again) calls a movie with no brand and a video track a `mov`.
- **A refusal on a share route (a link's 404, a recipient's 403) says `Cache-Control: no-store`.** Only the share's successful answers did; a 404 is cacheable by default, so a cache could keep "no such link".
- **`X-Process-Time` is sent to a signed-in person or key only.** A share link's 404 carried it and it varied (13 ms against 28 ms), so the time of an answer told whether a link existed. A stranger and a link visitor get no timing header. The inference routes' JSON bodies also no longer carry the header twice.
- **A share page or answer carries one `Referrer-Policy`, `no-referrer`.** nginx added the snippet's `strict-origin-when-cross-origin` and the share location's `no-referrer` as two header lines, which a browser reads as one list. The location now chooses the value of the one header the snippet adds.
- **An upload refused part way through (over the person's storage, over a cap, no sign-in) now reaches the browser as its 413, 401 or 404, not as a 502.** The front answered and closed with the rest of the photo unread; the connection was reset and nginx, which streams the upload, lost the answer ("writev() failed (32: Broken pipe)"). The front now reads and discards what is left of the body, within 30 seconds and the size the route accepts, before it closes, as RFC 9112 section 9.6 describes. Nothing of the refused upload is kept.
- **The app origin answers 404 `not_served_here` to `/jobs`, `/persons` and `/internal`, as it does to the other core routes it does not proxy.** They answered the app page (GET) or 405 (writes). A test now reads the namespaces from the API's route table, so a new router cannot be left out of the list.
- **A zip with a rewritten place (`coarse`, `drop`, `strip`), the share zip of a `strip` link first, holds its photos.** The job asked for its copies under one key and read them under another, so every copy was found missing and the zip held 0 of 230 photos (`completed_with_errors`, a manifest of counts only). A copy the front refuses is logged with the front's own reason. A JPEG with an Adobe APP14 segment (decoding hints only: ExifTool's `-all=` keeps it) is no longer refused by the read-back of a share copy.
- **The one 404 of a share is never kept by a cache and carries no server timing.** Answers under `/curation/s/` and `/curation/shared` left out `X-Process-Time` (it differed between two refusals of the same kind) and a share refusal now carries `Cache-Control: no-store`.
- **The video engine's models mount follows `OP_MODEL_CACHE_DIR`.** It was bound from `./pytorch_models/video` while the export wrote under the model cache folder.
- **A video can be in a memory while meanings are on.** The utility rule asked for a meanings ledger row that no video has, so no video was eligible; the test is skipped for a video.
- **No video counts as a photo still to be processed.** `GET {L}` `coverage` (`faces`, `people`) gave `pending` equal to the number of videos waiting for their analysis, which never fell on a server with no video engine, and counted the videos among the photos. The open ledger rows it counts are now the photos' only, and the stored total is the photos' (the registered videos are taken off it); the videos' analysis is the jobs page's `video_backlog`.
- **A server with no video engine says so.** A video's page and tile said "Waiting to be analysed" for ever while no engine ran. The one-minute dispatch tick now publishes whether any engine answered ready (Valkey `op:video_engines_ready`, 180 s expiry), and while none did the video's `analysis` is `off` with the words "Video analysis is not running on this server ... To analyse videos, start the video engine"; a missing or expired answer keeps "waiting". INSTALLATION.md has a "Video analysis" section with the steps.
- **A motion photo whose clip holds no place is kept.** The clip is copied through ExifTool with its place tags removed; when it has none, ExifTool reports the copy as `copied` and not `created`, and the copy was counted as not made, so 17 of 18 good Android motion photos of the video test set were refused as `location_remains` (the clips carry no GPS at all). The same copy now counts as made, which also lets a `drop` or `coarse` export copy of a photo with no place be written (ExifTool, `-o`: https://exiftool.org/exiftool_pod.html#o-OUTFILE).
- **A big library's scan no longer holds up the other libraries' work.** The four whole-library scans (the source scan, the metadata scan, the health check and the path repair) run on their own queue `library_scan` with their own worker `library-scan-worker`, so the memories, people, places and print jobs of the other libraries start while a big import is still being scanned. The queues page lists "Library scans" beside "Library work" and each can be held on its own. Migration `0049_library_scan_queue` widens the queue check; `./openprocessor upgrade` applies it and starts the worker.
- **Analysing videos again says why it refused.** `POST /curation/projects/{project}/library/videos/analyse` answered `no_video_to_analyse` when every chosen video already had a waiting or running analysis job. It now answers `videos_already_queued` with the sentence "4 videos are already waiting for analysis or being analysed.", and `no_video_to_analyse` ("The selection holds no video.") only when the selection holds no video.
- **An upgrade rebuilds an engine whose pinned model changed, and says so when it cannot.** An install upgraded to the PP-OCRv6 medium pins kept serving the small OCR engines without a word, because the stamp's ONNX hash is `-` for an ONNX outside the install and a not yet downloaded file has none. Each engine stamp now records the ONNX it was built from (`onnx=` in the flags); a stamp for another file is stale, and the OCR pair (`ppocrv6-medium-v1`) is stale once for stamps that predate the token. `./openprocessor models status` prints `[CURRENT]`, `[STALE]` or `[MISSING]` for each engine with the repair command. A rebuild that fails while the old engine is loaded no longer fails the upgrade: the group is recorded as `stale`, the summary names `./openprocessor models repair --only GROUP`, and `models install` and `models repair` exit 1.
- **Photos above 100 MP import.** They used to fail as `huge`; they are decoded reduced and ingested like any other photo.
- **A region typed by the name people know is found.** `GET /library/search/understand?q=Algarve` gave no chip, because GeoNames names the region `PT.09` "Faro". `geo_place_aliases` (revision `0044_place_aliases`) holds the alternate names GeoNames lists for each first-level region, in English, with no language given and in the search languages (never a historic name, an abbreviation or a link), and `examples/place_aliases.json` the few it lacks, each with its source (the Algarve is the Faro district). The understanding looks a typed name up in the table's key and joins the regions the library holds, so "Algarve" gives `admin1:PT.09`, and a name of two held regions asks like any ambiguous name. Run `./openprocessor places install --force` once to load the names (it also places every photo again).
- **Promoting a trained model serves it.** The Triton image carries the TensorRT backend only, but a promote wrote an `onnxruntime` config with no engine, so Triton refused the load and a config-only folder was left behind (inference answered 503, delete 404). A promote now builds the run's TensorRT engine on the model-export worker (the `promote` job runs on `gpu_export`; `model-export-worker` also starts with `--profile training`, and the route answers 503 while it is down), places `models/<name>/<version>/model.plan` only once the engine exists, and writes the same `tensorrt_plan` config as the shipped detectors (`src/domain/fused_detector_config.py`). A promote that fails withdraws its rows and leaves no new version and no folder without a version. The phases are `exporting`, `building`, `loading`, `warming`.
- **A photo taken in a city is held by the city, not by one of its districts.** GeoNames lists Paris's arrondissements as towns (`Paris 03 Temple` is a `PPL`, Marseille's are `PPLA5`), so the nearest row of a photo in Paris was a district and no level of `GET /library/places` listed Paris. `geo_places` has a new column, `parent_geonames_id` (revision `0043_place_parents`): the loader names for each place the seat of its municipality, the place of the same `admin4` unit with the highest seat code (`PPLC`, `PPLA`, `PPLA2` to `PPLA4`), and every other place of that unit is its district; a unit with no seat code or two equal ones, and a country that leaves `admin4` empty, roll nothing up. The place job still measures to the nearest row, so a photo in the 16th is nearer Passy than a suburb's centre, and then places it at the parent: Paris at the town level, under its region and country. A neighbourhood GeoNames files as `PPLX` is loaded only when it has a town (Lyon's arrondissements) and is otherwise left out as before. The stored data set version changes: run `./openprocessor places install --force` once to load the new column and place every photo again.
- **Each video analysis queues its own follow-ups, the storyboard among them.** A second analysis of a video at the same version queued nothing (the key held the version, not the run); the key now holds the run, a follow-up storyboard and the daily catch-up of one video exclude each other (one form of the video id for both), and a live job of the same group is named `busy` in the result instead of being swallowed with every other refusal.
- **A video's `face_grouping` ledger row exists only once its faces do.** A registered video has `face_detector` `pending` and no grouping row; its analysis writes the grouping row `pending` when it finishes, and re-analysis puts the video back (detector `pending`, grouping forgotten), so the people tick never reads the backlog of unanalysed videos and a person rule never passes a video whose new faces are not placed. The library's people coverage and the jobs page's people stage count a video waiting for its faces once.
- **The tile of a video face is cut from the kept still of its frame**, not from the video's poster, and a face-box cut of a video is refused (the whole-frame look-up stays); a face with no kept still answers 404.
- **HDR storyboard tiles are tone-mapped** on the CPU with jellyfin-ffmpeg's `tonemapx` (the storyboard runs on the remux worker, which has no GPU), sharing the tone-map options of the GPU chain.
- **A person in a video shows their face from that video**: `VideoPerson.cover_url` was always null and now names the thumbnail of the exemplar of their best track in it.
- **The weekly refresh of OpenTranscribe transcripts no longer reads a library's subtitle rows.** The sweep paged the project's caption rows through the project index and threw away every row that was not a transcript (7,000 rows read for a page of 200 in the plan test). Revision `0042_video_sweeps` adds the partial index `ix_video_captions_speech` (`project_id`, `caption_key` where `source = 'speech'`), built concurrently; plan test V38 bounds the page.
- **The OpenTranscribe sweep that looks for videos to send no longer walks the whole video table every two minutes.** It looked for analysed videos with no transcript row from the oldest video on, so each tick read every video already sent (50,000 rows in the plan test for a page of 200). It now looks among the project's newest `2 * 200` videos (an index-only read of `ix_library_videos_recent`), and the rows that wait for the connection or an interrupted upload are read through `ix_analysis_ledger_open`; plan tests V37 and V37b bound both. A video analysed while the library's switch was off and older than that window is no longer found by the sweep.
- **An upgrade rebuilds an engine only when its stamp says it changed.** Every upgrade brought a new Triton image digest and rebuilt all engines (about 27 minutes). The skip decision no longer reads the digest: the stamp's ONNX hash, TensorRT version, GPU architecture and build flags decide, a stamp without a TensorRT version rebuilds once, and a build whose ONNX is not on the host records `-` instead of an empty hash that every later run read as an old stamp.
- **The installer's health step no longer fails a healthy stack.** Its in-network probe imported OpenCV, which the api-py image lacks, and called routes that need a sign-in or a key; it now asks `GET /ready` with the standard library, and the Cropwright check asks the public `/curation/auth/status` instead of `/curation/health` (401 until someone signs in).
- **A local build of Cropwright is named what the installer asks for.** `docker-compose.dev.yml` tagged it `openprocessor-cropwright:dev`, so an install of a locally built tag stopped on "image op-local/cropwright:<tag> is neither local nor pullable"; the overlay now keeps the base file's name, and a test compares both file lists.
- **The upgrade's restore point is taken before any migration, with the install's own images.** The installer's backup used `docker compose run`, whose `depends_on` started `db-migrate` first, so a new image migrated the database before the point existed, and it called `backup now --direct`, which an older install does not know. It now starts only postgres, valkey and backup-worker (`--no-deps`), runs the server half's `now --offline` (the same direct call) and unsets `OP_IMAGE_TAG`, `OP_IMAGE_REPO` and `OP_API_IMAGE` for it. An install with no backup place is told so and upgraded.
- **A capped warnings list says so.** A print document or export that lists only its first 1,000 warnings serves `warnings_note` ("Showing the first 1,000 of 1,638 notes."), and the editor and the export status show it.
- **The automatic choice of a book aims at 100 pages**, not the profile's maximum: a range of a year became a 720-page book. `BOOK_AUTO_PAGES` in `layout_job.py` sets it; the profile maximum stays the limit of a book built or extended by hand.
- **The library worker mounts the store read-write, so the print export, the zip export and the print sweep can write.** Every export failed with `Errno 30` because `library-worker` had `/data/store:ro`; `JobKind.writes_store` now declares the kinds that write the store and `tests/compose/test_store_write_policy.py` checks that every consumer of their queues mounts it writable.
- **A print document or export with more than 1,000 warnings is served, not refused.** `GET /library/prints/{id}` answered 500 for a long book of small photos (a warning per slot); the document and the output now serve the first 1,000 warnings and `warnings_total` says how many there were.
- **The package `src.services.projects` imports nothing.** Its eager imports pulled the project lifecycle (and so the vector role) into every importer of a leaf module such as `membership`; the modules are imported by name.
- **The encoder switch recreates `media-analyse-worker` too**, and the video, prints and backup evaluation kits, the Apple import and the video sampling script send the person's API key; the backup command line, the offline restore and the direct gateway act as the system.
- **The VLM endpoint policy denies the video engines, phone upload, the media-analyse and probe workers** as model endpoints.
- **The edited-copy evaluation set maker moved out of `_eval_sets_ch9`** (the module the API and export images carry) into `_eval_sets_edited`, so the slim API image no longer ships a module that imports OpenCV; both images carry `scripts/lib/api_auth.py`.
- **`build_pe_engine.py` takes the workspace from `trt_build_settings` when `--workspace-gb` is left out**; the bench stand-in builds no longer name a literal.
- **The ktlint hook no longer excludes a path that does not exist**, and `locked_access.touch` is `locked_access.extend`.
- **One copy of a video no longer fails the whole media scan.** Two files with the same bytes in one chunk of 50 (a copy in the same day folder) got one photo key twice, `uq_library_videos_photo` refused the second facts row, and the `library_metadata_scan` job failed on every retry, so no source after it was scanned (the GoPro folder of a library never reached `/library/videos`). The second copy is now a duplicate of the first.
- **A wrong GPS fix no longer stretches a video track across the globe.** The tracks reader (`tracks@4`, so stored videos are read again) drops, after thinning, every fix that implies more than 515 m/s from the last kept one (the speed a GPS receiver stops reporting at, 1,000 knots), walking out from the fix nearest the median position so a wrong run at either end cannot take the track with it, and a GoPro sample whose `GPSP` dilution of precision is above 5 (the gpmf-parser README: under 500 is good).
- **The People stage no longer reports every video as missing.** Its count held the videos waiting for their analysis (2,371 for 2,371 videos), which the people assignment job never takes. It counts the photos its job takes; the videos stay in the people coverage and the video backlog line.
- **"Last good backup" is when the verified backup finished, not when the restore test passed.** `last_verified_at` on `GET /curation/backup` now serves the finish time of the newest backup that passed a restore test; before, it served the time of the test, so a backup made on Monday and tested on Thursday read as Thursday's.
- **"Last good backup" is the newest backup that passed a restore test, not the one tested last.** `last_verified_at` on `GET /curation/backup` read the run with the latest test, so an older backup tested today outranked a newer one tested earlier; it now reads the newest-made backup that has passed, and the schedule still counts the time of the latest test.

### Changed

- **The exclusion evaluation kit takes its identity faces from the curated references only.** `library_eval_exclusion.py --prepare` needs `--references <identity_references.json>`: each photo records its Commons `path` and the face of its identity's verified reference as `main_box` (not the face nearest the centre), and the manifest is stamped with the file's hash and the identities refused; scoring refuses an unstamped manifest and does not exclude a refused identity (`identities_refused` lists each with its reason). `exclusion_truth_sheets.py sheets` takes `--images` and `--references`, crops each `_ref.jpg` strip and `excluded_refs.jpg` tile from the verified reference box, and writes no strip or sheet for a refused identity (`refused_identities.json`).

- **The video evaluation kit scores the DeepStream video engine.** `--row engine` replaces `decode` and `speed` (video hours per wall hour, the share of MS14's all-engines NVDEC ceiling, two-card scaling, GPU 1 processes, host frame bytes, the licence and INT8 rules; timings go only to a private `--out`), `--row objects` and `--row transcript` are new, and `people` counts purity per tracker track. `video_baseline.py` gains `--parallel-gpu` (two decoders per card). Set V's derive commands pass `-map_chapters -1 -dn`, so a derived clip no longer carries its source film's chapter track.

- **A video goes through the photo trash and the photo erase.** `POST {L}/videos/trash` and `POST {L}/videos/restore` are gone: a video is moved with `POST {L}/photos/trash` and `/restore`, listed in `GET {L}/trash` among the photos (its tile carries `media_kind`), and erased with them, with its frames, faces, captions, highlight, embedded tracks, the vectors of its frames and its derived files, and the tombstone of a source-folder original. `TrashPage` loses `videos` and `n_videos`, `kind=video` is refused, and `TrashEmptyResponse.n_photos` counts the photos apart from `n_videos`. GPX tracks keep their own trash.

- **Revision `0037b_library_video_cutover` drops what nothing reads any more.** `library_videos` loses `video_id` and `trashed_at` (a video's wire id is its photo's `image_id`, its trash its photo's), `claims` loses `subject_video_key` and its `media_subject` check now says `subject_kind <> 'media' OR photo_key IS NOT NULL`; `ix_library_videos_size` and `uq_claims_op_subject` are made again without the dropped columns. The upgrade refuses, naming the count, while a claim names a video; the downgrade adds the columns back empty (every video untrashed, with a new `video_id`).

- **A video is covered by the photo rules and counted through its photo.** The clean-up list of large videos, the statistics (a shown video is counted as a video, not as a photo, and its bytes are kept apart from the photos'), the metadata report and the track reads take a video's trash from its photo. The exclusion rules no longer have a view of their own for videos: a date, place, person, class, text or album rule hides a video as it hides a photo, and a track follows its video's date through the video's photo.

### Added

- **A video's faces become tracks, and the people of a library include the people of its videos.** The job `library_video_tracks` (queued after the last window of the analysis, queue `media_analyse`) writes one track per face the video engine's tracker followed (a track never spans a cut; a face nobody followed is a track of its own), picks the sharpest face of each track as its exemplar and places only the exemplars (`face_state`, `assign_new_faces`), then sets the video's `face_grouping` row `done`. The people reads, face counts, face search and review queues see exemplars and stills only; the same-photo rule is the same-frame rule for video faces (a still keeps its own); a yes or a no on a face of a track applies to the track; forgetting a person removes every face of their tracks. `GET {L}/videos/{image_id}/people` lists the people of one video with the spans of their tracks.

- **A video's captions are the subtitle streams inside the file and a `.srt` or `.vtt` beside it.** A `library_video_captions` job on the `media_remux` queue reads each, parses and writes it as WebVTT with webvtt-py 0.8.0 (at most 2 MB, 20,000 cues and 20 tracks a video; a file over a bound or no caption file is named in the job's result with a plain sentence), extracts each embedded stream with one ffmpeg child run, stores the words for search, and removes a track its source no longer holds. It is queued after the analysis and when a new subtitle file is linked to a video. `GET /library/videos/{image_id}/captions/{caption_id}.vtt` serves a track as `text/vtt` and the video's detail lists them; a track with no cue yet is neither listed nor served. The `.srt` and `.vtt` rows join `examples/formats/accepted.tsv` as `member` files.
- **The same person in a library shared with you, by your own name.** `POST {L}/people/{person_id}/links/find` queues the job `share_people_match`: it compares the person's reference faces with the persons who have a face in a photo you already see through an album share, in libraries of the same face model, and proposes a link at the people service's own cosine (`AUTO_COSINE`). `GET {L}/people/{person_id}/links` lists the proposals with a picture of a shared photo and the owner, never the other library's name, person or a score; `accept`, `refuse` and `DELETE .../links/{link_id}` answer them, and `PUT {L}/people/{person_id}/share_optout` keeps a person of your library out of every proposal and ends their links at once. An accepted link makes `linked_names` serve your name for that person in the share; no face and no person moves, and the other library holds no row.
- **Email notifications for sharing (chapter 15).** People hear about what is shared with them by email, from your own mail account, without a request waiting on the mail server. A writer puts a row into the email outbox in its own transaction (`enqueue`); the one-minute tick `op.periodic.share_notify` sends at most 200 due rows through `smtplib` (`starttls` on 587, `tls` on 465, or `none` to a host on your own network) with a 20-second timeout on every call. Four kinds: an album shared with you, photos added (one email per album per 15 minutes, its count taken at send time under the share rule), a comment on your album, and a partner share. Each carries `List-Unsubscribe` with one https address and `List-Unsubscribe-Post: List-Unsubscribe=One-Click`; `POST /curation/notifications/unsubscribe/{token}` answers 200 and never redirects, an unknown token too, and `GET` answers the confirmation page's data. `GET` and `PUT /curation/account/notifications` read and set a person's choices (all on by default). A failed send is tried again after 1, 5, 30 and 120 minutes and is final after 6 attempts. `OP_SMTP_HOST`, `OP_SMTP_PORT`, `OP_SMTP_SECURITY`, `OP_SMTP_USERNAME`, `OP_SMTP_FROM` and `OP_SMTP_PASSWORD_FILE` are in `env.template`; unset, nothing is written or sent, and a half-set account is refused at start. The password file `secrets/smtp/password` is mounted only into the periodic worker. The outbound page lists "Email notifications" with the host once the account is set. An administrator can send a person's setup or reset link by email: `POST /curation/admin/users/{user_id}/setup_link?channel=email` queues it and the answer says so without the link.

- **Cropwright speaks https, and its pages carry a content security policy.** With `fullchain.pem` and `privkey.pem` mounted at `secrets/tls`, the Cropwright port is a TLS listener only (Mozilla intermediate settings; a plain request is redirected to the same host and port over https). `OP_TLS_HSTS=true` adds `Strict-Transport-Security: max-age=31536000` (set it only for a certificate you supplied, never a self-signed one). `OP_TRUSTED_PROXIES` names your own reverse proxies in front of Cropwright: only their `X-Forwarded-For` and `X-Forwarded-Proto` are believed, and nginx sends the API the one address it settled on instead of appending to a visitor's own header. The app document is served under a policy whose script part is the hash SvelteKit writes (no inline script runs without one) and whose other parts allow the map's tile server (`OP_MAP_TILE_URL`) and nothing else. `scripts/tls/make_self_signed.sh OUT_DIR NAME...` makes a self-signed certificate (825 days, with `localhost` and `127.0.0.1`). The access log hides the token of a setup link. The gateway sub-paths (`/grafana/`, `/prometheus/`, `/mlflow/`) now need an administrator's sign-in.

- **A person sees their space, and an upload cannot pass their quota.** `GET /curation/account/usage` serves what the person has uploaded (the stored originals of the libraries and workspaces they own; folders read in place are never counted), their quota, the bytes left, the fraction and the sentence to show ("4.2 GB of 50 GB used"; "4.2 GB used, no limit" without a quota). The upload check names the owner's bytes left. Before a batch is kept `POST /internal/ingest/v1/uploaded` refuses a batch that would pass the quota whole (413 `quota_exceeded`, nothing kept), and each stored original is checked again in the transaction that stores it, under a lock of the owner's quota (an advisory lock, so it holds for a service key's upload too), so twenty uploads at once never pass the quota: a photo with no room fails alone with `error_kind` `quota_exceeded`. A person with no quota is never locked or refused; a folder read in place is never counted.

- **Share the whole library with one person (a partner).** `POST {L}/partners` (library owner only) gives one active person a read-only view of the library with a details choice and a download switch; `GET {L}/partners` lists them, `PATCH {L}/partners/{partner_id}` changes the choice and `DELETE` ends the share at once. The library's location policy narrows the choice (`share_details_refused`); sharing with yourself (`share_self`), with nobody active (`share_unknown_user`) or twice (`name_conflict`) is refused, and a partner gets one `partner_added` email when mail is set up. Every create and end is an audit row. The partner reads the library at `GET /curation/shared/partners` (the libraries shared with them) and `GET /curation/shared/partners/{partner_id}` with `/photos` and each photo's `thumbnail`, `preview`, `full` and `download`: only photos the share rule shows (never hidden, archived, trashed, unprocessed, kept out by a rule, or video), with the share's details choice, no favourite, pick or person, and the next request after the share ends is a 404.
- **Groups of people for sharing, and a people directory.** `GET`, `POST`, `PATCH` and `DELETE /curation/account/groups` and `PUT /curation/account/groups/{group_id}/members` make a named group of active accounts (at most 200 people, 100 groups a person, one name each); `GET /curation/account/people?q=` finds active people by the start of a display name (two characters or more, 20 at most, a masked address beside each, 60 a minute). A person who is deleted is also cleared from every share column that named them (`forget_user`, called by the account deletion).

### Changed

- **The maintenance screen loads for anyone, signed in or not, while a restore swaps the database.** `GET /curation/maintenance` is a public route and the API answers it without looking up the cookie or key the browser sends, because the sessions table is the one being replaced. The backup and restore routes are administrator routes.
- **`./openprocessor backup now|list|verify|restore` sends the administrator's API key.** The command reads `--api-key` or `OP_API_KEY` and sends it to the API's address only; `--offline` needs none.
- **The Rust front asks Python whether you may upload before it reads a byte.** `POST /internal/ingest/v1/projects/{project}/upload_check` (internal, not published) replaces the `GET` of the project lookup: the front forwards the request's `Cookie`, `Authorization`, `Origin`, `Sec-Fetch-Site` and `User-Agent` (and the client address as `X-Forwarded-For`, which Python only logs), so Python signs the caller in, applies the cross-site rule and checks membership as for any route, and the front relays its 401, 403 or 404 before anything is stored. The call after the body landed (`/internal/ingest/v1/uploaded`) carries the same fields: a session revoked during a long upload is refused there and the landed files are removed. The answer also names `bytes_left`, the bytes the project's owner may still upload.
- **The front believes a forwarded client address only from Cropwright.** The Rust front used to write the connecting peer as `X-Forwarded-For`, which behind Cropwright's nginx is always the nginx container, so every per-address limit of sign-in would have been one shared bucket and every audit row would have shown the nginx address. It now keeps the one address nginx wrote when the peer is in `OP_API_TRUSTED_FRONTS` (default the service name `cropwright`, looked up through Docker's DNS every 30 s; address ranges work too) and writes the peer's own address for any other peer, for a chain, and for garbage. `X-Forwarded-Proto` is kept only from such a peer; anyone else gets `http`, so a LAN client cannot claim `https`.
- **An upload stops at what the person has left.** The front reads `bytes_left` from the same call that checks the upload and cuts the body as soon as the photos on the way pass it: 413 `quota_exceeded` with the served sentence, every file landed so far removed, nothing committed. A person with no quota has no limit.
- **CORS allows your own address and the product's loopback ports, not the whole LAN.** The API and the Rust front allowed every page on a private-network address (192.168.x.x, 10.x.x.x, 172.16 to 31, `host.docker.internal`) and any loopback port to call with credentials, which with the session cookie made any device on the network a cross-site request path. They now allow the origin of `OP_PUBLIC_URL`, `localhost`, `127.0.0.1` and `[::1]` at the ports of `OP_LOOPBACK_PORTS` (default 4603 and 5184) and the origins of `OP_EXTRA_ORIGINS` (a developer's Vite server), exactly as the cross-site rule of sign-in reads them. Both sides read the list from the same settings and are held to the same answers by `contracts/json/cors_cases.json`, which now also records the settings it was generated under.
- **The API port no longer serves `/metrics`.** The Rust front answers 404 to `/metrics` and everything under it (the Python API's series name projects and models, and anyone who can reach the port could read them); `/live`, `/ready` and `/health` stay public for the health checks. The front's own series moved from `/metrics/front` on the API port to the internal listener (`api:8001/metrics/front`, never published), and Prometheus scrapes it there (job `api-front`); the Python API's are scraped on `api-py:4613/metrics` as before.
- **Everything that read `/metrics` on the API port reads it where it lives now.** A bulk ingest run reads the pipeline stage timers from `OP_API_METRICS_URL` (default `http://api-py:4613/metrics`), and when they cannot be read it logs `stage_timings_unavailable` and the run's status says `stage_s_unavailable: true` instead of showing an empty `stage_s`. The baseline suite and `run_baseline.py` take `--api-metrics-url` (default `$OP_API_METRICS_URL`, else that address); the acceptance run's metrics phase asserts 404 on the public `/metrics` and reads the series from `--api-metrics-url`.

### Removed

- The benchmark scripts that read Triton or a metrics port with the client they made for the API send the person's key to the API's address only (`scripts/lib/api_auth_httpx.py`, an httpx auth), not as a default header of every host.
- The live tools sign in through one reader, `frontend/e2e/fixtures/live_auth.py` (`sign_in_headers`: the owner's key, a session file, or an owner login), which the live harness of `tests/live` now loads too; the retired basic-auth login (`OP_CROPWRIGHT_LIVE_USER`, `OP_CROPWRIGHT_LIVE_PASSWORD_FILE`, `http_credentials`, the browser's 401 answer) is gone from the live tier and the audit scripts.
- The chapter 4 gate scripts' client (`ch4_live_api.LiveApi`) no longer adds the retired Cropwright basic-auth header or reads `OP_CROPWRIGHT_LIVE_USER` and `OP_CROPWRIGHT_LIVE_PASSWORD_FILE`; it sends the headers it is given (the person's key).
- **The shared basic-auth login in front of Cropwright.** `OP_CROPWRIGHT_BASIC_AUTH` and `OP_CROPWRIGHT_BASIC_AUTH_FILE` are refused at startup, `./openprocessor cropwright password` is gone, and the installer no longer creates `secrets/cropwright/`. People sign in with their own accounts.

- **A person can keep photos in a locked folder behind a PIN.** `PUT /curation/account/pin` (after a fresh confirmation of the password or a passkey) sets or resets six digits, `POST /account/locked/unlock` opens the folder for 15 minutes of use (each read inside it moves the end, never past 60 minutes after the unlock) and `POST /account/locked/lock` shuts it; a PIN change, a password change and sign-out end it, and a key never opens it. Five wrong PINs in 15 minutes lock the PIN for a quarter of an hour (429); fifteen since the last right one refuse it until the person confirms their sign-in again. The PIN is a gate for the screen, not encryption: the files of locked photos are stored as any original.
- **Locked photos are on no other surface.** A locked photo is hidden too and ranked first in the one visibility rule (`LOCKED = 4`), so the timeline, albums, search, memories, places, the map, counts and the Hidden list leave it out and the month counts keep it apart; a person who appears only in locked photos is on no people list, and an album, person or stack counts the photos in view. `GET /curation/projects/{project}/library/locked/photos` lists the folder (and searches inside it with `q`) for a session that unlocked it; `POST .../locked/move_in` (a PIN must be set, no unlock needed) and `.../locked/move_out` (the folder must be open) move a selection, and moving out keeps albums, people and an earlier hide. The id of a locked photo names nothing to any other route, its original, thumbnails, crops and preview answer 404 until the folder is open and are `Cache-Control: no-store`, and trashing, archiving, hiding, favouriting or picking one is 409 `photo_locked`. The face search of the built-in library no longer returns a hidden photo.
- **`./openprocessor user service-keys` makes the keys of the services that call the API.** It runs `scripts.admin.service_keys` in the API image with `secrets/service_keys` mounted writable (`--rotate`, `--service NAME`). The installer, `upgrade`, `repair` and the live harness create each `secrets/service_keys/<name>` empty first, so Docker never makes a directory where a service mounts its key. Making a service's key now revokes every earlier live key of that service by name, not only the one its file held.
- **An admin sees why a deletion is waiting.** `GET /curation/admin/users/{user_id}` serves `blocked_reason`: once the seven days have passed and a library of the person is still there (a model it shares with another library, a running job), a sentence names the libraries; otherwise `null`.
- **The passkey list serves the help on synced passkeys.** `GET /curation/account/passkeys` answers `sync_help`, and the account screen shows it under the list.

- **The services that call the API hold keys of their own.** The detection worker (event publish) and the VLM worker (label batches) each mount one key file, `secrets/service_keys/<name>`, read-only at `/run/secrets/op_service_key`, and send it as a bearer key; with no key the detection worker sends no events (and says so once) and the VLM worker does not start. `python -m scripts.admin.service_keys` makes the keys (mode 0600, written through a temporary file and an atomic rename), keeps a live one and replaces a stale one, or every one with `--rotate`; the compose tests prove each service mounts its own key and no other.

- **A job that calls the API carries a key of its own.** The bulk ingest run and the training run (the kinds with `api_scopes`) get an API key when they start: it acts as the person who started the job (the owner of the project for a run no one started), holds only `curation.write`, expires within a day of being made and is revoked, with any other key of the job, when the run ends however it ends; the reaper also revokes the keys of a job whose lease it loses. The run sends it on every call (the bulk sender's HTTP client, the trainer's auto-promote and auto-quantise calls), a run longer than a day is given a fresh key before the old one expires, and the secret is held in memory only, never written to a file, a log or a job row. A job with nobody to act as fails at once with `job_key_unavailable`.

- **A person can make API keys.** `GET`, `POST` and `DELETE /curation/account/api_keys` list, make and revoke the caller's own keys (a cookie session only: a key can manage no key). A key has a name, one or more scopes from the closed list (`admin` only for an administrator, never `events.publish`), an optional library the person owns and an optional expiry; making one needs a fresh step-up and, beyond this host, HTTPS. The key is `op_<8 letters or digits>_<64 hex digits>`; its secret is in the answer once and the database keeps only the SHA-256, so a copy of the database or a log holds no usable key. A person holds at most 50 live keys; making and revoking write the audit log.

- **A key can ask who it is.** `GET /curation/auth/session` now answers a key as well as a cookie session: `kind` says `session` or `key`, and for a key the session part (`session_id`, `auth_method`, the expiries) is null while `scopes` are the key's own and `user` is the person it acts for. A service key acts for no person and is still refused.

- **A person can confirm with a passkey, and list, rename and remove their passkeys.** `POST /curation/auth/reauth/passkey/options` and `.../verify` give the same fresh ten-minute confirmation a password gives (a new token, the old session ends), asking only for the person's own passkeys. `GET /curation/account/passkeys` lists them (oldest first, paged), `PATCH /curation/account/passkeys/{passkey_id}` renames one and `DELETE` removes one after a fresh confirmation; the last way to sign in cannot be removed (409 `last_sign_in_method`), counting the other passkeys, a password while password sign-in is on and a linked single sign-on account.
- **A person can sign in with a passkey and no email.** `POST /curation/auth/passkey/sign_in/options` asks the browser for a discoverable credential (no allow list) and `.../verify` checks the answer: the credential is found by its id, the user handle must be the owner's public id, and the library checks the challenge, origin, relying party, user verification, signature and count. A count that goes back is refused and shown in the person's activity; a synced passkey that always counts 0 signs in as usual. Each ceremony is spent once and ends after 5 minutes, and both routes are counted per address.
- **A person can add a passkey to their account, or start an account with one.** `POST /curation/account/passkeys/options` and `POST /curation/account/passkeys` (after a fresh confirmation of the password or a passkey) add a passkey from a phone, a computer or a security key; `POST /curation/auth/setup/{token}/passkey/options` and `.../verify` make a passkey-only account from a setup link. The server follows py_webauthn 3.0.1: the person is named to the authenticator by their public id, never by email; a resident key and user verification are required; the challenge is kept for 5 minutes and spent once; the relying party is the host of the request's own origin, so a passkey made on `https://photos.example.test` is not offered on `http://localhost`, and an IP address never is. The sign-in page now offers the passkey button by that rule.
- **The audit log cannot be edited.** A row of the new audit log is never changed or deleted: a trigger refuses it for every role, row security gives the application no way to touch one, and the only delete is `op_audit_prune`, which removes rows older than 400 days and nothing younger whatever date it is given. A setting an application connection could forge does not open the delete.

- **The database can hold a locked folder and counts the bytes a person uploaded.** `photo_state` gains `locked` and `locked_at` (a locked photo is also hidden, enforced by a check), the new claim kind `locked_set` records a move into or out of the folder, and the size counters get the kind `uploaded_originals`: the bytes of the originals a project keeps in the store, ready for a quota. A photo read in place from a source folder costs nothing. Going back a revision after a photo was locked is refused, naming how many locks exist, because a lock cannot be removed from the append-only claim log.

- **Who made a claim, a job or a project is now a person.** The seven attribution columns that were always empty (`claims.actor_user_id`, `jobs.requested_by_user_id`, `projects.created_by_user_id`, and four more) become person keys that point at the new `users` table and are filled by the database from the person bound to the transaction; nothing was stored in them, so nothing moves, and claims written before the upgrade keep no actor. The configuration documents and the identity-text policy also record who last changed them.

- **People can sign in, and sessions can be ended.** `POST /curation/auth/login` checks an email and password (Argon2id, at most two hashes in flight per process, one answer and one cost for every failure), sets the `__Host-op_session` cookie and writes the audit row; `/auth/logout`, `/auth/session`, `/auth/reauth` (a ten-minute step-up with a new token), `/auth/status`, `/auth/admin_check` and the setup-link pair (`GET` and `POST /auth/setup/{token}[/password]`; a link is single use, lasts 72 hours, and a new one supersedes the earlier ones; the owner's first setup writes `owner_setup`) are served. A key in `Authorization: Bearer op_<prefix>_<secret>` is checked against its scopes. A cookie request or sign-in POST from another site is refused (`src/core/csrf.py`, `contracts/json/csrf_cases.json`); guessing is counted across every API process on Valkey (`limits` 5.8.0: five failures a minute per account, 30 attempts a minute per address, 60 failed keys a minute) and a daily tick prunes expired sessions, flows and audit rows. Every transaction of a request binds the person as its database actor. The uvicorn access log masks the token of a setup link. `make pe-text-status` now needs `OP_API_KEY` (an administrator's key). New pins: `argon2-cffi==25.1.0`, `limits==5.8.0`. The project registry now keeps its snapshot only through an unreachable database and raises every other error.
- **Every route has an access class, and the API asks who is calling.** `src/routers/_access.py` puts every route of the app into one class (public, session, member, user, inference, admin or internal) and names the scope a key needs; a route nobody classified is closed, and `tests/auth/test_route_access.py` fails on it. `authenticate` is the one global dependency of the app: the probes (`/live`, `/ready`, `/health`, `/metrics`) and the docs assets stay open, `/openapi.json` and the API docs now need a signed-in person, and every other route answers 401 `not_signed_in` until the sign-in routes land. The audit writer (`src/services/accounts/audit.py`) appends one `audit_events` row per security act and refuses a detail that names a secret, a token, a password, a PIN, an email or a name. The API no longer believes any peer's `X-Forwarded-For`: `src/core/client_ip.py` reads the address and scheme only from the product's own front.
- **A person can manage their own account.** `GET` and `PATCH /curation/account` (name; the email of a password account, with step-up: an address another person uses is 409 `email_taken`, the answer the admin create gives, and nothing is changed), `POST /account/password` (checks the current password; every other session ends and the locked folder closes on this one), `GET /account/sessions` (live sessions, the current one marked, the browser as "Firefox on Linux" from the stored user agent) with `DELETE /account/sessions/{session_id}` and `POST /account/sessions/revoke_others` (ending another session needs step-up), and `GET /account/activity` (the security events about the person, newest first). Administrators' acts on a person (`create_person`, role, quota, disable and enable, with the owner protected) are in `src/services/accounts/admin.py`. New pins: `ua-parser==1.0.2`, `ua-parser-builtins==202610`.
- **Administrators can add and manage people.** `GET /curation/admin/users` (newest first, filter by state or part of a name or email, the libraries, uploaded bytes and photos each person owns), `POST /admin/users` (a setup link is answered once), `GET` and `PATCH /admin/users/{user_id}` (role, name, state, quota, `require_passkey`; disabling ends the person's sessions and keys at once; the install owner's role and state are protected, 409 `owner_protected`), `POST /admin/users/{user_id}/setup_link` (never for the owner: his link comes from the server's terminal), `GET /admin/users/{user_id}/sessions`, `POST /admin/users/{user_id}/sessions/revoke` and `GET /admin/audit` (filter by kind, person and time; names are read when the log is read). Every write asks for step-up.
- **A person can be deleted, with seven days to change your mind.** `DELETE /curation/admin/users/{user_id}` schedules the deletion (state `deleting`, `delete_after` seven days on, sessions and keys end at once; never the install owner) and `POST /admin/users/{user_id}/restore` cancels it (back to `active`, `disabled` or `pending`, as the person was). A daily tick (`op.periodic.accounts_delete`) then deletes each library the person owns through the project delete job and, once none remains, makes the account a tombstone: email, name, password, PIN and provider subject cleared, passkeys, sign-in flows and source folder grants removed, state `deleted`. The row stays, so every claim, job and audit row that names the person stays valid. A library the delete guard refuses (for example one holding a model shared with another library) is logged as `user_delete_blocked` by name and waited for.
- **The database knows who is acting.** Revision `0036_accounts` adds the account tables (people, sessions, API keys, passkeys, sign-in flows, project membership, source folders and the audit log), each with row security so a person sees only their own rows, and `op_bind_scope`, which checks once per transaction that the actor is an active person who is a member of the project (or the system) before the scope is bound. The install owner is created from the existing install, `pending` with no password, and is the owner of every library that exists; nothing is moved or lost, and no sign-in is enforced until the later lanes of chapter 13 land.

- **Every database transaction acts as someone.** Each transaction now binds an actor, a person or the system, through the database function `op_bind_scope`: a person who is not an active member of a project is refused by the database itself, and a request refused that way answers 404 `project_not_found`, the same as a project that does not exist. A transaction with no actor is refused (500 `internal_isolation_error`). Only the listed modules may act as the system. A job acts as the person who started it and fails with `not_a_member` or `user_not_active` once that person has lost the project or the account; ticks, every Celery task's own work, the API's startup and scripts act as the system.

- **The accounts gate has a kit of its own.** `scripts/bench/accounts_eval.py` runs each live row of the chapter 13 gate (bootstrap, anonymous, isolation, csrf, sessions, limits, passwords, timing, keys, jobs, quota, locked, oidc, passkeys, upgrade, audit, restore, headers, zap, bind_cost, gateway and proxy_address) against a stack under its own compose project and writes `<work>/<row>.json` with the bar, what was measured and a verdict; `--help` prints every bar. The same kit ships a single sign-on test provider overlay (`docker/test/compose.oidc.yml`, Dex) and a browser test of passkeys with a virtual authenticator. Developer tooling only: nothing in the product changes.
- **The accounts gate runs every chapter 13 row on one gate stack.** `docker/test/compose.edge.yml` puts the Cropwright nginx on HTTPS under a supplied hostname certificate (HSTS on) with a second Docker network and a client on it, so `proxy_address` reads two source addresses nothing rewrites (`--client-service`); `compose.gateway-upstreams.yml` gives the gateway row something to answer 200 behind `/grafana/`, `/prometheus/` and `/mlflow/` (the row is `not_measured` and names the missing service when there is none); `compose.oidc-claims.yml` runs a test provider (`docker/test/fake_oidc.py`, joserfc) for the new `oidc_claims` row: the quota claim, a foreign issuer, a foreign audience, several audiences without `azp`, another `azp` and an expired token. The `limits` row proves the PIN cumulative cap (15 wrong PINs over three windows), the `restore` row now makes its key, passkey and audit checks, and `docker/test/README.md` holds the run order. Developer tooling only: nothing in the product changes.
- **A person can sign in through the household's identity provider.** When `OP_OIDC_ISSUER` and `OP_OIDC_CLIENT_ID` are set, `GET /curation/auth/oidc/start` sends the browser to the provider (authorization code with PKCE S256, a `state` kept only as its hash, and a flow cookie `__Host-op_flow` that ties the round trip to the browser that began it) and `GET /curation/auth/oidc/callback` checks the ID token (signature against the provider's keys with RS256, ES256 or EdDSA only, `iss`, `aud`, `azp`, `exp`, `iat`, `nonce`) and signs the person in, or sends them back to the sign-in page with the reason's code. A person is found by the provider's issuer and subject; a person who was added and never set up a way to sign in is linked through a verified email; an account that already has credentials is never linked; a new person is made when `OP_OIDC_AUTO_CREATE` allows it. `GET /curation/auth/oidc/reauth` confirms a signed-in person at the provider (`prompt=login`, `max_age=0`, the same person, a recent `auth_time`) and gives a new session with a fresh step-up window, and signing out of a provider session also returns the provider's end-session address (`client_id` and `post_logout_redirect_uri`, no ID token kept). The provider is listed as an opt-in destination of the outbound page. When `OP_OIDC_ROLE_CLAIM` names a list claim (`groups` for most providers) the person is an administrator while `OP_OIDC_ADMIN_GROUP` is in it and a user otherwise, never changing the install owner, and `OP_OIDC_QUOTA_CLAIM` sets the storage limit from a number of gibibytes; both are applied at every sign-in and audited as `oidc_claims_applied`. `OP_OIDC_ADMIN_GROUP` and `OP_OIDC_ALLOW_HTTP` are new settings; Authlib 1.9.10, joserfc 1.8.0 and the httpx2 packages Authlib builds on are pinned.

- **Accounts have their settings and served words before the sign-in is built.** `OP_PUBLIC_URL` (the address people open; required when `OP_BIND_ADDRESS` publishes beyond this host, else the API refuses to start), `OP_LOOPBACK_PORTS`, `OP_EXTRA_ORIGINS`, `OP_TRUSTED_PROXIES`, `OP_PASSWORD_SIGN_IN` and the `OP_OIDC_*` single sign-on settings are documented in `env.template` and read by one module; the origins a write may come from are the public one, `localhost`, `127.0.0.1` and `[::1]` on the product's own ports and the extra ones, never another local port. The provider's client secret is read from a file, never the environment. A plain sentence exists for every refusal of sign-in, keys and the locked folder, and a label for every role, scope, audit kind and session state.

- **The wire models of accounts exist before any route.** Sign-in, the setup link, passkeys, sessions, keys, the locked folder's PIN and unlock, usage, the activity list, the administrator's people and source folders, and the locked folder's photo list and moves each have a model with an example, served labels and sentences, and no integer key. The upload check answer gains `bytes_left` (`None` is no limit). The closed lists (scopes, roles, audit kinds, route classes) and the lifetimes are in one module.

- **The library backup has a command line.** `./openprocessor backup init|target add|target list|target remove|now|verify|list|restore|recovery-sheet|maintenance status|resume` (server half `scripts/backup/cli.py`, shell half `scripts/lib/cli_backup.sh`). `now`, `verify`, `list` and `restore` go through the API's routes; `--offline` calls the same services on a stopped stack and is refused while the API answers. `restore --offline [--fresh]` stops the apps (now including `backup-worker`), runs the role bootstrap and `scripts/backup/restore.py`, and brings the stack back up on a failure. `target add` reads the password and keys from the terminal into `secrets/backup/<name>/`, never from argv. `backup init` makes the default place's password and the scratch server's password before the first start, and the installer runs it after the first start. The upgrade takes a restore point (`backup now`) in place of the old dump.
- **The recovery sheet.** `backup recovery-sheet` (also printed by `init`) lists each place, where its password file is and what else to keep (`secrets/`, `.env`), and never a secret.

- **A restore can be started from a restore point, and is prepared beside the live library.** `POST /curation/backup/restore` (the point and its typed confirmation) starts the job `backup_restore`: it refuses a restore under way, a library still kept from the last restore, a paused backup queue and a pooler in front of the database before it changes anything; then the app turns read-only, the point's database is restored next to the live one with the live database's collation, access list and role settings, migrated and counted against the manifest, today's backup places are copied into it, and the journal hands the switch to the restore executor. A newer build's dump is `schema_too_new`; too little room on the database disk is `not_enough_space`; any failure removes the copy and ends read-only mode.
- **Only one restore executor runs at a time.** The executor holds the session advisory lock `RESTORE_SWAP` (class 110) on the cluster's `postgres` database, which a restore never renames, for its whole run; a second executor sent meanwhile (the stall tick, the command line, another host) answers `busy` and touches nothing. The lock ends with the executor's connection, also when its worker is killed.
- **A restore that stops after the database switch says so, and why.** When a step from the renames on fails three times, the maintenance file serves its own title and sentence (`restore_stopped`: the library stays closed; `./openprocessor backup maintenance status` says why and `resume` carries on from the same step) and the restore's journal keeps the error. The next step done clears both. The Rust front reads the journal's new `error` field from the same contract (`contracts/json/maintenance_file.json`) and the shared case table.
- **A restore swaps databases from a journal that survives a crash, and is taken back when it cannot finish.** The restore's executor reads its step from the maintenance file, goes `offline`, waits for requests in flight, asks every running job outside the backup group to pause or cancel and waits up to ten minutes (else the restore stops with `jobs_still_running` and nothing is swapped), closes the live database to new connections and ends its sessions, then renames the live database to `<name>_before_<stamp>` and the restored one to the live name, on the cluster's `postgres` database as the superuser. Each step reads `pg_database` first and does only what is not done, so a worker killed at any statement finishes the restore when the executor runs again; two databases never carry the live name. A failure before the renames lets the live database accept connections again, drops the restored copy (never while no live database exists) and records the failed restore; from the renames on, a step is tried three times and the install stays offline until the executor is sent again. After the renames one transaction in the restored database empties the activity log, settles `photos.added_xid` and `claims.added_xid` that lie above this cluster's transaction counter (so rules act on restored photos at once), moves restored running jobs to `interrupted` through the reaper's lease rule, and records the database kept from before the restore with its size.
- **A restore can run from the command line with the stack stopped.** `python -m scripts.backup.restore --target <name> --run <id|latest> [--fresh]`, in `backup-worker` (the image now copies `scripts/backup/`), is the restore job and its executor in one process with no job row: it refuses while a restore holds the install or a pooler is in the path, reconciles the target so the repository's restore points are listed, reads the point's manifest, prepares beside the live database and runs the swap to the end. `--fresh` is the empty-machine path and is refused over a library that holds photos. Exit 0 restored, 2 refused, 1 failed.
- **A restore never starts without the counts to check and the room to make.** A restore point whose row has no manifest (one the reconcile listed into a new install or an older restored copy) has it read from the `manifest.json` of its last file snapshot (`restic dump`); a point with neither is refused with `verify_mismatch` and a served sentence, before anything is made.
- **Beat keeps its single-run lock through a restore.** Beat's session advisory lock `BEAT` is now taken on the cluster's `postgres` database, with the live database's name (`hashtext(OP_DB_NAME)`) as its object, instead of on the live database. A restore closes the live database and ends its sessions, which ended beat before and with it the tick that sends a stalled restore on; two installs on one server still each run their own beat. `MAINTENANCE_DATABASE` has one home, `src/config/database.py`.
- **A stalled restore is sent on again.** The beat tick `op.periodic.backup_maintenance` runs every minute, also while the install is in maintenance, and reads only the maintenance file: when a restore's journal has not moved for five minutes (`EXECUTOR_STALL_S`) it sends `op.backup.swap` again, which carries on from the journal's step (a running executor keeps its journal fresh, and a second one answers busy).
- **A restore can be undone, or the library kept from before it freed.** `POST /curation/backup/restore/undo` and `POST /curation/backup/restore/discard_previous` start the job `backup_restore_finish` (`action` `undo` or `discard_previous`). An undo opens the kept database, copies today's backup places into it with its own `restore_undo` row, and hands it to the restore executor with the names swapped: the restored database is set aside as `<name>_undone_<stamp>` and dropped once the switch is done; an undo stopped before the renames never drops the kept database. A discard closes the kept database to connections, drops it `WITH (FORCE)` and records a `restore_discard` row. Both refuse while a restore is under way, and answer 404 when no library is kept.
- **A restore puts back the files the restored library names, then checks every library.** After the database switch the restore's executor (`op.backup.swap`, a task with no job row: its job table is the database it renames, so it is listed as a non-job task the worker-start check accepts) asks the store for every uploaded original the restored database names and restores the missing ones, the state folders and the live promoted models' folders from the restore point's file snapshots, newest first, with `restic restore --overwrite never --include-file`: a file already there is never written. Originals in no snapshot are counted and named (up to 1,000) in the restore's row. The app then leaves maintenance and starts one `library_health` job per library, keyed by the restore.
- **A backup that finished with a note is a restore point.** A `partial` backup (it missed only photos erased while it ran) is listed in `GET /curation/backup/targets/{target_id}/restore_points` and counts as the target's newest copy; the point carries a served `note` naming the files it missed. The `ix_backup_runs_points` index and the points statements now take `succeeded` and `partial` runs.
- **The backup evaluation kit uses the wire names the product serves.** It reads `target_id` and `points`, and takes a run's database and file snapshot ids from `backup_runs` (the wire does not carry them).
- **The backup page's overview reports the real maintenance state.** `GET /curation/backup` carried an always-`off` state; it now carries what `GET /curation/maintenance` serves, read from the maintenance file through one mapping.
- **Backups run by themselves, old copies are thinned by a policy you set, and the page says when something is wrong.** A ten-minute tick starts each enabled target's backup at its hour in its own time zone (a nightly backup stays at its hour however long it ran, and a clock change never starts it twice or skips a day), then the check of the new backup, the restore check every `verify_every_days` and the clean-up of old copies. The clean-up keeps the daily, weekly and monthly counts of the target (`restic forget --prune`, one job at a time with backups and restores) and then updates the list of restore points. A paused backup queue starts nothing, and while the install is in maintenance the tick is skipped. A target shows `overdue` after twice its period without a copy and `not_verified` after twice its check period without a restore check, with `next_due_at`, and `op_backup_last_success_timestamp{target}` is exported for the monitoring profile.

- **A backup is called good only after it has been restored and counted.** `POST /curation/backup/targets/{target_id}/verify` (body `{"run_id": null}` for the newest) starts the job `backup_verify`, which writes the backup's database dump out of the repository, restores it on the separate `backup-verify-db` server into a database made like the live one (`pg_restore -j --exit-on-error` as that server's superuser, `ANALYZE`, then the migrations), compares the exact row count of every table with the counts recorded when the backup was made and hashes a sample of 200 uploaded photos restored from the backup's files (a bucket store is asked for every photo instead). A pass sets `verified_at`, the last good backup; a failure names the table or photo (`verify_mismatch`) and clears it, a dump from a newer schema is refused before anything is created (`schema_too_new`), and a full scratch folder stops before the dump is read (`not_enough_space`). The scratch database and files are removed on every ending. The schedule starts the same job with only the target and the backup: it reads one rotating share of the repository (`restic check --read-data-subset=n/t`) and moves to the next share when it finds nothing wrong, and restores the copy when no restore test has passed in `verify_every_days`; a share that is damaged stops the job before the restore and is read again next time. The check alone never makes a backup good; a person's request (`mode: restore`) always restores. The restore code (`dump_to_scratch`, `restore_into`, `count_tables`) is one set of functions the restore will use on the live server behind an explicit flag.
- **An iCloud Photos data copy comes into a library with its dates, favourites and albums.** `python -m scripts.library.import_apple --project <slug> --icloud <folder or ZIP parts>` reads the data copy a person downloads from Apple (never logging in to Apple), uploads the photos through the product's own upload route and sends their details to `POST /curation/projects/{project}/library/imports/apple_photos/batch`, the route the Takeout and Immich imports use. Each ZIP part is read alone, because the same file name repeats across parts for different photos; the capture time is read only in the one form the research note documents (GMT) and any other is listed; hidden photos are skipped and counted (`--include-hidden` brings them in as archived) and deleted ones are always skipped. A second run changes nothing and a field you changed is kept. The same script reads a Mac library exported with `osxphotos export --sidecar xmp --directory "{folder_album}"` (`--osxphotos <folder>`): description, capture time, position and a favourite mark from each XMP sidecar, and an album from each folder; keywords and named people are counted, not imported.
- **The Rust front refuses requests while the install is in maintenance, from the same rules and words as the API.** A layer reads `OP_MAINTENANCE_FILE` (default `/run/op-maintenance/state.json`, the state volume's `maintenance` folder mounted read-only) at most once a second and answers 503 with `Retry-After` and the served message: changes in `read_only`, everything but the health routes and `GET /curation/maintenance` in `offline`, and a CORS preflight is passed on so a browser can read the answer. A file that cannot be read, or a missing folder, counts as `offline`. The allow lists and the words are not in the Rust code: the front embeds `contracts/json/maintenance_file.json`, and one case table (`tests/backup/maintenance_cases.json`) runs against both the Python and the Rust implementation.

- **While the install is in maintenance no worker claims a job and no scheduled tick runs, except the backup queue's own and the tick that nudges a stalled restore.** `run_job` reads the maintenance state before it opens a session; a job of any other queue is acknowledged with its row, its attempt count and its place untouched and its dispatch marker cleared, so the reaper sends it again afterwards. `run_periodic` skips every tick but `backup_maintenance`, and `op.periodic.reaper` and `op.periodic.vlm_batch_staging_sweep`, which do not go through it, ask the same question themselves; a test lists every `op.periodic.*` task and fails for one that is neither gated nor named exempt. A missing maintenance folder counts as `offline`, so a deployment must mount the state volume's `maintenance` folder.

- **The API refuses requests while the install is in maintenance, and says why.** A new global route, `GET /curation/maintenance`, answers the maintenance state (level, reason, step, title, sentence, since) from the maintenance file without touching the database. An ASGI middleware, inside CORS, answers 503 with `Retry-After` and `error: maintenance` to what the level refuses; `/ready` answers 503 naming `maintenance` while the install is not `off`, and `/` stays 200. The file is looked at once a second per process; a file that cannot be read, or a missing folder, counts as `offline`.

- **Maintenance mode has one file that every part of the install reads.** `maintenance/state.json` on the state volume says whether the install is `off`, `read_only` (reads are served, changes get a 503) or `offline` (everything but the health routes and `GET /curation/maintenance` gets a 503), why, and at which step of a restore it stands. The restore's writer replaces the file atomically (temporary file, `fsync`, rename, `fsync` of the folder) and refuses to remove it while the database swap is between its renames. The allow lists and the words are defined once in `src/domain/maintenance.py` and rendered into `contracts/json/maintenance_file.json`, which the Rust front embeds, so Python and Rust cannot differ.
- **The list of restore points follows what the backup place really holds.** After a prune or a restore, the install reads the repository's snapshots, adds the complete runs its list lacks (a restored database does not know the backups made after its copy) and marks the runs whose copy retention removed. A run is a restore point only when it holds the database copy and the file pass made after it; a failed run's snapshots are never listed.

- **"Back up now" copies the library as one consistent copy, and each target lists its runs and restore points.** `POST /curation/backup/targets/{target_id}/run` starts the `backup_run` job: file pass A, then one snapshot of the database whose exact counts and per-project originals are recorded in a manifest, then `pg_dump --snapshot` streamed into restic, then file pass B with the manifest, so an upload made while it ran is in the copy or named. A missing place is `target_missing` and is never created, a wrong password `wrong_password`, a full disk `target_full`; a failed run keeps no restore point. `GET .../runs` and `GET .../restore_points` page by cursor; each point serves the date to type to confirm a restore, a time estimate and what changed since.

- **The Backup page can list the backup targets and change their schedule, retention and what they copy.** `GET /curation/backup` serves every target with its state, a served sentence and a colour (`tone`, also on every run), what it leaves out and why, its last run and last good backup, and the library kept before a restore; `PATCH /curation/backup/targets/{target_id}` changes the fields sent, refusing an unknown time zone, a source that does not exist, originals on a bucket store and a retention that keeps nothing. Targets and their passwords are made only on the server's command line.

- **The wire models of the backup chapter exist before any route.** `src/schemas/curation/backup.py` holds the backup overview, a target with its served state and sentences, the schedule, retention and what is included, a run, a restore point with its typed confirmation phrase, the kept database of a restore, and the maintenance state (`off`, `read_only`, `offline`); every field has a default, every sentence a person reads is a served field, and no credential or integer key appears. `src/domain/backup_policy.py` holds the dump flags, the restore timings and the defaults of a backup target. The models reach `contracts/ts/libraryWire.ts`.
- **A printed book, calendar, set of prints, collage or contact sheet can be exported to a file.** `POST /curation/projects/{project}/library/prints/{print_id}/export` starts the job `library_print_export` (one at a time per library): the engine cuts each slot's picture once at the size it needs, the print program writes the PDF (or tags the print JPEGs, which are packed into a zip with a manifest), and the file is stored under the library's exports folder. A document with a photo that can no longer be printed is refused with 422 `print_stale_slots` and the pages that hold it. `GET .../output` serves the newest export with its progress, warnings and `layout_revision`; `GET .../output/file` sends it, answering 410 `print_output_stale` the moment a photo of the print is erased or no longer allowed (and 410 `print_output_swept` after the sweep). The sweep (`library_print_sweep`, every ten minutes and after each export) removes the files of stale and superseded outputs. The pictures an export cut are forgotten again afterwards.
- **A print document can be laid out again and a slot's photo swapped from a list.** `POST .../prints/{print_id}/relayout` lays the document out again from its source; with `keep_edited` the photos a person locked, their crops (when the place is the same) and the texts they edited stay, and a locked photo that may no longer be printed is dropped. `GET .../prints/{print_id}/candidates` lists the photos that could fill a place, newest first, 50 a page by a keyset cursor, each with how sharp it would print there.

- **A print document can be edited.** `PUT .../prints/{print_id}` takes the revision on screen and swaps a photo (a blurry photo or a screenshot a person chooses is printed), sets a crop (refused with its sentence when its shape is not its place's or when it would cut a face, by the edge, the margin, the trimmed part of the page or a text), locks or resets a slot, changes a text within its length, and in a book changes a page's layout, adds, removes and moves pages inside the print shop's page range. A change made on another screen first answers 409 and changes nothing.

- **A print document can be listed, read and deleted.** `GET .../library/prints` lists the documents newest first with a cover while its photo may still be printed, `GET .../prints/{print_id}` serves the pages with each photo's resolution and its sentence, and `DELETE` removes the document and the files of its exports. A photo that was erased or that the library's rules no longer let be printed (an excluded person, a hidden or trashed photo) is served `stale` with no picture, and the caption, file name and date that came from it are served empty; a blurry photo or a screenshot the person put in is kept.

- **A printed book, calendar, set of prints, collage or contact sheet can be started.** `POST /curation/projects/{project}/library/prints` stores the document and queues `library_print_layout` on the interactive queue; the job picks the photos (a memory's own, or the best of an album, a range or a selection), adds the titles, captions, places, holidays and birthdays, lays the pages out and stores them with their photos as members, so a photo that is erased leaves the document. The start refuses with the reason in words: an unknown profile or size, a kind the profile does not print, no photo that may be printed, too many photos; a layout the profile cannot hold ends the document `failed` with its reason as a warning. The `print_*` error codes moved into the list the answers use (the first list took them into the validation codes by mistake).

- **The print catalogue is served.** `GET /curation/projects/{project}/library/prints/profiles` answers the profiles (each with a `summary` such as "PDF/X-4 for print shops, 3 mm bleed"), page sizes, print sizes, the five kinds with their words and this library's defaults (the office profile; Letter or A4 by its holiday country), and `GET .../prints/templates` the page templates, now with the sides a photo place runs to the trim (`to_trim`) and a caption's place and its other place (`for_slot`, `alt_box`). Every `print_*` refusal code is in the error code list.

- **`GET /library/memories` takes `mark_seen` (default true).** A screen that only fills a chooser sends `mark_seen=false` and the memories it lists keep their "new" mark; the print dialog's memory list does.

- **The wire models of printed books, calendars, prints, collages and contact sheets exist before any route.** `library_prints` holds the create request (one source: a memory, an album, a range of dates or a selection; the kind's options as a discriminated union, so a calendar with book options is refused), the profiles, page sizes, print sizes and page templates a screen needs, the stored document (pages, photo slots with their resolution level and words, texts, shapes, warnings), the edit requests with their revision check, the list cards, the candidates of a slot, the export answers, and the examples of each. The words of the three resolution levels live in one table, `src/domain/print_words.py`. The generated TypeScript now reads a discriminated union as a union.
- **Every registered video is analysed once by the video engine, without babysitting.** The job `library_video_analyse` (queue `media_analyse`, consumer `media-analyse-worker`, no GPU of its own) holds one streamed `Analyse` call to a video engine per video, sends each still the engine keeps to the photo engine (the library's plan: the encoder's vector, faces, text and quality), joins each still's faces to the engine's tracks and stores the frames, vectors, faces, text and ended object tracks of a window in one transaction. A pause, a restart or the end of its 30 minute slice resumes at `analysed_to_s`; the poster is the best still of the first third. A refusal is final and served in words (`video_engine_failed` is new: a video the engine failed three times); an engine that is down is waited for 1, 5 and 15 minutes. Settings: `OP_VIDEO_ANALYSE`, `OP_VIDEO_ENGINE_URLS`.
- **The video analysis reaches the screens in words.** A video's detail serves its analysis (waiting, analysing with the windows done, done, refused with the sentence of the refusal, or off), its tile says why it has no poster yet, and the jobs page shows the analysis backlog with the time left at the last hour's rate. `POST /curation/projects/{project}/library/videos/analyse` analyses the chosen videos again (a frame with a face you confirmed is kept; a video being analysed is left alone; at most 1,000). A one-minute dispatcher queues the next videos in the order of the owner: fresh uploads first, then the backlog by capture time, one library at a time in turn, never more than the engines can hold.
- **The gRPC stubs of the video engine are generated and checked in.** `scripts/codegen/video_engine_stubs.py` writes `src/clients/_video_engine_pb/` from `native/video_engine/proto/video_engine_v1.proto`; `make contracts-check` covers it. Pins: `grpcio` 1.84.0, `protobuf` 6.33.6, `grpcio-tools` 1.81.0, `mypy-protobuf` 5.1.0.

- **The video engine's pipeline (C++ on DeepStream 9.2, `native/video_engine/`).** One long-lived process per GPU analyses many videos at once through recycled source slots (NVDEC decode, per-slot rotation and resume by seek, any decoder other than NVDEC refused before a frame is batched), the object detector, the face path and NVIDIA's tracker, and hands back GPU-encoded stills, window ends and ended tracks through the contract `proto/video_engine_v1.proto`; refusals are closed codes and no decoded frame reaches the host. The detectors' configs are rendered at start from the video model manifest; defective configs are refused by name. `video_engine_batch` runs the engine over a list of files. The image is built locally from NVIDIA's pinned image and never pushed; the server and the compose services follow.
- **The video engine is a service.** `video-engine-0` (compose profile `video`) and `video-engine-1` (`video-second-gpu`, a second card) serve the engine over gRPC: `Analyse` streams each video's stills, window ends and ended tracks, `Status` says whether every engine is built (and which is missing), `Cancel` ends a video, and the standard health service answers. Admission holds fresh slots back from the backlog, runs a `solo` request with no batch-mate and answers `RESOURCE_EXHAUSTED` when more than the slot count wait; on SIGTERM running videos end at their next closed window with the time to resume at. Prometheus series `op_video_engine_*` are published on loopback (`VIDEO_ENGINE_0_METRICS_PORT` 4618, `VIDEO_ENGINE_1_METRICS_PORT` 4619). The image starts as a non-root user, builds its TensorRT engines on first start into the `openprocessor-video-engines` volume under a key of card, TensorRT, batch, precision and models, and is built with `make video-engine-image`, never pulled or pushed. Settings: `OP_VIDEO_ENGINE_SLOTS`, `OP_VIDEO_ENGINE_FRESH_SLOTS`, `OP_VIDEO_DETECTOR_PRECISION`, `VIDEO_ENGINE_0_GPU_ID`, `VIDEO_ENGINE_1_GPU_ID`.

- **A video is a library item.** The folder scan and an upload register each video as one photo of kind `video` (through the one photo writer, with its state, its stream facts and its `video_analysis` ledger row pending), so it is in the timeline, the lists and every route by its `image_id`; the routes of a video (`GET {L}/videos/{image_id}` and its `/file`, `/track`, `/playback`, `/remux` and `/hls`, `GET {L}/tracks/{track_id}/videos`) answer by that id and 404 by the old `video_id`, which is gone from every answer. Tiles carry `media_kind`, `duration_s` and `duration_words`, the photo detail and the neighbours say which items are videos, and a video's thumbnails are cut from its poster, never from the video file. The clip of a Live Photo stays a member of its still in either order of arrival (a clip registered first is removed as an item when its still arrives). A video with no readable size is refused `video_unreadable` and said in the scan's summary. Uploads accept `.mov`, `.mp4`, `.m4v` and `.3gp`; the per-file cap stays `MAX_FILE_SIZE_MB`. The library's encoder switch now moves its video-frame space with the others.

- **The wire fields of the video re-scope exist before the lanes that fill them.** `VideoDetail` gains `objects` (class name, words and spans, at most 50) and `transcript` (state and words); `VideoMoment.why` gains `object`; a `speech` caption track names its `speakers`; `VideoAnalysis.eta_words` says how long is left; the queues answer carries a `video_backlog` (`videos_done`, `videos_total`, `eta_s`, words); the library settings gain the `video_transcript` switch (off); `PhotoDetail.media_kind`, the neighbour `before_kinds`/`after_kinds`, the tile's `analysis_words` and the filter's `media_kind` let the viewer and the Videos list tell videos from photos (the filter refuses until the query serves it). Every field is defaulted, so nothing written before them changes. The albums, places, facets and folders models moved from `library_organise` to `library_browse` (no wire change).
- **A video can be a library item: the tables and checks for it exist.** Revision `0037_library_video` adds `photos.media_kind` and `photo_state.media_kind` (photo or video), the video's frames, object tracks, face tracks, caption tracks with their cues, and its highlight, each with its photo and row security; it adds the `video_frame` vector target, the `video_trim` claim kind, the `media_analyse` queue, the video analyser kinds and the `preview`, `clip`, `analysis` and `subtitle` values of the closed lists. It empties `library_videos` (the next scan registers every video again as a library item) and refuses to run while a claim names a video. The cut-over revision `0037b` drops what a video's own id, trash and claim subject left behind.
- **The wire fields of the video re-scope exist before the lanes that fill them.** `VideoDetail` gains `objects` (class name, words and spans, at most 50) and `transcript` (state and words); `VideoMoment.why` gains `object`; a `speech` caption track names its `speakers`; `VideoAnalysis.eta_words` says how long is left; the queues answer carries a `video_backlog` (`videos_done`, `videos_total`, `eta_s`, words); the library settings gain the `video_transcript` switch (off); `PhotoDetail.media_kind`, the neighbour `before_kinds`/`after_kinds`, the tile's `analysis_words` and the filter's `media_kind` let the viewer and the Videos list tell videos from photos (the filter's `media_kind` term keeps videos only or photos only). Every field is defaulted, so nothing written before them changes. The albums, places, facets and folders models moved from `library_organise` to `library_browse` (no wire change).
- **A video can be a library item: the tables and checks for it exist.** Revision `0037_library_video` adds `photos.media_kind` and `photo_state.media_kind` (photo or video), the video's frames, object tracks, face tracks, caption tracks with their cues, and its highlight, each with its photo and row security; it adds the `video_frame` vector target, the `video_trim` claim kind, the `media_analyse` queue, the video analyser kinds and the `preview`, `clip`, `analysis` and `subtitle` values of the closed lists. It empties `library_videos` (the next scan registers every video again as a library item) and refuses to run while a claim names a video. Nothing is dropped yet: the cut-over revision `0037b` does that.

- **A public video set for the video chapter's tests and bars.** `scripts/datasets/video_set_v.py` fetches, derives and checks one pinned set (`scripts/datasets/manifests/video_set_v.json`: source, licence, author and SHA-256 of every file): the Blender films with their subtitles, Netflix HDR10 masters, 150 or more Wikimedia Commons clips, LibriSpeech speech, phone-like H.264 and HEVC encodes, AV1, rotated, 60 fps, 4K and HDR10 files, burned-in strings, embedded and sidecar captions, Android motion photos with the crafted range cases of Immich's fix, Live Photo pairs and stem collisions, eight crafted bad videos, and judging sheets for frames every 2 seconds with at least 60 moment queries. Only CC0, public-domain, CC BY and CC BY-SA files pass; non-commercial and no-derivatives files are refused. The data folder and the fetch budget are options; nothing of the set is in git or in an image (`ATTRIBUTION.md`).

- **The wire models of the video chapter exist before any route.** `library_video_analysis` holds the analysis state, moments, people spans, caption tracks, trim, highlight and saved-clip models, `library_storage` the storage bars, roots and use; every state word is a closed list with its served sentence (`src/domain/video_words.py`), and a length is served as seconds and as clock words (`1:02`). Photo tiles gain `media_kind`, `duration_s`, `duration_words` and `preview_url`, the video detail gains `analysis`, `poster_url`, `storyboard_url`, `captions`, `trim` and `highlight`, search tiles gain `moment`, a memory shot gains `clip`, and a Live Photo clip's playback plan has its model. Every new field has a default, so nothing written before changes.

- **The video evaluation kit scores every row of the chapter 14 gate.** `scripts/bench/library_eval_video.py` lists every bar with its source row before anything is scored (`--bars`) and scores ingest, poster and storyboard, decode and analysis speed with the zero-copy counter, moment search against the same judged frames ingested as photos, text, people, exclusions at `hide` and `block`, captions, playback modes per browser profile, Live and motion photos, trim and saved copies, storage bars, highlights and memories with clips. Frames, SSIM, luma and loudness come from the ffmpeg CLI filters (`ssim`, `signalstats`, `ebur128` and `ametadata` into a file); Python opens no picture. A timing taken under load is void, the speed floor is refused until confirmed from the baseline run, and a value that cannot be read is `not_measured`, never a pass. The kit reads the video set's own manifest and judged-truth folder through the set script's loader, takes the wire names from the generated models, and reads WebVTT times with their fractions (`webvtt-py` 0.8.0 is pinned for the tests).
- **Reaching share links from outside the home network (chapter 15, exposure).** Cropwright's nginx sends `Referrer-Policy: no-referrer` and `X-Robots-Tag: noindex, nofollow, noarchive` with every share page (`/s`, `/s/...`) and share answer (`<prefix>/s/...`, `<prefix>/shared/...`), hands the API the connection's own address as `X-Forwarded-For` for them (a header a visitor wrote is replaced), takes at most 4k of body on the three small visitor requests and has a `robots.txt`. `GET /curation/server/remote_access` (admin) serves six checks with a state and a sentence each: the API port on loopback, `OP_PUBLIC_URL` set, its scheme, this page over https, the mail account, and links beyond the home network. The installer's consent for a non-loopback bind says that anyone who holds a share link can open it, and its summary names `OP_PUBLIC_URL`. New guide `docs-site/docs/deployment/remote-access.mdx` (Tailscale Serve first, then one outer proxy with automatic certificates); `SECURITY.md` has a section on sharing and remote access. `OP_PUBLIC_URL` and `OP_SMTP_HOST` are listed in `env.template`.
- **A fourth zip choice, "Only the picture" (`strip`).** A zip of a selection can now carry copies with every detail removed: ExifTool deletes every tag and puts back only the colour profile and the orientation, then the copy is read back with every tag listed against a written-out allow-list (the container's own structure, the profile, the orientation) and refused if anything else is left, so a format ExifTool cannot clean is left out of the zip and named in its manifest, never sent as it was. `strip` is allowed under every location policy (it removes more than the others). The front's `location_copy` takes `strip` and an `allow_list` flag; the share zip (chapter 15) uses the flag for its `coarse` and `drop` copies, which remove everything and copy back only the date and time, camera, lens and exposure (and, for `coarse`, the town and above and a position to two decimals). The owner's own `coarse` and `drop` are unchanged.

- **Sharing: the wire models of chapter 15 (no behaviour yet).** `src/schemas/curation/sharing.py` holds every model of shared albums and their grants, public links, partner sharing, shared people, user groups, email preferences, the shared reads (`SharedPhoto` and `SharedPhotoDetail` have no field for text, boxes, favourites, picks, notes or ratings) and the remote-access checks, each with an example, exported in `contracts/openapi/library_models.json`; the error codes `share_not_found`, `share_expired`, `share_password_locked`, `share_public_url_missing`, `share_needs_https`, `share_this_device_only`, `share_slug_taken`, `share_slug_needs_password`, `share_details_refused`, `share_self`, `share_unknown_user`, `share_zip_stale`, `share_zip_too_big`, `share_zip_limit`, `share_picture_busy`, `share_upload_limit` and `share_comment_refused` join `ErrorCode`.
- **The sharing evaluation kit (chapter 15, stage 0).** `scripts/bench/share_eval.py` makes three accounts and a group, the owner's main library with a planted privacy set (a person under a block rule and another under a hide rule, a place rule, an annual date rule, hidden, archived, trashed, unprocessed, a video, plate text, a marker string in file name, title, caption, keywords and a face-region name, and three duplicate probes), two `commons_faces` libraries for shared people, and every kind of share, then runs the gate's rows through the front as every caller kind: `authz`, `enumeration`, `ratelimit`, `password`, `headers`, `exposure`, `privacy`, `erase`, `details`, `roles`, `partner`, `upload`, `comments`, `email` and `people`; `--timing` takes the measurements of the chapter. ExifTool and Mailpit are reached through `docker compose exec`; `docker/test/compose.mailpit.yml` adds Mailpit v1.34.1 to the live harness with no published port. `--check-routes` compares every route and field the kit uses with `contracts/`. Public data only; nothing in the product changes.
- **The server side of a connected phone: devices, backup answers, media and its configuration.** A phone registers and reports with `PUT {L}/phone/devices/{device_id}` (only the key it connected with may write its row), the Phones page lists phones with served words for their state (`GET {L}/phone/devices`, newest first, by cursor, with how long the feed has been held back by an open transaction) and forgetting one (`DELETE`) ends its key, deletes its rows and checkpoints and is audited. `POST {L}/phone/backup/check` answers `present` or `absent` for up to 1,000 content ids in one statement (planning only); `POST {L}/phone/backup/verify` answers `kept` only when the library holds the photo, its SHA-256 equals the phone's and the stored original is there, else `missing`, `different` or `not_stored`. The phone reads `GET {L}/phone/photos/{image_id}/thumbnail`, `preview`, `original` and `members/{motion|edited}` only inside the person's view (the one rule the feed applies, asked on every request: `410 photo_withheld` with no byte for a photo a rule, the trash, the hidden state or the lock keeps from phones); `original` and the members answer one `Range` so a video plays by byte ranges. `GET {L}/phone/config` serves the upload address (from `OP_PUBLIC_URL` and `PHONE_UPLOAD_PORT`, or `OP_PHONE_UPLOAD_PUBLIC_URL`; never the request's `Host`), the limits, the feed kinds and the sentence of every refusal, and `GET {L}/phone/connect` the address and library slug of the connect code. The import kind `phone` brings what the phone knows about a photo (capture time and place, favourite, album names, caption) through the library's own import, which keeps what the person changed on the server. New settings: `OP_PHONE_SYNC_PAGE`, `OP_PHONE_TOMBSTONE_DAYS`, `OP_PHONE_UPLOAD_MAX_BYTES`, `OP_PHONE_UPLOAD_EXPIRE_H`, `OP_PHONE_UPLOAD_PUBLIC_URL`, `OP_PHONE_UPLOAD_ROOT`.
- **The Android app's shell (not shipped yet).** `phone/android` is a Kotlin app with Jetpack Compose and Material 3 (dark only, edge to edge, predictive back): connect to the server by typing its address or scanning the QR code of the Phones page, sign in at the server's own page in a Custom Tab (RFC 8252 with PKCE), keep the device key in the Android Keystore, choose the library, register the phone, and the settings (Wi-Fi only, cellular, picture cache size, free-up days, the two delete switches) with sign out. The tabs Photos, Albums and Backup are empty screens a later lane fills. Stub mode (debug builds only) shows every screen in every state without a server. Tested by 62 JVM tests (five through the real core's stub server), 120 rendered screenshots at 360, 411 and 600 dp and at 200 percent text, and Compose UI tests written for the Mac's emulator.

- **The phone core builds for Android (not shipped yet).** `phone/android/scripts/build_core.sh` builds the core as a shared library for `arm64-v8a` and `x86_64` with `cargo-ndk` (API 30, NDK 28.2: 16 KB page aligned), generates the Kotlin bindings with UniFFI's library mode and, with `--host`, a Linux build for the JVM unit tests; `phone/android/core/` is the Gradle library module that loads it through JNA and installs Android's own certificate verifier (`PlatformVerifier.install(context)` from `Application.onCreate`). In the Kotlin bindings the record `Library` is `ServerLibrary` and an error's `message` field is `detail` (the Swift names are unchanged).

- **The phone core reads `photo.v2` (not shipped yet).** A photo row carries `hdr_kind` (`none`, `gain_map`, `pq`, `hlg`, or null before the server has read the file); the core reads the `photo.v2` and `photo.delete.v2` lines and no longer reads `photo.v1`. A store of `photo.v1` rows is emptied once and filled by the next sync (what the shell exported and the upload queue stay). The contract test now lists the lines of the feed the phone does not read (`photo.v1`, the shared-album lines), each with its reason, and fails for a line that is neither read nor listed. The stub's last line names the kinds asked for.

- **The phone core queues the readings the phone made of its photos and fetches title drafts (not shipped yet).** The new `Hints` object checks what the server would refuse (a payload of the wrong shape for its kind, a number outside the kind's range, a box outside the picture, more than 200 lines or 30 labels, a payload above 32 KB), queues the readings in the store, sends them 200 at a time, oldest first and each once, keeps all of them on a 503, an offline phone or a sign-in problem, and gives up only on a batch the server calls wrong (400, 413, 422). The new `Titles` object reads the memories that want a draft (words, never a picture or a face) and sends drafts of one line of at most 80 characters, 50 at a time; a server with drafts off answers with its own words.

- **The phone core reads `photo.v2` (not shipped yet).** A photo row carries `hdr_kind` (`none`, `gain_map`, `pq`, `hlg`, or null before the server has read the file); the core reads the `photo.v2` and `photo.delete.v2` lines and no longer reads `photo.v1`. A store of `photo.v1` rows is emptied once and filled by the next sync (what the shell exported and the upload queue stay). The contract test now lists the lines of the feed the phone does not read (`photo.v1`, the shared-album lines), each with its reason, and fails for a line that is neither read nor listed. The stub's last line names the kinds asked for.

- **The phone app's second part has its wire models before any route.** `PhotoRow` gains `hdr_kind` (`none`, `gain_map`, `pq`, `hlg`, or null before the read), and the feed's line union gains `photo.v2` and its delete line (beside the `photo.v1` ones until the feed is switched), the shared-album lines (`shared_album.v1`, `shared_album_member.v1`, their delete lines) and the snapshot `shared_album.set.v1`. A phone's hints are typed in `phone_hints.py` (text lines with boxes, labels, a named score; a batch holds at most 200, a payload at most 32 KB) and served in the photo's detail as `phone_hints` after the server's own values, with `hdr_kind` and its served word `hdr_label`; title facts, requests and drafts (one line, at most 80 characters) are in `phone_titles.py` and the memory's detail gains `title_draft`; the shared rows are in `phone_shared.py`. The bases of the library wire models moved to `wire_base.py` so the photo's detail can nest the hint models.

- **The iPhone app's shell (not shipped yet).** `phone/ios/` holds the Cropwright app as an XcodeGen project (iPhone only, iOS 18 and later, dark appearance, Swift 6): the four tabs (Photos, Albums, Backup, Settings), the connect flow (a typed or scanned server address, the server's sign-in page in the system browser with a PKCE proof, the device key in the keychain, the choice of library and the device's registration), the settings screen (Wi-Fi only, cellular, iCloud originals, picture-cache size, free-up age, the two delete-sync switches, sign out), a stub mode that shows every screen in every state without a server (`-stub full|empty|refusing|offline`), unit and UI tests, `scripts/test.sh` and `scripts/screens.sh` (run on the Mac build host), a privacy manifest and the SwiftLint and swift-format configuration.
- **The phone app's wire models exist before any route.** `src/schemas/curation/phone.py` holds the change feed (`SyncStreamRequest`, the tagged line union `SyncLine` on `type`: photo, album and album member rows and deletes, reset, complete; the ack text `<kind>:<xid>:<key1>:<key2>`), the phone configuration and connect answers, the device connect (`DeviceConnectRequest`, `DeviceTokenRequest`), the devices and their page, and the backup check and verify. `contracts/json/phone_lines.json` holds the line union's schema, which no route's response records. The served words of a phone's state and of every refusal are in `src/domain/phone_words.py`. The error codes of the phone routes (`device_not_found`, `sync_type_unknown`, `photo_withheld`, `digest_mismatch`, `upload_role_invalid`, `upload_original_unknown`, `library_not_writable`, `credential_refused`, `device_code_invalid`, `quota_exceeded`) join `ErrorCode`, and an import batch may now name the source `phone`.
- **The phone app's core, part one (not shipped yet).** The Rust crate `op_phone_core` holds what the iPhone and Android apps share and what needs no network: the content key (the same `image_id` the server derives from a file, through the one imohash port, with the file's SHA-256 read once), the wire types of the sync feed and the backup calls (checked against the generated contract once the server models exist), the app's SQLite store (WAL, versioned by `user_version`), the feed decoder (one transaction per page, forward-only checkpoints, a reset, deletes that name the cached files to drop) and the upload planner (originals before members, oldest first, a capped retry back-off, nothing planned for a photo the server already holds or the person erased there, and a photo the server holds with other bytes uploaded again).
- **A scripted phone to test the phone app's server side.** `scripts/bench/phone_eval.py` plays a phone against a live install: it reads the sync feed into its own SQLite store (acks after each stored page), uploads files over tus 1.0 (`tuspy`) and over the resumable-upload draft's interop versions 3 to 6, cuts streams and uploads at random points, makes its own device key through the browser flow with a PKCE verifier, and compares what it holds with the library's own lists. Its rows are `feed`, `exclusion`, `upload`, `trigger_cost`, `compare`, `restore` and `connect`; every bar is registered before anything is scored (`--bars`), and a row that needs something the run lacks says so (exit 8). It reads public photos only. `tuspy` and `tinydb` join `requirements-test.txt`.
- **The phone core's wire types now match the server's generated contract, and a lost copy is uploaded again.** The core's request, answer and feed-line types carry the names and shapes of `src/schemas/curation/phone.py` (checked field by field against `contracts/openapi/library_models.json` and `contracts/json/phone_lines.json` in a test that is no longer skipped), and it gains the configuration, connect, device and device-report types. When verify answers `missing` (the server lost its copy) the resource is queued for upload again, like `different`; `not_stored` (the server declined the file) keeps the resource's state and records the reason.
- **The phone core talks to the server (not shipped yet).** `op_phone_core` gains the HTTP client (rustls, timeouts of 10 s to connect, 30 s a call and 60 s of silence, a capped back-off retry only on a 503 or a lost connection and only where a repeat is harmless, the credential held in memory and never stored, every wait cancellable), the sync engine (a page is stored, then acknowledged; a stream cut inside a line resumes from the last ack; a reset empties the store and the picture cache once per run), the backup loop (hash, check, verify and describe in the served batch sizes, the device report with counts from the store, a tus 1.0 upload that continues from the offset the server holds, written once by the `tus-uploader` crate), the capped least-recently-used picture cache (a withdrawn photo's files are removed at once) and a stub transport that answers every route with the example of its model in the generated contract, in four scenarios for the screens' states. The new crate `op_phone_ffi` exposes all of it to Swift and Kotlin through UniFFI 0.33 (async calls, one cancel token per call, one error type with the served sentence), and `phone/ios/scripts/build_core.sh` builds the iOS libraries, the Swift bindings and `OPPhoneCore.xcframework` on the Mac build host.

- **A phone can follow the library's changes (not shipped yet).** `POST {L}/phone/sync/stream` answers JSON lines (`application/jsonl`): what changed since the device's last ack, each kind in the order asked, then `sync.complete.v1` whose acks move every checkpoint to the stream's horizon (the oldest running transaction, read once, so no change of a transaction still running is passed). A photo, album or album member the phone may not see (trashed, hidden, kept out by a hide rule, gone) is a delete line, decided at every read by `phone_view_keys`, the same view rule as the timeline. `POST {L}/phone/sync/ack` moves a checkpoint only forward; `DELETE` drops it. A stream answers `sync.reset.v1` alone when the app asks, when a checkpoint is ahead of a restored database or below the library's pruned floor, and the next stream starts over. After every exclusion-rule change, and when a near-duplicate run changes the stacks, the job `phone_marks_rule` tells the phones of the photos that changed side; the daily `op.periodic.phone_sync_prune` drops tombstones no phone seen within `OP_PHONE_TOMBSTONE_DAYS` (60) needs, and `op.periodic.phone_marks_reconcile` re-marks what a hide rule covers. `OP_PHONE_SYNC_PAGE` (1,000) sets the page. A restore resets every phone once (`src/services/phone/restore.py`).

- **The front can take a finished phone upload into landing.** `POST /internal/photo-path/v1/adopt_upload` (internal listener only) takes `{project_key, path, expect_sha256}`: the path must be a plain file under `OP_PHONE_UPLOAD_ROOT` (default `/data/store/phone-uploads`; a `..`, a symbolic link on the way, another folder or a directory is refused before the file is opened), the file is moved into the landing folder by one rename (a rename across file systems is refused as `cross_device`, never a copy), read once for its SHA-256 and `imohash`, and removed again with a 409 `digest_mismatch` when the SHA-256 is not the one the phone declared. The answer is `{landing_key, sha256, imohash, size}`, so the rest is the existing ingest. `PhotoPathClient.adopt_upload` is the Python side.

- **The phone core makes the three calls that come before a library is chosen (not shipped yet).** A new `Directory` object of `op_phone_ffi` (built from the server's address alone, no store) answers `auth_status` (`GET /curation/auth/status`: whether the server is set up, the sign-in methods and the served reason of one that is not offered), `list_libraries` (`GET /curation/projects?selectable=true&limit=200`, every page, only owned, writable, openable projects of kind `library`) and `forget_device` (`DELETE .../phone/devices/{device_id}`), so the iOS shell no longer calls them with its own HTTP code. The stub server answers each in its four scenarios. A server address that is not an `http` or `https` URL is refused when the transport is made.

- **Fireworks is measured for both image models.** The shipped set gives Fireworks the cut fitted on public Commons event groups, 0.1740 on PE and 0.2045 on MobileCLIP2-S2 (held out, 28 of 28 matched events right); the single-photo listing under Fireworks now uses the same number, which was not measured. The `event_meanings` row of the understand kit replays it on the product's own events.

- **Search in Spanish, French, German, Portuguese and Chinese.** The library settings gain `search_languages` (default all five), `search_language_options` (read only) and `search_translation` (`off`, `local`, `hosted_text_only`; default `local`). A sentence is read in its own language (a words file per language under `examples/understand/`: little words, months, seasons, "last", "yesterday", "N weeks ago"; Chinese reads each ideograph as a word and joins them, so 安娜 matches a name), the shipped meanings have labels in the five languages (`examples/meanings/labels.json`, read at match time so existing libraries have them), and the words a search leaves after its chips are translated to English by the active vision model, asked text only, in a bounded call (2 seconds, one attempt, at most 8 at once per process) inside the search request; a name, place or date the search recognised is not sent, other words are sent as typed, and `query_echo` says when the words were not translated and why. English search is unchanged and no photo is embedded again. **The shared API image grows by Lingua (`lingua-language-detector==2.2.0`, about 290 MB installed, every Python service): the first candidate for the image-slimming chapter (py3langid 0.4.0 under the same tests).** The `languages` row and the translator's privacy check join the understand gate kit.

- **"What is this?" on a photo, answered by the model on your own computer and never stored.** `POST /curation/projects/{project}/library/photos/{image_id}/lookup` sends the preview and one fixed question to the active vision model and `GET .../lookup/{job_id}` reads its answer (at most 400 characters) with the model's name and a caveat that the answer is often wrong and not saved. The picture goes only to a model that runs on this host (a service of this stack, the Docker host or loopback); a model on another machine or a hosted one gets nothing, the route answers 409 and `lookup_available` in the library settings is false. No model is recommended: none of the catalogue models reached the evaluation's bar (`docs/research/lookup_eval.md`). The answer lives in the job's result and the reaper clears it after an hour. The interactive worker gains the `host.docker.internal` line so a model on the Docker host is reachable.

- **A typed sentence becomes chips and words, by rules.** `GET /curation/projects/{project}/library/search/understand` splits "pizza in Italy 2019" or "Anna at the beach last summer" into chips a person can see and remove (people, places, dates, cameras, albums, keywords, objects, meanings, and one advanced rule for "or", "not" and "without") and the words left for the meaning search, with the merged filter; removing a chip puts its words back, and the photos are the ordinary search over that filter. No model is called. `dateparser` 1.5.1 is a new dependency of the API image for the date phrases the own rules do not cover.

- **A photo's place can name a landmark, from a data set you choose to download.** Once the Overture Maps places of interest are loaded (`POST /library/points/install`, a job with served progress; about 730 MB loaded; `GET /library/points` serves the offer, the state and the licence and credit words), a photo taken within 100 metres of a park, museum, station or similar landmark gets "Near <name>" in its place line (`PlaceWire.point`), the places list has a `point` level and the `place` filter takes `point:<id>`. Only the location policy `store` keeps it; `store_coarse` and `drop` never do. The data is CDLA Permissive 2.0, Apache 2.0 and CC0 (credited in `ATTRIBUTION.md`) and is not part of any image. House numbers are not part of it.

- **The library runs on the install's encoder, PE-Core or MobileCLIP2-S2, and the installer takes `--encoder pe|mobileclip|both`.** A person with a small GPU can install the library alone (`--tiers core,cropwright,render --encoder mobileclip`) and search, things, memories and stacks work on MobileCLIP2-S2; the project tiers can be turned on later. `--encoder mobileclip` is the acceptance of Apple's research licence (`apple-amlr`): it is never chosen silently, an unattended run on a card where PE does not fit stops with exit 9 and the licence words, and an interactive run asks you to type `accept`. `--encoder both` builds both engine sets so a later switch is a re-embed with no install; `--serve pe|mobileclip` chooses which one serves (without it PE serves unless `OP_CORE_ENCODER=mobileclip` is set); `--serve` with a single encoder must name it, else exit 2. The plan prints an `ENC` line and a `MEM` line per installed encoder, and PE-Core is installed only with the `curation` tier or as the library encoder. `./openprocessor models install` builds the installed encoder's groups. MobileCLIP2-S2 version 2 has its own measured search floors and meaning numbers (`sunset`, `forest` and `water` use the phrase floor until measured as the product applies them).

- **The wire models of the memories and calendar chapter exist before any route.** `library_today` holds the today card, calendar albums, notes, birth dates, the view beacon and the ranking that learns; events gain `note`, `note_suggestion` and `revision`, memories gain a `draft` or `ready` stage, `note`, `facts` and `kinds`, the settings gain a `time_zone`, calendar sources gain two switches and a trust offer, a person gains a birth date and an age, and the `memories_profile` body gains `lifecycle`, `rediscover` and the year-in-review window. Every new field has a default, so a profile or an answer written before still loads.

- **The memories follow the person's day and a saved memory stays as saved.** The library has a `time_zone` setting; "today" in the memories, the featured photos, "this day in earlier years" and the smart-album rules `on_this_day` and `taken_within_days` is the library's own date, and the three nightly jobs (the things build, the exclusion check, the memories build) start at 01:30, 02:00 and 03:00 local time, in that order in every zone. A trip, event or calendar memory whose last photo was taken less than a week ago is a `draft` (listed with `stage=draft`) until its quiet days pass or the person presses "Finish now" (`POST /library/memories/{memory_id}/ready`); an old trip imported today is ready at once. The nightly build no longer rebuilds a memory the person saved: it counts the new photos that could join it (`n_new_photos`) and `POST /library/memories/{memory_id}/refresh` rebuilds it once, keeping the person's edits; a dismissed memory is not rebuilt.

- **The library can learn which memories to show first from the ones you save and dismiss.** After about fifty choices a nightly fit (a regularised logistic regression on the terms the build stored) proposes weights for six terms of the memory score, kept between half and twice the standard value and checked on your newest 20 percent of choices; it is offered only when it orders them better by at least 0.03 AUC. It is off until you turn it on (`PATCH /library/memories_ranking`), `reset` gives the standard weights back at once, and it only changes which memories are shown first, never what is excluded. `GET /library/memories_ranking` shows the state, both AUCs, the weights in force and a sentence per kind ("You saved 12 of 14 trip memories"); `POST /library/memories_ranking/fit` starts a fit; a fit also starts after the nightly pick when you made ten more choices. The memory answer serves the stored terms of its score (`score_terms`, numbers only).

- **A release build now checks the size of every image.** `scripts/release/image_footprint.py` measures each image's exact per-layer sizes (from `docker save`), the bytes an install downloads with shared layers counted once (`--profile full`, `--profile library-only`) and, with `--registry`, the pulled (compressed) sizes. `scripts/release/image_budgets.tsv` holds one bar per image, and `build_and_publish.sh` fails a build of all images when one has grown past its bar.

- **A release build proves the Triton binaries find their libraries, and the gate refuses an FFmpeg that links libfdk-aac.** `scripts/release/smoke_image_binaries.sh triton-libs` runs `ldd` on `tritonserver`, `libtritonserver.so` and the TensorRT backend in the built image and fails on any "not found"; `build_and_publish.sh` runs it before anything is pushed. `tests/docker/test_render_image_licence.py` now reads `ffmpeg -buildconf` of the media image (`OP_MEDIA_IMAGE`) as well as the render image and fails on `libfdk-aac` (FFmpeg's documentation: its licence "is incompatible with the GPL"), which the existing nonfree check could not see.
- **The PDF writer for printed books, calendars and prints exists as a Rust program before any screen uses it.** The `op_print` crate turns a print render document and a folder of crop JPEGs into one PDF: pages in millimetres with trim and bleed boxes, each crop embedded as the file's own JPEG stream (never decoded or re-encoded, so the pixels in the PDF are the pixels of the crop), the Noto Sans and Noto Serif fonts embedded as subsets, and text wrapped by its shaped width, set smaller down to the layout's minimum size, then cut with an ellipsis; a character the font cannot draw is named in the report instead of being printed as an empty box. For the PDF/X-4 profiles it adds the output intent (Coated FOGRA39 with its profile embedded), the XMP packet and the Info keys, and it never uses transparency. A document with a picture that is more than half a percent off its box, a file name that leaves the input folder, or more than 1 GiB of pictures is refused with one JSON error and no file is written. The file is "identified and checked by rule", never called certified. The command line, the JPEG tagging and the image come with the next lanes of the chapter.

- **The API image carries `op-print`.** A Rust build stage (`op-print-build`, the pinned Rust image of the server's, the same cargo cache mounts) builds the program, and the `api` stage copies it to `/usr/local/bin/op-print` with the Noto fonts and the ICC profiles under `/usr/local/share/op-print/`, all owned by root and read-only to the app user. The library worker runs that image, so the export job can run the program there.

- **The export job has one client for the print program.** `src/clients/print_engine.py` runs `op-print pdf` and `op-print tag-jpeg` as a hardened child (a timeout, a cancel, a scrubbed environment, a bounded stderr tail) and returns the parsed report, or raises `PrintEngineError(code, page, item, file)` whose `sentence` is a served sentence of `src/domain/print_words.py`. The child runner moved out of the ffmpeg module into `src/clients/hardened_child.py` and ffmpeg calls it; it can also collect a bounded stdout.

- **`op-print` is a command.** `op-print pdf --document --input --fonts --profiles --output` writes the PDF and `op-print tag-jpeg --list --input --profiles --output` tags print JPEGs; each prints one JSON report line on stdout and exits 0, or prints one JSON error (`{"error": {"code", "message", page, item, file}}`) and exits 1, or 2 for a command line it cannot read (`bad_arguments`). It reads no environment variable, opens no network connection, refuses a document over 64 MiB unread, and writes its output atomically.

- **A print JPEG can be tagged with the sRGB profile and a 300 ppi density without touching a pixel.** `op-print tag-jpeg` (`native/op_print/src/jpeg_tag.rs`) copies each listed crop file with the compact sRGB profile in its `APP2` segments and the JFIF density set to 300 dots per inch (a file without a JFIF segment gets one); the scan data after the `SOS` marker is written back byte for byte, a test compares it with the input's. It refuses a file that is not a JPEG, a name with a folder or `..` in it, a link that leaves the input folder, a repeated name, more than 4,000 files or 1 GiB of files, and writes nothing until every file is known to exist. The profile, `sRGB-v2-magic.icc` (CC0 1.0, the one krilla embeds for an untagged crop), is vendored beside the output profile.

- **A re-exported print PDF keeps its document id.** The render document takes an optional `document_id` (a hyphenated UUID, the print document's public id): `op-print pdf` writes it as the PDF's `xmpMM:DocumentID`, so a re-export after an edit has the same document id and a new instance id. Without it the id is derived from the document as before; a value that is not a UUID is refused as `bad_document`.

### Changed

- **Receipts, documents and whiteboards are listed at limits refitted on a library's own stored vectors (MobileCLIP2-S2).** Receipts move from the phrase floor 0.2447 to 0.3144 (held out 9 of 9 listed right, 29 receipts), documents from 0.29 to 0.2888 (23 of 23, 72 documents) and whiteboards from 0.33 to 0.2991 (19 of 21, 31 whiteboards); each is the lowest cosine reaching precision 0.90 on the tuning half. The keep-out limits and the screenshot limit are unchanged. A library that never edited its copy of the set picks the new numbers up on its next build.
- The evaluator image is now the ML image: `openprocessor-ml`, override variable `OP_ML_IMAGE` (the old
  `OP_EVALUATOR_IMAGE` is gone), image key `ml`, build target `ml`. It also runs the probe worker. The
  bake-off worker's command and health check moved from the image into `curation-evaluator`; the dev
  overlay builds both ML services from target `ml`. The installer template, release script usage, release
  checklist, `images.lock` (no evaluator row, no unused OpenSearch rows) and the configuration page follow.
  The docs-screenshot seeder runs its results step in the ML container (`--ml-container`).
- The image scan in CI covers every built image: `ml`, `media` and `server` join the matrix and the
  path filter, and the `server` and `frame_engine` builds get their `contracts_json` context.
- **A person reaches only the projects they own.** Every project route answers 404 `project_not_found` to a person who is not a member, with the same body as a project that does not exist: an administrator is not a member of other people's projects either, and a project being built or deleted answers 404, not 409, to anyone but its owner. `GET /projects` lists the acting person's projects and its `total` counts the same set. A new project, the built-in library at first start and the default project each get their owner in the same transaction (the install owner when the system makes it), so only the install owner reaches the built-in `core` library and another person's `/search`, `/query` and `/ingest` answer 404. Changing, archiving, deleting a project, cloning settings from one and creating a clone of one need ownership. A key limited to one library reaches that library only. Acts that cross projects stay inside one person's projects: erasing a photo walks the copies the person owns only, a calendar revoke checks other accounts of the same Google person in the person's own projects only, and a model is shared with the person's own projects only (`409 model_share_other_owner` otherwise; the in-use answer of an unshare names none of another person's).

- **The event streams show a person their own projects and end when the sign-in ends.** The global stream (`GET /curation/events`) carries a project's or combine's events to the person who owns the project only (the event is stamped with its owner when published; the stamp is never sent) and the deployment-wide `vlm.*` events to everyone. All three streams (the project and global streams and the dashboard's pipeline stream) ask at most every 30 seconds whether the session or key still stands and the person is still active, and end when it does not. `GET /curation/jobs/{job_id}` answers 404 for a project create or delete another person started.

- **An admin chooses which server folders each person may ingest from.** `GET /curation/admin/source_roots` lists the folders the install offers (`source_root` and each `OP_SOURCE_PATH_ALIASES` name) with how many people may use each, and `PUT /curation/admin/users/{user_id}/source_roots` (step-up) sets a person's list and writes the `source_roots_changed` audit row. An administrator reads every folder; another person reads their own upload folder and the folders granted to them in the ingest configuration, the folder ingest and the image server.
- **One careful way to call the backup engine (restic).** `src/clients/restic.py` is the only code that starts restic: fixed argument lists with no shell, the password and storage keys read from files at call time and never in an argument or a message, a timeout on every call (restic gets a polite stop first so it releases its lock), a bound on every output line, and one error for each of restic's documented exit codes (missing repository, locked, wrong password, damaged). A backup that could not read some files still returns its snapshot with the list of what it skipped, so a backup run can tell "everything except a photo erased during the run" from a real failure. It also lists snapshots and files, dumps and restores (never overwriting unless asked), runs the rotating data check, applies a retention policy and reads repository statistics. Nothing calls it yet. The API image now carries the official restic 0.20.0 binary, fetched with a checksum that fails the build if a single byte differs.

- **The backup chapter has its tables and its queue.** Migration `0034_library_backup` adds `backup_targets` (where a library is copied to, its schedule, how long copies are kept and what they include; a repository address that carries a user name or password is refused by the database) and `backup_runs` (what each backup, check, clean-up and restore did, with the restore points a person can pick), both for the whole install rather than one library. The `backup` queue exists, can be held like the other queues, and has a liveness entry; the import ledger accepts `apple_photos` as a source and `/library/imports/apple_photos/batch` names it.

- **The stack has a backup worker and a scratch database for checking backups.** `backup-worker` is the only consumer of the `backup` queue and does one job at a time; it can reach the backup folder (`OP_BACKUP_DIR`, default `./library-backup`, point it at another disk), the originals, the models and the database directly, and it alone holds the database owner and superuser passwords. `backup-verify-db` is a second PostgreSQL of the same image and settings on its own volume, with no published port, that a check restores a backup into; without `secrets/backup/verify_db_password` it says so and stops. The front reads the restore's maintenance folder from a read-only part of the state volume.

### Changed

- **`db backup` and `db restore` are `backup now` and `backup restore`.** Every option moved: the folder is the default place at `OP_BACKUP_DIR` (renamed from `OP_DB_BACKUP_DIR`, default `./library-backup`), keep-N is each place's retention (`OP_DB_BACKUP_KEEP` is refused at startup), `--yes` stays, the confirmation question stays, and a failed restore still brings the stack back up. The installer's folder `db-backups` is `library-backup`. The docs say what is and is not copied and give the 3-2-1 advice for the photo folders.
- **Fewer ordinary photos are kept out of memories on PE, and a utility photo is still kept out.** The one keep-out limit for all five utility meanings (0.1374), fitted before the screenshot phrases changed, kept 2.8 % of ordinary photos out held out and let a life library fall under the album bar (0.939 of 0.95). PE now has a limit per meaning (screenshots 0.1205, slides 0.13, receipts 0.165; documents and whiteboards none, their own listing number holds them) and the band holds a photo only when its text lines cover at least 1 % of the frame (`keep_out_text_min`). Held out, 186 of 189 utility photos are still kept out (0.984) at a cost of 1.15 % of the ordinary photos, and the life library's album recall is 0.959. A photo whose text was never read keeps today's single limit: ingest now writes a `text_reader` ledger row when the text branch ran (also with no line), a text purge drops it, and libraries ingested before keep the old band for photos with no text line until they are processed again. A copy of the shipped set that nobody edited is saved again with the new numbers. MobileCLIP keeps its limits: no limit or gate fitted held 0.98 recall at a lower cost, so its 4 to 7 % of ordinary photos kept out stays a known finding until the classifier of chapter 10.
- **A photo added by a direct ingest route reaches the albums and memories within about ten minutes.** The things build started when a photo run ended and at night, so a photo stored by `POST /ingest/image`, `/ingest/batch` or `/ingest/objects` (no photo run) stayed out of calendar albums, memories, Today and featured until the next night. A beat tick every ten minutes (`op.periodic.library_meanings_incremental`) now starts one build per library and slot when meanings are on and one of the library's 2,000 newest photos with a vector waits on the ledger (two bounded indexed reads, a redelivered tick starts one build, a running build answers busy). A photo with no vector never starts a build; the run-end start and the nightly build stay as they were.

- **A photo that arrives by day reaches the albums and memories the same day.** The things build now also starts when a library's photo run ends and photos wait for it, not only at 01:30 and by the route; until it closes a photo, the photo stays out of calendar albums, memories, Today and featured, as before. One build runs at a time, and a running build reads its work list again so photos that arrived during it are taken by it, a library with things off or a workspace project starts none, and a start that fails is logged and left to the nightly build.

- **The text re-read job is pausable and runs in slices.** `region_text_reread` yields the library worker after ten minutes and resumes from its checkpoint into the same run, so a long re-read no longer holds the single library worker.
- **The VLM health answers carry one sentence (`vlm.summary`) and the VLM row of Settings no longer says "for this project" on an all-projects page.** `GET /health` (global and per project) says "The VLM for this project does not answer: ..." or "No VLM is turned on for this project" as one sentence, so a screen no longer joins "not reachable" and "no endpoint is configured" into a contradiction; the Settings axis description says each project uses the endpoint activated for it.
- **The things a person labels are "objects" in the readiness, preflight, promotion, workflow and settings sentences.** The served sentences said "crops" ("3 classes have fewer than 20 checked crops"), the Classes column said "Items" and the dashboard said "Objects"; they now all say objects, and "crop" stays only where a screen shows a cut-out picture.
- **Served words are spelt "labelled", as the rest of the product is.** The served sentences, labels and help that said "labeled", "unlabeled" or "labeling" (the export readiness and preflight messages, "Labelled by the VLM", the "Needs labelling" cohort, the models role line, the pack and open-vocabulary help, the auto-label job messages) now use British spelling, and `tests/test_served_words_spelling.py` keeps the files that write them that way.
- **The open-vocabulary and region-profile field help and the models descriptions no longer name internals.** "What SAM 3 looks for" and "Registry class the hits are stored as" now say "The words the segmenter looks for in the whole photo" and "The class the hits are saved as", and the encoder model cards say what the encoder is for ("Turns each cut-out object into 1,024 numbers, so similar objects can be found and grouped") instead of "1024-d unit-norm embeddings".
- **Models, encoders, endpoints and packs are named in words, not ids.** The local-model catalog gets a `display_name` column (`Qwen3-VL 8B (FP8)` instead of `Qwen3 vl 8b fp8`) and keeps its licence as written (`Apache-2.0`, no longer lower-cased); an endpoint row serves `model_label`, an active config ref serves `display_name` (the built-in endpoint is "Built-in VLM", not `env`), the prompt-pack field editor names the jobs a field serves ("Auto-labelling", not `auto_label_vlm_stage`), embedding spaces serve `dim_label` ("1,024 numbers") and `ready_at_note` (a ready space with no recorded day no longer reads "Not yet"), the encoder availability reasons name the encoder instead of the engine id, and a VLM card that was never tested reads "Not yet tested" instead of "Unknown".
- **Quality, Classes and the ingest-policy preview name a class by its words.** The readiness checklist rows, its coverage table and the policy cost preview serve a `display_name` beside the class id (`Dining table`, not `dining_table`), the sentences of the readiness checks and of Train's preflight say the same words, and a class name a person typed with capitals (`Ford F-150`) is shown as typed instead of being lower-cased.
- **System status serves every row with one word per state.** `GET /system/status` now returns the API and the labelling model beside the readiness probes, so the page no longer writes those two rows itself: a healthy service reads "OK" on every row (the API and the labelling model used to read "Online"), a labelling model that is not set up is level `off` ("Not set up", not a fault), and the disk sentence no longer starts with the word of its own badge ("15.7% of the data volume is free").
- **The render image is a target of the root `Dockerfile` over the machine-learning layer, with the one ffmpeg.** `docker/library-render/Dockerfile` is gone: the `render` target builds on `ml-base` (torch 2.15, shared with the `ml` and `export` images), adds only Beat This! 1.1.0 and torchaudio 2.11.1 under that layer's freeze, and takes the media image's pinned jellyfin-ffmpeg 8.1.3-2 instead of the distribution's ffmpeg, so the API requirements and a CPU torch are no longer installed a second time. The GPL-3.0 text is shipped at `/usr/share/doc/media/`; the checkpoint is still checked against its hash. The image name, queue and compose service are unchanged.

- **Triton 26.10 to 26.11, TensorRT 11.4 to 11.5, CUDA 13.4 to 13.5.** The Triton image, the SDK image and the hardened Triton image move to `nvcr.io/nvidia/tritonserver:26.11-py3` (server 2.75, CUDA 13.5.0, TensorRT 11.5, Python 3.12; [release notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html)), and `tensorrt-cu13` moves to 11.5.0.63, the build NVIDIA's apt repository and PyPI carry for it (the image's own list names 11.5.0.61; `Dockerfile.triton` installs the pinned build and asserts it). CUDA 13.5 belongs to driver branch R620; CUDA 13.x still runs on drivers >= 580 ([CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)). The `-dev` packages `Dockerfile.triton` removes are now the `13-5` ones. Every TensorRT engine is rebuilt on the next `./openprocessor models install` (the stamp records the TensorRT build and the Triton image digest). The vendored Triton protobuf files are identical at r26.11, so only their provenance line moves. ModelOpt 0.48.0 still caps `onnx` at 1.21 and `onnxruntime-gpu` below 1.31, so those pins stay.
- **Python dependencies moved to their latest releases.** The backend pins now sit at FastAPI 0.165.0, Pydantic 2.14.4, cachetools 8.0.3, Ultralytics 8.4.220 (the trainer image builds from the commit of that tag), umap-learn 0.6.0, transformers 5.24.1, OpenCV 5.1.0.95, SQLAlchemy 2.1.9, psycopg 3.3.9, boto3 1.44.13, tritonclient 2.75.0 and the rest of the manifests, with ruff 0.17.6 as the linter. The CPU UMAP reducers now ask for umap-learn's 0.5 layout pipeline explicitly (`compatibility_layout=True`), because 0.6 warns that its default will change to one that draws different maps. These stay put on purpose: onnx 1.21 and onnxruntime 1.30 (nvidia-modelopt 0.48 needs `onnx~=1.21.0` and `onnxruntime-gpu<1.31`), TensorRT 11.4.0.106 (it must equal the Triton image's TensorRT, and a new one means rebuilding every engine), caldav 3.7.0a0 (the stable 3.7.0 requires niquests, which replaces urllib3), packaging 26.2 (nvidia-dali needs `<=26.2`), the segmenter's numpy 1.26 and OpenCV 4.11 (SAM 3 needs numpy below 2), and torchvision 0.29.1 (the PyTorch CPU and CUDA indexes that the test venv and the trainer install from carry 0.29.1 only, and torch 2.15.0 is the newest torch).
- **The probe job runs on its own queue.** The `probe` job kind moves from the general `jobs` queue to a new queue `gpu_probe` (compose profile `curation`), so the one job that runs a PyTorch model no longer shares a worker with the rest. A new worker `curation-probe-worker` (compose profile `curation`, the ML image, one GPU, command `celery -A src.tasks.app worker -Q gpu_probe`) consumes it, and `jobs-worker` no longer reserves a GPU because no other job of the `jobs` queue uses a card. A probe queued while the `curation` profile is down waits and is failed by the reaper after its maximum queue wait, as for every profile queue. Nothing about the probe changes for a person: same route, same limits, same predictions. Database revision `0033_probe_queue` widens the queue check of `queue_controls` to accept the new queue; `contracts/json/job_kinds.json` records the kind's new queue.
- **The API process no longer imports PyTorch for its health answers.** `GET /` reports `backend.gpu_available` from NVML (true when the container sees at least one card, false when it has no NVIDIA runtime), and `/ready` and `/health` no longer carry `resources.process_cuda_allocated_mb` and `resources.process_cuda_reserved_mb`: the API holds no CUDA context, and the GPU's own memory is read from Triton or DCGM.

- **The trainer image is a target of the root `Dockerfile` and builds on the shared machine-learning layer.** `docker/trainer/Dockerfile` is gone: the `trainer` target starts from `ml-base` (the layer the `ml` and `export` images share) and adds only albumentations, MLflow and onnxslim (`docker/trainer/requirements.txt`), so it no longer carries a second copy of PyTorch, Ultralytics and OpenCV. It runs on Python 3.13 like every other image (it was on 3.14) and installs the PyPI Ultralytics 8.4.220 and the headless OpenCV wheel only. `ULTRALYTICS_SHA` stays as the commit of the release tag recorded in each run's manifest; it now names the training recipe, not the installed bytes. The queue, the one-run-per-child pool, the health check, the run folder and the entry point are unchanged.
- **An uploaded YOLO `.pt` is loaded in the export worker, not in the API.** `POST /models/upload` and `POST /models/{model_name}/export` now check only the file's structure (size bounds, a zip archive with one `data.pkl` member) and answer `400` for a renamed text file or a damaged archive. The restricted load (`torch.load(weights_only=True)` plus the Ultralytics class allow-list) is the first step of the export job, which reads the head kind and the class names from it, writes the class names to the model's row and only then replaces the stored `{name}.pt` with an upload. A file the load refuses (a pickle naming a class outside the allow-list, or a model that is not a detector) therefore fails the job (`error_code` `model_refused`, the reason in `error_message`) instead of answering `400`; the staged file is removed and the earlier weights of that name stay. A model's class names and count are served once its job has run (the export status shows them from the finished job), and the `models` row starts with empty labels until then. The API process no longer needs torch or Ultralytics for any of this.

- **The Perception Encoder text tower is tokenized without PyTorch.** `PEEncoder` no longer imports `perception_models`' `SimpleTokenizer` (it imports torch); it uses the Transformers `CLIPTokenizer` that MobileCLIP already uses, the same BPE vocabulary and merges, at PE's context length of 32, after PE's own text cleaning (`ftfy.fix_text` and two `html.unescape` passes). A recorded corpus of 35 texts (plain and mixed case, whitespace, contractions, curly quotes, full-width and ligature letters, mojibake, escaped entities, emoji, CJK, Arabic, the empty string, over-long text) gives the same ids as PE's tokenizer, and the test runs with torch blocked. Search results do not change. `src.utils.cache.clip_text_tokens` takes a context length and a list of texts.
- **The installer builds the PE engines in the export image, not in the Triton container.** The two PE image engines used `trtexec` inside `triton-server`; TensorRT's pip wheels carry no `trtexec`, so the build now runs `export/build_pe_engine.py` (Polygraphy 0.53.6's Python API, the same minimum, optimum and maximum shapes, workspace and TF32 setting as before) in the `model-export` one-shot, on the card Triton serves from (`API_GPU_ID` is set to `TRITON_GPU_ID` for that run). The stamp text of an engine does not change, so installed engines are not rebuilt.
- **The engine stamp reads the TensorRT version from the export image.** `_ms_trt_version` ran `trtexec --help` in `triton-server`; it now reads `tensorrt.__version__` in the `model-export` one-shot and writes it in the same form (`v` plus major, minor and patch as six digits, `v110500` for 11.5.0.63), so a stamp an earlier install wrote for the same release stays equal and no engine is rebuilt because of the move.
- **`make pe-build-trt`, `make pe-build-crop-trt`, `export/build_pe_trt.sh` no longer run `trtexec` in `triton-server`.** The PE script builds through `export/build_pe_engine.py` in the `model-export` one-shot, on the card named by `TRITON_GPU_ID` (the make targets pass it from `.env`); `PE_BUILD` replaces the former `TRTEXEC` override. The ArcFace step of `scripts/lib/export_steps.sh` no longer copies its ONNX into `models/` for `trtexec`.
- **The frame-engine stand-in tool builds its null plans in the export image.** `scripts/bench/frame_engine_stand_ins.py plan-commands` ran `trtexec` in the test bed's `triton-server`; its default runner now runs `export/build_pe_engine.py` in the `model-export` service of `docker-compose.yml` (set `API_GPU_ID` to the card the test bed serves from), with the same shapes and a 1 GB workspace.

- **The requirements are split in three sets, and the API image loses the CUDA machine-learning stack.** `requirements.txt` is now the runtime set (what the API and its Celery workers import): PyTorch, torchvision, Ultralytics, ONNX Runtime GPU, OpenCV, Matplotlib, pandas, timm, OpenCLIP and einops left it, and `seaborn`, `tabulate`, `hdbscan` and `cupy-cuda13x` (no importer) are gone. The new `requirements-ml.txt` (and the `ml` extra of `pyproject.toml`) holds the ML set with the same pins, and Ultralytics there is the `ultralytics-opencv-headless` distribution of the same 8.4.220 release (the plain one requires the GUI OpenCV wheel); `requirements-export.txt` gains OpenCLIP, timm and einops. `tritonclient[all]` becomes `tritonclient[grpc]` (the code uses only the gRPC client), `nvidia-ml-py` is a direct pin, and FAISS is `faiss-cpu==1.16.0` instead of `faiss-gpu-cu12` (no call site uses the GPU index; the CUDA 12 libraries are no longer shipped). The bake-off file lists only what the other sets do not pin. `tests/test_dependency_manifest.py` compares the `ml` extra with its file and loses the `core`, `pynvml`, `mlflow`, `PIL`, `pydantic` and `docker` allowlist entries, and the pyproject mirror now lists `dateparser`, `pytz` and `tzlocal`.

- **The root Dockerfile builds the image graph of the slim-image chapter.** `builder-ml` installs `requirements-ml.txt` under the runtime freeze into one delta, `ml-base` ships it as a single layer, and the `ml` and `export` images descend from `ml-base` (the `api` and `media` images do not), so a host that pulls them downloads the ML layer once. `builder-export` and `builder-eval` build on `builder-ml` and install under its freeze, with the superset check kept. The `evaluator` target becomes `ml` (`openprocessor-ml`): it has no `ENTRYPOINT` or health check, the bake-off command and the probe worker's command come from compose, and it also carries `scripts/healthcheck/` and `VERSION`. The PE package `perception_models` is installed in `builder-export` only, and the runtime builder no longer reads the NVIDIA package index.

- **A test proves the slim API image has every package its services import.** `tests/test_runtime_import_closure.py` starts a child process that refuses `torch`, `torchvision`, `ultralytics`, `onnxruntime`, `cupy`, `open_clip`, `timm`, `cv2`, `pandas`, `seaborn`, `matplotlib`, `hdbscan` and `beat_this`, then imports the app, every Celery task module, the worker entry points and each module a compose command of an API-image or media-image service names; a static scan fails when a file the API image ships imports one of them and is not on a written list (the probe models, the `.pt` check, the render's beat tracker, the bake-off package, the docs-seed script, the GPU clustering overlay), each with the queue or image that runs it.

- **The segmenter image is a target of the root Dockerfile, on the shared ML layer.** `segmenter` is `FROM ml-base` plus a `builder-segmenter` delta (SAM 3, its extras, the compiler `SEGMENTER_COMPILE=1` needs and the two service files), instead of `docker/segmenter/Dockerfile` on `pytorch/pytorch` (7.12 GB, 5.83 GB of it that base's Python tree, shared with no other image). SAM 3 declares `numpy<2` and `ftfy==6.1.1`, which the ML layer (Python 3.13, numpy 2.5.5, ftfy 6.3.1) refuses and which has no numpy 1.26 wheel for Python 3.13, so it installs with `--no-deps` and its other requirements are pinned in `docker/segmenter/requirements.txt`, now only the extras (`einops`, `iopath`, `pycocotools`, `scikit-image`, `timm`). OpenCV is the ML layer's headless 5.1 wheel, not 4.11. The segmenter's own `.dockerignore` and Dockerfile are gone: the image builds from the repository root. The segmenter golden of the build wave decides whether this stays.

- **The segmenter builds from the repository root in every build path.** Its row in `scripts/lib/image_keys.sh` names the root `Dockerfile` and the `segmenter` target, so the release script no longer special-cases its build context, the dev overlay's `segmenter` build uses the root context and passes `OP_BUILD_SHA`, the security scan builds the target (and rebuilds it when the root Dockerfile, `requirements.txt`, `requirements-ml.txt` or `docker/segmenter/` change), and Dependabot no longer watches a Dockerfile that is gone.
- **The memories evaluations make their exclusion rules from the identity truth file, as the exclusion evaluation does.** `scripts/bench/library_eval_memories.py` and `library_eval_memories_life.py` take `--truth-jsonl` (required by a scoring run, refused with exit 8 when missing) and write a `person` rule at `block` for every person the identity's own face is linked to at least three times, so a person split in two is ruled twice and a bystander at the photo's centre never decides. The result's `identity_persons` now holds `votes_per_person` in place of `person_votes` and `runner_up_votes`. A person that already has an enabled `block` rule gets no second rule in either evaluation (`exclude_identities`).

- **The Triton image carries only the TensorRT backend.** `Dockerfile.triton` is NVIDIA's composition of the server core and `backends/tensorrt` onto the CUDA DL inference-runtime image (both pinned by digest), so it has no Python backend, no repository agent, no Python packages and no `trtexec` (engines are built in the export image). TensorRT 11.5.0.63 stays installed exactly and held; the packages the backend never loads are purged and dpkg is told not to unpack the 3.3 GB builder resource. The daily OS upgrade now runs with every NVIDIA-maintained package held, so it rewrites about 25 MB of Ubuntu packages instead of a 4.6 GB layer. The W0 trial image measured 7.43 GB layered (21.4 GB before) with all 12 plans loading. `docker/hardened/` (a second, unpublished Triton build with its own scan harness) and `docker/triton/requirements-security.txt` (the Python security floors) are deleted: one Triton Dockerfile, scanned by the release scan.

- **The ml image drops 167 MB of pyarrow and the mlflow server stack: the bake-off installs `mlflow-skinny`.** The bake-off only logs parameters, metrics and one dictionary to the tracking server; `mlflow-skinny` is the same `mlflow` module without the server, UI and data-science dependencies (the full package added 167 MB of pyarrow to the image). The pin still equals the tracking server release. The size bars of the segmenter (`segmenter ml 1000000000`, it is built on the ML layer) and Triton (8.0 GB) in `scripts/release/image_budgets.tsv` follow the measured build graph.

- **The API workers no longer print "PyTorch was not found" at start.** The images set `TRANSFORMERS_NO_ADVISORY_WARNINGS=1`, the switch the Transformers logging documentation names for advisory warnings; other transformers warnings still show.

### Security

- **A library no longer answers the workspace routes that read its photos.** A library hides trashed and hidden photos (and, with exclusion rules, the photos a rule hides) on its own `/library/...` routes only, but `GET /images`, `/images/locate`, `/images/{id}`, `/crops`, `/search/*`, `/map*`, `/table`, `/clusters*`, `/review/{tab}`, `/stats/*`, `/detections/summary`, `/export/*`, `/training_set`, `/select/diverse` and the other workspace routes were mounted on every project and listed a library's photos with no such filter. Every route under `/projects/{project}` now answers a library `409 project_is_library` unless `LIBRARY_OPEN_ROUTES` names it with a reason (the library routes, settings, jobs, location policy, near duplicates, ingest, the class registry, the config documents, the model and embedding settings, the thumbnail and file of an image); a route added later is closed to a library until it is listed. A route-table test fails on a route whose group nobody decided. The shell no longer asks a library for the workspace map.
- **A combine no longer takes a library as a source.** `POST /projects/combine/preview`, `POST /projects/combine` and a resume copied every photo of a library source into a new workspace, trashed and hidden ones included, which bypassed what send to project leaves out. The combine now refuses a library source with the issue `source_is_library`; send to project builds its own request and does not go through that check, so it is unchanged. The combine wizard no longer lists libraries.
- **`POST /ingest/path_lookup` no longer answers the id of a library's trashed or hidden photo.** The route maps a client identifier to the photo's `image_id`, so a client who knew an identifier learned which hidden photo it was. On a library, an identifier whose photo is trashed or hidden is left out of the answer; a workspace and the ingest itself (which finds a photo by its content) are unchanged.
- **A library's near-duplicate groups and pins no longer show its trashed and hidden photos.** The groups, a group's members and the pinned pairs were read by key with no view, so a trashed or hidden photo appeared as a group's representative, member or pin (its id and thumbnail URL). On a library the three routes now count and list only the shown members, put the shown member closest to a hidden representative in its place, leave out a group with fewer than two shown members (its detail answers `404 group_not_found`) and a pin on a hidden photo. Counts of the stored run (status, runs) are unchanged. A groups page reads on past the groups this leaves empty until it holds `limit` groups or the run ends (at most five extra reads, then it returns what it has with the cursor that goes on). A workspace is read as before. The class registry (counts only) and the embedding space routes (no photo ids or crops) were checked and need no filter.

### Fixed

- **The composed Triton image starts.** The slim image lacked `libxml2`, which the server and the TensorRT backend load (`tritonserver --version` failed with "error while loading shared libraries: libxml2.so.2"); `Dockerfile.triton` installs it beside `libb64-0d`.

- **A cancelled or lost model upload no longer leaves its staged file.** An export job removes the `.upload-*.pt` files in `pytorch_models/` that no active export job holds and that are older than six hours, at the start of every export. A placed `{name}.pt` is never touched.

- **A refused model upload no longer leaves an empty model row.** When the export job refuses an uploaded `.pt` (`model_refused`), it deletes the `models` version its start created, in one transaction. A version that has class names or an engine is never deleted, so a refused re-export of a good model keeps its row.

- **The print list marks an export that went out of date.** `GET .../library/prints` served each card's stored `output_status`, so a document that lost a photo since its file was made still read `done` there while the document itself read `stale`. A card's `output_status` now takes the same rule (and may be `stale`), in the same two reads for the whole page, and the list shows it as "Export out of date".
- **A video is never handed to the photo engine by a work list.** A video is a library row, so the lists of photos with no ledger row of a kind, the frame-space re-index, the re-run lists, the face-region backfill, the ingest run's settle read, a combine, a training export's negative frames, a region evaluation, the near-duplicate candidates and pending count, the edited-copy pairs and the blur cull now keep stills only. The frame re-index total no longer counts videos. The Videos list is the `media_kind` filter term (`video` or `photo`), served by the partial index of videos. A guard test (`tests/library/test_media_kind_reads.py`) classifies every statement over `photos` or `photo_state` as still-only, both or owned by a video lane, and fails on one that is none of these.

- **Two renames of keywords to one name at once: the second is told which keyword holds the name.** Each rename checked the name before the other committed, so the loser failed on the unique index with no keyword named. A rename or move now takes the lock of the name under its parent before the check, so the second waits for the first, reads its keyword and is refused with it (`keyword_exists`).
- **Adding ten thousand photos to a library in one call works.** Each new photo's zero `photo_counts` row was written as a VALUES list of seven bind parameters per photo, so a batch over 9,362 photos passed PostgreSQL's limit of 65,535 parameters and failed; the rows now go as one array per column, one statement for any batch size.
- The README and quick-start examples that walk a folder or run the wheels example say where the API key comes from (`OP_API_KEY`, passed into the container with `-e`), and the walker's compose-network address is allowed with `--allow-insecure-http`.
- The live route sweep names the setup-link screen (`/setup/[token]`) as not opened, with the reason, instead of failing the route table: a setup link is single-use.
- **A locked photo is not named by its content or read by an item edit while the folder is shut.** `GET /library/photos/by_content/{image_id}` answers the absent shape for a locked photo unless the session has the folder open, and the inline embed of a drawn or edited box no longer reads a locked photo's file.
- **The locked folder no longer shows through the people.** A person's stored photo count is over the photos a person sees (not locked, hidden or in the trash) and moves when a photo is locked, unlocked, hidden, trashed or restored; the people list, a person's counts, faces and review counts leave those photos out; and `GET /library/people/{person_id}` answers 404 for a person who is only in the locked folder while the folder is shut.
- **A taken email on `PATCH /curation/account` is refused.** The route answered 200 with the email unchanged, which told the person a change had happened when it had not. It answers 409 `email_taken`, the code the admin create uses, and changes nothing.
- **Dead job keys are pruned.** The daily accounts tick deletes job keys 30 days after they expired, so the key table no longer grows with every job. A person's own key list, make and revoke now run as that person, so the database's row policy applies to them as well as the statement's filter. `anyio` is declared as a direct dependency (4.15.1).

- **A search of one or two words in another language reaches the translator more often.** The language of a short search was read with a minimum relative distance high enough to keep every English word English, which left more than half of the short Spanish and Portuguese words unrecognised and searched untranslated. A short text the detector is unsure of is now read again from Lingua's confidence values (README, "Confidence values"): foreign when the best language is not English and English holds under 0.08 of the probability (picked on a tune half of the test words and confirmed on the held-out half). Measured on 317 English words of one or two words (none called foreign) and 223 Spanish, French, German and Portuguese ones (148 sent on, was 107). Known English words and names still resolve as chips and are never sent.
- **The suggested-album list shows counts and covers for a full page.** `GET /library/calendar/albums` answered `count_unknown` with no cover on every card once a page held more than about four albums, because each album's count read every photo of the library through the created-output tests (the test of an album holds an OR with a probe of its overrides, so the planner could not take the window's range of the capture-time index). The test of an album now leads with the window or the photos the album holds as added or pinned, so a count and a cover read the window and the overrides only; the 300 ms budget and the `count_unknown` answer for a genuinely slow count are unchanged.
- **`POST /curation/projects/{project}/region_text/reread` now reads the text of every accepted stored box with the active profile's OCR reader, including boxes a person or an import validated.** It writes only readings, never a box, its state, its class or a reading a person typed, and it no longer sends items back to the region worker for a second verification (before, it skipped every validated item and answered `queued: 0`, and for the others it re-ran the VLM). The job ends when the readings are stored, and its run counts say how many boxes it read (`boxes_read`, `confident`, `partial`, `none`), skipped for a typed reading, found changed meanwhile, could not cut, or could not read because the box exists only as a person's or an import's drawing (`claim_only`). An engine that is down fails the job so it retries instead of finishing with no reads.
- **The text-on-an-object evaluation matches a box only against the truth of its own picture.** `scripts/bench/library_eval_identity_text.py` compared boxes alone, so two frames of one plate with almost the same box each matched both truth rows and both were left out (442 of 444 matched). It now reads the image list for each crop's file name and compares a box with that picture's rows only.
- **The local VLM is named by its model, not by its alias.** `GET /vlm/local` `served` carries `model_label` (the catalog name, else the repo the server reports, else the service name until it has been tested), and the endpoint list's `model_label` says "Local VLM" for the in-compose endpoint before its first test instead of `local-vlm`.
- **The model-choice table offers only detectors as detector options.** `GET /config/vocabulary` `model_choices` listed every ready model of the Triton index (face, text and photo encoders too, some twice under one name) as an option of "Detector (per request)" and "Region detector"; it now lists the models that have a class list.
- **Culling counts say which count is capped.** `CullingCounts.capped` is replaced by `pick_capped` and `reject_capped` (true only when more suggestions follow and that count is above zero), so a page with no picks reads "0 suggested picks", not "0+".
- **Re-reading the whole library no longer fails at once.** `POST /curation/projects/{project}/region_text/reread` with `filter: null` queued a job that failed with "an empty filter selects every item"; the job now builds its cohort from the filter directly (hold-out and human-ignored items stay out) and pages the library by keyset.
- `GET /models/status` serves `kind_label` on every card ("Model server", "Vision-language model", "Separate service") next to `status_label`.
- **Library words and totals the screens used to guess.** A GPS track is titled with its start day ("GPS track of June 14, 2019") and carries `source_label` ("GPX file", "Video"); `GET {L}/facets` answers `values_total` (how many values a field has before `limit` cut the list); `GET {L}/culling/suggestions` answers `counts.capped` (more suggestions follow, so the counts are at least that).
- **An event memory with no place is titled with the day it starts** ("April 6, 2021", not "April 2021"), so two events of one month are told apart on the Memories screen.
- **A memory states one count of its photos, with the sentences that say why it was made.** "Why this memory" used to show a build-time "Photos considered" count beside the memory's own "Photos in this memory" count, and the two disagreed once photos were taken out or hidden. The build no longer stores a count; the answer carries the one count of the photos the memory holds now.
- **Every date the backend writes into a text is month first.** A photo's accessible name ("Photo of June 14, 2019 in Lisbon"), a timeline day label, an exclusion rule's reason ("June 1, 2019 to June 30, 2019", "June 14 every year") and event titles used to mix "14 June 2019" with the month-first dates every screen shows. One helper (`src/domain/date_words.py`) now writes all of them.
- **Screenshots on MobileCLIP no longer list desks, rooms and iMacs.** A visual judge marked 22 of 50 served Screenshots photos wrong on MobileCLIP2-S2 (a desk or room with a screen in a corner, a hand holding a phone, a poster); the bar is 5. The meaning had no MobileCLIP number, so it was judged by the encoder's phrase floor (0.2447) and kept nothing out of a memory. It now has three contrast phrases (a desk with a computer, a room with a TV, a hand holding a phone), the monitor phrase is replaced by a video-game screenshot, and MobileCLIP lists a photo at 0.25 and keeps it out of created outputs at 0.178. Held out, precision rose from 22 of 35 (0.63) to 25 of 26 (0.96) at a recall of 0.53; on the judged picks the wrong ones fell from 22 to 4. The phrases are shared by both image models, so PE changes too, its numbers (0.1665 and 0.1374) kept: the screenshots PE lists fall from 44 to 41 of 47 held out (7 of 50 judged picks, all right ones), the share of the listed photos that are any utility photo rises from 0.58 to 0.75, and the keep-out holds every screenshot (90 to 93 of 93).
- **Receipts and documents are kept out of memories on MobileCLIP too.** Only PE had a keep-out limit, so a MobileCLIP library could put a receipt or a document in a memory. Receipts now keep out at 0.229 (held out 27 of 30, 1.1 % of the other photos) and documents at 0.167 (59 of 60, 5.1 %); documents are listed at 0.29 and whiteboards at 0.33 (both precision 0.95 on both halves), receipts at the phrase floor. Whiteboards and slides still have no MobileCLIP keep-out: the whiteboard limit that holds 98 % of them keeps out 71 % of the other photos, and there are no labelled slide photos.
- **The things Snow and Pets match fewer wrong photos, on both image models.** A visual judge found 6 and 7 wrong of 50 served Snow photos (ski jumpers in the air, a church tower, a kite, cars on gravel) and 4 and 7 of 50 Pets photos on PE. The truth the thresholds were measured against counted a photo as snow because a caption said ski, and as a pet because a caption said cat; it now needs a caption that names snow, and a cat or dog that fills 2 % of the frame. The Snow threshold on PE is 0.175 (was 0.14) and on MobileCLIP2-S2 0.22. Pets need a detected cat, dog, bird or horse in a box of at least 5 % of the frame (the new meaning field `require_class_min_share`), so a tiny or hidden animal is no pet photo; their thresholds are the phrase floors, 0.121 on PE (was 0.185) and 0.1452 on MobileCLIP2-S2, and they have two close-up phrases. MobileCLIP no longer judges either by the phrase floor, which let in about half wrong Pets photos.
- **A minimal or small install no longer leaves face models UNAVAILABLE.** The small build target halves each engine's max batch, but the uint8 SCRFD and ArcFace `config.pbtxt` kept the full batch (128 and 64 against engines of 64 and 32), so Triton refused to load them. The engine max batches are now one table (`scripts/lib/trt_engine_batch.tsv`) that the exporters and the config pass both read; every generated or healed `config.pbtxt` is capped to the batch its engine was built with, and preferred batch sizes above it are dropped. The standard target is unchanged.
- **The GPU plan no longer refuses a 12 GB card with 9 GB free for the OCR build, and a refused plan prints its card and profile.** The export floor counted the 10 GB of OCR's 8 GB TensorRT workspace although the workspace is only a limit on the builder's scratch memory. The `minimal` profile now builds its engines with the small target (2 GB workspace, as `small` does), and the plan's export floor follows the workspace of the profile: 4 GB for the detector, face, MobileCLIP and OCR groups on `minimal` and `small`, 10 GB for the PE encoders there. `standard` and `full` are unchanged. A plan refused after the placement printed empty `TRITON_GPU_ID` and `GPU_PROFILE` lines; it now prints them. Existing `minimal` engines built with the default target are rebuilt with the small target at the next `models install`.
- **A memory's whole-library statements no longer re-run the screenshot and scan rules on every read.** Whether a file says it is a screen capture or a scan (software tag, default file name, PNG or WebP with no camera, phone-screen size) was tested at read time inside every created-output statement, so the month counts read every photo of the library and ran the regular expressions on each, and the plan flipped between an index and a sequential scan of `photos`. The verdict is now stored per photo as `photo_state.utility_by_metadata` (revision `0020a_utility_by_metadata`, backfilled in the migration), set by the `photo_state` writer from `src/domain/utility_metadata.py` on every photo insert, capture write and folder-scan repoint; the memories' eligibility reads the column. The same photos are kept out.
- **An install whose uint8 engine config was damaged is healed by `models repair` and by an upgrade.** Before the fix that keeps an engine's built max batch, a profile pass set the PaddleOCR detector's `max_batch_size` to 16 while its engine supports 1, so Triton left `paddleocr_det_trt_uint8` UNAVAILABLE and every plate-text profile activation answered 422 `ocr_model_not_ready`. `./openprocessor models repair` (or `install`) and the installer, also with `--no-start` and `--skip-models` (a `--dry-run` only prints the change), now restore each uint8 engine config's `max_batch_size` to the value in `config.pbtxt.backup` (the exporter's file), keeping the instance count and GPU; a config that already matches is untouched. Then run `./openprocessor restart triton-server`.
- **Render and render-sweep jobs no longer fail with `ProjectNotBound`.** The handlers of `library_render` and `library_render_sweep` read the library's rules (its config documents) in a worker that had no request to bind the project, so every render and every sweep ended `failed` before any work. They now bind the job's project as the memories and meanings jobs do. The same gap closed in `library_bulk_op`: a large undo of a person's operation took the people lock by the bound project's key and failed unbound.
- **A memory's slideshow is cut on the beats of its track.** A timeline built on read carried no track and its cuts were by duration, and a render attached the default track after the cuts were fixed, so `music` was null and `beats` empty. The default track (mood, then closest length, analysed tracks only, no job started by a read) is now decided first and its beat grid goes into the builder, so cuts land on beats; the served timeline names the track and its beats, the end card carries the credit, and a render asked for a `length` picks the track for that length. A person's saved timeline keeps its own cuts and track. `GET {L}/memories/{memory_id}/music/suggested` moved from `music_tracks` to `memory_music` (same route).
- **Switching the core encoder to one whose engines are not built is refused, and `/ready` no longer says ready while they are missing.** A default install holds only the `config.pbtxt` of the MobileCLIP models. The installer writes `OP_REQUIRED_MODELS` for the encoder chosen at install time and that list replaced the default, so after `OP_CORE_ENCODER=mobileclip` `/health` still said `7 required models READY` while every `/embed/image` and ingest answered 503 `engine_unavailable`. The active core encoder's image and crop engines (and the MobileCLIP text tower, which has no fallback) are now required whatever `OP_REQUIRED_MODELS` holds. The `db-migrate` swap of the core spaces now reads Triton's repository index first and refuses (exit 1, the missing models named, `./openprocessor models install --only mobileclip`) when the target encoder's engines are not `READY`, or when Triton does not answer; nothing is changed.

- **The render image builds from the release script.** `docker/library-render/Dockerfile` stopped unless it was given `--build-arg BEAT_THIS_CHECKPOINT_SHA256`, and `scripts/release/build_and_publish.sh` passes no such argument, so `--only library_render` could not build. The Beat This! checkpoint (`final0.ckpt`, from the link in the Beat This! README) is now pinned as the Dockerfile's `ARG` default (`8c328b45...eb8331`, read 2026-11-25); a downloaded file with another hash, or an empty value, still fails the build.
- **A photo alone in the frame engine no longer waits on its own model inputs, and the smaller profiles' region holds the largest plan.** On `minimal`, `small` and `standard` (one worker) a photo may use the whole shared-memory region. A slice of it needs one contiguous block, and an answered model call gives its slice back only when the photo collects it, so a photo could wait 4 s on its own slices and answer a retryable `RESOURCE_EXHAUSTED` slab overload; a 1024 x 587 photo did so 22 times in a row until the API's 120 s deadline. The engine now collects the photo's own calls before it waits, sends a staged chunk before it stages the next one beside it, and waits only on other photos. A photo whose inputs cannot fit even with the region to itself answers `over_budget` at once (the photo fails alone with that reason) instead of an overload the API retries. A slab overload logs the photo's held bytes and open calls with the region's bytes in use and free blocks. The three profiles write `OP_FRAME_ENGINE_REGION_MIB=64` (was 16): the first round of the largest plan the product sends (4 detectors at 2,048 pixels, the frame encoder, faces and the text detector at 1,920 x 1,920) is 60.0 MiB, whatever the photo's size. `minimal` now counts 2026 MiB for the engine on the card (was 1978).
- **A photo with many faces no longer loses its face vectors on a small GPU profile.** The plan sent the faces to ArcFace in calls of 32, but the `small` and `minimal` profiles set the loaded model's `max_batch_size` to 16, so Triton refused the call (`batch-size must be <= 16`) and `face_embed` failed for the whole photo. Every engine call (`/faces`, the other routes with faces, and the library ingest) now cuts the faces' calls to the recogniser's own `max_batch_size`, read from Triton (kept for 30 s), so all faces of a photo go out in calls of at most that size. The crop encoder's calls (32 boxes) are cut the same way: the MobileCLIP image encoder's `max_batch_size` is set by the profile (16 on `small` and `minimal`), so a photo with more than 16 boxes lost its crop vectors there. When Triton cannot say the limit, the ingest reports the photo as a failed engine call (it is retried) instead of sending a batch Triton may refuse.

- **A core search against vectors of another encoder is refused, not a 500.** When `OP_CORE_ENCODER` and the stored frame space of `core` disagree (a half-finished encoder switch), `POST /search/text` and `/search/image` now answer `409 encoder_mismatch`, naming both encoders and the way to finish the switch (run `db-migrate`, then recreate `api-py`, `jobs-worker` and `periodic-worker` with one value). The check compares the stored space with the served core encoder; before, it compared with the PE encoder only, so a MobileCLIP core would have refused every search. The `db-migrate` swap of the core spaces now advances `config_epoch`, so an API that was running keeps no stale primary space.

- **`core_encoder_check.py switch` no longer hangs, and names a half-switched stack.** The step that expected `api-py` to refuse a start waited on an attached `docker compose up`; `api-py` no longer exits on that (it serves `/ready` 503) so the command never returned. The refusal is `db-migrate`'s: the script runs it, erases the photos, runs it again, then recreates `api-py`, `jobs-worker` and `periodic-worker` together with `up --wait --wait-timeout` (`--step-timeout`, default 600 s). A failed or timed-out step prints each service's state and encoder and exits 1.

- **A repeated project create no longer answers 404 after its project was deleted.** `POST /projects` with the `Idempotency-Key` of a create whose project had been deleted replayed the first job and then looked up the missing project (`404 project_not_found`). It now answers `409 idempotency_key_spent` (send a new key); a replay of a project that still exists is unchanged (draft-ietf-httpapi-idempotency-key-header, section 2.6).

- **The default `min_score` of the search routes is on the cosine scale again.** When `/search/*` moved onto the library's Postgres tables, a hit's score became the plain cosine, but the defaults were still the ones written for the k-NN index's `(1 + cosine) / 2`: `POST /search/text` cut at 0.2 (a text-to-image cosine is 0.1 to 0.3, so "a photo of a dog" with `top_k=10` returned 2 photos and text precision at 10 fell from 0.8405 to 0.7730), `/search/image` and `/search/object` at 0.5 (a cosine of 0.0 before, now almost every hit), `/search/face` and `/faces/search` at 0.7 and `/faces/identify` at 0.6. `/search/text`, `/search/image` and `/search/object` now default to `0` (`top_k` decides; no fixed floor fits every encoder). The face searches and the identify route default to 0.45, the library's automatic-assignment cosine (precision 0.995 on held-out identities, `docs/research/face_identity_eval.md`; the old 0.7 was a cosine of 0.4, and the old identify 0.6 a cosine of 0.2, which is no identity). `/faces/verify` already compared a raw cosine and is unchanged. The contract and the route descriptions say so; a test sends each route with no `min_score` and checks which hits the default keeps.

- **`openprocessor db restore` no longer destroys the vectors and the text search.** The restore ran `pg_restore` as `op_super` with `--no-owner --role=op_owner`, but the tables of the `vec` schema belong to `op_vector` and those of `txt` to `op_text_owner`, so every drop failed ("must be owner of relation"), the `vec` schema went and every vec object then failed to restore (3,097 errors), with the stack left stopped. It now restores as the superuser and keeps the dump's owners, in one transaction (`--single-transaction`: a failed restore leaves the database as it was), and when it fails before changing anything it says so and starts the stack again (PostgreSQL `pg_restore`, `--single-transaction` and `--no-owner`).
- **Restarting the API no longer fails a running bulk ingest.** A restart of the Python API cut the batches in flight (a broken connection, or the front's 502); each was a whole-batch failure that used an attempt, and five in a row aborted the run (gate: failed, 224 files failed). The sender now sends such a batch again up to 3 times (ingest is idempotent by content hash; a read timeout is not retried, and the last failure still uses an attempt, so a file that crashes the worker cannot loop) and keeps the busy retries for about 2.5 minutes (10 attempts), longer than the API takes to come back.
- **A bulk ingest taken over after its worker died counts exactly what it stored.** The resumed run reported `discovered` of what the last attempt had left only (1,664 of 2,000), and the photos the dead attempt stored before it settled their queue rows came back as duplicates (244). The run's totals are written in the transaction that settles the rows they count, `discovered` and `processed` carry the files earlier attempts finished, and a `duplicate` answer for a photo this run stored and no row settled yet is counted as the run's own ingest, once per photo.
- **A request that can get no database connection or lock is answered within 5 s, not 15.** A request waits for a pooled connection up to three times (the registry's and the config store's refresh, then its own session) and then for a lock; with a 5 s pool wait and the application role's 5 s `lock_timeout` the waits stacked to 15.8 s while the tables of the timeline were locked (the answer was the right 503 `database_busy`). The request pool now waits 1 s and the role's `lock_timeout` is 2 s (applied again by every `db-migrate`).
- **A video file the scan could not read is refused for the same reason by the POST and the GET of its playback plan.** Asking to prepare a remux of a playlist saved as `x.mp4` answered "This browser cannot play this video's format" while the list answered "This video file could not be read for conversion." The unreadable file is the reason in both.
- **The installer no longer refuses an upgrade for disk space the install already holds.** The free-space check used the fresh-install estimate (47 GB base, each tier's share, 20 GB headroom), so an upgrade with its models and data in place died with "need ~101 GB free ... have 66 GB". For an existing install the need is now the estimate minus what `models`, `pytorch_models`, `data`, `cache` (and a database volume kept under the install directory) already hold, never below the 20 GB headroom, and the message says how the number was reached ("estimate X GB, already installed Y GB"). A fresh directory is checked as before, `--force` still skips the check, and Docker's data root stays a warning.
- **A Samsung phone's DNG preview is no longer refused by the engine.** The full-size preview inside a Samsung DNG (the S23 Ultra sample of raw.pixls.us, 8160x6120) is a valid baseline JPEG whose restart interval carries two bytes after its last block (`FF 00`), which libjpeg reports as the warning "extraneous bytes before marker"; Pillow decodes it correctly, and the sibling S23+ sample (four such intervals) was stored while the S23 Ultra one ended `decode_failed`. The host JPEG decode now takes that warning to Pillow's path as it already did for two others, and a photo nvJPEG refuses as `decoder` is decoded on the host instead of being refused at once (it keeps the route `gpu` in its answer and the metrics, and logs "nvJPEG refused a photo"). The host decode is as strict as before for every other warning, except that damage elsewhere in a file that also has the extra bytes is not told apart (TurboJPEG reports no warning count). `native/frame_engine/tests/host_jpeg_extraneous.rs` holds the host decode on synthetic restart-marker files, and an ignored test on a real preview (`OP_TEST_SAMSUNG_PREVIEW`).
- **A Sinar `.sti` is listed, not dropped without a word.** The photo list did not know the suffix, so a Sinar back's `.sti` (a TIFF by ExifTool's `File:FileType`, with the sensor image in a later directory) never reached the ingest and its camera make and model were served as none. `.sti` is now a TIFF candidate (`TIFF_SUFFIXES`, `contracts/json/raw_formats.json`). The file's `BitsPerSample` are written little-endian in a big-endian TIFF (ExifTool prints `2048 2048 2048`), which libtiff and the engine's `tiff` crate both refuse, so its ingest ends `undecodable_picture` by name (`native/frame_engine/tests/host_tiff_sinar.rs` holds that behaviour on a synthetic file) instead of silently vanishing.
- **A RAW whose embedded picture is damaged is refused by name, not as a generic decode failure.** Some Leaf `.MOS` files carry a 24 to 55 KB preview JPEG with every `0x0A` byte lost (no line feed anywhere in it, and a DC Huffman table whose symbol 10 reads `0x20`), which libjpeg rejects ("Bogus Huffman table definition") and whose pixels are unrecoverable. The engine answered `decoder` and the ingest ended `decode_failed`, the same kind a bug in the product ends with. Now a RAW candidate (a camera RAW's JPEG, or a TIFF with a RAW's name) that the engine reads as `decoder` or `corrupt` fails with the new kind `undecodable_picture`, with the file's name and what the engine could not decode. Any other photo keeps `decode_failed`. The parity harness only counts such a file as not served by design when a second decoder agrees: `library_metadata_parity.py fields` reads the same picture with the reference ExifTool (`-b`) and decodes it with Pillow, and a picture Pillow reads stays a failure of the bar (the result has `verified_undecodable`).
- **A file the scan could not read as a video is no longer offered a conversion.** A text file saved as `x.mp4` (an HLS playlist, for example) is stored with no container, and `ffmpeg.input_args` already refuses such a file before any argv is built, so no network request can leave the worker; but the playback plan still answered a transcode "Preparing this video for your browser" for it, and a `POST` started a job that could only fail. The plan now answers no mode with the sentence "This video file could not be read for conversion." for a video with no stored container, unless the browser plays the original itself.
- **A release can no longer ship a Cropwright image whose nginx refuses its config.** The entrypoint rewrites the config at container start, so a buffer-size mistake in `frontend/nginx.conf` only showed as a restart loop (the unit tests never ran nginx). `scripts/release/build_and_publish.sh` now runs `scripts/release/smoke_cropwright_nginx.sh` on the built image: the image's own entrypoint render and `nginx -t` for seven variants (defaults, basic auth, gateway sub-paths, small and large size caps, custom prefix and upstreams, all on); a rejected variant fails the release before the push. An offline test also checks the proxy buffer rule on `frontend/nginx.conf`.
- **A JPEG with a RAW name is a photo, not a refused RAW.** The photo list takes files named like a camera RAW and the front decides by content; a Raspberry Pi `.raw` (a JPEG with the sensor data appended) and a phone's `.dng` that ExifTool reads as a JPEG were refused `not_a_raw`. A file that ExifTool reads as a JPEG, PNG, GIF, BMP, WebP, HEIC or HEIF is now decoded as that picture and its capture is read from the file itself. The internal `raw_preview` answer has `preview_key: null` for such a file. A file ExifTool reads as no picture and no RAW (text, an archive, a bare sensor dump) is still refused `not_a_raw` by name, and a RAW whose listed picture is no JPEG says so in its `no_embedded_jpeg` reason.
- **Library video bytes are sent by Cropwright's nginx, not by Python (`X-Accel-Redirect`).** Playing a video through the proxy chain (nginx, the Rust front, uvicorn) cost 107 to 114 ms to the first byte of a range at p95 under 20 players and 25 ms for an HLS playlist, against bars of 100 ms and 10 ms, because every byte passed through Python. nginx now tells the API it can serve an internal path (`X-Accel-Support: x-accel-redirect`, set only on the video location and cleared in every other API location); the routes `GET /library/videos/{video_id}/file`, `/remux`, `/hls/index.m3u8` and `/hls/{name}` do all their checks as before (project, row, lifecycle, the same `404` and `503` answers) and then answer `200` with an empty body, `Content-Type`, `Content-Disposition`, `Cache-Control` and an `X-Accel-Redirect` that names the file; nginx sends it with `sendfile` from read-only mounts of the store and the source folder, with its own byte ranges, `ETag` and `Last-Modified`. The internal path is built from the storage key only (`src/domain/accel_paths.py`; `..`, empty parts and separators are refused, each part is percent-encoded) and the two internal locations are `internal`, so a client cannot ask for them. Without the header (the API called directly, or a proxy that does not send it), or for a file under a source path alias that nginx does not mount, the API streams as before; if nginx cannot open the file (the mounts missing from an old compose file, a mode it cannot read) it asks the API again without the header. A request with several ranges is answered as if it had none (`max_ranges 1`) instead of for its first range. The `cropwright` service of `docker-compose.yml` mounts `openprocessor-store` and `OP_SOURCE_ROOT_HOST` read-only at `/data/store` and `/data/source`, so the Cropwright image and the compose file move together.
- **A database lock wait that runs out is a 503 `database_busy`, not a 500.** A statement that waited on a lock past the application role's `lock_timeout` (5 s) fails with SQLSTATE 55P03 `lock_not_available` (PostgreSQL errcodes appendix, class 55; `psycopg.errors.LockNotAvailable`), and the error handler answered it 500. It now answers 503 `database_busy` with `Retry-After: 2`, like a pool wait that runs out; every other server-side error stays a 500.
- **A GPX file over its cap, and a model file over its cap, answer 413 with the served sentence.** `POST /library/tracks/gpx` refused a file over 20 MB as `422 invalid_request` (from the GPX reader) and `POST /models/upload` refused a model file over its cap as `400`. Both now answer `413` with the body of the per-file cap: `{"detail": "File too large. Maximum: 20MB", "max_file_size_mb": 20, "request_id": ...}`, naming the cap that route enforces.
- **A body over Cropwright's nginx cap answers the API's 413 body, not nginx's HTML page.** The ingest, general API (`/curation`) and dataset upload locations of `frontend/nginx.conf` send nginx's own 413 (`client_max_body_size`) to a JSON location that answers `{"detail": "File too large. Maximum: <N>MB", "max_file_size_mb": <N>, "code": "proxy_body_too_large", "request_id": ...}` with `Content-Type: application/json` and the cap of the location that refused (`OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB`, default 256, or `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB`, default 2048). A 413 the backend answers passes through unchanged. The ingest run stops on the proxy's refusal as before.
- **Send to project no longer copies a trashed photo named by id.** A selection that names photos by id resolves them whatever their visibility (the Trash view restores named trashed photos), so a send of an explicit selection took the trashed ones along. The send now leaves every trashed photo out and counts them in the new `n_left_out_trashed` of the answer (`POST /library/send_to_project`, dry run and real send); a hidden photo named on purpose, for instance from the Hidden view, is still sent. A selection that is all trashed answers `n_photos: 0`.
- **A VLM endpoint's probe issues carry unique ids.** The issues of a probe record (`last_probe` on an endpoint, the probe result) were served with an empty `id`, so the endpoint page's list of issues keyed every row the same and the page logged a `each_key_duplicate` error. The probe result now stamps `code[:field]` ids (`#2` on a repeat) like every other issue list.
- **The segmenter reports a missing Hugging Face token instead of crashing.** The SAM 3 weights are gated; with no token, or one without access, the start-up download failed with a `GatedRepoError` traceback (twice, once for the shared-weights pool and again for the fallback), the lifespan aborted and the container restarted into the same failure. A 401 or 403 from the Hugging Face Hub is now one logged error that names the repo and the fix (`facebook/sam3`, set `HF_TOKEN` in `.env`, `./setup-openprocessor.sh --reset-hf-token`); the shared-weights fallback is skipped (it needs the same token), the service stays up, `GET /health` answers `status: not_ready` with a `reason`, `/segment` answers 503 with it, and the models roster shows the reason as the segmenter's `last_error`.
- **The promoted-model reload tick no longer fails on its read-only model repository.** After a successful `/load` the tick cleared the model's unload marker with `unlink(missing_ok=True)`, which fails with `OSError: [Errno 30] Read-only file system` on the `periodic-worker`'s `./models:/models:ro` mount even when no marker exists (the kernel checks the mount before the lookup), so a Triton restart left a promoted model unloaded and the task raised every 15 s. The tick skips every model that has a marker, so it has none to clear and now writes nothing; only the explicit `POST /train/reload_promoted`, a promote and the load route (the API, which owns the repository) clear markers, as before.
- **The summary compactor no longer fails when a photo is erased while it runs.** The count rows of a photo (`photo_counts`) were written for every pending delta whose photo `EXISTS` in the statement's snapshot, so an erasure that committed after that read made the insert fail its foreign key check (`ForeignKeyViolation: fk_photo_counts_photo_key_photos`, a failed `sum_compact` job and a traceback in the jobs worker's log). The batch now takes `FOR KEY SHARE` on those photos in key order in the same statement (PostgreSQL 18, SELECT locking clause): it waits for an erasure in flight, skips the photo it deleted and drops that photo's deltas.
- **A text box with no area no longer fails its whole photo.** A text box clipped at the frame edge can end with corners on one line or a repeated corner; the engine then had no perspective map for it and failed the photo (`text line N has a singular perspective map`), so the photo's detections, faces and embedding were lost (51 of 431,000 photos of a public set). Such a box is now dropped where the text boxes are settled, as a box under one pixel already was, and the photo is read without it.
- **A photo the engine refuses fails at once with its reason instead of waiting as an outage.** The engine's own `INTERNAL` error and an `INVALID_ARGUMENT` were counted as `engine_unavailable`, a transient kind a bulk run retries without limit; a photo the engine refuses is refused again, so it now ends `failed` as `detector_infer` with the engine's words. Only `UNAVAILABLE`, `DEADLINE_EXCEEDED`, `RESOURCE_EXHAUSTED` after the client's own retries and a transport `INTERNAL` stay transient (gRPC status codes, https://grpc.io/docs/guides/status-codes/).
- **A file that keeps failing for a reason that is not its own no longer keeps a bulk run waiting for ever.** A file whose batch ended `engine_unavailable`, `database_busy` or `busy` used no attempt and was sent again after its pause without limit, so a photo that failed the same way every time held the run open and was never counted as failed. The queue now counts these failures per file (`ingest_source_files.transient_attempts`, migration `0019k`); the 20th ends the file `dead` with its last error, and the run counts it in `progress.failed` and lists it in the failures. 20 is 10 to 20 minutes of a stalled engine or database after the sender's own retries. A retry of the dead files starts such a file again with a clean count.
- **A bulk ingest reports the files waiting for a retry while it still sends.** A file whose batch ended `engine_unavailable`, `database_busy` or `busy` waits for its pause and does not count as failed, but the run's `waiting` count was only set after the whole queue was drained, so for hours of a large run the counters read `failed 0, waiting 0` while the failure list held the waiting files. The counters now read the waiting rows at every progress write.
- **GoPro speeds were 3.6 times too high with ExifTool 13.04 or newer.** ExifTool 13.04 prints a GoPro `GPSSpeed` in km/h (it was m/s before; its Changes list "Convert GoPro GPSSpeed and GPSSpeed3D from m/s to km/h"), and the track reader kept treating it as m/s, so every GoPro route served on the stack (ExifTool 13.25) had speeds 3.6 times the recorded ones. The reader now takes the unit from the version of the ExifTool process (`ExifToolPool::version()`, read from `-ver` at start). The reader version is `tracks@3`, so the next scan reads each stored video again.
- **A change of the video track reader now reaches the videos already stored.** The media scan called a video "unchanged" when its size and time matched, so after the reader that drops GoPro fixes with no satellite lock was installed, a rescan answered `unchanged` for every clip and the old routes stayed (the HERO6 clip kept 25 points where 14 were recorded with a lock). Each video now stores the version of the reader that read it (`library_videos.tracks_reader`, migration `0019l`; the front sends its `tracks@N` with every answer and the API refuses a version it does not store), and the scan reads a video again, replacing its embedded track, when the stored version is not the current one. A video stored before the versions has none, so the first scan after the upgrade reads each of them once; nothing else is rewritten for a file that is unchanged.
- **A GoPro clip recorded with no satellite lock no longer has a GPS track.** The video track reader served every `GPS5` fix of a GoPro clip, also those a camera wrote before it had found its satellites: the HERO8 clip of the gpmf-parser samples (13 of 13 samples `GPSF` 0, DOP 99.99) showed a route jumping about one degree a second, a HERO6 clip with a Bluetooth link (11 of 11) a stale constant position, and a HERO6 clip (12 of 23 samples) positions written without a lock. `GPSF` 0 means no lock, 2 and 3 a 2D and a 3D lock (the gpmf-parser README); the reader now asks ExifTool for `GPSMeasureMode` and drops the fixes of every sample with no lock. `GPSF` is sticky metadata, so a sample that does not carry it keeps the value of the last sample that did; before the first value, and in a format with no such tag, the fixes stay. A clip with no locked sample has no track and no position on the map. The thinning (one point per second and the last) is unchanged.
- **Re-running the installer on a running install no longer refuses because of the install's own GPU use.** The GPU plan read the card while the install's own `triton-server`, `frame-engine`, `vlm` and `segmenter` still held its VRAM, so an upgrade with `--gpu-plan triton=0,...` stopped with `GPU plan refused ... only 4 GB free`; counting the install's processes through `nvidia-smi` pids is not reliable, and a vlm left running would also hold its card while the engines export. A re-run that goes on to start services (not `--no-start`, not `--dry-run`) now stops the install's own running services first (`docker compose -p <project> --profile '*' stop`, as the documented stop-the-world upgrade) and then plans from what the card really has free. Another project's containers are not touched and still count as used, so a card they hold still refuses the plan. A `--no-start` re-run stops nothing and keeps counting the install's own VRAM as before.
- **A library of videos with GPS tracks has a map.** `GET {L}/map` counted located photos only, so a library of GoPro clips and no located photo answered `available: false` and every video page said "No map for this library". The library map is now available when a photo, a video's own track or a GPX track has a stored position, and `bounds` covers the tracks too; `n_located` and `n_without_location` still count photos. Under `drop` nothing is served, as before.
- **A photo copied into a watched folder with its old time is found.** The folder scan kept the time of its last pass and skipped every file older than it, so a photo copied in later with the camera's own time kept (a camera import, `cp -p`, `rsync -t`, a restore from a backup) was never queued. A pass now lists every file and lets the source's queue, which is idempotent by path, modification time and size, keep what is new: a known file queues nothing and a rewritten file queues again. The listing was already read in full each pass, so the cost is one `INSERT ... ON CONFLICT DO NOTHING` per 1,000 files.
- **A video, GPX file or RAW copied into a scanned folder with its old time is found.** The library scan skipped every video, GPX track and RAW or edit file older than its last pass, so the files of this month's camera card, copied with the camera's own times (`cp -p`, `rsync -t`, a hard link, a restore), were never found. The scan now lists the whole folder and reads a file older than the last pass only when nothing stored holds it with its size: a video by its row, a member (a Live Photo clip, RAW, edit recipe, sidecar) by its row on the photo or among the orphans, a GPX file by a small per-source ledger of path, time and size. A file the scan has stored is not read again; a file at or after the last pass is read as before, and one that failed to read is tried again. The cost at 500,000 files is the folder listing the scan already did plus four set-based reads (no sequential scan, a plan test names the indexes) per 500 files; no file content is read for a stored file. An erased original that is still in the folder is read again for its fingerprint on each pass.
- **A photo far from any town is filed under its country.** A photo taken in Antarctica, Greenland's ice or the outback had no town within 100 km, so it got no place and was in no Places card (2,000 geotagged public photos: 42 without a place, country agreement 0.9715 against the bar of 0.98). The place job now names such a position by the country boundary it lies in (GeoNames `shapes_all_low`, CC BY 4.0, loaded by `./openprocessor places install` into the new table `geo_country_shapes`, migration `0019j`), with the country only: no region and no town, under `store` and `store_coarse` alike; `drop` still writes nothing and open sea still has no place. A town within 100 km still names the photo. The data set now counts as loaded only when the towns and the boundaries are both there, so an install made before this change shows `places_data_set: null` until `places install` runs once more (no `--force`); the place job then places every located photo again.
- **A send into a new target reaches the vector tables.** The library worker runs `library_send`, which builds the new target project and its per-space vector tables as the `op_vector` role, but only the jobs worker held that role's password, so the job failed with `OP_DB_VECTOR_PASSWORD_FILE: the password file /run/secrets/op_pg/vector_password cannot be read`. `library-worker` now mounts the password and sets the variable in the deploy compose, the live harness and its built-image overlay. A test derives the workers that need the role from the job handlers that import the vector DDL, and checks all three files.
- **A photo is no longer filed as its own edited version.** After a library scan, every photo whose file name is not a camera's `IMG_1234` found itself as its "edited render" and was recorded as its own member (10,411 of 10,411 photos of a public set showed `linked`). Only a camera name has a render name (`IMG_E1234`); other photos have none.
- **A folder the library scan could not read is scanned again, not forgotten.** The scan remembers the time of its last pass over a folder source and skips every file older than that. A pass that could not list the folder, or whose path was under no photo root, still moved the mark, so after the setting was repaired the videos and GPX tracks already in the folder were never found (10 GoPro clips and 8 public clips: `videos: 0, gpx_files: 0`). A folder the scan cannot list now counts as a failed file (the job ends `with_errors` and the mark stays), and a folder whose path has no key fails the job with the error that names it, before anything is read. A library whose mark was already moved by the old scan needs its folder source removed and added again.
- **The library metadata scan reads the photo folders on an install.** `library-worker`, `periodic-worker`, `cluster-worker` and `open-vocab-worker` mount the source root at `/data/source` but did not set `OP_SOURCE_ROOT`, so the scan failed every run (`is not under a configured photo root`) and no video, GPS track or RAW member reached a library. A test now checks that every Python service that mounts the source root sets it.
- **`openprocessor faces purge` and `ocr purge` run on an installed product.** The API image did not carry the two purge scripts, so both commands failed with `ModuleNotFoundError`; the image now copies them, and a test checks that every `python -m scripts.x` the command line runs is in its service's image.

### Added

- **A photo-library-only install.** `./setup-openprocessor.sh --tiers core,cropwright,render` now installs the library without `curation`, `vlm`, `segmenter` or `trainer` (the tier `cropwright` implied `curation` before; it now implies `core` only). Running the installer again with `--tiers core,curation,vlm,trainer,cropwright,render` adds the project tiers, starts only the new containers and models, and ingests nothing again. The page "Library, projects, or both" in `INSTALLATION.md` and the docs site says which tiers each choice needs.
- **A workspace is refused with one sentence when the project tiers are off.** `POST /projects` for a workspace on a library-only install answers `409 project_tiers_off` naming the tiers and the installer command to run; Cropwright shows it in the create dialog.
- **One folder for the downloaded model files.** `--model-cache DIR` (`OP_MODEL_CACHE_DIR`) holds the Hugging Face hub cache, the vLLM cache and the source weights; installs that name the same folder share one copy (the built engines in `./models` and the data in `./data` stay per install). Every downloaded model has a pinned revision, and `--offline-models` (`HF_HUB_OFFLINE=1`) starts the stack with no call to the hub when all of them are cached.
- **The GPU plan says what it leaves off.** The plan the installer prints has a `MEM` line per placed service and an `OFF` line (for example `ocr (profile minimal)`, `curation (tier off)`); the Triton profile follows the free memory of the card.
- **A `render` install tier for the slideshow render worker.** The installer's tiers were `core,curation,segmenter,vlm,trainer,cropwright`, and no tier started `library-render` (compose profile `render`), so an installed stack could not render a memory. `--tiers render` (also part of `--all`) writes the `render` profile into `COMPOSE_PROFILES`, implies `core` only, and `./openprocessor start`, `stop` and `status` follow the profile (`status` lists `library-render`). `scripts/release/build_deploy_bundle.sh` now refuses an `images.lock` that lacks a key of `scripts/lib/image_keys.sh` (the committed lock still holds 0.6.0 digests; `make release` rewrites it with every key, including `server`, `export`, `media`, `frame_engine` and `library_render`).
- **A purge of text on objects.** `./openprocessor identity-text purge --project SLUG [--dry-run | --yes]` removes every stored reading of the identity-text objects of one project that a library in `raw` mode kept (the items the active region profile marks): the readings, the folded text of the boxes and the fragment search copy, the text of the claims that hold a typed reading or a drawn box's text (each claim keeps its id, so the box keeps its place, state and lock and the undo order is unchanged), the crop text lines and the photo's text lines that lie on a box. It is the job `identity_text_purge` (library queue, exclusive with a re-read and a vote, resumable, the region stage paused while it runs), counts every place before and after and writes a counts-only row to `privacy_purges` (flagged `failed` when it stops early); it refuses unless that library's mode is `off` and an active region profile marks identity text. Every database engine hides statement parameters, a failed job keeps the type and SQLSTATE of a database error, and logs of the API and the workers scrub database detail and the query string of the access line. In `off`, writing a box also removes the photo's whole-photo text lines that lie at least half inside it. See `SECURITY.md`, "Privacy: text on objects".
- **A memory from a few words.** `POST {L}/memories/from_prompt` (`prompt`, `length` of `short`, `standard` or `long`) starts the job `library_memory_from_prompt`, which makes a memory of kind `prompt` from the photos whose meaning is nearest to the words (above the image model's search floor, inside the memories' rules). With an active VLM endpoint the model is also asked, with the words only and never a picture, for a `library_rule/1` filter over the date, year, objects, keywords and text; an answer that does not follow the schema, or a filter that keeps too few photos, is dropped and the words alone are used. `VlmLabeler.ask_json` is the text-only call. The small title model is never asked for a rule.
- **Featured photos.** `GET {L}/featured` serves up to six photos from earlier years, none shown in the last 90 days, picked once a day by the job `library_featured_build` (queued at the end of the nightly memories build) from the newest 1,500 eligible photos of earlier years, clear and unlike each other. The memories' rules apply: no excluded person, receipt or other utility photo, unprocessed, trashed, hidden, archived or blurred photo is picked, and they are applied again at every read.
- **Smart albums can use holidays and calendar entries.** The rule field `holiday` (`in`, names of the library's holiday country, worked out to their days when the rule is saved) keeps the photos taken on those days of any year; `calendar_event` (`in` entry ids, `summary_contains` phrases) keeps the photos of the events a person accepted a calendar entry for, read from the stored matches by key. Both are served by `GET {L}/rules/schema`.
- **A birthday entry is tied to a person.** `PUT {L}/calendar/events/{calendar_event_id}/person` sets (or, with a null `person_id`, clears) the person of a birthday entry and of every occurrence of its series; only a `birthday` entry and a person the library holds are accepted, and a calendar sync never rewrites the link.
- **Calendar entries are matched to events.** After a calendar sync and after an events build, an entry is suggested for an event when at least 60 percent of the event's visible photos fall inside its window (an all-day entry's local days; a place name in common raises the score). `GET {L}/calendar/matches` lists the suggestions with their reasons, `POST {L}/calendar/matches/{match_id}/accept` and `/reject` decide, and an event card and detail show the accepted (else best suggested) entry as `calendar_match`. Nothing is applied until a person accepts; a decided match is never rewritten.
- **Calendar files and links.** `POST {L}/calendar/accounts/ics` adds an ICS file (multipart `file`, a snapshot) or a secret ICS link (JSON `{url}`, encrypted like a token and polled with `ETag` by the calendar sync tick). A link must be https and public: this deployment's services, this machine, private and link-local addresses, and a redirect to one are refused (`422 calendar_url_denied`) by the same URL policy as the VLM endpoints, with a timeout, a 10 MiB cap and the connection pinned to the checked address. Repeating entries are stored as occurrences over the photo date range (bounded), a yearly all-day entry is a `birthday`.
- **Holidays per country.** `GET {L}/holidays?year=` lists the public holidays of the library's `holiday_country` and `holiday_subdivision` (English names, one row per holiday, no moved days), from the `holidays` package; no country gives an empty list, an unknown one `422 holiday_place_unsupported`. New packages: `holidays`, `icalendar`, `recurring-ical-events` (with `x-wr-timezone` and `tzdata`), see `ATTRIBUTION.md`.
- **Memories of a photo library.** The library offers memories for this day in earlier years, a trip, an event, a person through the years and a full month or year (`GET {L}/memories`, `GET` and `PATCH {L}/memories/{memory_id}`, `POST {L}/memories/{memory_id}/photos/remove`, `POST {L}/memories/build`). Each has a template title in the library's language, a cover, chapters, a varied selection of its best photos and a mood. The job `library_memories_build` runs every night at 03:00 UTC and on request, one memory kind at a time, and does nothing while `memories_enabled` is off (`409 memories_disabled` on the route). Excluded people, utility photos, unprocessed, trashed, hidden, blurred and stacked-away photos are never in a memory, and the rules are applied again at every read; the list's `total` counts only the memories that still have a photo the rules let them show. A person's title, save, dismissal and removed photos are claims, undone by the library's undo and kept when a memory is rebuilt. The numbers are the config kind `memories_profile`.
- **The slideshow timeline of a memory.** `GET {L}/memories/{memory_id}/timeline` serves the person's saved timeline, or one built from the memory's photos at revision 0: shots held for 2, 4 or 8 beats (whichever is closest to 2.25 seconds at the track's tempo), cuts on beats, a crop of the preset's shape that keeps every face, a pan and zoom of at most 12 percent, the whole photo on a blurred fill when no crop can keep the faces, and faces held in place across a cut between two shots of one chapter. `PUT` saves the person's timeline as one undoable operation (`memory_timeline_edit`) against the timeline's own revision (`409 revision_conflict`). Every read leaves out the shots whose photo a memory may not hold now (the memories' own rules: an exclusion rule, a receipt or other utility photo, the trash, hidden, archived, not processed, too blurry, under the top of a stack), and frames the rest again, keeping the pan and zoom the person set; a `PUT` naming such a photo answers `422`. A render drops the same shots.
- **Events and trips.** The library groups its photos by time and place into events and trips (`GET {L}/events`, `GET {L}/events/{event_id}`, `POST {L}/events/rebuild`; the job `library_events_build` and a tick every 5 minutes), keeps an event's id when more than half of its photos stay together, and suggests the home place from the night-time photos. Counts, covers and chapters are of the photos a person can see.
- **The library filter has `event` and `trip` terms.** Any library list can be narrowed to the photos of one or more events or trips (their ids); an unknown id keeps nothing; the smart-album rule fields `event` and `trip` (`in`) are served by `GET {L}/rules/schema`.
- **Library settings.** `GET` and `PATCH {L}/settings` serve and change the library's keys (`language`, `home_place`, `holiday_country`, `holiday_subdivision`, `memories_enabled`, `vlm_titles`, `calendar_store_descriptions`, `hide_low_quality`, `body_link`) with their defaults, the shipped language codes and a revision check (`409 revision_conflict`); other code reads them through one reader, `src/services/library/settings.py`.
- **Text on an object is gated by a mode, a deployment ceiling and the profile.** `OP_IDENTITY_TEXT_MAX_MODE` (`off` or `raw`, default `raw`; another value refuses startup) is the highest mode a project may use, and a project with no policy row reads as `off`. A region profile's new `identity_text` field marks its regions as text on an object (the shipped license-plate example sets it) and `text_confident_char_min` is the per-character cut of the confident tier (0.0, the default, means none, which is what ships: the tier did not reach its bar on the public set). For such a profile the detection worker stores no reading while the mode is `off`; every stored reading carries its tier (`partial` or `none`) and the `region_pass` run that read it (codes and counts only); a box serves `text_tier`, `text_reader` (the reader's name), `text_frames`, `text_frames_agree` and `text_vote_id` and no `text*` field while the mode is `off`; and the crops list answers `400 identity_text_off` to `region_text` and `same_text_as`.
- **The groups of text on an object.** `GET identity_text/groups` lists the folded texts of readings of tier `partial` or `confident` in folded-text order (a keyset on `ix_box_state_text`), each with its item count, first and last indexing time and a representative box; a group opens in the crops list with that box's `same_text_as`. No group is served while the effective mode is `off`. The wire descriptions no longer say "confident readings only" or "largest first".
- **The words of text on an object are served.** `GET identity_text/words` answers the label and help line of every mode, match kind and tier and the two sentences of an empty screen (`IdentityTextWords`), so a screen holds no word of its own.
- **A person rule finds the person in more photos.** Creating a person rule starts a search (`sweep_job_id`; `POST {L}/exclusions/{rule_id}/sweep` starts it again, the job `library_exclusion_sweep`, one at a time per rule) for the faces near the person's own: a face at or above the threshold fitted for the library's face model (`arcface_w600k_r50`: 0.30, fitted on LFW alone) becomes a candidate, one just below it only when the person is in a photo within ten minutes, and a face rejected for the person never does; a new face is checked the same way as it is stored, so its photo is covered before it can be listed. `GET {L}/exclusions/{rule_id}/candidates` lists the photos waiting for a decision with their evidence and `POST .../candidates/decide` keeps them under the rule (`forced`, the faces are confirmed as the person's) or releases them (`released`, the faces are rejected), one undoable operation (`exclusion_decide`). Each search and a nightly check (02:00 UTC, which also starts a search for a rule whose person changed) leave a counts-only audit row. A face model with no fitted threshold fails the search with `exclusion_thresholds_missing`.
- **A person rule can find the person without a visible face (off by default).** With the library setting `body_link` on, the search of a person rule also proposes, inside one event, the person boxes with no face in them whose crop vector is as close as the cut fitted for the library's crop model to a person box that holds a face of the person: a candidate with evidence `body`, never a decision, and never a photo a person already decided for the rule. A crop model with no fitted cut fails the search with `body_cut_missing`; `scripts/bench/library_fit_body_cut.py` fits the cut from the library's own face-labelled bodies.
- **Exclusion rules of a photo library.** `GET`, `POST {L}/exclusions`, `GET`, `PATCH`, `DELETE {L}/exclusions/{rule_id}`, `POST {L}/exclusions/preview`, `GET {L}/exclusions/{rule_id}/coverage` and `POST {L}/exclusions/reset` keep a person, a kind of object, a text, a date range, a yearly date, a place or an album out of the views (`hide`), out of what the library makes and sends (`block`), or less likely as a cover (`show_less`). Every library list applies the hide rules in its one query builder, so a count and its list agree; the surfaces that read photos with their own statement apply the same clauses too (the map box and count, a track's photos, the people list, a person's photo count, cover, faces and suggestions, the search suggestions, an album's cover and count, keyword counts, the library summary, the Duplicates groups, the video lists for date rules, and the inference API's searches, clusters and duplicates over the built-in `core` library); a person with no photo in view leaves the people list and a place, album or person whose photos are all hidden is not suggested; a photo's detail names the rules that cover it (`excluded_by`), send to project leaves out and counts (`n_left_out_by_rules`) the photos of block and hide rules, and forgetting a person deletes its rules; while a person rule exists a photo not yet checked for faces is treated as covered. A delete is an undoable library operation (`exclusion_rule_delete`). A yearly date can be given by a holiday name of the library's holiday country: the rule stores the days that holiday falls on (29 years back to 30 ahead) and hides them in every view; no country set, or a name the place lacks, is refused (`422 validation_failed`).
- **Counts agree with the rules, and cost what the rules hide.** The metadata report (cameras, time sources, "with location") counts only the photos in view and is made again when the hide rules change, when a decision under a rule changes, or when a person is merged into a hidden one. The inference API's `GET /query/stats`, `GET /duplicates/stats` and the cluster sizes of `/clusters` leave out the photos a hide rule keeps out of every view. Under a hide rule the timeline's month counts and a list's total, these core counts and the duplicate totals start from the stored totals and subtract the hidden photos, so they cost what the rule hides (about 12,000 plan cost units for a rule hiding 1% of a 100,000 photo library, against about 258,000 for one pass over the library), not the size of the library; the decisions of all the rules of a view are read in one probe, so a page under 20 rules costs a fortieth of what it did.
- **The exclusion screens are told the words.** `GET {L}/exclusions` answers `options`: the label and sentence of each level and kind of subject, and the label of each kind of evidence and result of a search, in the order a screen lists them; the contract names every code with its words.
- **Things in a photo library.** The config kind `meaning_set` (document `default`; `GET`, `PUT` and `DELETE /curation/projects/{project}/meaning_sets/{name}` and `.../meaning_sets/schema`) holds a library's things: a name, a kind (`theme`, `event_kind`, `utility`, `setting`), labels per language, 2 to 5 phrases, up to 3 contrast phrases, thresholds per image model and guards; at most 300. A photo matches a thing when its best phrase scores at least the thing's threshold for the library's image model, above its contrast phrases, and its guards hold (the rule is `src/domain/meanings.py`). `GET {L}/meanings/status` says whether things are on (derived from the document and the image model, never stored) with a sentence that says why not, `GET {L}/meanings` lists the things that hold photos with their counts and group headings (each item serves `threshold`: `measured` or `phrase_floor`), `GET {L}/meanings/{meaning_id}` is one thing, `GET {L}/meanings/{meaning_id}/photos` lists its photos through the library's filter and views, `GET {L}/photos/{photo_id}/meanings` lists what one photo was recognised as, and `DELETE {L}/meanings/{meaning_id}/photos/{photo_id}` takes a wrong match away as one operation that undo brings back (a re-run of the build leaves it removed). A typed search that equals a thing's name, label or phrase adds that thing's best photos (up to 200) to the fused list, inside the filter and views. `utility_clause(on)` keeps utility photos, and photos the build has not looked at, out of created outputs while things are on. Nothing writes matches yet (the build is a later lane): every reader answers "nothing matched" and the status answers `off` until a document and a build exist.
- **An opt-in line reader for text on a marked object.** A region profile's `text_recognizer` (`ocr`, the default, or `line_reader`) with `text_line_reader_model` and `text_line_reader_version` makes the engine's `ocr` branch read each region cut as one line with a dedicated model instead of the text detector and recogniser. The model is the `identity_text_reader` Triton model, built by `./openprocessor models install --only identity_text` (in no tier's default list; the weights' training data are not stated by their publisher, see `ATTRIBUTION.md`). The engine's plan carries it as `ocr.line_reader`; the answer uses the same six `ocr_*` tensors, one row, with the picture's corners as the box. `GET /config/vocabulary` serves `text_recognizers[]` and `ocr.line_reader_models[]`.
- **Wire models of exclusions, stacks and assisted culling.** `src/schemas/curation/library_curate.py` holds the request and answer models of the curate routes (typed exclusion subjects, rules with coverage and candidates, stacks, the culling profile, suggestions and apply); `contracts/` carries them; the exclusion, stack and culling routes serve them.
- **Stacks of near-copies.** A group of exact copies and near-copies of the current image-level duplicate run is one tile on the library timeline (the filter term `collapse_stacks` is on there by default; albums, the trash, search and the photos an action selects are never collapsed), with `stack_size` and the `stack` badge. The photo that stands for a stack is the one a person picked, else the best by fixed tiers (a screenshot or document last, sharper faces, fewer clipped pixels, a larger face, a sharper picture, more pixels, an earlier capture, the lower key), stored after each run in `near_dup_groups.auto_top_key`, each step served as a reason. `GET {L}/stacks`, `GET {L}/stacks/{group_id}`, `POST .../top` (kept by every re-run, one live pick, 409 on a stale revision, operation kind `stack_edit`, whose undo brings back the pick it replaced), `POST .../keep_top` (the others to the trash in one undoable act, no source file touched), `POST {L}/stacks` and `DELETE {L}/stacks/{group_id}` (a stack by hand through the Duplicates page's verdicts, each an undoable `stack_edit` operation; 422 `stack_too_large` above 30 photos; the next run keeps both). A hidden photo is in no stack and no count. There is no burst stack.
- **Assisted culling.** `GET` and `PUT {L}/culling/profile` (the config kind `culling_profile`: `blur_max`, `exposure_max`, `duplicate_of_top` and one weight per tier, 0 turning a tier off; its JSON Schema is served), `GET {L}/culling/suggestions` (picks and rejects with the reasons and the values measured: a screenshot or document, a blurry photo, a near-copy of a stack's best, the best of a stack) and `POST {L}/culling/apply` (one undoable operation; a mark a person set is never overwritten; at most 200 photos). Saving the profile ranks every stack's stored top again in the background (job `library_stack_rank`). Nothing is refitted and nothing is applied without a person.
- **The library filter has `collapse_stacks` and `quality` terms.** `quality` is `low` (below the profile's `blur_max`) or `ok`; the timeline leaves it out unless the library setting `hide_low_quality` is on, which keeps only `ok`. A photo with no measured sharpness is `ok`.- **The installer takes the data folder and the photo folder.** `--data-dir DIR` (`OP_DATA_DIR`) and `--source-root DIR` (`OP_SOURCE_ROOT_HOST`) write `OP_DATA_DIR` and `OP_SOURCE_ROOT_HOST` to `.env` and `.install/managed.env`, so an unattended install needs no hand edit. Both must be absolute paths (exit 2 otherwise). The installer creates the data folder the way `./openprocessor start` does (`postgres`, `valkey`, `store/landing`, the store owned by uid 1000, and the refusal to start empty over a volume that holds data). An option wins over what is in `.env`; without it a re-run or upgrade keeps the recorded value, and a value you wrote yourself.
- **`GET {L}/photos/{image_id}/neighbours` answers a window of photos in one request.** It takes `reach` (1 to 25, default 1) and answers `before` and `after`, each a list of photo ids nearest first, in place of `previous_image_id` and `next_image_id`. A list the filter describes (and a smart album) reads one `LIMIT reach` statement per direction and dated segment on the order's index; a search is ranked once and sliced around the photo; a track slices its photos-along list. The viewer's full-width filmstrip needs up to 15 photos each side, which took about a dozen chained reads (each re-ranking a search) before.
- **A library imports the sidecars OpenProcessor exported, as claims, and only into another library.** An exported XMP sidecar now names its maker (`xmp:CreatorTool` `OpenProcessor`) and the library it came from (`xmp:Identifier` `openprocessor:<library id>`). The capture reader no longer merges such a file into the photo's read values: it returns its time, position, title, caption and keyword paths apart (`exported_edits` in the capture document; the generated capture cases hold Rust to the same rule). When a library ingests a photo as new, `exported_edits` becomes claims of the `import` actor in one operation (`sidecar_import`, listed and undone like any library operation) and the keywords become keyword tags; a person's later edit still wins. Each photo's import has a deterministic operation id (project, photo and a digest of the edits), so a second import of the same photo and edits writes nothing and one left open by a failure is finished by the next call; the import runs after the ingest's commit, retries a database failure twice and then raises it. A sidecar that names the importing library itself is ignored, a photo the library already holds is never read for a sidecar again, and source folders are never written. A sidecar another tool wrote keeps the XMP convention (its values beat the embedded ones, as read values). The sidecar round trip of the chapter gate (`scripts/bench/library_roundtrip.py`, `library_metadata_parity.py roundtrip`) now compares library A with a fresh library B that imported A's export, checks that B read nothing from a sidecar and that A's source folder is byte-identical.
- **A photo's detail names the size and kind of each of its files.** `GET .../library/photos/{image_id}` answers `file_size_bytes` and `file_format` for the photo's own file and `size_bytes` and `format` for every other file of its bundle (a RAW beside its JPEG, an edited render, a Live Photo clip, a recipe, a sidecar), so the info panel lists every file with its name, kind and size and a download of each as stored (`.../files/{role}` for a member, the original's file URL for the photo's own).
- **The front can read the JPEG a camera RAW carries.** `op_media::preview::read_embedded_jpeg` asks the ExifTool pool for the file type found in the content (a `.TIF` of a Phase One back is an `IIQ`, a plain TIFF or JPEG is no RAW) and the sizes of `JpgFromRaw`, `PreviewImage` and `OtherImage`, then fetches only the largest and checks it is a JPEG of the stated size. A RAW with none is refused by name and reason. This is the first step of making a lone RAW a photo.
- **`raw_preview`, a new call of the front, keeps that picture once per RAW.** `POST /internal/photo-path/v1/raw_preview` (`project_key`, `keys`) hashes each RAW, finds `projects/<key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg` in the store or makes it with the ExifTool pool, and answers the key, the size and whether this call made it. A file that ExifTool does not read as a camera RAW is `not_a_raw`, a RAW without a JPEG `no_embedded_jpeg`, each with the format and the reason. The key rule is in `derived_key_cases.json` and held in both languages.
- **The engine decodes the picture inside a camera RAW.** `decode_input` (`src/services/curation/raw_preview.py`) is the one place that decides what the frame engine is given: for a file whose name is a RAW candidate it reads the kept picture (or asks the front's `raw_preview` once) and passes those bytes, for anything else the photo as before. Both callers of the engine use it, so ingest, thumbnails, crops, embeddings and faces of a lone RAW all come from its embedded JPEG while the RAW stays the original. A RAW that gave no picture fails its photo with the new kinds `not_a_raw` or `no_embedded_jpeg` and the file's name; a front that cannot answer is the transient `engine_unavailable`. `PhotoPathClient.raw_preview` is the client call.
- **A lone camera RAW is a photo of a library.** A library's photo queue now also lists the camera RAW candidates (`src/domain/raw_formats.py`: the ExifTool RAW formats, and `.tif`/`.tiff`, which only their content can tell), and leaves out a RAW that has a still of the same stem beside it (that RAW stays a member of the still's photo, as before). The front decides by content: a lone RAW becomes a photo from the JPEG inside it with the RAW as its original; a TIFF that is no RAW is decoded as the TIFF it is; a file ExifTool does not read as a RAW, or a RAW with no embedded JPEG, ends as a terminal failure named by file with the kind `not_a_raw` or `no_embedded_jpeg` (listed with the run's failures) and stays an orphan of the media pass. The media pass records a RAW that is a photo of its own as neither a member nor an orphan, and removes the orphan row it left before the photo existed. The media pass lists all the RAW suffixes (it listed eight) and `.x3f` is a RAW.
- **The metadata parity harness scores a lone RAW like any photo.** `library_metadata_parity.py fields` compares a lone RAW's fields with the photo the product serves for it (ExifTool reads the RAW itself, so both sides read the same file), and a RAW that carries no JPEG (`no_embedded_jpeg`) is reported apart as `not_served_by_design` with its suffix counts, left out of the bar and of the minimum sample (`files`; `reference_files` counts every file read). A RAW with a picture that the product did not serve still fails the bar.
- **Erasing a camera RAW erases the picture kept for it.** An erased photo whose name is a RAW candidate (`src/domain/raw_formats.py`) leaves a `rawpreview:<sha256>` entry in the erasure job's pending list, and the file step removes `raw_previews/<xx>/<sha256>.jpg` through `forget_derived` (`paths`). The chunk's one statement now also reads each photo's content hash.
- **Place names are loaded on an install.** `./openprocessor places install [--force]` fetches the GeoNames data (CC BY 4.0) and loads it with the existing loader; the installer runs it once after the health check and warns `places: not loaded` (without failing) when the network is missing. Until a data set is loaded the place job never starts and the library summary (`GET {L}`) serves `places_data_set: null`; once loaded it names the version (`geonames-<date>`). The API image now carries `scripts/library/`.
- **The installer takes the data folder and the photo folder.** `--data-dir DIR` (`OP_DATA_DIR`) and `--source-root DIR` (`OP_SOURCE_ROOT_HOST`) write `OP_DATA_DIR` and `OP_SOURCE_ROOT_HOST` to `.env` and `.install/managed.env`, so an unattended install needs no hand edit. Both must be absolute paths (exit 2 otherwise). The installer creates the data folder the way `./openprocessor start` does (`postgres`, `valkey`, `store/landing`, the store owned by uid 1000, and the refusal to start empty over a volume that holds data). An option wins over what is in `.env`; without it a re-run or upgrade keeps the recorded value, and a value you wrote yourself.
- **Core ingest is answered by the Rust front, on the core library.** `POST /ingest` and `POST /ingest/batch` (and the `/v1` twins) read the upload in the front and ingest into the built-in `core` library: the same recipe as every project, with the deployment's core encoder (`OP_CORE_ENCODER`) and the request's `enable_*` switches deciding which branches run (a switch that is off computes and stores nothing; all off stores the photo bare). A client's `image_id` is the photo's source identifier, `metadata` and `image_path` are kept in `client_metadata`, a duplicate's `existing_image_path` is the stored photo's path, else its client id, `embedding_norm` is `1.0` when a frame vector is stored and `0.0` otherwise, and near-duplicate candidates for a whole request come from one statement. The routes left the Python OpenAPI (`contracts/openapi/core.json`) and are listed in `contracts/json/front_routes.json`; `docs/design/curation_api_contract.md` describes the request and answer. `POST /ingest/directory*` is now the bulk-ingest run of the core library (`directory_ingest` job removed): `recursive=false`, `max_images`, `skip_duplicates=false`, `defer_heavy_ops=true` and a switched-off `enable_*` answer `422 core_directory_parameter_unsupported`.
- **Trash, restore and erase for videos and GPS tracks.** `POST {L}/videos/trash`, `/videos/restore`, `/tracks/trash` and `/tracks/restore` move videos and GPX tracks in and out of the one trash (each is an operation in `GET {L}/operations` that its undo takes back); a track read from a video goes with its video (`422 embedded_track`). `GET {L}/trash?kind=video|track` lists them with the days left, and `POST {L}/trash/empty` counts and erases photos, videos and tracks in one job (`confirm_count` is the three counts together); erasing a video removes its row, its embedded track points and its prepared playback files, and a source folder is never touched. Revision `0019f_media_trash`.
- **An erased file does not come back from its source folder.** Erasing a photo, video or GPX track whose file sits in a read-only source folder records the file's SHA-256 and size (nothing else) in the project; the folder walk (`POST /ingest/batch`, answered as a duplicate) and the source scan skip it. An upload of the same file adds it again on purpose and clears the record.
- **A photo keeps the position a track gave it.** Erasing a GPS track never changes a photo that was geotagged from it: the position is the photo's own data, the geotag still undoes, and clearing positions stays a separate edit of the place.

- **XMP sidecar export of a photo library.** `POST {L}/sidecars/export` starts job `library_sidecar_export` (pausable, in lists of 512, one at a time per project) that writes a standard `.xmp` file for every photo a person edited, or for the selected photos: capture time with its offset, position under the project's location policy, title, caption and keywords (flat and hierarchical). The files are made by ExifTool in the Rust front (the new internal call `sidecar`), never by a hand-written serializer, and kept under the project's derived folder as `sidecars/<root name>/<relative path>.xmp`; originals are never written and a sidecar beside the original is refused (`409 sidecars_beside_disabled`). The store accepts the `sidecars` and `video` kinds of derived files, so erasing a photo removes its sidecar.
- **The map of a photo library.** `GET {L}/map` and `GET {L}/map/cells` serve the library's photos in grid cells from the position after its edits and geotags, inside the library filter, with the same location-policy rules as the project map.
- **Search of a photo library.** `GET {L}/search` finds photos by the words typed (title, caption, keywords, text in the picture; a quoted phrase matches in sequence), by meaning and by a photo as the example, inside the library filter; a photo below the search floor of the library's image model is left out, so a word with nothing to show answers fewer photos, not the nearest ones. `GET {L}/search/suggest` says what a typed prefix could mean. The `place` and `text` filters are served; a `person` filter still answers 400 until the people lane.
- **Marks, picks, archive, trash and the operations list of a photo library.** `POST {L}/photos/annotations` sets favourite, pick, archive or hidden on a selection (named photos, a filter, or both) as one operation; `POST {L}/photos/trash` and `/restore` move photos in and out of the trash; each answers what it changed and an `op_id`, and a selection above 200 photos runs as job `library_bulk_op` that survives a kill. `GET {L}/trash` lists the trash newest first with the days each photo has left (30 days), `POST {L}/trash/empty` counts the photos, detected objects and faces it would erase (and the copies a trained model keeps), asks for the count back (`409` when the trash changed) and starts job `library_trash_empty`; the daily tick `op.periodic.library_trash_expire` erases what outlived the retention. `GET {L}/operations` lists the library's operations with a served sentence each and `POST {L}/operations/{op_id}/undo` undoes one (a later edit of the same photo is kept). Library operations keep their own history (1,000 multi-photo and 5,000 one-photo), so labelling batches never push them out.
- **A video the browser cannot play is converted on the server's graphics card.** `GET {L}/videos/{video_id}/playback` decides from what the browser can play (the file itself, a remux, or an HLS transcode) and `POST` starts or joins the preparation; `GET {L}/videos/{video_id}/remux` and `.../hls/index.m3u8`, `.../hls/{name}` serve the prepared files. The transcode (job `library_video_transcode`, queue `media_transcode`) writes H.264 with NVENC, tone-maps HDR to SDR and writes a complete VOD playlist before ffmpeg starts, so a player starts from 0 with the true duration.

- **A library follows moved and deleted source files.** Job `library_source_scan` (and its hourly tick `op.periodic.library_source_scan`) walks each source folder root of a library: a photo whose file moved inside the root (same SHA-256) is repointed with its items and labels kept, a photo whose file is gone becomes `missing`, and one whose file is back becomes `present` again. A root that is unreachable, or lists no files while its photos are present, changes nothing and is reported as `root_unmounted`, so an unplugged drive never empties a library.

- **Albums of a photo library.** `GET/POST {L}/albums` list and make albums (the served Favourites album first, then the albums with the most photos), `GET/PATCH/DELETE {L}/albums/{album_id}` read, rename, describe, set the cover or the sort (`409 revision_conflict` on a stale `expected_revision`) and delete an album (its photos stay; undo brings it back), `GET {L}/albums/{album_id}/photos` pages the photos in the album's sort (by hand, oldest first, newest first), `POST {L}/albums/{album_id}/photos` and `/photos/remove` add and remove a selection as one operation (more than 200 photos run as job `library_album_members`), and `POST {L}/albums/{album_id}/photos/reorder` moves photos between two others, writing only the moved photos. The Favourites album follows a heart at once and answers every change with `409 read_only`. Revision `0019d_album_position_index` adds the index an album page in the person's order reads.

- **People of a photo library: the list, a person's page, its faces and the review band.** `GET {L}/people` lists the people with at least one photo (a person's `photo_count` is kept as its photos change, so the list pages on an index), `GET {L}/people/{person_id}` serves one person with its face counts, `GET {L}/people/{person_id}/faces` and `/suggestions` page its faces and the faces waiting for a yes or a no, and `GET {L}/faces/{face_id}/thumbnail` serves a face crop. A merged person answers as the person it was merged into; a forgotten one is 404. Merging two people, or undoing a merge, moves their faces and photo counts to the right person.

- **Name, hide, merge and split the people of a photo library.** `PATCH {L}/people/{person_id}` names a person, hides or unhides it and sets its cover (one of its own faces), checked against the `revision` you saw (`409 revision_conflict` when it changed); `POST {L}/people/merge` merges people into one, `POST {L}/people/{person_id}/split` moves chosen faces to a new person, and `POST {L}/people/{person_id}/faces/confirm` and `/reject` answer "same person?" for a face. Each is one operation that `POST {L}/operations/{op_id}/undo` takes back (undoing a merge gives each person its faces again, even after a grouping run), and a person whose forget is running answers `409 in_use`. A merge, an undo of a merge and a grouping run on the same person now wait for each other instead of leaving a lock cycle to the database.

- **Forget a person.** `POST {L}/people/{person_id}/forget` with `dry_run` counts the faces, photos and smart-album rules the person (and the people merged into it) holds, and says nothing stays as training data of a model (`kept_for_models` is empty for a person; `n_memories` is 0 until memories exist). Without `dry_run` it needs `confirm_count` (the face count shown; `409 confirm_mismatch` when it changed) and starts the erasure job (`library_erasure`, subject `person`): the faces and their vectors and files go, the photos and their other faces stay, the smart albums that named the person stop matching, and the person answers `404` afterwards. A person being forgotten answers `409 in_use` to edits.

- **The inference API's stored routes are answered from one built-in library, `core`.** `core` is a reserved photo library created when a server starts (never listed among a person's projects, never created, renamed, paused, cloned into or deleted by a person; its frame, item and face spaces follow `OP_CORE_ENCODER`). `POST /search/image`, `/search/text`, `/search/face` and `/search/object` search its vector spaces (a hit below `min_score` is cut; a photo in the trash is never a hit) and `POST /search/ocr` searches the text read from its photos. `GET /query/image/{image_id}`, `GET /query/stats` and `DELETE /query/image/{image_id}` read and erase it. An `image_id` is the identifier the client sent when it sent one, else the 32-hex content id.
- **A region box can carry a vote's result.** The box wire (`region_boxes[]` of an item, and a test-run candidate) gains `text_tier`, `text_frames`, `text_frames_agree` and `text_vote_id`, all `null` until the text vote of a later change fills them.
- **Wire models of text on an object.** `src/schemas/curation/library_identity_text.py` holds the models of `GET` and `PUT identity_text/policy` (modes `off` and `raw`, the ceiling, the effective mode, retention, `expected_revision`), `GET identity_text/groups`, `POST region_text/reread`, `POST region_text/vote` (both answer a job reference) and `GET region_text/runs`, exported in `contracts/openapi/library_models.json` and `contracts/ts/libraryWire.ts`. Only `GET identity_text/groups` and `GET identity_text/words` are served so far.

- **Wire models of the create phase.** Pydantic models and generated TypeScript for events, the library settings (`language`, `home_place_suggestion`), calendar accounts, holidays, memories (`mood`, the kind `period`, `meanings`) with their slideshow timeline, featured photos, music tracks, renders (state `stale`, `410 render_stale`) and things (`MeaningItem`, `MeaningPage`, `MeaningStatus`, `PhotoMeaning`) are in `src/schemas/curation/library_create.py` and `contracts/ts/libraryWire.ts`. No route serves them yet.
- **Music and slideshow renders.** An optional render image (`openprocessor-library-render`, compose profile `render`, queue `media_render`, FFmpeg from the distribution with free codecs only) turns a memory's timeline into an MP4: the engine cuts each shot's picture, FFmpeg's graph does the pan and zoom, dissolves and captions, and Pillow draws only the cards on an empty canvas. A default track is chosen by the memory's mood, then the closest length (`pick_track`); a starter set of six CC0 tracks is fetched on first use against pinned checksums; Beat This! (MIT, CPU) finds each track's beats (job `library_music_analyse`). The job `library_render` drops every shot whose photo is no longer eligible, encodes with NVENC when the worker's self-test proved it and libx264 otherwise, and writes the file atomically; `Render.encoder` serves the encoder that ran. The job `library_render_sweep` (a tick every ten minutes) marks renders stale when a photo is no longer eligible or an erased photo's member row is gone, and deletes their files; revision 0020 gains the partial index `ix_renders_file` for its walk. A track licensed `public_domain` no longer gets a credit line on the end card. The music routes: `GET` and `POST {L}/music` (multipart upload with its licence; `cc_by` needs its attribution; at most 64 MiB and 500 tracks), `DELETE {L}/music/{track_id}` (a starter track stays) and `GET {L}/memories/{memory_id}/music/suggested`; the timeline route now serves the `beats` of its track. The render routes: `POST {L}/memories/{memory_id}/renders` (queues the render with the default track and its credit), `GET {L}/renders/{render_id}` (status, encoder, file URL; `stale` as the rules stand at the read) and `GET {L}/renders/{render_id}/file` (byte ranges; `410 render_stale` queues the sweep).
- **Connect a Google calendar to a photo library.** `POST {L}/calendar/accounts/google/start` and `/complete` sign in with Google's OAuth 2.0 (PKCE, the loopback redirect to Cropwright's port, or the address pasted back from another browser); `GET {L}/calendar/accounts` lists the accounts and says whether the Google client is set up; `DELETE {L}/calendar/accounts/{account_id}` revokes the grant and deletes the secret (`purge` also deletes the entries and matches, `dry_run` counts first). Only the refresh token is stored, encrypted under the Fernet keys of `secrets/library/token_key` (the installer makes it; `OP_LIBRARY_SECRETS_DIR`), never in a log or an error body. A reconnect is `start` with `account_id`. Every 15 minutes (`op.periodic.library_calendar`) and on `POST {L}/calendar/accounts/{account_id}/sync` the job `library_calendar_sync` reads each account's switched-on calendars (`GET`, `PATCH {L}/calendar/accounts/{account_id}/sources`): a full pass, then Google's sync token, deleted entries removed, a 410 starts over, rate limits are retried with backoff, and a revoked grant sets `needs_reauth`, writes a `calendar.needs_reauth` event and stops. `GET {L}/calendar/events` lists the entries that start in a window, recurring ones expanded, a private title masked. The accounts answer carries the served words (`labels`). Revision 0020 gains `calendar_accounts` one Google account per person (the OpenID `sub`, `provider_subject`), `calendar_events.recurrence` and two indexes. The sign-in asks for `openid` and verifies the identity token with `google-auth`; Google's revoke (disconnect, a refused sign-in, a failed store) is never sent while another stored account holds the same person, because it would end that connection too. Turning the library setting `calendar_store_descriptions` off deletes the descriptions already stored, in the same write.

### Removed

- **The hourly database dump of the periodic worker, and `OP_DB_BACKUP_INTERVAL_H`.** The schedule is set per backup target on the Backup page; a start with the old variable set is refused with that message. The periodic worker no longer mounts the database owner's password or the dump folder.

- The search service is gone from the code: the OpenSearch client, the visual-search service, the project guard, `OCCFinalConflictError` and the log filter for its outages. `GET /health` no longer lists `services.opensearch` or an OpenSearch volume in `services.disk`; `GET /curation/health` and `GET /curation/global-status` no longer carry the `opensearch` field (`status` is `down` while the database does not answer).
- `GET /clusters/stats/{index}` serves `clusters` and `total_clusters` in place of `opensearch_clusters` and `total_clusters_in_opensearch`. The bulk-ingest preview no longer carries `opensearch_bytes` and `opensearch_bytes_per_image`. `OP_DASHBOARDS_URL` and `OP_DASHBOARDS_PORT` are refused at startup with the other search-service variables (there is no Dashboards link in `GET /settings`). The metrics `op_occ_retry_count` and `op_occ_final_conflict` are removed (nothing counted them after the global person index went). `scripts/bench/replicate_items.py`, `scripts/bench/export_project_embeddings.py` and the `core` mode of `scripts/research/near_dup/live_ingest.py` are deleted, and the baseline suite and `run_baseline.py` no longer take `--opensearch-url` or `--skip-settle`.
- Photos in the old core indexes are not carried over: the migration `0019h_drop_core_globals` deletes the project-less cluster and near-duplicate rows and drops `image_contents`; send those photos again (wipe and re-ingest).
- The command `./openprocessor faces purge` and the new `scripts/purge_text_data.py` (replacing `scripts/purge_ocr_data.py`) run one erasure job per project (subjects `faces_all` and `text_all`): chunked, resumable, audited with counts only; the queue's workers must be running.
- **The Python `/ingest` routes and the `directory_ingest` job.** `skip_duplicates=false` on `POST /ingest` and `POST /ingest/batch` is refused `422 core_duplicates_not_reingested` (the core library keeps one copy per content hash and fails loudly instead of silently not storing; erase the photo first). Only the extensions the upload receiver accepts are ingested, as before for uploads (fail closed). Photos already in the old core indexes are not carried over; send them again.

- **`cluster_id` and `cluster_distance` of `GET /query/image/{image_id}`.** The `metadata` object no longer carries them: `core` has no cluster run, so they were always empty.
- **The combine request's `dedup` field.** A byte-identical photo is always merged into the first source's copy; a request that sends `dedup` (`content_hash` or `none`) is refused with 422. `dedup_iou` stays.
- **`POST /persons/cluster` no longer takes `similarity_threshold` and `min_faces_per_person`.** The thresholds are measured constants of the product and a client cannot tune them; the request queues the library's grouping run. `GET /persons/cluster` answers from the grouping status: `partition_id` is the id of the grouping job that finished last, `n_persons` the persons that hold a photo, the two thresholds the product's constants, `created_at` the job's finish time, and `404` before the first run.
- **`POST /clusters/train/{index}`, `POST /clusters/assign/{index}`, `POST /clusters/rebalance/{index}` (and their `/v1` twins), `GET /clusters/albums`, and the `global` and `faces` clusters indexes.** They trained or moved an index of a search engine, or read clusters no run produces; the record clusters by runs (`cluster_run` jobs) and `GET /clusters/{stats,balance}/{vehicles,people}` read the serving one. The `TrainResponse`, `AssignResponse` and `ListAlbumsResponse` models leave the contract.
- `OP_HNSW_EF_CONSTRUCTION` and `OP_HNSW_M` are refused at startup (and by the deploy CLI's `.env` check) with the other retired variables: nothing read them. The HNSW build parameters are fields of each embedding space's spec. The unused `hnsw_ef_construction` and `hnsw_m` fields of the curation config are gone.
- **The ONNX Runtime serving fallback of the PE encoders is gone.** `export/build_pe_ort_fallback.sh`, `make pe-build-ort`, the `--platform` option of `export_pe_image_encoder.py` and `export_pe_text_encoder.py`, the text encoder's `--kind` option and its ONNX copy install no longer exist, and `export_pe` of `scripts/lib/export_steps.sh` no longer falls back to them when the TensorRT build fails: it stops with the build log. Every model ships as a TensorRT plan, so Triton needs no ONNX Runtime backend. A repository that still holds a `model.onnx` beside a PE plan keeps working; nothing reads it.

### Fixed

- **The purge of text on objects reaches every claim of a photo and follows a relabel.** The claims that hold a reading are selected by photo: a withdrawn drawn box, the claims of an item a re-detect dropped and those of an item relabelled out of the marked classes are emptied and counted too (the class filter now excludes only an item that exists and was never in the marked classes), the scope is read again in every chunk, and the pause of the region stage is checkpointed before the first chunk so a resumed run lifts the pause it made. A purged typed box keeps the person's decision until a person types again (documented in `docs/CURATION.md`).
- **The detection and VLM workers log through the redacting setup; no error text carries a reading.** Both worker entry points call `configure_logging`, a guard test reads the compose files so a new script is held to it, the mask of a database error's `DETAIL:` and `CONTEXT:` runs to the next field (a reading with a line break), validation errors of claim payloads, box edits and the item filter print no input, and an export's `manifest.json` records that a text filter was used and never its value.
- **A reading from the normal region pass reaches the vote.** The minute tick that starts `region_text_vote` no longer waits for a flag the re-read job set: it compares the highest key of the stored readings (and the latest reader run) with the marks `seen` and `voted` in the project's `region_text_vote_marker` state row, and votes when newer readings have stayed the same for 30 seconds and no item waits for the region stage. A re-read no longer writes the flag. A reading rewritten in place by a re-read moves no key, so it is voted once the region stage has drained.
- **The exclusion rule routes no longer scan the whole library.** `GET`, `POST`, `PATCH {L}/exclusions`, a rule's page, its coverage and the preview count each rule from the photos its kind may cover (through its own index), in one statement with a 2 second budget; over it `n_excluded`, `n_waiting`, `n_waiting_faces` and a preview's `by_surface` values are `null` (unknown). Create and PATCH count after their write has committed.
- **Exclusion rules hold on the surfaces an audit found open.** The core `GET /persons` and `GET /persons/{person_id}` no longer serve a hidden person, a cover or faces from hidden photos, or face counts that include them; `GET {L}/people/{id}` answers 404 for a person a hide rule names and counts only photos in view (merging and editing such a person still work). The album list and its total leave out an album a hide rule names or hides whole; search suggestions no longer offer a class, keyword or text a hide rule names; a track that meets a hidden date or place is left out with its photos; the Duplicates decisions list leaves out a pair with a hidden photo; the core cluster `n_persons` leaves out hidden persons. Send to project applies the rules again when it copies each page, so a rule turned on after the request still counts in `n_left_out_by_rules`.
- **Exclusion rules cannot be undone by another setting or a race.** Deleting a person a rule names answers `409 person_has_exclusion_rules` (forget removes both); switching the location policy to `drop` while a place rule is on answers `409 place_rules_enabled`, and a place rule under `drop` answers `422 location_policy_drop`; a regroup keeps the identity of a person a rule names. The 200-rule cap is counted under the library's rule lock, a second undo of one delete answers `409 already_undone`, and an undo restores the person's decisions made after the delete. A text rule with no word or only negated words answers `422 text_rule_invalid`. Every photo added to a library is written with its pending face-detection records, so the hidden set never misses a photo, and a stored metadata report goes stale when what a rule hides moves. A rule's coverage says why its photos wait (`waiting_note`) while face detection is off.
- **A photo the frame engine can never hold fails alone, and every profile holds the largest photo.** A photo whose reserve is above the whole frame budget, and that the card still refuses, now answers `over_budget` (the photo fails with `decode_failed` and a reason in words: "it needs more device memory than the engine's frame budget holds for one photo"; `huge` says "it has more pixels than the engine accepts") instead of the retryable `gpu_memory`, which a bulk run retried for ever (five batches in a row aborted the run). A card that is only busy with other photos still answers `gpu_memory` and waits. `minimal`, `small` and `standard` write a frame budget of 630 MiB and a pool cap of 727 MiB (were 185 and 282), the engine's own rules for one 100 MP photo, the largest it decodes (`OP_FRAME_ENGINE_MAX_MEGAPIXELS`); a 50 MP photo no longer runs the 282 MiB pool out of memory. `minimal` now counts 1978 MiB for the engine on the card (was 1533). nvJPEG's reduced-scale decode needs the hardware backend of the A100 and H100 class, so it is not an option on other cards.
- **The library worker has the front's address.** `library-worker` had no `OP_PHOTO_PATH_URL`, so every job of the `library` queue that reads a photo's file (the source scan, the metadata scan, sidecar export, send to project, erasure) failed with `EnvError ... OP_PHOTO_PATH_URL: not set`. A test now checks every worker of a queue that calls the front, in the deploy compose and the harness.
- **Videos, GPS tracks and the members of a photo reach a library after its run.** Job `library_metadata_scan` was never started, so `videos_total` and `tracks_total` stayed 0 after a folder source ran. It now starts when a library's photo run ends (one scan per run, a scan already running is left alone) and on the hourly source-scan tick, which also finds media added to a folder that holds no new photo.
- **A new library shows its people on its own.** Only a full grouping run (`library_people_group`) makes persons; the assignment places faces in persons that exist, so a fresh library showed no people until someone called `POST {L}/people/grouping/runs` with `mode: full` by hand, and the faces of someone new never formed a person. A full run now starts when a library's photo run ends and the library has faces but no finished full run, and the assignment tick (every 15 s) starts one for the same case and when 2,000 faces newer than the last full run's read are held by no person (checked every five minutes). It shares the people exclusive group, so a busy group is asked again on the next tick, and a failed run is asked for again once an hour. The run keeps confirmed, named, merged and split persons and refused faces, as a run you start by hand. `scripts/validation/ch4_load_library.py run` waits for the grouping job of a library and reports it with the served people status.
- **A re-run of the installer keeps the install's image repo.** A re-run with `--image-tag` and no `OP_IMAGE_REPO` switched the install to the default namespace and stopped on "not present locally"; it now uses the repo recorded in `.env`, and a given `OP_IMAGE_REPO` still wins. The upgrade's log lines (`postgres is not running ...`) no longer interleave with the backup directory's name.
- **The project view no longer offers Delete or Archive for the built-in library.** `GET /curation/projects/core` served `deletable`, `archivable` as true while every lifecycle call answers `409 project_reserved`; a reserved project now serves `deletable`, `archivable` and `unarchivable` as false.

- **The installer runs compose with the same files as `./openprocessor`.** `setup-openprocessor.sh` passed `docker-compose.yml` alone, so an upgrade of an install with `OP_DATA_DIR` started its postgres for the pre-upgrade dump on a new empty named volume (`<project>_openprocessor-pg`), the dump failed with `role "op_owner" does not exist` and the upgrade stopped. One list, `scripts/lib/compose_files.sh` (base file, dev overlay in a checkout, ingest-focus, faces-off, data-dir, triton-cards, `docker-compose.local.yml`), now serves the CLI, `scripts/setup.sh` and every compose call of the installer, read from the files and `.env` of the install being acted on. An install that already holds a stray `<project>_openprocessor-pg` volume from this fault keeps it: nothing removes it; check it holds no data you need, then `docker volume rm` it. An install older than this release has no `compose_files.sh`: uninstall and rollback ask you to re-run the installer first.
- **A clean install's API starts again.** The API created the built-in `core` library's vector tables as the vector database role, whose secret only `db-migrate` and `jobs-worker` hold, so `api-py` died at start with "the password file cannot be read" and restarted unhealthy. `db-migrate` (which runs before every start and upgrade) now creates `core` and its tables; the API only looks, and while `core` is incomplete `/ready` answers 503 with `services.core_library` naming what is missing and `/live` stays 200. The live harness gives every service exactly the secret files the deploy compose gives its twin (a test compares them), so it can no longer pass what an install cannot run.
- **The item list sorted by class confidence or detector class, and the rows with no value of a nullable sort, read an index.** Migration `0019i_item_read_indexes` adds five partial indexes on `item_state`, built concurrently: class confidence and detector class name each get one index for the rows with a value and one for the rows without, and the detector-confidence walk gets one for the rows without. Before, a first page of those sorts on a large project sorted every matching row. A list filtered by `label_source` alone keeps its exact total and never runs the capped count.
- **Work that meets models still loading waits; it no longer fails photos.** While the Triton models load (a first start, or a model-server restart) the frame engine answers "not ready". A reprocess counted every image of the chunk `failed`, a detect counted each photo `failed`, an open-vocabulary pass stamped each photo `failed`, a dataset import failed chunks and then the job, and a re-index ended on the first batch. Now the engine error leaves the pass and the job waits (a bounded exponential backoff, at most an hour) and runs the slice, chunk or batch again; its progress shows stage `waiting_for_models` with `models_ready` and `models_required`. A model that will not load (missing, wrong size, a failed load) fails the job at once with `model_unavailable` and the model's reason; an engine error while every model is READY still fails with its own text. A request that meets the same state answers 503 with `Retry-After`, and its body now says `models still loading (n of m READY)` with a `models` object.
- **The region worker no longer reads an engine that is not ready as "found nothing".** It waits for the models at start (so the box-vector stage is not switched off for the life of the process because the crop encoder was still loading), claims no crop while they load, and a crop whose detector call meets an unavailable engine stays pending instead of being written as a detector miss.
- **A fresh install no longer reports "unhealthy" while it only loads models.** The `api-py` healthcheck asked `/health`, which answers 503 until the 7 required Triton models are READY, so a first start (about 31 minutes on a loaded host) and an upgrade right after it failed with `container ... is unhealthy` although nothing was wrong. The `api-py` check now asks `/live` and the front's asks `GET /`; readiness is a bounded wait in `./openprocessor start` and the installer (`scripts/lib/api_ready.sh`) that prints `models READY n of m`, ends in "still loading" (exit 2 from `start`, 8 from the installer) at `OP_READY_TIMEOUT` seconds (default 3600), and stops at once with the reason when a model cannot load. `/ready` carries `services.models.required` for the count.

### Changed

- **A release build picks up the OS security updates published since the last build.** Each image's `apt-get upgrade` (or `apk upgrade`) step sits behind an `ARG OS_PACKAGES_REFRESH`, and `scripts/release/build_and_publish.sh` passes the UTC date (or `--os-refresh VALUE`), so a warm build cache re-runs that step once a day instead of replaying an old one. The Trivy allowlist drops the five Triton `linux-libc-dev` entries a fixed package now covers.
- **`GET /query/stats` sizes are exact and fast.** Each size is the logical data size of the project's rows (fixed columns by width, text by length, vectors by dimension), kept as the rows change in the new table `project_data_sizes` (migration `0019g_project_data_sizes`): statement-level triggers with transition tables on `items`, `text_lines` and the frame, item and face vector tables add the change of each INSERT, UPDATE, DELETE or TRUNCATE in one statement, spread over up to 16 slot rows so concurrent writers never wait on one row or deadlock on it. A read sums the slots; index bytes are added only for the vector tables, which a project owns alone. The job `project_size_reconcile` (beat tick every 6 hours) recounts each table of a project in one snapshot, in windows of its key, and adds the difference, so a table made before the triggers is counted at the next tick. The sizes no longer apportion `pg_total_relation_size` of shared tables. On a 10,000-row insert the triggers cost under 6 percent (within the run-to-run noise).
- **An export is named, never addressed by a server path.** `POST /export/yolo` and `POST /export/single_class` answer `export_name` (and `profile_name`), and `GET /export/status`, `GET /export/single_class/status` and `GET /export/datasets` serve `export_name` instead of `export_dir`; `path`, `manifest_path`, `data_yaml_path` and `current_symlink` are gone from every answer. Both export requests take `export_name` instead of `export_dir` (`ExportSingleClassRequest` now refuses unknown fields). `POST /train/start`, `/train/preflight` and `/train/start_campaign` take `dataset_export: {profile_name, export_name}` (null is the current export) instead of `dataset_export_dir`; a path, lineage or campaign field in the body is `422`, and a ref the project does not have is `422 export_not_found` (`export_outside_project` is gone). A dataset import source takes an `export` ref of any active or archived project instead of a path. The trainer records `lineage.export` (the name) in the run manifest instead of `lineage.export_dir`; the bake-off and run retention read the names and the queued folder. Old runs' lineage and old trainer manifests are not read: wipe and re-ingest.
- **The photo list, the photo page, the map and the photo table read the new store.** A filtered page is never cut short (the item filter is a semi-join inside the page statement), the total stops at 10,000 and says so (`total_capped`, `total_unknown`, `index_capped` on the locate answer), and `join_truncated` is gone from `GET /images`, `GET /table` and the map cells. The unlabelled-count sorts are always offered; `422 image_counts_not_ready` is gone.
- **The region pages and the training cohorts say what their counts are.** `GET /regions`, `/regions/training_candidates` and `/regions/suspected_false_positives` carry `total_capped`, `total_unknown`, `total_rows_capped` and `total_rows_unknown` (a count stops at 10,000; one that did not finish, or a fuzzy `text` search that read its candidate limit, is `unknown` and never a number); `rows_truncated` is gone, every matching box of a page item is a row; pages come newest item first. `GET /training_cohorts` rows carry `count_capped` and `count_unknown` (`count` is null when unknown); `GET /training_cohorts/summary` cohorts carry `total_capped` and `total_unknown`, and each row's `counts_unknown` lists the cohorts whose per-class counts ran over their budget (their `counts` entry means nothing).
- **`text` on `GET /regions` is a fragment of 3 or more characters** unless `text_match` says otherwise (shorter answers `400 text_too_short`), and `cluster_uid` on `GET /regions` answers `400` until the cluster reads move to the record store.
- **Photo card counts follow the stored per-photo counts, not `include_test`.** They exclude held-out and set-aside items (plan 15a), so a card no longer changes with `include_test`; `label_state` and `in_holdout` read the same counts.
- **`near_dup` on `GET /images` answers 400 until the near-duplicate tables are moved**, and a card serves `near_dup: null` (lane S5 restores both).
- **Ingest writes the record store.** A commit group of photos is one PostgreSQL transaction or nothing: each new photo's row (its key, size and hashes from the file; its size, orientation frame and decode route from the engine), its objects as items with one detection row each (naming the analyser of the detector that found the box), its derived-files and capture rows, the vectors of its items and its whole frame (or the reason one is missing), the analysis ledger, the near-duplicate pending marks and one `crop.created` event per new item. Ingest writes no search document, so there is no half-stored photo to repair: the same bytes again answer `duplicate` (by SHA-256 on the project's photos), and a photo whose commit failed is stored whole by the retry.
- An engine answer without the orientation `frame` (1 to 8) fails its photo with `decode_failed`; the frame is never read from EXIF in Python.
- The `crop.created` event carries the photo's `image_id` instead of its `image_path`.
- Ingest into a project created before the record store answers 409 `project_predates_record`: create a new project and ingest again.
- A new project gets one vector table per embedding space when it is created, made by the `op_vector` database role; a project made before the record store gets none.
- `GET /curation/projects/{project}/ingest/status`, `POST .../ingest/path_lookup` and `GET .../ingest/region_drain` read the stored photos and region results instead of the search index. The path lookup finds photos by the identifier their ingest request named (`source_identifier`); the store keeps no server path, so a path ingest that named no identifier is not found there (its bytes still answer `duplicate`). A failure answers 503 `database unavailable`.
- The `source_backfill` job reads and writes the record store: the `capture` step reads the capture data of every photo that has none and stores it with its ledger entry; the `location_purge` step rewrites the stored positions a page of photos at a time.
- A dataset import that carries labels answers 409 `import_labels_not_moved` until import labels move to the record store; an import without labels ingests its photos as an upload does. The release walk skips its dataset import and combine phases with that reason while the refusal stands.
- The ingest routes no longer schedule the open-vocabulary pass for new photos; it returns on the record store.
- A dataset import accepts a path under the export root of any project of the deployment (`<projects data root>/<slug>/exports/`), not only the importing project's own, so an export written by one project can be imported into another (read-only; symlinks are resolved first and `..` is still refused). Before, it answered 422 `dataset_path_not_allowed`.
- A Celery job can import `scripts.*`: the `api` image stage sets `PYTHONPATH=/app` (dataset import failed with `No module named 'scripts'` in the jobs worker).
- **The float-input OCR models are gone.** `paddleocr_det_trt` and `paddleocr_rec_trt` had no caller after `ocr_pipeline` was deleted, yet Triton loaded them (the recogniser holds 11.5 GB of card memory). The compose files, the model groups, the export scripts and `make load-ocr-models` build and load only `paddleocr_det_trt_uint8` and `paddleocr_rec_trt_uint8`, and the exporters have no `--uint8` flag (every build is the uint8 one). A region profile, or `OCR_DET_MODEL` / `OCR_REC_MODEL`, naming an OCR model whose `x` input is not `TYPE_UINT8` is refused (`ocr_model_unusable`; `/ready` names the model). An existing install can delete `models/paddleocr_det_trt/` and `models/paddleocr_rec_trt/1/`; `./openprocessor models install --only ocr` builds the uint8 pair.
- `POST /ingest/directory` ingests a folder where it lies and no longer reads a photo in Python: each file is described by its key (hashes from the Rust front, one call per batch) and the engine reads it by that key. A folder outside every configured source root (`OP_SOURCE_ROOT` and the `OP_SOURCE_PATH_ALIASES` entries) is refused with a 400 that names the roots; before, any readable folder was accepted. The core duplicate check and claim work from the file's hashes, not its bytes.
- The frame engine is Rust (`native/frame_engine`). The Python engine (`frame_engine/`) is removed.
- Uploads are received by the Rust front and kept in the store by content hash, no longer in the
  project's upload folder. The upload folder now holds only dataset-import copies and photos
  uploaded before this change.
- **The frame engine's smallest sizes hold a 26 MP photo.** `minimal`, `small` and `standard` write a frame budget of 185 MiB and a pool cap of 282 MiB (were 64 and 64), which refused photos whose colour table or frame did not fit; `docker-compose.yml` passes `OP_FRAME_ENGINE_POOL_MIB` and `OP_FRAME_ENGINE_LANES` with the other three sizes, and `gpu plan` counts the decode lanes' buffers.
- **Every photo goes through the frame engine.** The API no longer decodes a photo and has no host
  decode path to fall back to.
- **A project can run several detectors.** Its ingest profile lists them, and each box keeps the name
  of the detector that found it.
- **Derived files are in the store.** Crops, thumbnails and renditions are written by the engine into
  the store and read from there; there is no crop cache.
- **Detector failures are listed per detector**, not as one failure for the photo.
- **The stored `/persons` routes are served from the built-in `core` library.** They keep their paths and fields, and read the library's own people: `person_id` is now the person's uuid (photos sent before are not carried over; send them again), `GET /persons` lists the persons that hold a photo, most photos first, with true face counts, `GET /persons/{person_id}` lists at most the first 1,000 faces with the true `face_count` (`quality_score`, `is_reference`, `indexed_at` and the box are real values; `image_id` and `image_path` follow `/query/image` (the client's own string, else the content id; the `image_path` the client sent, else that id), `indexed_at` is the photo's creation time; `reference_thumbnail` and `thumbnail_b64` are the stored face crop as base64, read from the store with no engine call, and null only while no crop of that face has been stored, which the library route `GET {L}/faces/{face_id}/thumbnail` does on its first request), `PUT /persons/{person_id}/name` and `POST /persons/merge` are the library's undoable operations and answer the face counts, and `DELETE /persons/{person_id}` queues an erasure job and answers `202` with the counts known before it and a `job_id` (`delete_faces=false` keeps the faces, which become unassigned). A person that is unknown, deleted or forgotten answers `404` (it used to answer `200` with `status: error`).
- **`/clusters` reads the library's serving clustering run.** Only `vehicles` and `people` exist (`global` has no run to read and `faces` answers `400` like it). `cluster_id` is the cluster's display number in the run, and a run made in the other encoder's space is never served. `GET /clusters/stats/{index}` describes the run's clusters of that category (`faiss.is_trained` is true while a run serves, `trained_at` is when it finished, `empty_clusters` is `0` because a cluster of a run is never empty, `opensearch_clusters` lists the 100 largest). `GET /clusters/balance/{index}` advises a new run when the largest cluster is over 10 times the smallest or when the items outside the run exceed half of those inside (`vectors_since_training` counts them). `GET /clusters/{index}/{cluster_id}` pages by a keyset walk with `page * size` at most 10,000 (a deeper page is `400`); `cluster_distance` is the cosine distance to the nearest prototype and `score` the detector's confidence. A request with no run answers `status: error` instead of a made-up number.
- **`/query/duplicates` reads the library's current image-level near-duplicate run.** `group_id` is the group's uuid, the list pages by a keyset walk (`page * size` at most 10,000, else `400`), a run made in the other encoder's space is not served, and the periodic tick now starts the built-in library's image-level run itself (the first run, then again after new photos once the run is ten minutes old).
- **`/faces/search` and `/faces/identify` search the library's face space**, with the person each stored face is assigned to; a face in a photo in the trash or hidden is never a match.
- **`POST /search/ocr` ranks by PostgreSQL's text-search rank.** `score` and `min_score` are `ts_rank` values (below 1, no longer BM25; the `min_score` default is 0.0 instead of 0.5), and a page past 10,000 photos is a 400. `size_bytes` of `GET /query/stats` is measured from the database catalogue (the vector tables of `core`; `visual_search_ocr` is `core`'s share of the text-line table); the five `visual_search_*` names stay as names. A deletion by `DELETE /query/image/{image_id}` runs in the request (one bounded chunk) and answers `409 job_busy` while another erase of `core` runs, or `504` when it did not finish in its time (a worker finishes it). Photos stored by an earlier version are not carried over: wipe and send them again (no data migration).

### Removed

- The `content` step of `source_backfill` (a photo row carries its hashes from ingest); `{"steps": ["content"]}` answers 422.
- The ingest repair of incompletely stored photos with its `error_kind` `incomplete_write`, the search-document writer of ingest, and the scripts `scripts/bench/ingest_consistency.py`, `scripts/bench/ingest_write_path.py` and `scripts/curation/backfill_item_ids.py`.
- The image counts backfill job, its route and the five-second drain: a photo's counts follow every write on the record store.
- The settings `OP_SEARCH_IMAGE_MAX_PIXELS` (the engine's size limit answers the 413),
  `OP_INGEST_GPU_DECODE` and `OP_INGEST_INFLIGHT_MB` (the engine decodes every photo; the API holds no
  decoded pixels), and `OP_CROP_CACHE_DIR` and `OP_CROP_CACHE_MAX_BYTES`
  (derived files live in the store; there is no crop cache). The tmpfs volume
  `openprocessor-crop-cache` is gone from the compose file. Each variable is on the retired list
  (`src/config/retired_env.py`): a process that still sets one refuses to start and names it.

### Fixed

- **One project with an unreadable region profile no longer blocks every model delete with "retry".** The refusal is now a 409 that names the project, the profile and the decode error (a stored profile with a retired field, such as `ocr_pipeline_model`, was the cause); retrying never helped. It still refuses, `force` does not skip it.
- **The cluster refresh no longer queues a project that has too few vectors to partition.** A project with one vector was queued every beat and refused every time. The schedule starts a run only once the pool reaches the partition minimum `run.py` enforces (`MIN_POOL`).
- **A refused cluster run is one warning, not a traceback.** `cluster_run` on a pool too small to partition (a project with one vector) failed with `handler_error` and a logged traceback every beat. It now fails the job as `run_refused` with the reason, and the job runner logs a failure a handler raises on purpose (`JobFailedError`) as one WARNING without a traceback; an unexpected error still logs its traceback.
- **A photo with more than 127 objects indexes.** `crop_rank_in_image` is mapped `short` in new project indexes (it was `byte`, so the 128th item of a photo failed with a mapper error). An index created before this keeps `byte` until its data is re-ingested into a new index.
- **`db-migrate` and project start-up work on projects made before the wider rank field.** The quality-field migration put `crop_rank_in_image` as `short` in the same request as four other fields, so an index that holds it as `byte` made OpenSearch refuse the request and the project was refused as not migrated. Each field is put alone now: the old index keeps `byte` and the other four fields are added.
- A Celery job that needs a crop with no derived file yet (a VLM label batch, the assist loop) no longer fails with `frame engine pool not initialized`: the render opens an engine pool in the job and closes it.

### Added

- **Create a photo library, switch between libraries and workspaces.** The create-project dialog asks for a photo library or a labelling workspace and sends `kind`; the project switcher lists libraries first, each with a photo-library icon and every workspace with a workspace icon; a workspace image offers "Show in library" when a library holds the photo (the `by_content` lookup), and the library viewer gets a "Show objects" link to the same project's workspace.

- **HEIC and HEIF photos ingest.** The frame engine decodes them on the CPU route through libheif (shared library, LGPL-3.0; about 41 ms per megapixel), applies the container's rotation and mirroring once, and hands the embedded ICC profile to the colour step. Upload (`OP_UPLOAD_ACCEPTED_EXTENSIONS`) and bulk ingest accept `.heic` and `.heif` by default; the format is found by content, not by name. The engine image installs `libheif1` and the libde265 plugin.
- **The encoder of the core routes is a choice** (`OP_CORE_ENCODER`, `pe` by default or `mobileclip`). It picks the image, crop and text models of `/embed`, `/analyze`, `/search`, core `/ingest` and core duplicates from the model catalogue (`src/services/core_encoder.py`); curation and the gallery stay PE. The core indexes are made at the encoder's width (the face index stays 512) and carry `_meta.space`; an index of another encoder that holds documents refuses `db-migrate` and the API start, naming both spaces and `python -m scripts.opensearch.migrate --step core-indexes`, which recreates the five core indexes. `/health` readiness lists the chosen encoder's models and names a MobileCLIP image model that does not take UINT8 (`make export-mobileclip`); `GET /` serves `core_encoder`, `core_image_encoder` and `core_text_encoder` in place of `clip_image` and `clip_text`. The engine's recipes gain `whole_frame_bilinear` and `center_crop_bilinear` (the engine side is a later lane). `scripts/bench/engine_route_compare.py` and `scripts/bench/core_encoder_check.py` record and check the core routes over HTTP.

- **The plain inference routes send the client's bytes to the frame engine** (`/detect`, `/faces`, `/embed`, `/ocr`, `/analyze`, `POST /models/{name}/test`, the `/search` routes that take a picture, core `/ingest` and `/ingest/batch`, and the curation search by picture). The API no longer decodes a picture for them: one engine call per photo, planned from the core encoder (`OP_CORE_ENCODER`). The four `/embed` answers carry `encoder` (the space of their vectors, so the width of `/embed` follows the setting) and `AnalyzeResponse` and `BatchAnalyzeResult` carry `encoder` and `crop_encoder`; a vector of another width is the 502 `encoder_width_mismatch`. `/analyze` `timing` reports one `engine_ms` instead of per-stage timings. Core ingest takes its detections, crop vectors, frame vector, faces and text from that one call; a busy engine is the 503 with `Retry-After` and a photo it cannot decode is that image's error. The curation search by picture sends the picture (or the stored file's key) and the optional box to the engine and always uses the PE crop encoder; the pixel limit is the engine's (`OP_FRAME_ENGINE_MAX_MEGAPIXELS`, a `huge` photo is the 413), so `OP_SEARCH_IMAGE_MAX_PIXELS` no longer acts.
- **The native frame engine's settings, metrics and lane count are held to the Python engine's** (plan 17 N2). `scripts/codegen/frame_engine_parity_goldens.py` runs the Python settings reader on 278 environments and reads its metric registry; the Rust tests replay them (same defaults, ranges and refusal text for all 24 settings; same metric names, types and labels, `process_*` included). The reviewed differences: `OP_FRAME_ENGINE_SWITCH_INTERVAL_MS` is refused, `OP_FRAME_ENGINE_EXPECT_BUS_ID` and two nvJPEG gauges exist only in the native engine. The native engine's `OP_FRAME_ENGINE_LANES` default is now the CPU cores lowered to the lanes whose nvJPEG buffers fit in the card's free memory (8.1 MiB per megapixel of the largest photo per lane, measured; it warns when not even one fits); a set value is used as it is. The vendored C libraries of the native image are listed in `docker/frame-engine-native/vendored-c-libraries.cdx.json` for `trivy sbom`.
- **The native frame engine reads a photo by key** (plan 17 N2). A request may carry `source` instead of `image`: a JSON document with a landing-zone or source-folder key and the size and `imohash` the server holds for the file (`read_by_key` in `contracts/json/frame_engine_v1.json`; the cases are `contracts/json/frame_engine_source_cases.json`). The engine reads the file once from a read-only root (`OP_FRAME_ENGINE_LANDING_ROOT`, `OP_FRAME_ENGINE_SOURCE_ROOT`) on its finish pool, refuses a key that leaves its root (the canonical-prefix rule, now one copy in the new crate `native/op_local_file` that the server's `op_storage` uses too), and the photo then follows the path a bytes request follows. A key the engine cannot take is `INVALID_ARGUMENT` (`bad_key`, `unknown_root`, `bad_claim`, `root_not_configured`, both or neither of `image` and `source`); a file that is gone, changed since the claim, above `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` or unreadable is the photo status `missing`, `changed`, `too_large` or `unreadable`. `op_engine_client` sends a key as one typed choice (`PhotoInput`) and knows the four statuses. The Python engine and client are not changed; the native test bed mounts the two roots read-only into the native engine only.
- **A Rust front on the API port** (`native/op_api`, `native/op_server`, plan 18 slice R1a). The service `api` now runs `op-server api` (image `openprocessor-server`, `docker/op-server/Dockerfile`, override `OP_SERVER_IMAGE`): it answers `/live` and its own metrics (`/metrics/front`) itself and forwards every other request, `/metrics` included (it stays the Python API's) to the Python API with its method, path, query, headers and body streamed both ways (large uploads are never held in memory, server-sent events arrive as they are sent). It adds `x-request-id` (kept when safe, replaced when not), `x-forwarded-for` (the address that connected; a client's own value is dropped) and `x-forwarded-proto` (when absent), applies the CORS rule of `src/core/cors.py` to the routes it owns, answers the 4097th concurrent request 503 with `Retry-After` (`OP_API_CONCURRENCY_LIMIT`, the connection bound; uvicorn's `--limit-concurrency=512` is per worker process and stays on each Python worker, whose 503 passes through; `/live` and `/metrics/front` are outside the limit), closes idle connections after 75 s and gives in-flight requests 30 s at stop. Its own metrics are on `/metrics/front` (Prometheus job `api-front`); the Python API's are scraped from `api-py` (job `api`) and are still what `/metrics` on the API port returns. Nothing changes for a client. The server image has no published tag before the first release that carries it: its default tag is the `VERSION` file like every other image's, the release step bumps `VERSION` and the compose defaults together, and `scripts/release/build_and_publish.sh` pushes `openprocessor-server:<VERSION>`.
- **The retired-variable refusal as a contract** (`contracts/json/retired_env.json`, `scripts/codegen/retired_env_contract.py`, `native/op_config` module `retired`). Every role of the Rust server that serves or works (today `api`) refuses to start, naming the variable and what replaces it, when a variable of `src/config/retired_env.py` is set; a drift hook keeps the file equal to the table. `op-server health` is a probe of a running front, not a serving role: it reads only the listen address and refuses nothing.
- **The native frame engine's body transport** (plan 17 section 1.1). `OP_FRAME_ENGINE_TRANSPORT=body` now starts the native engine instead of refusing it: the model inputs are copied to the host by the decode or launch thread that wrote them, after its stream wait, and sent in the request's `raw_input_contents`, as the Python `BodyTransport` sends them. The region is still allocated and bounds the bytes in flight, but it is not exported and nothing is registered, purged or unregistered; the health tick asks readiness only. The outputs come back in the response body in both modes.
- **The native frame engine's host route** (plan 17 N1a). A photo nvJPEG does not take (progressive, CMYK, small, truncated JPEGs, PNG, WebP, TIFF, BMP, GIF) is decoded on its decode lane's CPU as the Python engine decodes it (libjpeg-turbo strict for JPEG, Pillow's mode conversions, orientation rule and PNG checksum policy) and uploaded, then runs every branch; its answer carries `cpu_<reason>` and the upright size. The probe before the budget answers `huge` and `decoder` as Python does, and the frame reserves one upright copy. A corpus of 92 generated files (`scripts/codegen/frame_engine_host_corpus.py`: every format and mode, the eight EXIF orientations, XMP, damaged files) holds the route, status and pixels to the Python engine's; PPM, TGA, ICO, PCX, QOI, JPEG 2000, SGI and palette TIFF, which Pillow opens, answer `decoder` here.
- **The native frame engine schedules `if_detected` branches in a late round** (plan 17 N1a). A branch the plan makes conditional, and what needs it, holds its round-1 inputs back; after the detector's settle its condition is checked against the detector's classes (`not_run` when none was found, `dependency_failed` without a detector answer, for it and what needs it), and when it holds its inputs are written from the frame the photo still holds, by launch jobs within the photo's region window, and its calls go out before round 2, as the Python engine's `_Rounds` does. The conditional branches themselves (faces, OCR) hook in as they are built.
- **The native frame engine converts photos with a non-sRGB colour profile to sRGB on the card** (plan 17 N1a). The rule is the one both decode routes follow (`scripts/bench/icc_srgb.py`), ported over Little CMS 2.19, Pillow's version: the kind of each profile (sRGB-class, convert, other) and, for a profile that moves colours, the conversion table of every 8-bit input, gathered in place by the shared `colour.cu` kernel. The kinds and tables are equal to the Python engine's on all 85 distinct profiles of COCO val2017, the three fixtures and 13 generated profiles (table bytes compared by SHA-256). A table is built once per profile on the finish pool while every photo with that profile waits asynchronously, at most 30 s (then `RESOURCE_EXHAUSTED`, cause `colour`); at most `OP_FRAME_ENGINE_COLOUR_TABLES` tables stay on the card. Until now such photos were decoded without the conversion.
- **The native frame engine takes stored boxes** (plan 17 N1a). A request that carries `boxes` (a re-run, a repair, a box a person moved) gets its crop vectors and crop JPEGs cut from those boxes instead of the detector's, as the Python engine does: normalised rows of the oriented frame scaled, rounded half to even, cut to the frame and at least one pixel wide and high, in the request's order; no blur sums (they belong to `detect`); zero rows answer empty crop outputs; a coordinate that is not a finite number fails the photo, as Python's `round` does. The crop side cap `OP_FRAME_ENGINE_CROP_MAX_SIDE` is now taken too: a longer crop is shrunk before its JPEG with OpenCV's area filter, ported and byte-equal to OpenCV 5.0.0 on 13 golden crops.
- **The native frame engine no longer refuses large photos once its decode lanes have grown** (plan 17 N1a). nvJPEG's lane buffers only grow, and charged to `OP_FRAME_ENGINE_POOL_MIB` they filled it for good after enough of the 24 lanes had decoded a 20 MP photo: later photos that fit answered `gpu_memory` (2 of 6 and then 4 of 6 public 24 MP photos in the N0 shakedown, where the Python engine answered `ok`). They are now counted outside the frame cap, as the Python engine's lanes allocate outside its pool limit, and reported as `op_frame_engine_nvjpeg_in_use_bytes` and `op_frame_engine_nvjpeg_peak_bytes`, at start and whenever the peak passes another 256 MiB. Every `gpu_memory` answer logs one warning (the first and every hundredth) with the photo's size, the bytes asked, the bytes in use and the limit that refused them.
- **The native frame engine's GPU pipeline** (`native/frame_engine/`, plan 17 N0). `op-frame-engine --pipeline gpu` decodes each photo once on the card and runs `detect`, `embed_frame`, `embed_crops` (chunks of the plan's batch, `embed_classes`) and `crops: inline` from that frame, with the Python engine's routing, frame budget, region window, deadlines per call, branch failures and statuses: nvJPEG on decode lanes (orientation by a new `orient.cu`), round-2 kernels and blur sums on a launch pool, crop JPEGs through libjpeg-turbo on a finish pool (bytes equal to OpenCV's on the test pattern), model calls over CUDA shared memory. Every stream that touched a frame or a slice is waited for before either is let go, also after an error or a panic. `OP_FRAME_ENGINE_STAGE_SYNC` waits for the stream at the end of the kernel stages as in Python. N0 answers `decoder` for photos of the host route, refuses stored boxes, answers `unsupported_branch` for faces, OCR and renditions, and runs no colour step. New: `op-frame-engine health` (the running engine answers `ModelReady`), `op-frame-engine self-check` (plans F and C on the card, one line per stage) and `OP_FRAME_ENGINE_EXPECT_BUS_ID` (the start is refused on another card, checked before any memory is taken there).
- **The measuring side of the native frame engine's first phase** (plan 17 N0). `op-fe-loadgen` (`native/frame_engine_loadgen/`) measures any engine that speaks protocol version 1 with one closed-loop client (`engine`), and the models alone through `gpu_frame` with their inputs resident (`z`); one JSON line per row carries the rate, p50 and p99, failures by key, the measured process's CPU from its cgroup, the card's busy share and per-process device memory from NVML every 50 ms, the model server's statistics deltas, and the command, list and plan SHA-256, card, host and load. `scripts/bench/frame_engine_sets.py` builds the photo lists from header reads only; `frame_engine_stand_ins.py` generates the null and capture stand-in models; `gpu_prep_parity.py` gains `--plan frame|ingest`, `--models real|null|capture`, `plan`, the rows of plan 17 section 1.2 with the engine-against-itself floor, `--crop-counts-out` and `compare-inputs`; `frame_engine_hold.sh` and `frame_engine_faults.sh` run one exclusive hold (S0, H1, H2, H3) and the kill and restart holds. `docker/frame-engine-native/` holds the native image (three stages on pinned bases, libjpeg-turbo 3.1.2 checked by SHA-256, non-root, health check) and the `op-n0` test bed. The root `.dockerignore` excludes `native/target/` and lets `native/Cargo.lock` through. The plan builder in `gpu_prep_parity.py` now calls the API's own `ingest_engine_plan`; its old copy had no crop encoder spec.
- **The native frame engine's front, settings, parser, geometry, metrics and a model-free pipeline** (`native/frame_engine/`, Rust; plan 17 N0). `op-frame-engine --pipeline stub` serves protocol version 1 with no GPU: the five KServe calls the API makes, the Python front's statuses and check order, the outputs filter, the engine's error prefix through gRPC message encoding, `RESOURCE_EXHAUSTED` for a message over `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` (tonic's `OUT_OF_RANGE` is mapped), graceful drain on SIGTERM, every `OP_FRAME_ENGINE_*` setting with its name, range and refusal (`OP_FRAME_ENGINE_LANES` defaults to the physical cores; `OP_FRAME_ENGINE_SWITCH_INTERVAL_MS`, the body transport and a crop side above 0 refuse the start), the metric families of the Python engine and the plan parser, equal to Python's on every generated plan case (209, with each numeric range at both ends). The geometry, resampling weights (23,341 sets, bit for bit) and JPEG header routing are held to goldens generated from the Python functions (`scripts/codegen/frame_engine_goldens.py`, deleted with the Python engine). `pytest -m native tests/native` drives the release binary and the Python front with one set of cases, through `tritonclient` and the API's own client.
- **The crop encoder's input can be 336 as well as 224 (`PE_CROP_SIZE`).** 224 stays the default (2.1 to 2.3 ms of GPU per crop); 336 (4.5 to 4.8 ms) is for classes that differ in fine detail (aircraft variants: ten-label accuracy 0.775 against 0.747). Each size is its own embedding space (`pe_core_l14_crop224`, the new `pe_core_l14_crop336`), so a project keeps the space it was created with and a deployment of the other size refuses it until its photos are re-ingested into a new project; the wrong-space guard compares the input size as well as the model. `PE_CROP_SIZE` accepts exactly `224` or `336` and anything else stops start-up, the export and the installer. The installer, `make pe-export-crop` / `make pe-build-crop-trt` and the engine stamp follow it (a stamp of the other size is stale, so changing it rebuilds with `./openprocessor models install --only pe`). `gpu plan` and the installer plan 1,024 MiB per card for the 336 crop encoder (an upper estimate, 768 measured at 224), so the installer's whole-GB gate needs 3 GB for the PE encoders instead of 2 and a single card of 10 to 11 GB (or 12 GB with nothing else on it) no longer recommends the curation tier at 336 (`docs/design/v070_rebuild/13b_crop_vectors_plan.md` section 9).

### Changed

- **The Python API is the service `api-py`.** It listens on port 4613 inside the compose network and publishes no port; `api` is the Rust front on 4603 (`http://api:8000` and the `op-api` alias reach the front, as before). Commands that run Python in the API container now name `api-py`: `docker compose exec api-py python ...`, `./openprocessor restart api-py`, the CLI's `faces purge`, `ocr purge`, `db verify` and `vlm` commands, `make shell-api`, `make restart-api`. `make logs-api` follows both.
- **The generated frame engine contract gains the plan faults' messages, every numeric plan range, the stages and the metric families.** The native parser is held to all four; no wire behaviour changes.
- **The engine's plan parser refuses three more spellings.** A `version` given as `true` or `1.0` (Python's `==` took both for 1) answers `bad_version`; the literals `NaN`, `Infinity` and `-Infinity`, and a key repeated inside one object, answer `bad_json`. The API never sent any of them (a test parses every plan it builds with the stricter parser). New generated contracts `contracts/json/frame_engine_v1.json` (tensors, check order, statuses, branch outputs, plan faults, ping policy) and `contracts/json/frame_engine_plan_cases.json` (101 plan texts with what `parse_plan` answers) are what the native engine is held to; `scripts/codegen/export_api_contracts.py` gains the generator `frame-engine`, and the `api-contracts-drift` hook runs when the wire module, the engine's front or either file changes.
- **The frame engine's CUDA kernel sources are files.** The four kernels the Python engine compiled from C strings (`prep_kernels.py`, `colour.py`, `faces/kernels.py`, `ocr/kernels.py`) are now `native/frame_engine/kernels/prep.cu`, `colour.cu`, `faces_warp.cu` and `ocr_warp.cu`, read by `frame_engine/kernel_sources.py`; the native engine compiles the same files. The text handed to the compiler is byte for byte what it was (SHA-256 recorded in `tests/frame_engine_tests/test_kernel_sources.py`), so no output changes. The image copies `native/frame_engine/kernels` and the dev compose file mounts it.
- **The crop encoder is a model of its own, and a crop is the whole box.** `pe_crop_encoder` is PE-Core-L14 built at a 224 input (`make pe-export-crop`, `make pe-build-crop-trt`; `PE_CROP_MODEL`, `PE_CROP_SIZE`) and called per box by the frame engine's `embed_crops` branch through its own plan object (`crop_embed`: model, size, batch, `letterbox` recipe, fill 128); the frame encoder (`embed`, 336) is unchanged. Each box is scaled to fit the square with its aspect kept and padded grey, on the GPU and in the API's host path (`letterbox_crop_rgb`), antialiased (area-weighted) when the box is larger than the 224 input and plain bilinear when it is smaller (Pillow `BILINEAR`; the rule is stated once, beside `letterbox_geometry`); the centre-square rule, which cut away about half of a wide box, is removed everywhere (`resize_crop_rgb`, the `resize_crop` recipe). A new project's item and box spaces are the new `pe_core_l14_crop224` space (the frame space stays `pe_core_l14_336`): the vectors are not comparable with the old ones, so a project is re-ingested; the text tower is the same for both. Measured through the engine against the 336 letterbox: COCO crop R@1 0.703 (0.712), Cars 0.911 (0.913), no placed-object set (32 to 512 px) more than 1.5 NMI points below it over ten paired k-means seeds, the crop model 750 MiB of model-server device memory, 2.2 times the images per second per crop, 1.6 times the photos per second on COCO (`docs/design/v070_rebuild/13b_crop_vectors_plan.md` section 7).
- **A model that is loaded is unloaded before it is loaded again.** Triton's explicit model control wants this, and a reload in place after the files were rewritten crashed the server (SIGSEGV, TensorRT backend). The load route, export, promote and the shell setup and repair steps unload a READY model, wait until it is no longer ready (bounded), then load it; that model answers unavailable for a second or two.

- **Ingest runs one photo at a time from the frame engine to its write, and the API no longer decodes photos.** Every photo of a curation ingest goes to the frame engine with one plan (a baseline JPEG is decoded on the GPU, any other image on the CPU inside the engine); the API size gate and `OP_INGEST_GPU_MIN_MEGAPIXELS` are gone (a `.env` that still sets it is refused at startup and by the installer and the CLI), and so is the API-side fallback: a photo the engine cannot answer fails with a reason (`engine_unavailable`, `decode_failed`, `detector_infer`) and `decode_route` values `cpu_gpu_off`, `cpu_single` and the API-gate `cpu_small` and `cpu_not_image` no longer occur (`cpu_host` marks a photo the API decoded: `OP_INGEST_GPU_DECODE=0` or a project with a secondary detector). A request no longer works in barrier phases (all detect, all classes, all embed, one commit): each photo moves on its own, the PostgreSQL steps (registry classes, placement, content claims) run in at most three commit groups per request, and the `crop.created` events are published once at the end, also when the request is cancelled. An ingest request answers 503 with `Retry-After: 5` (`code: engine_unavailable`) when the engine is not ready and a photo is new, or took none of the new photos; a photo that fails after a commit group failed with a busy database answers `database_busy` and the stored photos keep `success`. An engine overload is retried with a jittered backoff until the photo's deadline (120 s). The bulk-ingest preview no longer reports the gate (`gate_megapixels`, `share_at_or_above_gate`, `gpu_min_megapixels`). A batch ingest no longer refreshes the indexes at its end: a photo is searchable within the refresh interval; `/ingest/image`, `/ingest/upload` and `/ingest/objects` still refresh before they answer. New stage timer `crop_cache`.
- **`OP_DATA_DIR` roots the database, search and queue data on a chosen directory; `OP_OPENSEARCH_DATA` is removed.** Solid-state storage is a requirement for the PostgreSQL, OpenSearch and Valkey data (a commit on a spinning array waits 40 to 60 ms; the database phase was 78 to 87 percent of an ingest request there). Set `OP_DATA_DIR=/abs/path` in `.env`: the CLI, `make` and `scripts/setup.sh` add `docker-compose.data-dir.yml`, and the data lives in `<dir>/postgres`, `<dir>/opensearch` and `<dir>/valkey`. `./openprocessor start` refuses when a named volume holds data and its directory is empty, the installer and `status` warn on a rotating disk, and a `.env` that still sets `OP_OPENSEARCH_DATA` is refused at startup. Upgrade: replace the `OP_OPENSEARCH_DATA=<path>` line with `OP_DATA_DIR=<dir>` where `<dir>/opensearch` holds that data (move it as in docs-site Operations > Storage and sizing). `make dev-up`, `dev-down`, `dev-restart` and `dev-ps` ran an empty command (`DEV_COMPOSE` was undefined) and now run docker compose.

- **The GPU decode is the frame engine.** Photos above the size gate are decoded once on the GPU by the new `frame-engine` service (`frame_engine/`, image `openprocessor-frame-engine`), which calls the detector and the PE encoder in Triton as a client; the `gpu_image_prep` Triton model is removed. Outputs are bit-identical for the photos it decodes. Every request is answered within its deadline (`OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`, `OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS`); its stage counters are `op_frame_engine_stage_*` on port 4613; the installer writes its sizes per GPU profile. Upgrade: the model seed step deletes the installed `models/gpu_image_prep/` directory; `GPU_IMAGE_PREP_MODEL` in `.env` is refused at startup.
- **Boxes per item are limited to 74.** One item document may hold 149 nested documents (OpenSearch k-NN issue 3623, see Fixed): each box takes two (the box and its vector), a second box space three, assist attributes more. `OP_REGION_MAX_BOXES_PER_WRITE` defaults to 74 and a larger value stops the start; `limits.max_boxes_per_write` on `GET /health` and `GET /regions/vocabulary` serves 74, 49 or 37 by the project's live box spaces; `max_regions_per_item` of a region profile is validated against the same bound. A write that would take an item to 150 nested documents is refused, never truncated: the box edit routes answer 422 `item_over_nested_limit` (with `limit`, `nested_docs`, `boxes`, `crop_id`), the region worker records the item as `detection_failed` with that reason, a dataset import reports the image as failed, and a combine skips the item and lists its id in `over_nested_limit_ids` (`items_over_nested_limit`). An item that already holds 150 or more accepts no write but one box-list write that brings it under the limit, which also empties its box vectors (the embed stage and `backfill_region_embeddings.py` re-create them); `scripts/curation/find_items_over_nested_limit.py --project <slug> [--repair-plan]` lists those items and exits 1 when any exist. The cluster projection and the embedding-state backfill leave such an item as it is and count it (`skipped_over_nested_limit`). The region worker and the VLM worker skip such an item before any model call, count it (`skipped_over_nested_limit` in the worker metrics, one warning per fetch with the count) and keep it out of the next query for ten minutes, so it neither costs GPU or VLM work every cycle nor holds a drain busy. The other writers that send raw partial updates to item documents are listed in `docs/opensearch_schema_design.md`; they are reachable only for items already over the limit.
- **A batch ingest writes to PostgreSQL once per step, not once per photo.** After the inference results exist, a batch of 32 photos opens about 5 transactions instead of about 200 (each ended in a COMMIT that waits for the WAL, 40 to 60 ms on a shared disk): one lookup of the stored contents, one creation of the registry classes its detector labels need (once per batch, not per photo; a class one request created is not created again by the next), one placement of all its items against the serving partition's prototypes, one transaction for the content claims and the pending near-duplicate rows of every stored photo (advisory locks taken in sorted order, so two batches that share contents never deadlock), one release of claims whose write failed, and one `crop.created` publish. A photo still fails alone: a refused claim or a failed write fails that photo only, and a batch whose transaction fails as a whole runs photo by photo (`op_ingest_batch_fallback_total{stage,reason}` counts it). Photos whose files share an `imohash` but not their bytes are finished in a later wave, after the earlier file is stored. New stage timers `capture`, `class_create`, `placement`, `claim`, `release` and `publish` (`op_pipeline_stage_seconds`). The per-request connection budget (`src/db/checkout_budget.py`) is gone: nothing runs database work in parallel inside a request any more.
- **Detector classes are created in one transaction.** The registry classes a detector's new labels need are added together (`ClassRegistry.ensure_entries`: one commit, the registry row locked once) instead of one transaction per label per photo; when that transaction fails each label is created alone and only the photos that carry a failed label fail. `ClassEnsurer` takes a list of labels and `ensure_detector_class` is `ensure_detector_classes`. `op_ingest_batch_fallback_total{stage,reason}` counts the batches that fell back to the per-label path.
- **Capture metadata without a temporary file, in parallel.** A new photo's EXIF is read by a pool of 2 to 4 kept-open ExifTool processes (one per 8 cores) instead of one process behind one thread: the file's bytes reach the process through a named pipe in a private directory, not through a whole-file temporary file. 14 to 17 MB photos read in 9 ms instead of 32 ms (indicative, loaded host); the tags are identical for every format tested (JPEG, PNG, TIFF, WebP, AVIF, GIF and the decoder fixtures). A read that hangs is killed and the photo's capture is recorded as unknown, as before.
- **Search text encoder on the GPU.** `pe_text_encoder` is a TensorRT FP16 plan on the GPU instead of ONNX Runtime on one CPU instance. `make pe-export-text-triton` builds the plan and installs it only when it matches the FP32 graph (median cosine at least 0.999, p01 at least 0.995; measured 0.99998 and 0.99995 on 2,400 COCO captions). `--platform onnxruntime_onnx` builds the CPU fallback. Re-run the export to switch an installed model.

### Added

- **Native frame engine workspace (`native/`).** A Cargo workspace (Rust 1.99.1 pinned in `native/rust-toolchain.toml`, edition 2024) with two empty crates, `gpu_frame` (the general GPU parts) and `frame_engine` (the product part, binary `op-frame-engine`), is the start of the Rust rewrite of the frame engine that plan 17 describes; the Python engine stays as the reference until the switch. Gates: hooks `cargo-fmt`, `cargo-clippy` (warnings denied; `unwrap`, undocumented `unsafe` blocks and `unsafe` operations in `unsafe fn` denied outside tests), `cargo-test` and `cargo-deny` (licences, bans, sources; `native/deny.toml` allows only licences compatible with AGPL-3.0-or-later), each scoped to `^native/`; the RustSec advisories check at push; the CI job `native`; a weekly Dependabot entry. The pytest marker `native` (`-m native tests/native/`) is left out of every offline selector; the file-size ratchet covers `native/**/*.rs`.
- **Frame engine `ocr` branch.** The engine reads text from the one resident frame: the detector input and every text line are cut from the full-resolution photo by CUDA kernels (`frame_engine/ocr/`), recognised in batches by PaddleOCR's recipe, with the recogniser's arg-max inside its graph (`indices` and `scores` per time step instead of a `[B, T, 18710]` tensor). New models `paddleocr_det_trt_uint8` and `paddleocr_rec_trt_uint8` (`export_paddleocr_det.py --uint8`, `export_paddleocr_rec.py --uint8`; built by the `ocr` group, loaded with the model server, `make export-paddleocr`); new plan object `ocr` and outputs `ocr_quads`, `ocr_texts`, `ocr_scores`, `ocr_char_min`, `ocr_det_scores`, `ocr_overflow`. On the 400 COCO-Text images the end-to-end strict F1 at recogniser confidence 0.8 is 0.238 against 0.186 for `ocr_pipeline` (the reference's detector size rule, BGR order, box score and batching); the frame-engine image gains `pyclipper` 1.4.0 and the recogniser dictionary. The detector engine's profile is 1 x 1920 x 1920 and the recogniser's 16 x 48 x 2048, so the pair holds 2.4 GB in the model server at two instances each (1.2 GB at one). `ocr_pipeline` and the `/ocr` route are unchanged.
- **Decode route per photo.** A newly ingested photo's images document stores `decode_route` (`gpu`, or `cpu_<reason>` such as `cpu_progressive`, `cpu_call_failed` or `cpu_gpu_off`), `IngestResult` and the batch summary carry it (`decode_routes` counts per route), and `GET /ingest/bulk/{run}` serves `decode_routes` for the run, so a silent fall-back from the GPU decode shows per photo and per run. One closed list (`src/domain/decode_route.py`) names the routes for the metric and the fields. The release acceptance script now treats `cpu_gpu_off` (not the never-emitted `cpu_off`) as policy.
- **Geotagged test photos.** `scripts/datasets/fetch_geotagged_commons.py` fetches 52 licence-checked street photos with real camera GPS from Wikimedia Commons (pinned in `scripts/datasets/manifests/commons_geotagged_60.json`), so the map has real positions to show; `docs/CURATION.md` describes the set.
- **Ready to train.** `GET /quality/readiness` answers whether the dataset can be trained on: a `verdict` (`ready`, `warn`, `blocked`), one check each for class minimums, the frozen test set, machine labels nobody has checked, the accuracy audit (with each class's precision and interval), near-duplicate groups, unlabelled objects on exportable photos and the newest export, every check with its `label`, `severity`, `message`, `count`, worst `classes` and a `link` to the items that need work, plus `coverage` per class (validated, machine-set, detector-only, test). The class and test-set rows are the same checks `POST /train/preflight` runs.
- **Preflight row labels.** Every row of `POST /train/preflight` serves `label` beside `name` ("Class balance", "Trainer GPUs", ...), so the form shows names, not ids.
- **Recent-class keys in the class picker.** The keymap serves a `class_picker` context with `class_picker.recent_1` to `class_picker.recent_9` (keys `1` to `9`, rebindable), so the most recently used classes are one keypress in the open picker.
- **Audit outcome filter.** `audit_outcome` (repeatable: `agree`, `detector_wrong`, `vlm_wrong`, `both_wrong`) on the shared item filter and every route that takes it, such as `GET /crops`: the audited crops a person labelled and whose label still stands, so each count of the accuracy audit report lists its crops.
- **Map match counts.** `GET /map/cells` serves `n_located_matching` and `n_unlocated_matching`: how many photos match the request filter with and without a position, across the whole map (the viewport box does not narrow them), so the map can say "12 of 63 located photos match" or why it is empty.
- **Review default queue.** `GET /review/tabs` serves `default_tab`: the first queue in served order that has work, null when every queue is empty.
- **Accept machine labels.** `POST /label_ops/accept_machine` validates the detector's and the VLM's labels that reach a bar (`min_confidence` 0.50-1.00, `sources`, an optional item `filter`) as one undoable label operation with the label source `human_bulk_accept`. The dry run (the default) serves the counts by class and what is held back (`excluded`, `holdout`, `audit_sample`, `locked`, `deprecated_class`); a person's or an import's validated class, the test holdout, excluded or review-dismissed items, an open audit sample and a deprecated class are never written. One operation writes at most 20,000 items; `remaining` says how many are left.
- **Region cluster names.** Cards of `GET /regions/clusters` serve `display_name` and `display_name_kind` (`class`, `detector`, `none`) with the same rule as item cluster cards: the items' most common class, else the detector's most common class.
- **Collapsed duplicates in the image list.** `near_dup=collapsed` on `GET /images`, `/images/locate` and `/table` keeps one image per near-duplicate group (its representative) plus every image in no group; `representative` alone drops the ungrouped images.
- **Embedding scatter under the shared filter.** `GET /viz/projection` takes the shared item filter instead of its own `cluster_uid` and `class_id`: points the filter leaves out are served with `matched: false` (dimmed, not dropped), `legend` lists the classes with their colour slots and counts, and the new `viz_box=x1,y1,x2,y2` filter keeps the items whose scatter point is inside a box (an inverted box is a 422).
- **Single label writes are label operations.** `PUT /crops/{crop_id}/label` stays synchronous, records its operation in the same request and answers `op_id`; it appears in `GET /label_ops` (the Label history) and `POST /label_ops/{op_id}/undo` restores the previous class under the same lock rules as a bulk undo. Single writes are retained apart from bulk operations (the newest 200 bulk and 1,000 single; `GET /label_ops` serves `retention` and `single_retention`), so a run of single labels never evicts a bulk operation.
- **Preset schemas and axes.** `GET /serving_profiles/schema`, `/cluster_profiles/schema`, `/assist_loop_presets/schema` and `/near_dup_profiles/schema` serve `{kind, axes, json_schema}`: the JSON Schema of the body, generated from the model that validates it (every field now has a description), and where the kind can be activated (`axis`, `label`, and the body `target` a cluster profile axis serves). Activating a cluster profile on the axis of another target is `422 axis_target_mismatch`.
- **Embedding space builds and evaluation.** `GET /embedding/spaces` names each space's newest re-index run (`run_id`, `run_mode`, `run_status`), and `GET /embedding/spaces/{space_key}/evaluations?target=` lists the evaluation runs of a space with the verdict, metrics, sample and whether the run counts for promote (`counts_for_promote`, `evaluated_against_primary`).
- **Table view.** Detections or images as rows with chosen columns, a server-side sort by header click, cursor paging and a column choice kept in the page address, on `GET /table` and `GET /table/columns`.
- **Quality page.** Accuracy audit, near-duplicates and label history are tabs of `/quality` (`/quality/audit`, `/quality/near-duplicates`, `/quality/history`); the `/audit`, `/near-duplicates` and `/label-ops` pages are gone and the top bar has one Quality entry.
- **Next steps.** The Dashboard and the empty Workspace show the served curation loop (`GET /next_steps`), and a near-duplicate group opens in the Workspace.
- **Locate a crop.** `GET /crops/locate?crop_id=` takes the same filter and sort as `GET /crops` and answers where the crop sits (`index`, `total`) with the cursors that load a page starting at it (`cursor_before`) or right after it (`cursor_after`), or why it is not in the list (`not_found`, `filtered_out`).
- **VLM providers.** A VLM endpoint names its `provider` (`vllm`, `ollama`, `anthropic`, `openai_compatible`), which sets the defaults for `json_mode` and the new `temperature` (override either) and the headers sent; the `env` endpoint reads `OP_VLM_PROVIDER`, `OP_VLM_JSON_MODE` and `OP_VLM_TEMPERATURE`. The probe sends the endpoint's own parameters. A provider answering HTTP 4xx is no longer retried or reported as `vlm_unreachable`: `vlm_label_batch` and `vlm_verify_region_batch` end `failed` with `error_code` `vlm_request_rejected` naming the endpoint, status and provider message.

- **Annotation writes and the geometry lock.** `POST /images/{image_id}/items`, `PATCH /crops/{crop_id}/geometry`, `POST /crops/{crop_id}/geometry/undo`, `GET /exclude_reasons`; the lock rule covers item geometry: re-detect, open-vocabulary runs and import reconcile never move, delete or re-create a drawn, moved or human-deleted item. `origin=drawn` filters the items people drew; the item wire serves `geometry_revision`, `geometry_source`, `geometry_locked` and `lock_label`, and `thumbnail_url` ends `?v=<geometry_revision>`. `reason` of `POST /crops/batch_exclude` is now the served vocabulary (an unknown reason is a 422) and gains `not_an_object`.

- **Image view model.** `GET /images` pages the project's source images with the shared item filter (an image matches when one of its items does), `source`, `has_location`, `geo_bbox`, `in_holdout`, `near_dup`, `label_state`, a served `sort` and an opaque `cursor`; each card carries served item counts, its near-duplicate group and the boxes to draw (`BoxView`: image coordinates, label and tone decided by the backend), and the page says how many held-out and excluded items it hides and why it is empty. `GET /images/{image_id}` serves one image with its facts, every item on it and its boxes; `GET /images/{image_id}/file?max_dim=` and `/thumbnail?size=` serve the clean pixels by id.
- **Selection summary and box names.** `POST /selection/summary` counts what a bulk action on a selection touches (detections, images, clusters, locked, classes, positions) and says it in one sentence; boxes and region boxes serve one display name (`display_name` on region boxes, `label_kind` on image boxes). `GET /next_steps` serves the curation loop, its next step and the Workspace default view.

- **Table and image locate.** `GET /table/columns` and `GET /table` serve the Table as cursor-paged rows of ready-made cells (text, raw value, tone) for detections or images, sorted on the server by any sortable column under the shared item filter; an unknown column is `422 unknown_column`. `GET /images/locate?target_image_id=` answers where an image sits in the gallery order with the cursors that load a page at or after it. `GET /images` also sorts `file_name:desc`.

- **Adopt detector classes.** `POST /label_ops/adopt_detector` gives every item that has a detector label and no class the registry class of that name, as a machine label (`class_source` `detector`, never validated), after adding the registry classes the detector's labels need. It is a recorded label operation (kind `adopt_detector`, the `label_op` job), so it shows in `GET /label_ops` and `POST /label_ops/{op_id}/undo` restores each item. A classed, validated, human- or import-locked, test-holdout or excluded item is never written; a detector name that matches a deprecated or the region class is skipped and reported. `dry_run` (the default) counts; one operation writes at most 20,000 items and `remaining` says how many are left. The `classes` step of `GET /next_steps` is done only when every detector class is in the registry and no detector-named item is left without a class; otherwise it carries `action: adopt_detector_classes`.
- **Crop context preview.** `GET /crops/{crop_id}/preview?pad=&min_side=&max_side=&outline=` serves the item's box with a margin of its surroundings, scaled with Lanczos so its longest side lands between `min_side` and `max_side` (a small box is enlarged, which a thumbnail never does), optionally outlined; LRU cached, `no-cache` with an `ETag`. `min_side` above `max_side` is `422 preview_sides`.
- **Training cohort summary.** `GET /training_cohorts/summary` serves the classes x cohorts matrix in one request (one multi-search, one search per cohort, never per class): each cohort with its total and, per active class, the count in every cohort. The cohort "Detector proposals not decided" (items with no class yet) is listed while such items exist and is counted by the detector's label, with a `kind: detector` row for a label the registry lacks.
- **Export preview and test holdout.** The Export page shows the served image and object counts and any warning before you export, and shows the preview's refusal instead of a stale count; the frozen test holdout can be refrozen from the UI with the confirmation dialog as the only step.
- **Train page hints.** The Train page says which classes the default selection leaves out and why, shows Find disagreements beside the newest run's Promote, labels past runs by start time (run id as a tooltip, with a copy button), names the dataset default "Latest export" with its time, and serves a readable Triton name for the promote form.
- **Keep my label.** A "Keep my label" button and Shift+K in the Disagreements queue keep your label against a model disagreement; the choice is undoable.
- **Mixed clusters.** A mixed cluster says what it holds, never focuses Apply, and offers the split before it can be labelled whole.
- **New class hotkeys.** A new class gets the first free hotkey letter; only classes a person creates get one.
- **Projects list.** One More menu per row, a Building state and a capacity footer.
- **Dashboard and Quality pages.** The Dashboard shows a stepper, four headline numbers and "Labeled by source" up front, with details collapsed; Import dataset is a tab of Ingest.
- **Workspace polish.** The full-size view follows Next and Previous, detection cards focus on click, Assist and Reprocess sit under More on a detection, the Detections grid pages in 200s with further prefetch, and the Table honours the duplicates control like the Gallery.
- **Typography and layout.** Inter and JetBrains Mono are bundled, text is sentence case on the scale tokens, key hints are spelled with capitals, and the header is ordered as the curation loop with breadcrumbs only on object pages.
- **Job timing settings.** `OP_JOB_LEASE_TTL_S`, `OP_JOB_HEARTBEAT_TICK_S`, `OP_JOB_FENCE_MARGIN_S` and `OP_REAPER_INTERVAL_S` set the job lease, heartbeat, fence margin and reaper interval; the defaults are unchanged.
- **Smaller, faster image builds.** The frontend image is smaller, pip and npm use BuildKit cache mounts, the root build context is trimmed and the Cropwright image gets the generated contracts through a named build context.

### Changed

- **Periodic ticks reuse database connections.** A tick runs on a small pooled engine (4 connections, no overflow, 5 s wait) disposed when the tick ends, instead of a no-pool engine that opened a new PostgreSQL session for every lock and every session of every project (about 18 new sessions a second on an idle stack). Ticks still take transaction-level advisory locks.
- **Periodic ticks share their clients.** `image_counts_drain`, `open_vocab_sweep` and `cluster_refresh` build one guarded OpenSearch client (and the drain one Valkey client) per tick, on first use, instead of one per project. Each client built its own project registry, which re-read every project from the database, so an idle tick over N projects made N reads of the project list. Cadence and results are unchanged.
- **Cheaper worker health probes.** The Celery pool healthcheck asks the worker through Celery's own `app.control.inspect()` on a task-less app (one bounded broker connect, a 12 s hard stop) instead of starting `celery inspect`, which imported the whole task app on every probe: about 1.9 CPU-seconds per probe on the periodic worker. `model-export-worker` now runs the same probe, which also checks its pool and replaces `inspect ping` that imported the export code (about 17 CPU-seconds per probe, 28% of a core while idle). The export image carries `scripts/healthcheck/`.
- **One vector reader.** Every scan of item vectors (the cluster fit's pool snapshot, the residual pool for scores and the scatter view, outlier ranking, the selection pool, the near-duplicate member scans) reads sliced point-in-time pages at once and asks for the vector through `docvalue_fields`, decoded from base64 float32 in one step per page (OpenSearch 3.7), instead of five readers that each paged `_source` JSON lists their own way. The vectors are the same float32 values and every read is sorted by document id. The selection pool and the outlier read used to arrive in shard order, so the scatter view's seeded downsample of an over-cap pool, and exact ties or last-bit float differences in the diverse selection and the outlier ranking, can now resolve differently than before (they are now a function of the document set); the per-box vectors, a nested field the docs do not cover, keep `_source` through the same pager. `fetch_residual_embeddings_parallel` is gone: `fetch_residual_embeddings` is the one residual read.
- **OpenSearch 3.9.0.** The compose default, the live test harness, the vector-database bench and the image keys move from 3.6.0 (and Dashboards 3.6.0) to 3.9.0: 3.7 added vector retrieval through `docvalue_fields` (k-NN #3321, base64 default #3324), which the one vector reader uses. Existing indexes roll forward in place; take a snapshot first if the data matters.
- **Detector labels have their own row.** `GET /stats/dataset` serves `labeled.by_detector` and a `labeled.rows` entry "Detector, unchecked" for classes the detector named and nobody has checked, so they are no longer counted under "Other". The `label` step of `GET /next_steps` names where the work is ("1,131 machine labels to check in Check machine labels") and links the queue.
- **Cluster facets name their review filters.** In `GET /clusters/{cluster_uid}/facets`, `review_tabs` is a list of `{value, count, label}` (it was an object of counts) and every `FacetCount` carries `label` (the served name; null for a class or a source), so the review chips show "VLM unsure" instead of `vlm_low_conf`.
- **The detector's class is a machine label by default.** `detect.class_resolution` of the ingest policy now defaults to `by_name`: a detection gets the registry class named like its detector label, written with the new non-confident `class_source` `detector` (reviewable in Check machine labels, still in the clustering pool, still open to the VLM). A label the registry lacks is added by name, once per ingest; a deprecated or region class of that name is never brought back or duplicated, and a detection below the primary's confidence floor stays a low-confidence proposal. `proposal` is the opt-out; policies saved with it keep it. Human, import and validated classes are untouched.
- `GET /crops/{crop_id}/thumbnail` accepts `size` up to 1024 (was 512).
- "Diverse sample…" is a Workspace selection action again: it starts the served diverse-selection job over the current filter, follows it, and makes the picked items the selection. `POST /select/diverse` takes the Workspace item filter as `scope.item_filter`.
- `GET /clusters` serves `hidden` (frozen-holdout and ignored items its filter leaves out); the Clusters view shows the same "N matching" note as the other views, with the served total and hidden counts.
- Ctrl/Cmd+A is one Workspace action (`workspace.select_all`) in every view that selects (Gallery, Detections, Table, an open cluster, search results): the first press selects the loaded page, a second on a full page offers "Select all N matching" with the served total. `cluster.select_all` and `clusters_search.select_all` are gone.
- Items serve `clarity_label` (soft, clear, sharp) and `rank_label` (largest, 2nd, …), thresholds in `src/domain/item_labels.py`; the card chip shows them instead of "b0.14" (G-20).
- `POST /classes` refuses an invalid name with 422 `invalid_class_name` and a `suggested_name` the caller can create instead. `POST /selection/summary` counts a human-moved box or a human delete as `locked`, like the other locks a bulk write skips.
- **Review queues are five served filter presets** (To label, Check machine labels, Disagreements, New class proposals, Audit sample) plus the region queue while a region profile is active. `GET /review/tabs` takes the shared filter and serves each queue's `count` under it; a queue that cannot fill (no pending audit sample) is not listed and `GET /next_steps` serves a step for it; `available` and `unavailable_reason` are gone. The other tab ids (`all`, `mismatches`, `vlm_low_conf`, `detector_disagreements`, `outliers`, `uncertainty`, `model_disagreements`, `primary_low_conf`, `classifier_blind_spots`, `imported`) stay valid as `review_tab` filter values and are `404 not_a_queue` as `/review/{tab}` paths. `GET /review/{queue}` no longer takes `dataset_split` (`GET /crops` does). `GET /review/{queue}` serves `sort_options` (`{id, label}`; every id is a valid `sort`, and a sort whose field no item carries is not listed), so a client offers the order choice from the server's list. `import_id` is a parameter of the shared item filter, so every list, count, locate and search route that takes the filter takes it, the queues and their counts included. The model-disagreements training cohort reads `GET /crops?review_tab=model_disagreements`. Removed `GET /audit/queue`: the drawn sample is the `audit` queue, `GET /review/audit`.
- The shared item filter takes `cluster_uid` (repeatable), `geo_bbox`, `geo_polygon`, `has_location` and `near_dup_group` on every list, count and bulk route; area filters are snapped to the location policy; list responses serve `join_truncated`; `hidden` counts follow the filter. Reprocess and auto-label runs refuse an image-level predicate (the workers have no image join). Map cells serve `bounds` and single-photo `image_id`; `GET /map` serves `n_without_location`. `GET /review/{tab}` and its locate twin take `region_text_match` (`exact`, `fuzzy`, `fragment`) with `text` on the regions tab.
- **Cursor paging.** `/crops`, `/review/{tab}`, `/regions`, `/regions/training_candidates` and `/classes/{class_id}/crops` page with `cursor` and `next_cursor`; `page` and `page_size` are removed (`limit` is the page size), the 10,000-item page-depth refusal is gone, and lists read past 10,000 items. A cursor belongs to the sort that served it (`400 cursor_invalid` under another). `order=outliers` and `order=diverse` rank in memory and serve one bounded page with `next_cursor: null`. `/crops` serves `sort_options` (id and label) and `sort_applied`, sorts by class name, detector class name and validated, and says why an empty list is empty (`empty_reason`, `empty_message`). `/review/{tab}/locate` answers `{index, total, cursor_before, cursor_after}` in place of `rank` and `page`. `ClusterSortOption` is now `SortOption`.
- **Removed** `GET /crops/{id}/context` and `GET /crops/{id}/image` (use `GET /images/{image_id}` and `/file`), and `GET /images/serve` and `GET /images/root/{alias}` (no route takes a file path any more; pixels are served by image id, only for images the project holds).
- **OCR runs PP-OCRv6** (small tier, official PaddlePaddle ONNX exports) in place of PP-OCRv5. The recognition dictionary is `ppocrv6_dict.txt` (18708 characters, 18710 classes) and the detector now normalises with ImageNet mean/std. `ocr_pipeline` `MODEL_VERSION` is 3 (the new `rec_char_min` output, the lowest single-character probability of each line, next to `rec_scores`): rebuild the `paddleocr_det_trt` and `paddleocr_rec_trt` engines (`openprocessor models repair`).

### Fixed

- **The native frame engine no longer stalls a thread on a named pipe when it reads a photo by key.** A key that names a named pipe (FIFO) under a source folder made the open wait for a writer for ever; the file is now opened with `O_NONBLOCK` and its type checked on the open file, so a pipe, a socket and a folder answer the photo status `unreadable` at once.
- **A text search no longer fails once after the stack sat idle.** The harness's fake model server answered the API's idle keepalive pings with GOAWAY `too_many_pings` (the `503 semantic search unavailable` of the 2026-11-15 sweep); it now permits them as the compose files' Triton flags do, a test pins both to the API's channel options, and a text search and its readiness check try once more when the channel was closed under them.
- A job refused by the wrong-space guard (reprocess, re-index, dataset import) ends `failed` with `error_code` `embedding_model_unavailable` and the whole refusal text (project, space, both builds, the remedy) as its error. The embed reprocess used to count every image failed with no reason, and the dataset import retried the refusal on six chunks and cut the text to 300 characters.
- The ExifTool pool removes its `op-exiftool-*` temporary directory when it ends (close, garbage collection, interpreter exit, Celery pool-child shutdown); it was left in `/tmp` before.

- **A bulk run whose files waited and were then stored ends `completed`.** The run's `failed` count and its `completed_with_errors` status counted every failure it had seen, so files that waited for an engine that was refusing and were stored after it came back still ended the run with errors, and `processed` counted each of them twice. A transient failure is now reported as `waiting`, not `failed`, and a file stored by a later pass leaves the failed count: `failed` is what is still failed at the end.
- **The frame engine and the API agree on keepalive pings.** The engine's gRPC server ran on gRPC's defaults (no pings without calls, 5 minutes apart) while the API's channels pinged every 30 s even when idle: the server answered with `GOAWAY too_many_pings` (354 times in a 1 hour speed chain). The server's policy is `frame_engine.front.SERVER_OPTIONS`, the API's is `src.clients.frame_engine.ENGINE_CHANNEL_OPTIONS`, and a test runs both at 1/30 of the durations over a real channel.
- **One refused readiness probe no longer refuses an ingest request.** The probe of the engine, made before a batch, took any transport failure (a GOAWAY on its channel) for "not ready" and the request answered 503 with nothing stored. The probe is now asked again on the next channel (3 attempts, 0.1 s and 0.2 s apart, 2 s each), an engine that refuses connections is still judged in about 0.3 s, and the log and `op_engine_probe_total` tell "the engine answered not ready" from "the engine could not be asked".
- **ExifTool no longer forks the API while engine calls are in flight.** PyExifTool starts ExifTool with `preexec_fn`, which makes Python `fork()` a process whose gRPC threads have calls in flight; four photos of a 10,000 photo run failed with `INTERNAL: Stream removed`, each in a request whose first capture read started the process. The API's lifespan and a job worker's pool children now start the processes before any gRPC channel exists, and every start, a replacement included, runs without `preexec_fn` (`vfork`), with the parent-death signal set by `setpriv --pdeathsig` (ExifTool does not exit when its input closes).
- **A call the transport lost is sent to the frame engine again.** Six photos of a 10,000 photo run failed with `INTERNAL: Stream removed` or `RST_STREAM error code 1` although the engine had decoded most of them; the client sent again only `UNAVAILABLE` and overload. The engine call is a pure function of the photo, so a status the transport made (`INTERNAL` whose text does not start with the engine's own prefix `frame engine:`) is now sent again up to 3 times; an `INTERNAL` the engine raised for the photo is not.
- **A failed engine call can be traced.** `frame_engine_call_failed` names the gRPC code and the number of attempts, every API log line carries the process id (`pid`) beside the request id, and `op_engine_call_failures_total{code,outcome}` counts failed attempts as `retried` or `exhausted`. The baseline benchmark clients (`scripts/bench/run_baseline.py`, `suite_ingest.py`) record each failed photo's name, error kind and message (`failed_photos` in the report), and a refused request names its status, request id and answer.
- **A photo is stored whole or not at all.** The images doc was written before its items; when the items step failed, or the writer died between the two writes, the claim was released but the doc stayed, so the next upload of the same bytes answered `duplicate`, no item was ever written and the bulk ledger marked the file done: the photo sat in the library with no objects. A document the store refused was only logged and the photo still answered `success`. Now the images doc lists its items (`item_ids`), a `duplicate` needs every listed item to exist (also when a content claim finds its holder), and the next ingest of an incomplete image completes it: it CREATES the items no existing item stands for and rewrites none (a detection whose box overlaps an item of the image at IoU 0.5 or more is that item, the rule a re-detection uses, so a detector that is not bit-stable adds no second item; a stored item, a person's box and the holdout are never touched), under a lease on the images doc so two repairs of one image never run at once; nothing is deleted. An incomplete image that a writer may still be writing is answered `failed` with the new `error_kind` `incomplete_write`; a refused item or images doc answers `failed` with `bulk_index`. A writer that sees its own write fail marks the doc (after the answers are out) so the retry completes it at once; otherwise the repair waits `REPAIR_AFTER_S` (6,727.7 s, 112 minutes: the 28 requests of the longest path in a row, each at most 4 attempts of the 60 s client timeout, plus the 429 pauses). A failing unit fails only its own photo. `delete_items` takes the ids of deleted items off the list first, a combine does not copy it, and a doc without the field (written before this change) counts as whole. New index fields `item_ids`, `ingest_incomplete` and `repair_started_at` (the mapping migration adds them, one request each), the counter `op_ingest_whole_total{event}`, and `scripts/bench/ingest_consistency.py --project <slug>` (read only, exit code 1 on any inconsistency) for the sweeps. Upgrade: every API and worker container must run the new code before ingest resumes (a normal `docker compose` update recreates them together); an old container that deletes items leaves a list naming a missing item, which the next ingest of the same bytes repairs by creating that item again, and an old combine copies the source's list so every combined image looks incomplete. Then run `scripts/curation/backfill_item_ids.py --project <slug> --apply` once to list the items of existing images (optional). A bulk run still counts `incomplete_write` as an attempt until its ledger treats it as transient.
- **Wrong box vectors on items with many boxes.** On OpenSearch 3.x with derived source (k-NN issue 3623, fixed upstream in 3.10), an item document with 150 or more nested documents across its nested fields (75 boxes with their vectors) was read back with another item's box vectors on search, `GET` and `mget`, and any partial update, scripted update or `update_by_query` then wrote them to disk (measured on 3.6.0: 96% of items at 75 boxes, none at 74). Items can no longer reach that size (see Changed). `docs/opensearch_schema_design.md` no longer says `_update` is unaffected.
- **Large photos no longer stall the GPU decode.** Finding the end-of-image marker of a photo with bytes after it (a motion photo, maker data) scanned the file in an interpreter loop, about 80 ms per 7 MB photo with the interpreter lock held, which capped one `gpu_image_prep` process at about 7 photos per second and halved bulk ingest of large photos. The scan is now one vectorised pass (about 2 ms, lock released); `MODEL_VERSION` is 3, so an upgrade replaces the installed model.
- **Label operations have their own queue.** `label_op` and `label_undo` run on a new `interactive` queue consumed by the new `interactive-worker` (`OP_INTERACTIVE_CONCURRENCY`, default 2), so bulk jobs on `jobs` cannot keep a person's label waiting. `GET /jobs/{job_id}` serves `queue_ahead` for a `queued` job: how many jobs are queued before it on its queue.
- **Assist loop sizes its own scope.** `POST /assist/loops` without `scope.min_root_size` now chooses it from the serving partition (40, or the size of the tenth largest cluster when fewer reach 40) and the stored run records the number; it no longer refuses `no_roots` on a partition of small clusters. An explicit value is kept, and the start form leaves the field empty by default.
- **Class counts agree with the class list.** A class name filter (`class_names`, `exclude_class_names`) matched an item's detector proposal name even after the item was labelled another class, so a class's list was longer than its `GET /classes` count (person 444 against 432). The proposal now names an item only while it has no class.
- **Image editor: held arrow keys.** Moves queued before the first answer was back all sent the item's old geometry revision (a `409`) and moved from the old box; each move now takes the revision and box the commands ahead of it left.
- **Class picker accepts a typed name.** `POST /classes` stores a display name such as "Traffic light" under its registry slug (`traffic_light`, the same rule ingest by name uses) and answers that `class_name`; a name with no letter or digit is still `422 invalid_class_name`. The `suggested_name` field of that error is removed.
- **The Anthropic `env` endpoint probes and labels.** With `OP_VLM_PROVIDER` unset, an `OP_VLM_URL` on `api.anthropic.com` is now the `anthropic` provider (it was `vllm`, so no `anthropic-version` header was sent and `/models` answered 400); an explicit `OP_VLM_PROVIDER` still wins.
- **Audit counters.** `POST /audit/start` waits for its marks to be searchable, so `GET /audit/report` right after a draw counts every drawn crop as waiting instead of a lagging share of them.
- **Small-crop thumbnails.** `GET /crops/{crop_id}/thumbnail` serves a box under 32 px on its long side with its surroundings (the preview cut, at the thumbnail size) instead of a few pixels that showed as a black tile, and a box under one pixel wide renders instead of answering 400.
- **Adopt detector classes.** An item excluded while an adoption runs is no longer given a class, and detector names that normalize to nothing no longer count as pending items (the workflow step now reaches done and "adopt again" stops repeating).
- **Navigation.** The desktop and menu navs have distinct landmark names, the menu closes when the window grows to the desktop layout, and the scroll and back chevrons are icons.
- **Crop preview cache.** The `GET /crops/{crop_id}/preview` cache is bounded in bytes (16 MiB per process) instead of by entry count, so 2048 px previews cannot grow it past that.

- `GET /crops` and `GET /review/{tab}` serve `hidden` (`test_holdout`, `excluded`), the items the page leaves out, so a total lower than the dashboard's explains itself.
- `GET /review/tabs` serves `available`, `unavailable_reason` and `count` per tab (the counts come from one `_msearch`), and the sort-fallback note reads "Sorted by X. 'Y' needs a clustering run." instead of naming the index field.
- `GET /clusters` serves `empty_reason`, `empty_message` and `pending_partition` so an empty list says whether no run was served, a built partition waits for activation, or a filter matched nothing.
- `GET /stats/dataset` serves `labeled.total` and `labeled.rows` (key, label, count, share) for every provenance including imported labels, and `regions.coverage_share`; the dashboard summed the counts itself and left imports out, so it showed fewer labels than the project holds.
- The GPU letterbox and the CPU letterbox un-map with the pad they paste at: a frame whose margin is odd (for example a 101x61 photo into a 640 square) was un-mapped half a pixel off, now the pad is the integer paste offset on both paths. The geometry is one module, `src/domain/image_geometry.py`, copied into the GPU image-prep model directory (`models/gpu_image_prep/1/image_geometry.py`, held byte-identical by a test); the model version is 2, so an upgrade replaces the model files.
- A photo with an EXIF orientation of 5-8 (a phone held upright) is read upright everywhere: `/embed`, `/analyze` objects and crops, the CPU detect-and-embed path, the batch ingest image size and the resize and crop of a dataset export. Before, those paths used the stored sideways pixels, so an exported box landed beside its object and the crop embedded the wrong region. Orientation 1 is unchanged. `decode_image` moved to `src/utils/image_decode.py`.
- API shutdown unpublishes the Triton pool and the shared executor after closing them, so nothing later in the process is handed a closed pool (it gets the "not initialized" refusal instead).
- The 0.6.0 upgrade refuses, at verify and before deleting anything, when it cannot find a project's class registry (no registry document and no `class_registry.json` where the project record says) and the project's items carry classes; the message names the project and the expected path. A project with no registry and no classed items still upgrades. Two earlier faults stopped every real upgrade: verify counted the seeded built-in models as unexpected rows, and the index reopen after the analysis-settings step passed a duration string as the transport timeout.
- A batch write that errors on an item (a failed bulk request, a mapping error) is reported in that item's `failed` entry (`reason: write_failed`) on `POST /crops/discard_batch`, the new-class resolve and the assist apply, not as a `conflicts` entry that says someone else edited it. A 4xx bulk error is no longer retried. Label operations and the assist loop fail the job on an unwritable item.
- **Ingest decoding.** A JPEG with data after the end-of-image marker goes to the GPU path, a JPEG with a harmless libjpeg SOS warning decodes through Pillow, and the detector model loads on demand before a decoupled stream.
- **Ingest database load.** One ingest batch holds a bounded number of PostgreSQL connections, and a bulk batch the route answers with 503 and `Retry-After` is retried.
- **Source backfill.** The purge counts only updated documents, retries a pass that hit only version conflicts, and bounds those retries.
- **Class names.** A natural class name selects the existing class and creating one is explicit; the project delete dialog says the slug is retired for good.
- **Locks and disagreements.** The editor lock, not the automated-writer lock, is served as `geometry_locked`; the editor shows the served lock reason on a locked row; the disagreements queue lists only items the probe has an opinion on.
- **Images and near-duplicates.** An uploaded image shows under your own file name, and a near-duplicate run that finds no groups names the images it could not compare.
- **Interface fixes.** The editor header no longer sticks on Saving, the Review source pane ends under its image, the Table keeps items selected in another view, the next steps refresh after a clustering run, and the Promote Triton name pattern accepts hyphens.
- **Next steps** read the keymap inside the project scope, and the Export step counts the exports on disk.
- **Filters and endpoints.** `audit_outcome` is forwarded to `GET /clusters`, and the VLM endpoint list refuses `interactive-worker` as a host.

### Removed

- **`pool` and `assign` on the cluster profile body.** They were stored and never read; a cluster profile document carrying them is now a 422 like any unknown field.

### Added

- **Embedding spaces.** A project can hold more than one embedding of its items, boxes, frames and item text. `GET /curation/projects/{project}/embedding/spaces` lists them and `GET /curation/embedding/models` lists the encoder versions the deployment can serve. `POST .../embedding/spaces` registers a candidate space and `POST .../spaces/{space_key}/build` fills it in the background (a reindex run, cancellable at `POST .../embedding/reindex-runs/{run_id}/cancel`) while the primary keeps serving; `POST .../spaces/{space_key}/promote` swaps it in as the primary in one step (a promote also starts a cluster run and a near-duplicate score on the new vectors) and `POST .../spaces/{space_key}/retire` removes it. A build checks the storage estimate first. New error codes: `embedding_space_exists`, `embedding_space_not_found`, `embedding_space_not_ready`, `embedding_model_unavailable`, `embedding_insufficient_storage`, `embedding_capacity_unknown`, `embedding_evaluation_missing`, `embedding_run_not_found`. A project's existing PE-Core vectors are its default spaces under their old field names, so nothing moves on upgrade. `docs/ARCHITECTURE.md` and `docs/CURATION.md` describe the model.
- **Cluster partitions.** A clustering run writes a versioned partition instead of overwriting cluster ids: `POST /curation/projects/{project}/clusters/runs` starts one (202), `GET .../clusters/partitions` and `.../partitions/{partition_id}` read them with their method, backend, counts and metrics, and `PUT .../clusters/activation` (202) serves one (`409 partition_conflict` when the caller did not see the current serving partition). Every cluster has a stable `cluster_uid` that a later run keeps when its members mostly stay together; a cluster you named or anchored keeps its members; a member is `assigned`, `review` or `unassigned`. New items are placed on the serving partition as they are ingested, and a periodic refresh starts a full run when the project has grown. The method, its parameters, CPU or GPU, the refresh rule and whether a finished partition is served at once are a revisioned `cluster_profile` (`/curation/projects/{project}/cluster_profiles`).
- **Near-duplicates** at two levels (image and item), as groups built from vector similarity: `GET /curation/projects/{project}/near_duplicates/status`, `POST .../near_duplicates/runs` (202), `GET .../runs`, `.../groups` (filters `level`, `purpose` `dedup` or `leak`, `min_size`, `has_holdout`) and `.../groups/{group_id}`, and `POST` / `DELETE .../near_duplicates/decisions` to record that a pair is `same` or `different` (a decision survives re-runs). Items and images carry `near_dup_group_id`, `near_dup_group_size` and `near_dup_is_representative`; the cuts are a revisioned `near_dup_profile`. The service keeps the groups current in the background and rebuilds them weekly.
- **Serving profile and multi-server Triton routing.** `/curation/serving_profiles` (list, get, put, delete, activate) is a deployment-wide revisioned document naming the Triton servers, the models each keeps resident, instances, the GPU image-prep settings and priorities. With a profile active, every Triton caller (inference, analyze, OCR, embed, ingest, the workers) asks a router for a server that holds the model it needs; a profile change is picked up on the next poll, and a rebuild that fails leaves the router refusing calls. With no profile the single `TRITON_URL` server serves as before.
- **Auto-label loop control.** `POST /curation/projects/{project}/assist/loops/{loop_id}/pause` and `PATCH .../budget` pause a loop at the next time slice and edit its budget while it runs; the loop state carries a `control` block (`can_pause`, `can_resume`, `can_cancel`, `can_edit_budget`, `can_rollback`, and why a resume is blocked). Budgets are reserved before every VLM call and settled from the endpoint's reported usage (crops, requests, tokens, wall time per slice); a call with no usage is charged what it reserved. Presets are `assist_loop_presets` documents. The whole record is in PostgreSQL.
- **`Idempotency-Key`** on the routes that start a job: a repeat with the same key returns the first job (project create answers 200), and the same key with other parameters answers `422 idempotency_key_reused`. `GET /curation/jobs/{job_id}` reads a deployment job by id.
- `./openprocessor ocr purge [--dry-run] [--yes]` empties the core text index and writes a counts-only record to the new `privacy_purges` table (revision `0004_privacy_purges`); `faces purge` writes to the same table, and the upgrade imports an existing `data/audit/*.jsonl` once.
- `OP_DB_BACKUP_DIR` and `OP_DB_BACKUP_INTERVAL_H` make the periodic worker take a `pg_dump` on a schedule; `docker-compose.pgbouncer.yml` is an opt-in PgBouncer in front of PostgreSQL; the `monitoring` profile gains Flower, a Valkey exporter and a scrape job for the Celery workers' own metrics (`OP_WORKER_METRICS_PORT`), with job gauges `op_jobs{kind,status}`, `op_jobs_oldest_queued_seconds` and `op_jobs_failed_total`.
- `OP_BATCH_SYNC_MAX` (default 500): the number of matching items above which the batch routes queue a job instead of working in the request.
- Developer guards: a noqa-count ratchet, a process-state ratchet (the API keeps no per-process state outside a reasoned list), a file-lock guard with no baseline, `tests/` type-checked by mypy, prettier, eslint and knip hooks on `frontend/`, ruff on the frontend Python, and a two-command db test tier. See `CONTRIBUTING.md`.
- Capture metadata at ingest: capture time (EXIF `DateTimeOriginal` with offset and sub-second, the GPS UTC delta as a fallback), camera make, model and lens, orientation and the GPS fix are read with ExifTool through one long-lived `-stay_open` process per worker and stored on the image; items carry the two capture times only. The `libimage-exiftool-perl` package is in the API image and `pyexiftool` 0.5.6 is a dependency. A missing tag leaves the field empty; an ExifTool outage stores `exif_status` `unknown` and no coordinates.
- `GET /crops` and every route taking the shared item filter accept `taken_from` and `taken_to` (inclusive ISO days) and `image_id`; the item wire has a `capture` object (no coordinates).
- `GET` / `PUT /curation/projects/{project}/location_policy` (`drop`, `store_coarse`, `store`); a change that keeps less starts the `location_purge` step of `source_backfill`. `POST /source_backfill/runs` takes an optional `steps` list (`content`, `capture`, `location_purge`); the capture step fills images ingested before this release.
- A `drop` project's exports strip the GPS tags from the copied image files losslessly; a combine keeps a copied position only as far as the target project's policy allows.
- `GET /map` and `GET /map/cells` (GeoJSON grid cells from an OpenSearch `geotile_grid`) for the Cropwright Map page; `OP_MAP_TILE_URL` and `OP_MAP_TILE_ATTRIBUTION` set the basemap tiles the browser draws (OpenStreetMap by default).
- **Control data in PostgreSQL.** Projects, classes, config documents and their activations, settings, holdout freezes, label operations, events and jobs are PostgreSQL rows; row-level security isolates each project's rows.
- **A job runtime on Celery.** Jobs are rows in the `jobs` table run by Celery workers (`jobs-worker`, `periodic-worker`, `open-vocab-worker`, `cluster-worker`), with `jobs-beat` for periodic work. A reaper runs every 30 seconds: it recovers jobs whose worker died, resumes interrupted resumable jobs, and prunes old events and finished jobs. Every long operation of the curation API, the trainer, the evaluator and the model export is a job on it (see the Changed entry on `202` responses).
- **Job routes.** `GET /curation/projects/{project}/jobs` lists a project's jobs (newest first, filtered by `kind` and `status`, keyset pages) and `GET /curation/projects/{project}/jobs/{job_id}` returns one; another project's job answers `404 job_not_found`.
- **Serving, cluster and assist-loop presets** as revisioned documents like the prompt packs: `/curation/serving_profiles` (deployment-wide), `/curation/projects/{project}/cluster_profiles` and `/curation/projects/{project}/assist_loop_presets`, each with list, get, put, delete and activate.
- **`./openprocessor db backup|restore|verify`** (`verify` reports class drift, missing indexes and storage problems).
- **Settings** `OP_DB_*` (host, port, database, roles, password files, pooler, SSL mode), `OP_API_REPLICAS` and `OP_DB_API_CONNECTIONS_TOTAL` (connection pool sizing), `OP_QUEUE_URL` and `OP_QUEUE_PASSWORD_FILE` (the task queue).
- **A `small` GPU profile for 12 GB cards** (#42). The installer and `setup.sh` pick it for a Triton card with 12 to 15 GB free (`standard` is now 16 GB and up, `minimal` under 12 GB): all models, one instance each, max batch 16. It builds engines with the new small TensorRT target (2 GB workspace, engine max batch halved, floor 16). `./openprocessor models install|repair` take `--build-target default|small` and `--workspace GB`; `.env` keys `OP_TRT_BUILD_TARGET` and `OP_TRT_WORKSPACE_GB`. `standard` is unchanged. See INSTALLATION.md, "12 GB cards".
- Engine build stamps record the build target and workspace, so a changed target rebuilds only the affected engines and a switch between `standard` and `full` rebuilds nothing. Stamps written before this release count as the default target and workspace, so an upgrade rebuilds nothing.
- **Per-stage timing on curation kNN search** (#414, #356). `GET /search/text` and `GET /search/similar` answer with a `Server-Timing` header naming the wall milliseconds of `bootstrap`, `encode` (text only), `source_vector` (similar only), `filter_build`, `knn_page`, `knn`, `unembedded_count` and `hydrate`, plus `encode_cache_hit` and OpenSearch's own `os_took_ms`; the same stages feed the `op_search_stage_seconds{route,stage}` Prometheus histogram. `knn` and `unembedded_count` run together, so `knn_page` is their wall span. The JSON body and `contracts/` are unchanged, and an error response carries no header. `retrieval_eval.py latency` reports p50/p95/p99 per stage on distinct COCO captions, unfiltered and by filter selectivity band, and `scripts/bench/replicate_items.py` grows a project's real items to a target size for the 100k and 1M item checks. The numbers are in `docs/PERFORMANCE.md`.
- **Ingest profiles** (#366). A project's ingest detector is now a named, revisioned config document (`/curation/projects/{project}/ingest_profiles`: list, create, get, revisions, save, delete, validate, schema, clone, activate, active, rollback, deactivate), with the same history and rollback as prompt packs and region profiles. A profile has a required `primary` detector and an optional `secondary` classifier, each with `model`, `version`, `input_size`, `labels_path`, `confidence_floor` and `batch_limit`; a field left empty inherits the `OP_INGEST_*` value. Activation checks Triton serves the models (422 with the reasons; `force` bypasses only an outage). With no profile active the deployment's `OP_INGEST_*` settings apply. A read-only `coco80` template ships; the `ingest_profile` project-clone axis copies profiles and the activation.
- Every reader of the ingest detector now resolves it through one function, so a project's own detector is also used by the open-vocabulary validation, the class-source catalog and the empty-VLM-answer repair, the model catalogs, and `DELETE /models/{name}` (refused with `detector_in_use` while an active profile names the model).
- **Processing plan model, first slice** (#67 P1): `src/domain/processing_plan.py` (closed branch vocabulary, dependencies, per-route allowlists, default plans, `resolve` with typed refusals including `faces_disabled`) and the wire models in `src/schemas/processing_plan.py`, with `tests/test_processing_plan.py`. No route, model or wire uses them yet; `docs/design/processing_plans_plan.md` is updated for #379, #428 and #220 PR 1.
- Deployment-wide face switch (#379): `OP_FACES_ENABLED=false` (installer flag `--no-faces`) turns the face models off everywhere. The face, person and `/search/face` routes and the `faces` cluster index answer `400 faces_disabled`; ingest and analyze skip faces and report `faces_enabled: false` (new field on the ingest and analyze responses); the opt-in overlay `docker-compose.faces-off.yml` (added by the CLI and the Makefile) stops Triton preloading SCRFD and ArcFace; the installer skips the `faces` model group.
- `./openprocessor faces purge [--dry-run] [--yes]` (#379): deletes the face index, the face FAISS files and the face link on people documents, and writes a counts-only record to `data/audit/faces_purge.jsonl`. `--yes` requires faces to be off first. Command line only, no API route.
- `GET /curation/projects/{project}/search/similar` (#402 step 1): kNN from the stored vector of a crop (`crop_id`), with the same filters, default exclusions and page as `/search/text` and no encoder. A crop that is not in the project is `404 not_found`; one without a vector is `409 crop_not_embedded`. Cropwright adds a "More like this" action on crop cards and in the review pane.
- `POST /curation/projects/{project}/search/image` (#402): semantic search by a picture. The upload (or an `image_id` already in the project) is decoded once, optionally cut to a normalized `box`, encoded with the PE image tower and ranked like `/search/similar`; nothing is stored. Over `OP_SEARCH_IMAGE_MAX_BYTES` (20 MiB) or `OP_SEARCH_IMAGE_MAX_PIXELS` (50 MP) is `413`; an encoder that cannot answer is `503 image_encoder_unavailable`, never an empty page.
- `target=item|box` on `/search/text`, `/search/similar` and `/search/image` (#402): `box` ranks the per-box vectors (nested kNN over `region_box_embeddings`) and returns the parent item with `matched_box_id` and `matched_box_stale`. `/search/similar` also takes `box_id` to use one box's stored vector as the query (`404 box_not_found`, `409 box_not_embedded`).
- Native dataset import for Pascal VOC XML and Open Images CSV (boxes plus class descriptions, MID to name), auto-detected, with class identity by name (#370). New issue codes: `voc_xml_invalid`, `voc_size_missing`, `voc_difficult_skipped`, `openimages_csv_invalid`, `openimages_class_unknown`, `openimages_class_duplicate_name`, `openimages_group_skipped`, `openimages_image_split_conflict`, `openimages_image_unreferenced`, `image_file_missing`. The `image_size_mismatch` label is now format-neutral; its code is unchanged.
- Native dataset import for CVAT for images 1.1 (`annotations.xml`), Label Studio (full JSON export, rectangle labels), KITTI (`label_2` + `image_2`), CreateML JSON and LabelMe JSON, plus YOLO datasets whose class names come from `classes.txt` / `obj.names` instead of a `data.yaml` (#370). Same path as VOC and Open Images: auto-detected, classes carried by name never by index (a YOLO dataset with no names source is refused), no-object images are negatives, rotated boxes and non-box shapes are skipped. New source formats `cvat`, `labelstudio`, `kitti`, `createml`, `labelme`; new issue codes `cvat_xml_invalid`, `labelstudio_json_invalid`, `labelstudio_task_skipped`, `createml_json_invalid`, `labelme_json_invalid`, `yolo_names_file_invalid`, `shape_not_box_skipped`. User guide: `docs-site/docs/guides/dataset-import.mdx`.
- `GET /curation/projects/{project}/label_ops` pages with `after` and serves `next_after` (newest first by `op_id`; a malformed `after` is 422) (#419).
- `gpu_image_prep` waits for device memory instead of failing into the CPU fallback (#392): each photo reserves its decoded frame from `DEVICE_BUDGET_MIB` (default 2048) and waits at most `BUDGET_WAIT_SECONDS` (20); the budget is reserved at load, so an instance that cannot hold it fails to load (ingest then decodes on the CPU, visibly); a failed allocation, a timed-out wait and an over-sized photo are the counted routes `cpu_gpu_memory` and `cpu_over_budget` in `op_ingest_decode_total` and `op_reprocess_decode_total`; a `budget` stage counter shows the wait.
- Opt-in ingest load profile (#393): `OP_LOAD_PROFILE=ingest` (overlay `docker-compose.ingest-focus.yml`, added by the CLI) preloads only the detector and the PE encoders, which frees 27.7 GB on a 48 GB card; the face, MobileCLIP and OCR models load on their first call, so every endpoint still answers. Per-model memory and the endpoint check: `docs-site/docs/operations/ingest-load-profile.mdx`. The default (`full`) is unchanged.
- `scripts/bench/gpu_prep_parity.py`: captures and compares `gpu_image_prep` answers before and after a change.
- Auto-label loop (#286): `POST /assist/loops` (a dry-run plan by default, then a start), `GET /assist/loops`, `GET /assist/loops/{loop_id}`, `GET .../nodes`, `GET .../nodes/{node_path}/members`, `POST .../cancel`, `POST .../resume` and `POST .../rollback`. It samples each cluster, asks the VLM, writes the top class to the cluster's other free members when an exact bound shows the cluster homogeneous (`class_source: assist_propagated`, a machine label kept out of the training export until reviewed), splits what fails and recurses, within a hard crop, request and time budget, with an optional second-model audit that pauses the loop below its floor and a rollback that keeps anything changed since. It runs in the new `curation-assist-loop-worker` service (profile `curation`) and never overwrites a human, validated, excluded or holdout item. See `docs-site/docs/guides/auto-label-loop.mdx`.
- The scripted release acceptance run covers the 0.7.0 features: `health` asserts `services.models.ok` and `/live`, `cluster` checks the served sort and filter, `label_agreement` (no `label_purity`) and that cluster facets equal the filtered crop totals, the new `label_ops` phase batch-labels, dry-runs, undoes and re-undoes an operation with holdout and validated items unchanged, an optional `loop` phase dry-runs the auto-label loop, and `metrics` checks the GPU decode fallback rate and Triton's `op_gpu_prep_stage_*` counters (skipped when absent). New flags: `--control-plane-only`, `--triton-metrics-url`, `--decode-fallback-max`, `--label-ops-crops`.
- Bulk label and move are recorded as label operations (`op_id` on `PUT /crops/batch_label` and `POST /crops/move`, a `label_op_id` tag on each written item, `op_id` on its class history entry), and `GET /label_ops` lists them with how many items still carry each label. `POST /label_ops/{op_id}/undo` undoes one by id, item by item: a later edit, an exclusion, a class merge or the test holdout keeps the item, a renamed restore target is refused, a dry run is the default, and an operation of up to 20,000 items is undone in one request. Records are rows in PostgreSQL.
- `GET /clusters` is typed (`ClusterListResponse`) and sorts and filters on the server: `sort`, `dominant_class`, `detector_class`, `min_size`, `max_size`, `validation_state`, `flag`, `needs_review`. Cards gain `detector_top_class`, `detector_top_share`, `detector_conf_mean`, `validation_state`, `review_counts`, `needs_review_count` and `flags`; the response gains `sort`, `sort_options`, `flag_vocabulary` and `truncated`.
- The shared item filter takes `detector_class_name`, `detector_conf_min`, `detector_conf_max` (exclusive) and `review_tab`; `GET /crops` sorts by `detector_confidence`; new `GET /clusters/{cluster_uid}/facets` counts a cluster's members by detector class, class source, validation, review tab and detector confidence for filter chips.
- Self-seeding docs screenshots (#335): `capture_docs_screenshots.py --seeded` seeds its own public projects on an isolated GPU-less stack (`docker/test/compose.docs-shots.yml`, with a stand-in segmenter) and captures 17 states in one run; the harness host ports are `VERIFY_*_PORT` variables.
- Research notes for the cluster program (outcome summary, decision per arm, fine-grained and standard-benchmark results, Leiden prototype, judge harness) under `docs/research/`, with their research scripts and tests. No product behaviour changes.
- Cluster scoring: BCubed, AMI, risk-coverage and view/size pair strata in `scripts/bench/cluster_eval_metrics.py`; a scorecard envelope (`scripts/bench/scorecard.py`) that refuses quality fields on a synthetic dataset; seeded calibration/heldout splits by source image or identity (`scripts/bench/eval_split.py`, 3,000-item split under `scripts/datasets/manifests/splits/`) with a refusal to score on what was tuned on; `scripts/bench/setp_inventory.py`.
- Cluster-quality evaluation harness: `scripts/bench/cluster_eval.py`, `cluster_eval_metrics.py` and `cluster_eval_set.py` (pair precision and recall, false-merge and false-split rates, stability, protected-item moves) and a recorded baseline (#341, `docs/research/cluster_eval_baseline.md`).
- Host IO-pressure sampling in `scripts/bench/scale_run.py` (#337).
- Stage timing inside `gpu_image_prep`: Triton counters `op_gpu_prep_stage_seconds` and `op_gpu_prep_stage_observations` per stage (queue, decode, letterbox, detect, embed_frame, embed_crops, embed_pe, crop_copy, crop_jpeg, blur) on the Triton metrics port; `STAGE_SYNC=1` attributes asynchronous kernel time for profiling runs.
- `scripts/bench/run_baseline.py --reps N --drop-cache` (fresh project per repetition, page cache dropped, load average and a `gpu_prep_stages` block in the report); `scripts/bench/ingest_profile.py` (the stage profile protocol and per-stage table) and `scripts/bench/sample_copy.py` (seeded NVMe sample copies under neutral names).
- The embed reprocess pass sends photos of at least 3 MP to the GPU decode model with the stored boxes (28 img/s against 12 on the CPU route for about 21 MP photos, API CPU 0.03 against 0.50 s per image) and counts routes in `op_reprocess_decode_total` (#259).
- The embed reprocess pass embeds two 64-photo chunks at once, so no chunk boundary idles the encoder: 51 against 28 img/s on about 21 MP photos with the GPU decode, 85 to 92 percent GPU busy, API CPU 0.025 s per image (#259).
- Measurement log for the 0.7.0 work: `docs/research/v070_measurement_log.md`; research notes on the three clustering kinds and on spatial memory.
- `/health/pe_text` reports `pid` and `cache_scope`.
- **The media image and the two media workers** (the base of playing a video a browser cannot play). `openprocessor-media` is the API's Python runtime plus a pinned jellyfin-ffmpeg 8.1.3-2 build (GPL-3.0-or-later, a separate program run as a child process, never linked; licence text at `/usr/share/doc/media/`, source at the `v8.1.3-2` tag). `media-remux-worker` (queue `media_remux`, CPU) and `media-transcode-worker` (queue `media_transcode`, the card `MEDIA_GPU_ID`, never shared with a remux) are always on; `OP_MEDIA_REMUX_CONCURRENCY` and `OP_MEDIA_TRANSCODE_CONCURRENCY` set their pools, `OP_MEDIA_IMAGE` the image. Prepared versions are the writable store kind `video`, written only by those two workers.
- **Remux, the lifecycle of a prepared video and the cache bound** (the media workers' first jobs). One ffmpeg runner starts every child with a scrubbed environment, only the `file` protocol and the `mov` demuxer, in its own process group, killed with its job and by the parent-death signal; a cancel is seen at each progress line. A startup self-test reports `nvenc` and `nvdec` in the worker's capabilities. Job kind `library_video_remux` copies the video stream into an MP4 (`hev1` retagged `hvc1`, audio copied or encoded to AAC, `+faststart`) and ends with a reason from a closed set, never ffmpeg's text. Every attempt gets a new row and idempotency key (`video-playable:<playable_key>`); a preparing row whose job died is `failed` with `job_lost` and replaced by the next ask; a recent non-retryable failure waits 10 minutes. Job kind `library_video_cache`, started by the 10-minute tick `op.periodic.video_cache`, fails dead preparations and evicts the least recently played versions down to 90 percent of `OP_MEDIA_CACHE_MAX_GB` (gauge `op_media_cache_bytes`).

### Changed

- The decode route counters `op_ingest_decode_total` and `op_reprocess_decode_total` are one counter, `op_decode_route_total{route,path}` (`path` is `ingest` or `reprocess`); dashboards and alerts that read the old names must move to it. The release acceptance `metrics` phase reads the new name.
- **Breaking: long operations answer `202` with a job id instead of working inside the request.** Follow the job with `GET /curation/projects/{project}/jobs/{job_id}` (the body also names the record, such as `op_id`, `import_id` or `run_id`). Affected: `POST /curation/projects` (below), project delete and combine; `PUT .../crops/batch_label`, `POST .../crops/move` and `POST .../label_ops/{op_id}/undo`; `POST .../crops/region/undo_batch` and `POST .../review/new_class_proposals/resolve` above `OP_BATCH_SYNC_MAX` matching items (200 as before at or below it); dataset upload and import (and resume); `POST .../ingest/bulk` and the source run and event routes; non-dry-run `POST .../assist/runs`; `POST .../pipeline/auto_label/start`; scores, probe, projection and false-positive centroid builds; `POST .../vlm/label_batch` and `.../vlm/verify_region_batch`; `POST .../train/promote/{job_id}`; and the new cluster, embedding-space, near-duplicate and source-backfill routes. A job has the statuses `queued`, `running`, `paused`, `cancelling`, `completed`, `completed_with_errors`, `failed`, `cancelled` and `interrupted`; an exclusive kind answers `409 job_busy` while one is active. Migration: read `job_id` from the response and poll; Cropwright does.
- **Breaking: clusters are partitions addressed by `cluster_uid`.** Items and boxes carry a `cluster` object (`uid`, `partition_id`, `state`, `score`, `margin`, `assigned_by`, `display_no`) instead of `cluster_id`, `cluster_kind`, `cluster_distance`, `cluster_similarity`, `cluster_is_core`, `cluster_nearest_id` and `cluster_subid`; every `cluster_id` query or body field (`GET /crops`, `GET /regions`, `POST /crops/move`, `GET /assist/runs`, `auto_label/start`, the select and viz scopes) is `cluster_uid`; `GET /clusters` cards drop `purity`, `cluster_kind`, `n_subclusters` and `subcluster_ids`, and a label no longer moves an item to another cluster. The upgrade turns the 0.6.0 candidate clusters into one ready partition per project (one cluster per old id, same members) and serves it; class-id clusters are not clusters any more. Migration: store `cluster_uid` strings, start a run with `POST .../clusters/runs` when the old grouping is too coarse.
- **Breaking: the cluster-refresh service is a beat tick.** `curation-cluster-refresh` is gone from the compose file, `make` and the CLI; `jobs-beat` queues `op.periodic.cluster_refresh` (every `OP_CLUSTER_REFRESH_INTERVAL_S`, default 120; `0` removes it) and the `cluster-worker` runs the run. The growth threshold, deferral and backoff are the `refresh` rule of the active cluster profile (the defaults are the old ones: 200 items, 1800 s, 600 s). The refresh no longer calls auto-promote. Migration: remove the retired variables below; set the rule in the cluster profile.
- **Breaking: job state is in PostgreSQL; the job directories and pause sentinel are gone.** The `/jobs/*` directories for reprocess, assist runs and loops, dataset imports, combine, probe, scores, selection, projection, bulk ingest, auto-label, training and bake-off, the region-drain streak file and the VLM pause sentinel no longer exist, and the `openprocessor-jobs` volume and the mounts that carried them are removed from the compose file. The global VLM pause is a deployment setting that the GPU arbiter and `openprocessor vlm use` write. The detection worker's `--pause-sentinel` is gone and `--sentinel-sleep` is `--claim-poll-interval`. The GPU arbiter is a beat tick run by `gpu-arbiter-worker` in the opt-in `docker-compose.gpu-arbiter.yml`, the only service that mounts the Docker socket; users who enabled the overlay must re-apply it. A training start or probe that cannot get its cards is refused with `gpu_busy`.
- **Breaking: retired environment variables stop startup** (in addition to the five above): `OP_TRITON_URL` (now `TRITON_URL`), `OP_AUTO_LABEL_STATE_DIR`, `OP_ASSIST_JOBS_DIR`, `OP_ASSIST_LOOP_JOBS_DIR`, `OP_BAKEOFF_JOBS_DIR`, `OP_BULK_INGEST_DIR`, `OP_COMBINE_JOBS_DIR`, `OP_DATASET_IMPORTS_DIR`, `OP_PROBE_JOBS_DIR`, `OP_REPROCESS_JOBS_DIR`, `OP_SCORES_STATE_DIR`, `OP_SELECT_JOBS_DIR`, `OP_TRAIN_JOBS_DIR`, `OP_VIZ_JOBS_DIR`, `EXPORT_TASK_DIR`, `OP_CLUSTER_REFRESH_AUTO_LABEL`, `OP_CLUSTER_REFRESH_GROWTH_THRESHOLD`, `OP_CLUSTER_REFRESH_MAX_DEFERRAL_S`, `OP_CLUSTER_REFRESH_RETRY_BACKOFF_S`, `OP_IVF_RETRAIN_CHECK_S`, `OP_IVF_RETRAIN_GROWTH`, `OP_IVF_RETRAIN_MIN_INTERVAL_S`, `OP_MAX_REFINE_MEMBERS`, `OP_RESIDUAL_EMBEDDING_FIELD`, `OP_CROP_DUP_THRESHOLD`, `OP_OPEN_VOCAB_STALE_S`, `OP_PAUSE_SENTINEL`, `OP_PAUSE_SENTINEL_TTL_S`, `OP_WORKER_PAUSE_SENTINEL`, `OP_GPU_ARBITER_TRAINER_CONTAINER`, `OP_PE_TEXT_BACKEND`, `OP_PE_TEXT_ONNX_PATH` and `OP_PE_TEXT_ORT_THREADS`. Each is refused with a message naming its replacement or the reason; `./openprocessor upgrade` strips the retired job-directory variables from `.env`; remove the rest by hand.
- **Breaking: the stack's containers have no fixed names.** They are `<project>-<service>-<n>`; use `docker compose -p <project> exec|logs <service>`, not `docker exec <fixed name>`. Every worker profile (curation, training, export, evaluator) now needs the PostgreSQL and Valkey secrets; `./openprocessor upgrade` and `--repair` create them.
- **Breaking: near-duplicates replace the duplicate threshold.** The exports' `dedup_threshold` is replaced by `collapse_near_duplicates` (keep one representative per group), the per-item `dup_*` score fields are cleared by the upgrade, and a project has no near-duplicate groups until a full build ran (`POST .../near_duplicates/runs`, level `image` and `item`; the weekly build and the background rescore keep them current after that). Before a test holdout is frozen nothing is refused. The first freeze needs a current item-level run; a freeze also holds out every member of an item-level leak group that holds a selected item (`moved_by_near_dup` in the response); and once a holdout is frozen, a re-freeze, `POST .../export/yolo` and `POST .../export/single_class` answer `409 near_dup_stale` while the groups are stale. Migration: run the near-duplicate build after the upgrade and before the first export.
- **Breaking: exact duplicates are keyed on the sampled `imohash`.** The ingest response field `content_sha256` is `imohash`, an image's id is derived from it, and a SHA-256 is computed only to confirm when an `imohash` is already stored. Two files that share an `imohash` but differ in content are kept as two images (counted in `op_exact_key_imohash_collisions_total`) instead of being reported as duplicates.
- **Breaking: semantic search takes an embedding space.** `GET .../search/text`, `.../search/similar` and `POST .../search/image` take `space` and `fuse` and echo the `space` they ranked in; an item reports `embedding_states` per space instead of `embedding_state` and `score_space` on search hits; an unknown space is `404 embedding_space_not_found`. The text encoder runs in Triton only: the in-process ONNX and PyTorch backends and `OP_PE_TEXT_*` are gone, so the API no longer mounts `pe_text_encoder.onnx`; `/health/pe_text` drops `backend`, `requested_backend`, `onnx_path`, `onnx_path_exists` and `triton_fallbacks`; the `Server-Timing` header no longer has `knn` and `unembedded_count` (`knn_page` remains).
- **Breaking: bulk ingest and source runs are jobs.** A run id is a job UUID (it was `bulk_<timestamp>_<hex>`), the queue is rows in PostgreSQL, and the dispatcher is a beat tick (`OP_INGEST_DISPATCH_S`); a run needs `OP_API_LOOPBACK_URL` in the worker and the same image mounts as the API. The one-shot S3 start and the folder one-shot settle are fixed.
- **The API worker count is one setting, `API_WORKERS`** (the installer writes `min(nproc, 32)`; compose passes it as `WEB_CONCURRENCY`). The database, thread and Triton-channel pools are split from deployment totals per process, so more workers do not mean more connections; with several replicas set `API_WORKERS=1` and raise `OP_API_REPLICAS`. `INSTALLATION.md` has the formulas. The API holds no per-process state that another process would need to see.
- **Face routes answer `400` for an undecodable image and `503` for a model failure** (they answered `500` or `200 status: error`); `POST /analyze` reports a failed face stage as `faces_error` and still returns the other stages; the model and vocabulary routes answer `503` when Triton's repository index cannot be read instead of an empty list; ingest fails an image whose blur computation fails (`error_kind: blur_failed`, retried by a bulk run) instead of storing it with a blur of 0.
- **The Triton clients share one routed pool.** The synchronous inference paths, the detection worker and the workers' reindex, import and auto-label embedding all go through the router; the fixed-URL helpers are gone.
- **`/settings` and the monitoring links.** `GET /curation/projects/{project}/settings` returns `resource_links` with the reachability of Grafana, Prometheus, OpenSearch Dashboards and MLflow, probed by the periodic worker.
- **Breaking: the control plane needs PostgreSQL and Valkey, and new secrets.** The stack adds `postgres` (PostgreSQL 18), `valkey` (Valkey 9), `db-migrate` (one-shot schema and index migration), `jobs-worker`, `jobs-beat`, `periodic-worker`, `open-vocab-worker`, `cluster-worker` and `flower` (port 4613, bound to `OP_BIND_ADDRESS`). The API and the workers refuse to start until PostgreSQL, Valkey and OpenSearch answer at the schema revision the image carries. The installer creates `secrets/postgres/`, `secrets/valkey/` and `secrets/flower/`. Back up `secrets/` and the PostgreSQL volume together; `./openprocessor db backup` and `./openprocessor db restore` cover the database.
- **Breaking: upgrading from 0.6.0 is one step.** `./openprocessor upgrade` stops the services, starts PostgreSQL, Valkey and OpenSearch, migrates the schema, copies the 0.6.0 control data (projects, classes, configs, settings, label operations, holdout freezes) into PostgreSQL, verifies it, and only then deletes the 0.6.0 copy from OpenSearch. A failed verification stops the upgrade, writes `UPGRADE_REPORT.json` next to the backup bundle and deletes nothing. Class ids are kept; `class_registry.json` is renamed `class_registry.json.migrated`. An upgrade from 0.6.0 cannot use `--no-start`. `./setup-openprocessor.sh --rollback` restores the 0.6.0 control data from the newest bundle; anything written to PostgreSQL after the upgrade is not carried back.
- **Breaking: `PUT /curation/projects/{project}/settings` requires `expected_revision`.** `GET` returns the current `revision`; a stale value answers `409 revision_conflict`.
- **Breaking: retired environment variables stop startup.** `OP_EVENT_BUS`, `OP_EVENT_LOG_MAX_BYTES`, `OP_REGION_DRAIN_STATE_DIR`, `OP_GLOBAL_CONFIGS_INDEX` and `OP_PROJECTS_INDEX` are refused with a message naming them; remove them from `.env`.
- **Breaking: the class registry moved to PostgreSQL** (a table per project, written with optimistic concurrency; `class_registry.json` is only an export snapshot): the error codes `registry_not_migrated`, `registry_full` and `registry_conflict` and the `migrate-registry` command are gone.
- **Breaking: `POST /curation/projects` answers 202, not 201.** It claims the slug and returns the project in status `building` with the `project_create` job in `job_id`; the directories, indexes and settings clone run in that job, which ends the project `active` (or `failed` with the reason in the job). A repeat with the same `Idempotency-Key` answers 200 with the first job; a taken or retired slug is still 409, before any write. `project.created` is published when the job finishes.
- **`/ready` (and `/health`) now probes the database, the task queue and free disk space.** A down database or queue, or a data or OpenSearch volume below `OP_DISK_CRITICAL_PCT` (default 3 %) free, answers 503 naming it; below `OP_DISK_LOW_PCT` (default 10 %) the body says `disk: low` and stays 200. Ingest, import and dataset or model upload starts answer 507 `insufficient_storage` at critical. The gauge `op_disk_free_ratio{volume}` exports the free fraction. `/live` still probes nothing. Probes now run one after another instead of concurrently.
- **Celery workers and beat exit at start** when the database is unreachable (after a 60 s wait) or at another schema revision than the image.
- **Breaking: error bodies no longer carry `error_type`.** The 500 body and the Triton-unavailable 503 body hold `detail` and `request_id`; use `request_id` and the server log (which still records the exception class).
- **Breaking: `/curation` JSON bodies no longer carry `total_time_ms` and `request_id`.** The `X-Process-Time` and `X-Request-ID` headers remain; core inference routes and their `/v1` aliases are unchanged.
- **Breaking: `POST /ocr/search` is removed.** Use `POST /search/ocr`, which now also takes `page` (0-indexed, `top_k` results per page) and `fuzzy`; its `total_results` counts matching images across all pages.
- **Breaking: `./openprocessor bench` is removed.** Its tool was never in the repository. Use the `make bench-*` targets or Triton's `perf_analyzer` in the `triton-sdk` service.
- **`cachetools` is now a declared dependency** (bounded TTL and LRU caches), so the images rebuild. Saved clustering index metadata is now `<index>.meta.json`; an old `<index>.meta.npy` is ignored (it only held training counts and a timestamp).
- **Breaking: the model export toolchain moved out of the API image into a new `openprocessor-export` image** (#41). The `openprocessor` image (API and curation workers) no longer holds TensorRT, ModelOpt, `/opt/venv-y11`, `/app/export` or the model-repo seed: it is 9.4 GB instead of 21.2 GB. The new image (`davidamacey/openprocessor-export`, `OP_EXPORT_IMAGE`, compose service `model-export`, profile `setup`) is the `export` target of the root `Dockerfile` and shares the runtime layers with the API, so a host pulls them once.
  - `docker compose exec api python /app/export/...` no longer works. Use `./openprocessor models install|repair`, `./openprocessor export <model>`, the `make` export targets, or `docker compose run --rm model-export python /app/export/...`. Every script, doc and Makefile target was moved.
  - `POST /models/upload` and `POST /models/{model_name}/export` still work, through the job queue: the API queues an export job on `gpu_export`, the new `model-export-worker` service (profile `export`, `docker compose --profile export up -d model-export-worker`) builds the engine and loads it into Triton. While the worker is down both routes answer 503 naming it, before anything is saved. Export tasks are no longer reconciled by the API at startup; the reaper recovers what a dead worker left.
  - `docker/evaluator/Dockerfile` is gone: the evaluator is the `evaluator` target of the root `Dockerfile` (9.6 GB, was 14.4 GB; about 1 GB of its layers are its own).
  - The installer pulls and digest-verifies the export image with the rest and prints how to remove it afterwards. An upgrade keeps the old images; `docker image rm` the previous `openprocessor*` tags to reclaim their disk space. Engines built before stay valid.
  - `requirements.txt` no longer carries the export toolchain (`requirements-export.txt`, `pyproject.toml` extra `export`); `cupy-cuda13x` is now declared (it used to arrive through ModelOpt; the CUDA 13 wheel, so the runtime and export images own the same `cupy/` files) and `onnxruntime-gpu` is held to `>=1.24.2,<1.25` so the runtime and export images resolve one version.
- **Breaking: `POST /persons/cluster` gives every face a person and keeps ids stable** (#354).
  - Removed: the `max_persons` query parameter and the `persons_created` and `faces_assigned` response fields. A cap cannot hold when every face gets a person. The 100000-face read cap is gone too (it truncated silently).
  - New response fields: `persons_total`, `persons_kept`, `persons_new`, `persons_retired`, `singletons`, `faces_updated`, `faces_locked`, `faces_skipped`.
  - A group smaller than `min_faces_per_person` becomes one person per face. A re-run keeps each id by member overlap and writes nothing when nothing changed.
  - A person that was named (`named_at`) or merged (`merged_at`) is locked: the clusterer never moves its faces, and new matching faces join it and take its name. Merges made before this change stamped only the moved faces, so the target side of an old merge is protected only if named. There is no migration.
  - The similarity matrix is replaced by an exact range search (same partition as before, no n x n matrix).
  - Fixed: rename and merge built their script by string interpolation, so a name containing `'` failed and could inject script code; they now pass parameters. Merge stamps both sides and gives the union one name; dissolving a person (`DELETE /persons/{id}`) clears its lock stamps.
- **Cropwright gets optional HTTP basic auth** (#351). The installer turns it on when Cropwright is published beyond loopback (`OP_CROPWRIGHT_BASIC_AUTH`, `OP_CROPWRIGHT_BASIC_AUTH_FILE`); `./openprocessor cropwright password` changes the login. The container healthcheck moved to `/nginx-health`, which stays open. See SECURITY.md.
- **Breaking: the unused `backbone_embedding` field is removed** (#410).
  - Removed: the `backbone_embedding` item field, its ingest writer, the dual-head detector export (`export/export_detector_dual_head.*`), `make export-dual-head` and the region-profile field `feature_output`.
  - A stored region profile that still has `feature_output` now fails to load with "unknown field". Remove the key, or re-save the profile from its template.
  - `OP_BACKBONE_EMBEDDING_DIM` and the `OP_INGEST_PRIMARY_`, `OP_INGEST_SECONDARY_` and `OP_REGION_DETECTION_` `FEATURE_OUTPUT` variables are rejected at startup.
  - Existing indexes keep the stored vectors and the dead mapping until the project is re-ingested. Nothing reads them.
- **Every engine group now carries a build stamp** (#415, follows #209): the yolo, mobileclip, faces and ocr engines are stamped in `.install/precision.tsv` like the PE engine (precision, TensorRT version, GPU compute capability, ONNX sha256, flags). An install without stamps rebuilds those groups once on the next `./openprocessor models install` or `repair`; after that a missing stamp, another GPU architecture, a re-exported ONNX or a recorded fallback precision makes the group rebuild instead of being skipped. The precision ledger now lists only `*_fallback` rows as degraded, since FP32 is the designed precision of the OCR and MobileCLIP text engines.
- **A running auto-label loop holds the cluster refresh** (#286): the periodic cluster refresh skips a project while its loop is live, and a label-operation undo over the loop's propagations answers `409 assist_loop_running`, until the loop ends or is cancelled.
- **The compose stack has a new service**, `curation-assist-loop-worker` (profile `curation`); `./openprocessor curation up` and `make curation-up` start it.
- **Re-embed existing vectors before a large ingest.** Crop vectors of items touching the right or bottom image edge were made from a zero-padded crop, and region vectors were made after a JPEG round trip (#259, #360). New data is embedded from the stored box's decoded pixels on every route. For old projects run `POST /curation/projects/{project}/reprocess` with `scopes: ["embed"]` (parts `crop` and `region`). See `docs-site/docs/operations/upgrade-and-backup.mdx`.
- **Image document ids are now derived from the content hash** (#358). Existing images keep their ids; new images get content ids. Re-ingesting identical content reports `duplicate` even when a lookup would have missed it.
- **The crop cache is per project** (`<cache>/<slug>/<crop_id>.jpg`) and a project delete removes its directory (#359). Old flat cache files age out.
- **`gpu_image_prep` runs one Triton instance in every profile.** Two instances (#268, 48.3 against 38.9 img/s) do not fit a 48 GB card next to the default load list (36.5 GB resident): photos fell back to the CPU decode, up to 23 percent. For two instances set `count: 2` in `models/gpu_image_prep/config.pbtxt` together with `OP_LOAD_PROFILE=ingest`. Existing installs keep their old count until the model config is regenerated: `./openprocessor upgrade` does it, or run `./openprocessor models install --only preflight` (`./openprocessor profile` needs a checkout).
- **`gpu_image_prep` gained an optional `boxes` input.** The installer used to seed models with `cp -rn`, so an upgraded install kept the old model files and the GPU embed route stayed off. The seed step now replaces a model directory whose `MODEL_VERSION` is older than the release's (`export/sync_model_seed.py`) and then regenerates the profile values (#377). After an upgrade run `./openprocessor restart triton-server`; in a checkout `git pull` supplies the files.
- **Index bootstrap and route warm-up run at API worker start** (#356), so a worker's first request no longer pays about 0.4 s plus 0.9 s.
- **Semantic text search is on by default** (#371). A fresh install answers `GET /curation/projects/{project}/search/text` with 200 instead of 400. Set `OP_SEMANTIC_SEARCH_ENABLED=0` to turn it off. The text encoder warm-up already ran at every API start, so there is no new startup cost.
- The installer's tier prompt is a numbered menu; `--tiers` is unchanged.
- **Events are PostgreSQL rows streamed over SSE with resumable ids.** `GET /curation/events`, `GET /curation/projects/{project}/events` and `GET /curation/projects/{project}/pipeline/events` send an `id:` on every event; a client reconnecting with `Last-Event-ID` resumes there, and an expired or foreign cursor gets a `reset` event. The file event bus and the in-process event hub are gone.
- **The class registry is a PostgreSQL table** written with optimistic concurrency (classes, names, hotkeys, the next class id).
- **OpenSearch index creation and mapping migration run once, in `db-migrate`.** The API no longer creates or migrates indexes at worker start; it refuses to start when a project's index mapping is not current.
- **Pause is stored in PostgreSQL** (`POST /curation/projects/{project}/pause` and `.../resume`), so every worker reads the same state.
- **Detection and VLM stream workers share projects**: each replica claims a fair share in PostgreSQL instead of every replica taking every project.
- **Cancel and pause are database writes.** No Celery revoke is sent; a worker refuses a message for a cancelled or paused job when it claims it.
- **A VLM endpoint cannot target a control-plane service** (PostgreSQL, Valkey, the job workers, Flower).
- Every Python dependency outside the model-output set is pinned to an exact version (`==`), identical across `requirements.txt`, `requirements-test.txt` and `pyproject.toml`, at the newest release on 2026-11-05: the web layer (uvicorn 0.54.0, pydantic 2.14.3 now declared explicitly, pydantic-settings 2.16.2), the clients (opensearch-py 3.2.0, tritonclient 2.74.0, boto3 and botocore 1.43.125, aiohttp 3.14.5), the pure-Python libraries and the dev and test tools (pytest 9.2.0, pytest-asyncio 1.4.1.post1, pytest-cov 7.1.0, ruff 0.17.4, pre-commit 4.7.0). A test now fails on any floor or unpinned line outside a shrink-only list of the packages that can change model output (numpy, OpenCV, torch, the ONNX set, the Hugging Face stack, Pillow), which are pinned with the next GPU check. The images rebuild.
- `make gate` (`scripts/dev/gate.sh [py|fe|all]`) runs the local pre-PR checks: the installs first, then the Python track (pre-commit, the offline suite with the `addopts` marker expression, the contract and docs checks) and the frontend track (check, lint, knip, unit tests, build, e2e, the docs site build) in parallel, one log per step and a summary with exit codes, holding new steps while the host load is high.
- CI runs only the checks a change needs a change needs and runs the offline suite in 4 balanced shards: docs-only pull requests skip the full suite, each image is rebuilt and Trivy-scanned only when its base image or requirements change (the weekly scan still covers all), and the suite takes about 16 minutes instead of 77. Coverage is combined across shards and checked once.
- Dependency bumps (dependabot #423, #433, #434 re-applied by hand): ruff 0.17.3 (with the `ruff-pre-commit` hook), mypy 2.4.1, pydantic 2.14.2, fastapi 0.162.0 (the segmenter image pin follows), the e2e `pytest` 9.2.0, and the `node` and `nginx-unprivileged` image digests. `onnxruntime-gpu` stays below 1.25 (`nvidia-modelopt` requires `~=1.24.2`); `.github/dependabot.yml` now ignores that cap, interpreter minor/major moves and Triton minor/major moves.
- **YOLOv10 uploads use the NMS-free export path** (`[batch, 300, 6]`), like YOLO26, instead of the EfficientNMS toolchain.
- **One Ultralytics release, 8.4.208, in every manifest and image** (`requirements.txt`, `requirements-test.txt`, `pyproject.toml`, the trainer and export images; it was `>=8.4.174,<8.5`, then 8.4.197). The detection export head changed inside 8.4.x without notice (#447), so a range let two builds export different heads. A test keeps the manifests on one `==` pin. The second YOLO11 environment (`/opt/venv-y11`) and the interpreter re-exec are gone: every family exports in the main environment. `YOLO_AUTOINSTALL` is off in every image and in the tests, so an export or a run never `pip install`s a missing requirement. The numeric, vision, Hugging Face and GPU library stacks are pinned exactly in every manifest (torch 2.15.0, torchvision 0.29.1, numpy 2.5.4, transformers 5.22.2, onnx 1.21.0, onnxruntime 1.30.0, among others).
- **TensorRT workspace and engine max batch are decided in one module** (`export/trt_build_settings.py`, `scripts/lib/trt_settings.sh`) instead of ten literals; the defaults are the old values. The unconditional 8 GB workspace of `scripts/export_paddleocr.sh` is gone: det builds with 4 GB and rec with 8 GB like the Python exporters.
- The engine stamp's compute capability is read from the card that built the engine (`API_GPU_ID` for the export container, `TRITON_GPU_ID` for the PE trtexec) instead of always the Triton card.
- The engine-build out-of-memory hint names `--build-target small`.
- **Promoted detector models take uint8 pixels like the built-in engines** (#429). The promote step writes the served `model.onnx` with the `/255` scaling inside the graph (`src/utils/uint8_input.py`, the same prefix `export/uint8_input.py` applies to built-in engines) and declares `TYPE_UINT8`, so a request carries a quarter of the bytes. The trainer's `best.onnx` stays standard FP32. Models promoted earlier keep their FP32 input and are still served: the client sends each model the datatype it declares.
- **OCR sends uint8 pixels** (#220, step 1). The `ocr_pipeline` model takes `ocr_images` and `original_image` as `UINT8` BGR (was FP32), a quarter of the request bytes; the BLS applies the `x/127.5 - 1` detector normalization itself, so recognition output is unchanged (the arithmetic is bit-identical; exact parity on public images still has to be run on a GPU). `models/ocr_pipeline/MODEL_VERSION` is new, so an upgrade replaces the installed pipeline files; a pipeline that still declares FP32 is refused by `/ocr`, `/analyze` and the curation OCR worker with a pointer to `./openprocessor models repair` (no FP32 fallback). A 16-bit image is scaled to 8 bits before OCR. The stale "batch=1 only, 4 instances" recognition docstring is corrected.
- **Image sizes** (#41), local builds of the same commit: API 9.4 GB (21.2 on main, 22.8 in the issue), evaluator 9.6 GB (14.3; 0.27 GB of it its own), Triton 26.7 GB (32.1), trainer 7.6 GB (7.61), segmenter 8.2 GB (8.16; +11 MB from today's `apt-get upgrade`). The export image is 14.9 GB, 5.6 GB of it not shared with the API. Pulling API, export, evaluator and Triton takes 41.9 GB instead of 67.6. See `docs/image_size_audit.md` section 8 for the measurements and the Trivy counts.
- **The release build is one multi-target `Dockerfile`** (`base`, `builder`, `builder-export`, `builder-eval`, `runtime-base`, `export`, `evaluator`, `api`); `scripts/lib/image_keys.sh` gains a build `target` field and an `export` key, `scripts/release/build_and_publish.sh` builds `--target`, audits each image against its own stage, and takes `--scan-severity` and `--report-dir` (a CRITICAL,HIGH JSON report per image next to the CRITICAL gate). `OP_BUILD_SHA` is declared last in every target so a commit rewrites only a metadata layer.
- **CI scans every published image** (api, export, evaluator, trainer, segmenter, cropwright, triton), one image per job, not only the API.
- **Triton image**: the unused `-dev` packages of the NGC base (cuBLAS, cuSOLVER, cuSPARSE, cuSPARSELt, NPP, NCCL, NVSHMEM headers and static libraries, and the TensorRT Windows builder resource) are removed before the TensorRT pin and the upgrade rewrite them, which keeps about 5 GB out of the image. `trtexec` and every runtime library stay.
- **Trainer and segmenter**: no pip in the runtime stage; the segmenter probe is Python instead of `wget` (the package is gone), in the Dockerfile and the compose override; the trainer sets `OP_BUILD_SHA` and `ULTRALYTICS_SHA` last.
- `/health` leaves the face models out of the required list when faces are off (also from an explicit `OP_REQUIRED_MODELS`) and reports `services.faces` with the counts of face data still stored; it never makes `/ready` fail (#379).
- The IVF cluster fit runs one k-means restart instead of five (#337): the fit is about eight times cheaper (50 s against 388 s on 91,184 real photo crops, host load about 100) and on real vectors the clusters are as pure and as compact (public COCO set, 7 seeds: purity 0.7962 against 0.7963, false-merge rate 0.3008 against 0.3009). Cluster ids move on the next full recluster, as they do after any retrain.
- `POST /crops/label/undo_batch` is typed (`CropUndoBatchResponse`) and writes in paged conditional bulks instead of one update per id; `POST /crops/discard_batch` does the same.
@@
- Docs: the published site is linked from the README and the repository homepage; first-run steps corrected after a new-user review.
- **`/search/object` answers 422 `object_class_not_indexed` for a box of a class that is neither a vehicle nor a person.** It used to query the whole-image index with a box vector (two different vector spaces). Use `/search/image` for whole-image similarity.
- **`/embed/image` and `TritonClient.encode_image` share one MobileCLIP preprocessor** (`center_crop_cpu`, cv2 bilinear instead of Pillow). Vectors can differ slightly from earlier ones, and a 300x187 image no longer loses a row to truncation; stored vectors are not recomputed.
- **Breaking: every detector serves and reads only the fused `[300, 6]` tensor.** The ingest primary detector, the region detector, the `/detect` and `/analyze` adapter, the GPU image-prep model (`gpu_image_prep` now asks `output0`, its detection boxes are letterbox pixels) and the trainer's promote comparison read one tensor, `output0` `[batch, 300, 6]` (`x1, y1, x2, y2, score, class` in letterboxed input pixels, zero rows as padding). The four-tensor end2end contract (`num_dets`, `det_boxes`, `det_scores`, `det_classes`), the raw `[5, N]` region head with its anchors decoder and pre-NMS cap, and the normalized box frame are gone; each detector adapter declares its box frame and `inverse_letterbox_coords` no longer guesses it from `boxes.max() > 1.0`. An engine that still serves the old contract fails closed: the ingest profile refuses to activate (`detector_model_unusable` with the export command), a region profile naming a raw-head model is refused on every save with `422 detector_model_unusable` naming the dims, and the `/detect` adapter raises `unsupported_detector_contract` with the export command. The `input_size` key of the detection result is gone. Migration: re-export the engines (`./openprocessor models install`, `./openprocessor export <model>`, or `POST /models/{model_name}/export`); the engine stamp carries the export recipe (`fused-v1`), so `models install` after an upgrade rebuilds every detector engine from a fresh ONNX. The `_trt_end2end` and `_end2end` Triton model names are unchanged (they now name the fused engine).
- **Breaking: export formats on the wire are `onnx`, `trt` and `all`.** `onnx_end2end` and `trt_end2end` named the EfficientNMS plugin path and answer `422`; `normalize_boxes` (the `POST /models/upload` form field, the `ExportRequest` field and the job parameter) is removed because the fused tensor is always in letterboxed input pixels. The default format is `trt`. The form field `use_end2end` of `POST /models/{model_name}/test` is now `embedded_nms` (it still picks the `{name}_trt_end2end` model over `{name}_trt`). Migration: send `trt` or `all`, drop `normalize_boxes`, rename the form field.
- **One export module for every Ultralytics detection family** (`export/ultralytics_export.py`; YOLO11, YOLO26, YOLOv10 and the rest of the family registry in `src/domain/model_families.py`), one worker command and one set of callers, and the exporter writes the detector `config.pbtxt` itself instead of a shell heredoc. The promote export in the trainer follows the same head registry. Before an engine is built the export refuses an ONNX exported for another batch than the engine serves, a missing batch key, and a kept config whose `max_batch_size` is larger than the export batch (images past the export batch would otherwise come back empty with no error); a smaller kept value is allowed with a warning. Bake-off precision goes to Ultralytics as `quantize` instead of the deprecated `half`.
- **Triton 26.06 to 26.10, TensorRT 11.1 to 11.4, Python bases.** The Triton image, the SDK image and the hardened Triton image move to `nvcr.io/nvidia/tritonserver:26.10-py3` (server 2.74.0, CUDA 13.4); `tensorrt-cu13` and the Triton image's TensorRT move to 11.4.0.106 in lockstep (a test keeps the pins in agreement). The trainer and the fake-VLM test image move to Python 3.14; the API, export and evaluator images stay on Python 3.13 because `faiss-gpu-cu12` 1.14.1 requires Python below 3.14. The driver floor is R580 (CUDA 13.x minor-version compatibility). Engines are rebuilt on the next `./openprocessor models install` (the stamp records the Triton image digest and the TensorRT version). Python 3.14 makes `forkserver` the default multiprocessing start method on Linux; run a short training after the upgrade.

### Removed

- **`--control-plane-only` (and `OP_CONTROL_PLANE_ONLY`).** Every service needs its dependencies and the API refuses to start without Triton, so a stack without Triton cannot run. The installer and `./openprocessor` refuse the flag with that explanation, and an upgrade of an install made with it stops before changing anything. Install on a host with an NVIDIA GPU and the NVIDIA container runtime, or stay on 0.6.0. `--control-plane-only` is gone from `scripts/release/acceptance_run.sh` too: acceptance runs the normal stack.
- **Routes:** `POST /clusters/refine/{cluster_id}`, `POST /regions/clusters/refine/{cluster_id}`, `POST /regions/cluster`, `GET /regions/cluster/status`, `GET /regions/fp_centroids/status`, `POST /clusters/auto_promote` and the `label_purity`, `purity` and sub-cluster fields. Cluster runs, partitions and `label_agreement` replace them.
- **Services and files:** the `curation-cluster-refresh` service and `scripts/curation/cluster_refresh_daemon.py`, the file job protocols and their directories (above), the in-process text encoder backends, and the file event bus.
- **Six per-project OpenSearch index roles** (`configs`, `classes`, `settings`, `umap_state`, `umap_viz_state`, `labels_confirmed`). A project keeps two indexes, `images` and `items`.
- **The `op_projects` and `op_global_configs` indexes**; the upgrade moves their data to PostgreSQL.
- **`./openprocessor curation migrate-registry`** and `scripts/curation/migrate_class_registry.py`; the upgrade does the move.
- **`POST /curation/projects/{project}/classes/sync_to_opensearch`.**
- **Breaking: `detector` is gone from the ingest policy** (`GET`/`PUT /ingest/policy`, and its 422 `detector_not_servable` / 503 responses). It moved to ingest profiles. There is no migration: a `detector` already stored in a project's policy is reset when the policy is next read (logged as `retired_policy_field_reset`, naming the replacement), and the project runs the deployment's `OP_INGEST_PRIMARY_*` detector until you create and activate an ingest profile.
- The unused `ingest_faces` service and OpenSearch client methods, which nothing in production called (#379).
- The vendored Ultralytics export fork (`src/ultralytics_patches`), the EfficientNMS plugin export path, the separate YOLO11 export toolchain and `export/export_models.py` (replaced by `export/ultralytics_export.py`), and the unused `pytorch_utils` module.
- `validate_cuda` in the installer, a dead driver check whose floor (570) was below CUDA 13's.

### Fixed

- **A bake-off stops submitting pairs when it is cancelled** and ends `cancelled` with no matrix; before, the grid ran to the end.
- **A combine records the exact-duplicate key of every image it copies**, so re-ingesting a combined file is caught as a duplicate at once.
- **A Valkey outage no longer stops a Celery worker from consuming.** When the broker connection dropped while an `acks_late` task was running, kombu 5.7.0 restored the unacknowledged messages through a transport it had already collected and raised `AttributeError`; Celery treated that as unrecoverable and the worker shut down behind its running tasks (kombu#970, kombu#582). The workers' Redis transport now raises a connection error there, so Celery reconnects; the unacknowledged task returns after the visibility timeout. The live control-plane smoke (`tests/live/test_control_plane_smoke.py`) covers a broker loss with a task running.
- **#447: YOLO26 uploads export the NMS-free `[batch, 300, 6]` head.** `export_yolo26.py` passes the documented `nms=False`, and both the export and `POST /curation/projects/{project}/train/promote/{job_id}` refuse an ONNX whose output is not `[300, 6]` (promote answers 422 naming the dims) instead of serving the raw one-to-many head.
- **A YOLO26 upload is no longer routed to the YOLO11 toolchain.** Uploads route by head kind (`one2one` for YOLO26 and YOLOv10, `nms` for the rest) instead of `model.end2end`, which is `False` for a loaded YOLO26 checkpoint on Ultralytics 8.4.x. Export jobs queued before the upgrade fail with "re-upload the model". An original YOLOv5 checkpoint is refused with a message naming YOLOv5u.
- **Ingest detectors map classes by name.** The secondary detector, and the primary when `OP_INGEST_PRIMARY_ASSIGNS_CLASS` is set, resolve the registry class named like the model's output instead of using the output index as a class id, so a registry that is not in the model's output order labels correctly. A model name with no active registry class leaves the item unlabeled (the secondary leaves the primary's class) and is logged as `detector_class_unmapped`.
- **The YOLOv5 objectness probe reads its input size from the ONNX.** A static export of any square size works (the official `export.py` default is 640; the probe assumed 1280), a `--dynamic` export runs at 1280, and an output that is not `[.., N, 5 + nc]` with `nc` equal to the metadata names is refused when the probe is built.
- **A hung Triton no longer holds a worker forever.** The sync Triton client, the face client, the PE text backend and the MobileCLIP embedding calls now pass a 30 s `client_timeout`; a missed deadline answers 504 and is never retried.
- **Triton retries follow the error status.** `RESOURCE_EXHAUSTED` and `ABORTED` are retried (the old check read a `code()` that `InferenceServerException` does not have), and `INVALID_ARGUMENT` and `DEADLINE_EXCEEDED` are not.
- **A huge-dimension image is refused from its header.** `decode_image` checks the 16384 bound before allocating the bitmap.
- **A sliver crop no longer allocates up to 3 GB.** `center_crop_cpu` samples only the 256x256 centre window of a crop whose resize would exceed four times the output.
- **A transient failure no longer pins ingest to the CPU decode.** `gpu_decode_ready` caches only a verdict, not an error from a Triton restart.
- **Model readiness is read from Triton on every use** under `OP_LOAD_PROFILE=ingest`, so a model unloaded by hand or lost to a restart is loaded again.
- **Filtered visual search returns `k` hits.** The class and cluster filters now sit inside the `knn` clause (efficient filtering) instead of post-filtering the global top k.
- **`/audit/queue` answers 422, not 503, for a page past the OpenSearch result window**, and `/clusters/representatives` bounds `offset` (422 above 64535, so the aggregation stays within `search.max_buckets`).
- **The embedded-state backfill runs as a polled OpenSearch task** instead of a blocking `update_by_query`.
- **Scroll contexts are cleared on the error path** in the class merge and the cluster embedding extraction.
- **A failed PIT slice cancels its siblings** in the clustering scans (no orphan searches against a deleted point-in-time view).
- **The detection worker exits when a stage task dies** instead of reporting healthy and doing nothing.
- **`/search/object` no longer blocks the event loop.** The detect-and-embed call and the other visual-search encoders run in a worker thread, and the upload is read asynchronously.
- The class-name cache is keyed by the `labels.txt` version, so every API worker sees a promote at once (no cross-process invalidation call).
- Per-process caches no longer serve stale or cached-error results: a failed settings read raises instead of caching an empty document, the diverse-order and outlier caches are bounded and expire, and the eval-dataset listing follows registry renames, new test images and `data.yaml` edits.
- Thumbnail and source-image renders run off the event loop, so a large image no longer stalls other requests on the worker.
- The VLM probe cap (two at a time) is documented and worded as per API worker process.
- Two requests can no longer start one exclusive job twice (a `409 job_busy` names the active one); a worker that dies leaves its job `interrupted`, and the reaper resumes it, instead of the job showing `running` forever.
- Two trainer replicas can no longer run one job, and a second export worker no longer fails the first one's running export at start.
- The item-score, projection and probe writers counted every item as written even when OpenSearch refused some in the bulk response; they now count the refused items and fail a job that wrote nothing (OS-3).
- Class adds, merges, renames, deprecations and hotkey changes no longer lose updates between API workers or against the VLM and detection workers: every registry write is a compare-and-set on the project's registry row and retries on a lost race. Dataset import and combine create their classes idempotently by name, so a resumed or concurrent run adopts a class instead of duplicating it.
- **OCR box expansion uses pyclipper, and its absence is an error.** The detection post-processing imported `pyclipper` inside a `try` and, on `ImportError`, silently scaled each box about its centre instead of offsetting it by `area * ratio / perimeter` as PaddleOCR's DB unclip does (a 200x20 line at ratio 1.5 came out 300x30 instead of 227x47). Nothing installed it, so every OCR request used the fallback. `Dockerfile.triton` now installs `pyclipper==1.4.0` (the Triton Python backend runs the pipeline), the import is a plain top-level import so the `ocr_pipeline` model fails to load when it is missing, and the fallback is deleted. `requirements-test.txt` gains it so the offline BLS tests import the module. The Triton image needs a rebuild.
- **`/ocr` reads the same frame it reports.** The service decoded with EXIF orientation applied and reported that `image_size`, but the Triton client decoded the bytes again with `IMREAD_UNCHANGED`, which ignores EXIF, so a phone photo with orientation 5-8 was recognised sideways and its normalised boxes did not match the reported size. The service now hands its single oriented decode to the client. Images with transparency are decoded with Pillow (`ImageOps.exif_transpose`, then `Image.alpha_composite` onto white), so transparent pixels stay white rather than black (`IMREAD_COLOR` alone would drop alpha) and the float64 numpy compositing is gone.
- **`/ocr` boxes are no longer shifted up and left.** The client zero-padded the detector input to a multiple of 32, while the pipeline maps boxes back by dividing by the (padded) map size, so any image whose resized side was not a multiple of 32 got boxes and recognition crops cut from the wrong place (about 9 px high on a 427 px image). Each axis is now stretched to its own multiple of 32 with no padding, as PaddleOCR's `DetResizeForTest` does.
- **Concurrent writers of a state file no longer raise `FileNotFoundError`.** Files that remain (exports, bake-off configs, uploads) wrote through one fixed temp name (`state.tmp`) and then renamed it, so when two processes wrote the same file the second rename found the temp file already gone and the request failed with a 500. Every such write now goes through `src/utils/atomic_write.py`, which uses a temp file unique to each writer in the target directory and an atomic replace (no lock; last whole document wins). The status polls of the scoring, embedding-projection and selection jobs also no longer write: a stale heartbeat is reported as `failed` in the response only, and persisting a repaired state stays with the startup reconcile and `FileJob.repair_if_stale`.
- **`review_dismiss` no longer reports an OpenSearch outage as "crop not found".** Every exception from the update became a 404, so a degraded OpenSearch told the client the crop was gone. Only a missing document (`NotFoundError`) answers 404 now; any other failure answers 503.
- **The API workers recycle with jitter, as `docs/PERFORMANCE.md` says.** The compose `api` command set `--limit-max-requests=10000` but not `--limit-max-requests-jitter`, so all workers reached the limit after similar request counts and restarted together, killing in-flight jobs at once. It now passes `--limit-max-requests-jitter=1000`; an offline compose test requires the jitter wherever a service recycles. The flag exists from uvicorn 0.41.0, so `requirements.txt`, `requirements-test.txt` and `pyproject.toml` now declare `uvicorn[standard]>=0.41.0` (a static test pins the floor).
- **The first create of a config, activation or keymap doc is create-only.** `save_config`, `activate` (and so rollback) and `save_keymap_doc` left the OCC token empty when the document did not exist yet and called `index` with neither `if_seq_no` nor `op_type`, so two concurrent first writers both succeeded and bypassed `expected_revision`. The absent-doc branch now sends `op_type=create`, as do the immutable revision copy and the activation event; the loser gets the existing `RevisionConflictError` / `ActiveConflictError` / keymap 409. The last-write-wins singletons (probe record, local desired state, runtime heartbeat) are unchanged.
- **The test holdout freeze fails closed on bulk item errors.** `POST /test_holdout/freeze` discarded the bulk response, so a crop deleted between selection and flagging (item 404) or a rejected item still produced a freeze record, sha and `n_frozen` for crops that were not flagged, which could leak into training. Any failed item now answers 502 naming the failed ids and persists no record; a rerun is idempotent. The per-item failure scan is now the public `failed_bulk_items` (`src/clients/opensearch/bulk.py`), which the clustering writers' logging reuses.
- **No in-process lock stands in for cross-process safety.** The curation index bootstrap held one `asyncio.Lock`, which excluded nothing across the API's worker processes and failed with "bound to a different event loop" under a second loop; every bootstrap step is idempotent (create-if-absent, additive mapping puts, the schema marker last), so the lock is gone and concurrent bootstraps are tested. The SSE dashboard's stats cache used one lock for every project, so one project's slow aggregation held up all the others; concurrent tabs of a project now share one in-flight aggregation. An unused class-registry lock was deleted.
- **Uploaded model files are validated in the restricted load mode.** `validate_pytorch_model` reads the checkpoint with `torch.load(weights_only=True)` and the Ultralytics class allow-list (`torch_safe_load(..., safe_only=True)`), requested explicitly at the call site. A checkpoint that references anything other than model weights and known model classes is refused at upload and at export; a regular Ultralytics detection checkpoint validates as before.
- **Model lifecycle routes validate the model name.** The status, load, unload and delete routes now accept only a model slug (the check the export route already used) and, before touching the filesystem, confirm every target resolves strictly inside the model repository. A name that is empty, a dot segment, or contains a separator is refused with 400 and nothing is deleted.
- **Engines already on disk are adopted, not rebuilt** (#411). A fresh install seeded with valid TensorRT engines and `.install/precision.tsv` rebuilt all eight (about 30 minutes) because Triton loads models only when it starts: engines copied in afterwards were never READY, and a group is skipped only when its models are READY. `models install` and the installer now ask Triton to load an existing engine first; the load is the proof it fits this GPU, TensorRT and config, and only an engine Triton refuses (or that is missing or stamp-stale) is rebuilt, with the reason logged. An engine whose ONNX is not on the host (a fresh install has none) is kept too; an unstamped one is adopted with an ONNX hash of `-`, replaced by the real hash the first time the ONNX is seen (the engine is kept, a later ONNX change is then caught). A Triton that cannot be reached stops the group with a clear error instead of being logged as "engine invalid, will be rebuilt"; a load Triton refuses still rebuilds. A GPU profile change does not invalidate engines (only the `small` target does).
- **A re-run keeps the explicit segmenter GPU** (#411). With `--gpu-plan segmenter=N` and the segmenter tier off, the key was never recorded in `managed.env`, so a re-run printed another card and a later `--tiers +segmenter` could place it there. A key recorded in `managed.env` is now kept even while its tier is off, and an explicit `segmenter=` is written.
- **`openprocessor models install|repair` accept `--yes`** like the other subcommands (it never prompts).
- **`setup-openprocessor.sh --skip-models` no longer exits 1** (#411). It starts the stack without gating dependents on the API (which answers 503 without models), brings OpenSearch up healthy first (the API creates its kNN indexes once at boot), skips the per-model READY checks, accepts the 503 while OpenSearch is up, and says so. Real failures (compose, OpenSearch down, other tiers) still exit 8.
- **`tests/test_full_system.py` no longer passes with missing inputs.** When the COCO test images could not be downloaded (for example into a root-owned `test_images/`) it warned, skipped every check that needs one and still reported success. It now stops with a non-zero exit and names the missing images; a directory ingest that was declared mounted (`OP_TEST_INGEST_DIR_MOUNTED=1`) but is absent fails instead of skipping.
- **Demo targets, the setup smoke test and the model validation use public COCO images** (#445). `make download-test-images` fetches two val2017 images (`scripts/datasets/fetch_test_images.py`) instead of the Ultralytics bus and footballer pictures; `tests/expected_results.json` is re-recorded against them, and `validate_models.py` reads `API_PORT`. The setup smoke test and `validate_models.py` fail when the images cannot be fetched instead of skipping.
- **The region detector decodes a promoted YOLO26 model** (#437). It read every output as a YOLO11 `[5, N]` head (`cx, cy, w, h, score`), so the end2end `[300, 6]` head (`x1, y1, x2, y2, score, class`) produced wrong boxes. It now decodes the fused `[300, 6]` head only and refuses any other declared `output0` (see the fused-tensor entry under Changed); padding rows (score 0 or an empty box) are dropped. The detector stays single-class: the class column is not used.
- **Cluster refresh no longer starts a run while an ingest is still running** (#443). The refresh treated a flat item count and no pending region work as "quiet", which an ingest batch slower than one poll satisfies. It now also requires that no image was indexed within two poll intervals (logged as `recent_ingest`). The check asks OpenSearch for the first match only (no document count). The refresh is now a beat tick that reads the active cluster profile's rule.
- **Activating a VLM endpoint right after creating it no longer answers `not_found`** (#442). A by-name lookup that missed the registry snapshot (trusted for a second) now re-reads the revision counter and reloads only if it moved; concurrent misses share one read (at most one per second per store), and an unreadable registry answers 503 `config_store_unavailable` instead of "unknown endpoint" without marking the snapshot stale for other readers. The prompt-pack and region-profile activate routes use the same path.
- **A validation issue's "can be overridden" flag now matches its own gate.** Ingest-profile and open-vocab validation built issues with the region-profile bypass set, so an ingest profile whose model was not ready said "can be overridden" although `force` cannot bypass it, and an unconfigured segmenter on an open-vocab set said it could not although `force` can. Each validator now stamps `bypassable` from its own `BYPASSABLE_CODES`. The set is required (`issue_builder(codes)`, no default), including for the prompt checks the region and open-vocab validators share.
- **An installer re-run no longer changes the GPU plan** (#411). `./openprocessor upgrade`, `repair` and `--rollback` re-planned from live free VRAM, which includes the install's own Triton and VLM, so a single-GPU `--profile standard` install flipped to `minimal` and the api and workers were recreated. A re-run now keeps every installed GPU value (ids, `GPU_PROFILE`, `SEGMENTER_INSTANCES`, ...) unless `--profile` or `--gpu-plan` is given. Fresh installs are unchanged.
- **Re-running or repairing an install made with `--release-dir` no longer needs `--version`**: the installed release is reused. An upgrade still names its version with `--version`.
- **Release acceptance harness** (`scripts/release/acceptance_run.sh`): the `bakeoff` phase starts the on-demand `curation-evaluator` (it never did, so the job sat queued) and stops it afterwards if it started it; cleanup cancels the throwaway project's running jobs and retries the delete instead of stopping at `project_busy`; the `loop` phase passes `scope.min_root_size` (new `--loop-min-root-size`, default 10) so the dry run is exercised on a 100-image set instead of skipping with `no_roots`; `installer_upgrade` always passes its own `--version` last.
- **A bake-off on a holdout no larger than `--warmup` no longer reports 0 ms latency and 0 fps** (#411). The warmup is clamped so at least one frame is timed and the report records `warmup_frames`; a run with no timed frame is refused, and an empty latency sample raises instead of returning zeros.
- Tests no longer depend on a developer's local `.env` or ignored `models/` directories, and `tests/test_full_system.py` fetches public COCO images and skips the directory ingest unless the API container mounts `test_images` (`OP_TEST_INGEST_DIR_MOUNTED=1`). `docker/test/README.md` documents running the live harness under another project name.
- **A small crop budget no longer disappears into clusters the loop cannot finish** (#411). With `node_concurrency` nodes running at once, each took a slice of the budget for its first draw and none was left for the top-up its dissent needed, so a 120-crop loop over 25 clusters of 18 to 26 members ended `completed` with every crop spent, nothing propagated and nearly every cluster `unvisited`. The scheduler now starts a node only when the crops it may still need (top-up included) fit beside those the running nodes may still need; alone, a node needs just its first draw (its top-up then counts as a claim like any other, so the next node is not admitted against crops the first still needs), and a node the budget cannot cover is left `unvisited` without asking the VLM, with the budget that bound it (`budget_crops`, `budget_requests` or `budget_time`; requests and time are checked too). Admissions are recorded as `admit` events and a resume restarts those nodes on their claim. With `node_concurrency` above 1 the set of clusters a binding budget covers can differ between runs (it depends on which running nodes have finished); at 1 it is reproducible. Every crop spent now belongs to a node with a decision. Node rows carry `reason_message`, a served sentence for `reason`. The requests of one draw (and of one audit batch) now run in a task group: when one raises, its siblings are cancelled and awaited instead of finishing, and spending budget, after the loop has failed.
- **The auto-label loop no longer burns its budget when the VLM is down** (#286). A node whose sampled crops all got a failed VLM call was read as failing the gate and split, so the loop spent the whole crop budget with zero answers and ended `completed`. It now stops `failed` with `stop_reason: vlm_failed` and the error, leaves the node open, writes nothing and spends no more; that `failed` loop can be resumed once the endpoint works. The same applies to a top-up whose calls all fail and to an audit batch whose calls all fail (previously recorded as `ok`). An answer with no usable class is unchanged.
- The export GPU-memory check logged the card's total memory as "free"; it now reads the free memory.
- Project clone's `settings_defaults` axis dropped the ingest policy's `clustering` switch.
- **Ingest profiles fail closed.** A project whose config store never loaded, or whose last refresh failed, now answers `503 config_store_unavailable` (and the empty-VLM-answer repair script refuses) instead of silently running the deployment's `OP_INGEST_*` detector. A config store that recovered at an unchanged revision now clears its stale flag. `PUT /ingest/policy` refuses rather than skipping the unknown-names check, and the class-source, models and region-vocabulary routes refresh the store first.
- Unloading or deleting a model (`/models/...` and `/curation/projects/{project}/models/...`) is refused with 403, even with `force`, while another project's active ingest profile runs it; the models list marks it `is_region_protected`. An unreadable project refuses with 503.
- `POST /ingest_profiles/{name}/activate` could not pin an older revision (404); it now can.
- The `secondary_model` class source counts as classifier output even when the deployment sets no `OP_INGEST_SECONDARY_*` model, so a project-level secondary's rows are no longer treated as unclassified.
- **The segmenter and Triton images clear the CI scan's fixable HIGH findings.** The segmenter builds fixed pillow, certifi, filelock, dnspython and fastapi (and so starlette) into its user site and deletes the base image's stale copies, with no pip in the runtime stage; Triton upgrades filelock and virtualenv after torch.
- **`setup-openprocessor.sh --repair` of an `--image-tag` install keeps `OP_IMAGE_REPO`.** Repair reused the installed tag but reset the repo prefix to `davidamacey`, so a local build under another repo was looked up as `davidamacey/<image>:<tag>`. Tag mode resolves every image, the evaluator and export images included, to `${OP_IMAGE_REPO}/<image>:<tag>` and clears the per-image digest pins a lock install left behind.
- **Stopping the model-export worker is seen by the API at once.** The worker now handles SIGTERM (what `docker compose stop` sends) by leaving its loop cleanly and removes its heartbeat file on every exit, so `POST /models/upload` answers 503 immediately instead of queueing a job nobody runs until the heartbeat ages out.
- **`setup-openprocessor.sh --rollback` works across a library change.** The rollback sourced `scripts/lib/image_keys.sh` after restoring the previous release's files, so an older library replaced the running installer's functions and the image pull died with `compose_image_refs: command not found`. The installer now loads its library before the restore, never re-sources it mid-run, and reads the restored image pins from the restored `.env`.
- The model-export worker stops an export that runs over 4 hours and marks it failed, so one hung build cannot hold the queue while the heartbeat says the worker is alive. At start it also fails a task left running with no job file (for example one the in-API export left behind at an upgrade).
- **An upgrade from 0.6.0 no longer rebuilds every engine.** 0.6.0 stamped only `pe_image_encoder` in `.install/precision.tsv`, so the YOLO, MobileCLIP, face and OCR engines had no row and counted as stale. An unstamped engine is now adopted (a stamp with reason `adopted: built before per-engine stamps` is written) when it is provably valid: engine file non-empty, source ONNX present, model READY in Triton, config input datatype known, and TensorRT version and compute capability known and equal to the PE stamp's when there is one. Anything else still rebuilds.
- **A promoted project model answered 500 on `/detect` and as an ingest detector.** The client sent uint8 pixels to the model's float32 `images` input. Detector requests now use the input datatype the model declares (read from its Triton metadata): uint8 for the built-in engines, float32 (pixels / 255, same letterbox) for a promoted model. Any other datatype is refused with a clear error.
- A COCO image whose only annotations are crowd boxes is imported as `unlabeled`, not `negative`: it contains objects, so it is not a verified empty image (#370).
- **The VLM connection is pinned to the validated address** (#101): the URL policy resolves the endpoint host once and the labeler and the endpoint probe connect only to those addresses (Host header, TLS server name and certificate check unchanged), closing the DNS-rebinding window between the check and the connect. A pinned client ignores proxy environment variables.
- **`/health` and `/ready` report not ready when a required Triton model failed to load** (#391). Triton runs with `--exit-on-error=false`, so a missing engine (an empty `models/pe_image_encoder/1/`) used to leave `/health` at `status: ready`. The probe now reads the repository index and answers `503`, naming each model that is not `READY` in `services.models.not_ready`. Required models default to YOLO, SCRFD, ArcFace, MobileCLIP and the PE image encoder; `OP_REQUIRED_MODELS` replaces the list; the installer writes it from the installed tiers, so a core-only install is not held back by the PE encoder. `/live` and `GET /` are unchanged, and a control-plane-only install (no Triton) keeps its OpenSearch-only wait.
- A refresh-daemon (assign-only) cluster pass that read under 99 percent of the pool it counted at its start, or whose write-back failed, reported `success`; it now reports `partial` with `expected_pool` and `coverage` and records no last run (#357). The whole-index cluster reset runs as a polled task: 250,000 rows reset in 592 to 799 s instead of failing after 34 minutes.
- Undo and discard of many items ran one conditional update per id with no concurrency limit (`undo_batch`, `discard_batch`, and the region `undo_batch` now bounded at 32 in flight).
- Undoing a class label left the accuracy-audit verdict the label had stamped; the undo now restores it, so the item returns to the audit queue.
- Installer rough edges from the 0.7.0 drives (#363): Ctrl-C prints how to continue (exit 130 or 143); `./openprocessor status` skips services the install's tiers do not run and prints `HTTP 000`, not `HTTP 000000`; a dry run checks free disk on the target filesystem; the control-plane-only summary names the liveness URL; branch installs print a 12-character SHA; branch mode's `sha-<12 hex>` image tag is documented.
- The model registry push in the trainer sets a `staging` alias instead of calling the deprecated `transition_model_version_stage` (#154).
- Two ingest timing tests no longer fail on a loaded host; they assert ordering and thread identity (#383).
- Installer: upgrade and rollback replace release files by rename so a running installer is never rewritten in place; concurrent installer runs are serialized by a lock; `--rollback` honors `--no-start`; `secrets/vlm` and `data/source` are created as the installing user instead of root-owned by Docker; several confusing messages corrected (`docs/research/installer_drive_log.md`).
- A dataset import job page crashed when the import had any issue: `issues_summary` served only code, count and severity where Cropwright renders id, message and samples. The job now serves the same issue shape as the preview (#335).
- An empty or idle project no longer queues an `auto_label` job on every refresh cycle (#350).
- Installer: the `full` profile (models plus one `gpu_image_prep` instance) is chosen only for a Triton card with 40 GB or more free; 24 and 32 GB cards get `standard` with the GPU decode off, so the plan no longer puts more on a card than it has (#373).
- The region-embed stage decodes each source photo once per flush, however many boxes it has, with the concurrent decodes bounded by CPU count and `OP_INGEST_INFLIGHT_MB` (#362).
- Activating a region profile whose detector model has no `output0` tensor (for example a YOLO end-to-end model) is refused with `detector_model_unusable`; saving it warns. Before, it activated and every item ended `no_region_box` (#362).
- Identical content in concurrent ingest batches is stored once (#358).
- Ingest and the embed pass embed the stored, image-clamped box instead of an unclamped one (#259).
- Region vectors no longer depend on a JPEG round trip, so CPU and GPU routes agree (#360).
- Project delete leaves no crop-cache files behind (#359).
- **The promote comparison fed FP32 to every incumbent and treated an inference error as no detections.** The trainer's incumbent sweep read the old four-tensor outputs (a `KeyError` per image, so every comparison was empty) and sent FP32 to a UINT8-input engine. It now reads the fused `output0`, sends the datatype the incumbent declares in its Triton model metadata, and fails the comparison (`compare: null`) on an inference or metadata error.
- **A normalized box that overshot 1.0 (641/640) no longer flips the whole image to pixel handling**: the box frame is declared by the adapter, not guessed.
- The bench detector capture and the GPU decode parity script read the fused `output0` tensor.

### Security

- **The image routes serve only images the project ingested.** `GET /curation/projects/{project}/images/serve` and `images/root/{alias}` streamed any file under the shared source roots, so one project could read an image only another had ingested; both now answer the same 404 as a missing file unless the project's own images index holds the path. No other cross-project leak was found by the isolation sweep, which now reaches 35 more routes with seeded jobs, runs and files.
- **The control plane stays internal.** PostgreSQL and Valkey publish no port and require passwords (files under `secrets/`, never environment values); task messages are JSON only; Flower needs a login. `SECURITY.md` states the preconditions neutrally.
- **The segmenter image builds SAM 3 from a pinned commit** (`SAM3_SHA` is a full commit, not `main`).
- Limit what the labelers record in logs (#468): parse-failure logs carry reply lengths and error types, not reply text.
- Project isolation and purge for the core text index (#472): `python -m scripts.purge_ocr_data` counts (`--dry-run`) or empties (`--yes`) the core text index and appends a counts-only audit record.
- `SECURITY.md` states what external endpoints and the research judge may receive, the stored-text and location rules, and the socket mount of the monitoring profile.
- Saved clustering index metadata is stored as JSON instead of a pickle-capable format; `SECURITY.md` notes the trust boundary of the stored reducer state.
- `openprocessor config show` masks more credential-style names (`PASSWD`, `CREDENTIAL`, `AUTH`).
- Search routes answer an unavailable backend with a generic 503 message; the cause is logged server-side.
- Error responses (500, 502, 503) no longer include the underlying exception text in the body on any route; the status codes are unchanged and the cause is logged server-side. A test scans the routers so it cannot come back.
- The open-vocabulary target test upload refuses an image whose longest side is over the 16384-pixel cap other image paths use, before decoding it.
- Renaming a person no longer logs the name (#379).
- **Model upload and export refuse a model name that is not a slug.** `POST /models/upload` took `triton_name` (or the uploaded file name) straight into a path under `pytorch_models/`, the model directory and the export command, so `../` wrote outside the model directories and `:` broke the export argument. The name must now match `^[a-z0-9][a-z0-9_]{0,63}$` after the usual lower-casing (else 400, before anything is saved or queued); `POST /models/{model_name}/export` checks its path name the same way, and the export queue refuses a bad name too.
- The release script refuses `--push` with a `--scan-severity` that drops CRITICAL from the gate.
- The release Trivy gate blocks fixable findings only (`--ignore-unfixed`), as the CI scan already did; a finding with no upstream fix (today 14 kernel-header CVEs in `linux-libc-dev` in the Triton and segmenter images) no longer blocks a release. The `--report-dir` reports now list unfixed findings too.
- **A detector `labels_path` set through the API must name a file inside the model repository.** A path outside it, or a symlink leading out, is refused when a project policy or region profile is saved and again when the file would be read. `OP_INGEST_PRIMARY_LABELS_PATH` is held to the same rule.
- **Examples no longer use a real LAN address.** Docs, docstrings and tests now use the RFC 5737 documentation address `192.0.2.10`, and the naming-leak scan rejects the old host address anywhere in the tracked tree.
- **The 0.6.0 API image shipped local, untracked model files.** `davidamacey/openprocessor:0.6.0` contained 24 files (about 1.55 GB) under `/opt/openprocessor/model_repo_seed`: a promoted throwaway project model, ONNX exports, TensorRT engine leftovers and bytecode from the build host's `models/` directory. The 0.6.0 tag is re-published clean. The release script now builds every image (including the segmenter and frontend contexts) from an archive of the committed revision, never from the working directory, refuses an uncommitted revision, and audits every built image against the committed tree (and for model artifacts) before anything is pushed. The `.dockerignore` files also exclude model artifacts and caches at any depth, so local builds stay clean.

## [0.6.0] - 2026-10-16

### Highlights

0.6.0 makes ingest much faster and adds a way to point the VLM at exactly the crops you choose. Images are decoded once and (for large photos) on the GPU, detector and embedding inputs travel to Triton as uint8, the embedding engine is FP16, the PE image encoder can spread across several GPUs, and ingest writes to OpenSearch are batched; on the pinned public COCO set one RTX A6000 went from 8.9 to 17.4 images/s through `/ingest/upload` on the FP16 engine alone, with the rest of the gains measured in `docs/PERFORMANCE.md`. The new **assist runs** (`/assist/runs`) send a crop, a selection, a cluster, a sub-cluster or a filter to the VLM, with cluster label proposals you apply explicitly. Bulk ingest runs in the background from a folder, a manifest or S3, with a preview first, and ingest can be detection-only. A project calls no VLM until you activate one. The repository itself was cleaned up (guards, dead code removed, large files split, one typed env module, one docs source of truth).

### Upgrade notes / behaviour changes

Read these before upgrading from 0.5.0.

- **New projects start with the VLM off** (#282). A project calls no VLM until it activates one (`GET .../vlm/endpoints/active` answers `source: "off"`). Projects that exist already are pinned once, at the first start of this version, to what they had (`env` when `OP_VLM_URL` was set, else `off`), so their behaviour does not change.
- **`make` and `model` are no longer hard-coded VLM outputs.** The reply keys, `vlm_item_make` and `vlm_item_model` are gone (old values stay in old documents, unread). Declare such facts as prompt-pack `attributes`; assist runs store them in the item's `assist` object.
- **`POST /vlm/label_cluster/{cluster_id}` and `POST /vlm/verify_regions` are removed.** Use `POST /assist/runs` (a `cluster` target, or `verify` on a `crops` or `boxes` target), or `?cluster_id=` on `auto_label/start`.
- **`curation-evaluator` moved from the `curation` profile to its own `evaluator` profile**, so `--profile curation up -d` no longer reserves a GPU for it. Start it with `./openprocessor curation up curation-evaluator`.
- **`CROPWRIGHT_*` env names are now `OP_CROPWRIGHT_*`** (`_IMAGE`, `_BIND_ADDRESS`, `_PORT`, `_INGEST_MAX_REQUEST_MB`, `_DATASET_UPLOAD_MAX_MB`). A `.env` that still sets an old name is refused at startup (`./openprocessor` and the installer exit 2, the container exits). Rename the keys and run `./openprocessor restart`.
- **Region-profile fields `aspect_min` and `aspect_max` are retired** (and `OP_REGION_DETECTION_ASPECT_MIN` / `_MAX`). A stored profile that carries either is rejected by name, and skipped with a warning when the registry loads; re-save it without them.
- **Rebuild the detector and PE image encoder engines** (`./openprocessor models repair`): both now take uint8 input, and a model whose plan and `config.pbtxt` disagree does not reach READY.
- **GPU decode is on by default** for the `full` profile (`OP_INGEST_GPU_DECODE`; `minimal` and `standard` default off). It adds about 8.5 GB to the Triton card.
- **New projects use the Lucene vector engine** (`ef_construction` 128); existing projects keep their faiss fields (no migration; re-ingest to move one).
- **Tests default `OPENSEARCH_URL` to a refused local address**, so an offline test run never reaches a live OpenSearch; set `OPENSEARCH_URL` for the live suite.
- **Retired region statuses `pending` and `pending_verify`, `regions.by_human` (use `regions.by_human_drew`) and `scripts/curation/region_worker_main.py` are removed.** `scripts/curation/ingest_walker.py` is replaced by `scripts/curation/bulk_ingest.py` (`--folder` instead of the old flags).
- **`TRITON_WORKERS`, `MAX_BATCH_SIZE` and `SHM_SIZE` are gone** from `.env`, `env.template` and the profile JSON (nothing read them); `setup.sh` no longer writes `docker-compose.override.yml`.
- **New environment variables** (all optional, documented in `env.template`): `OP_ASSIST_JOBS_DIR`, `OP_BULK_INGEST_DIR`, `OP_API_LOOPBACK_URL`, `OP_CPU_POOL_THREADS`, `OP_INGEST_INFLIGHT_MB`, `OP_INGEST_GPU_DECODE`, `OP_INGEST_GPU_MIN_MEGAPIXELS`, `OP_INGEST_DISPATCH_S`, `OP_CLUSTER_REFRESH_INTERVAL_S`, `_GROWTH_THRESHOLD`, `_MAX_DEFERRAL_S`, `_RETRY_BACKOFF_S` and `_AUTO_LABEL`, `OP_S3_ALLOWED`, `OP_S3_ENDPOINT_URL`, `OP_S3_REGION`, `OP_S3_PATH_STYLE`, `OP_S3_FETCH_WORKERS`, `OP_S3_LIST_WORKERS`, `OP_S3_INFLIGHT_MB`, `OP_S3_MAX_OBJECT_MB`, `OP_SOURCE_ROOT_HOST`, `OP_VLM_POLL_S`, `OP_VLM_WAIT_S`, plus the renamed `OP_CROPWRIGHT_*` set. `OP_HNSW_EF_CONSTRUCTION` now documents the new default of 128.
- **Compose changes**: the `evaluator` profile above; Triton gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (so `TRITON_GPU_ID=0,2` means the lowest listed id first), `CUPY_CACHE_DIR` and glibc malloc tuning for the API; Triton runs with `--log-verbose=0`; the API's memory reservation uses the `deploy.resources.reservations` form; an optional git-ignored `docker-compose.local.yml` is loaded after the stock files; the `gateway-wrap` message names `OP_CROPWRIGHT_BIND_ADDRESS`. Image defaults now point at `0.6.0`.

### Added

- Stage timers `file_read` and `gpu_decode` in `op_pipeline_stage_seconds` and the bulk run's `stage_s`, so time spent reading source files and in the GPU decode call no longer lands in `opensearch_write`.
- `OP_OPENSEARCH_DATA` (compose): the OpenSearch data directory as a Docker volume name (default) or a host path; docs-site Operations > Storage and sizing recommends local NVMe with measured numbers and the steps to move.

- `scripts/bench/scale_run.py`, a driver for 100k-image ingest benchmarks (forced stop, resume, 15 s progress polls and 30 s resource samples, `--folder` or `--manifest` source), and `scripts/datasets/fetch_openimages_bench.py`, a seeded, checksum-pinned fetcher for a CC BY 2.0 Open Images v7 train set (pin in `scripts/datasets/manifests/openimages_bench_100000.sha256`). Results are in `docs/PERFORMANCE.md`, "Scale ladder: 10k and 100k".

- `scripts/docs/check_docs_vs_code.py` gains an `envnames` check: a non-`OP_` variable a doc names in a code span, on a line about env or variables, must be read by a compose file, script or code (#287).

- Example prompt pack `examples/prompt_packs/general_objects.json`: the generic item prompts plus three domain-neutral item attributes (`brand`, `colour`, `material`) for COCO-style objects; validated by the pack validation in a test.

- `GET /clusters` cards serve `subcluster_ids` (the sorted sub-cluster ids, at most 200; `n_subclusters` stays the exact count).

- The item wire serves the accuracy audit state (#166): `audit_sample`, `audit_batch_id`, `audit_sampled_at`, `audit_label_name`, `audit_label_source`, `audit_outcome` and `audit_human_name` (null for an item never drawn), so `GET /audit/queue` items can show the machine label they were drawn with.

- Cropwright **Assist…** (cluster page, one crop, one box, Matching items): a dialog to pick what the VLM sees (selected, all, a representative sample), the actions (classify, attributes, verify, segment) and the VLM and prompt pack, with the server's dry run; the cluster and sub-cluster label proposal card with the agreement, an explicit dry-run-first **Apply** and the `scope_changed` refusal; dashed "VLM suggests" attribute chips; and a **Region verification** switch (`region_verify`) on the VLM scope panel. See the guide [Selective VLM and segmenter assist](docs-site/docs/guides/selective-assist.mdx).

- Pack attributes in whole-project VLM runs: `vlm_attributes=true` on `POST /pipeline/auto_label` and `/start` makes the VLM stage use the pack's combined `assist` call and store the item attributes in each item's `assist` slot. The region worker's combined call asks for the pack's item attributes on the items it classifies and writes them to `assist.attributes` too.

- Selectable segmenter verification: the VLM policy takes `region_verify` (`vlm`, the default, or `none`) for the region worker, and an assist run with the `segment` action re-segments chosen crops, a cluster or a filter, with `segment.verify` (`vlm` or `none`) for those items only. The run waits in the new status `waiting_region` and reports `result.segment`. Refusals: `409 region_profile_required`, `no_segmenter_leg`, `region_stage_paused`, `verify_endpoint_mismatch`. With the worker's VLM requested but unreachable, an item is written as `detection_failed` (`vlm_unavailable`).

- Assist runs on boxes: a `boxes` target (chosen `{crop_id, box_id}` pairs) takes `verify` and `attributes`. The `verify` action replaces `POST /vlm/verify_regions` (one verdict per box, only the named boxes, never a human- or import-owned one); box attributes the pack declares with `applies_to: box` are stored under the item's `assist.boxes[]`, apart from the box.

- Cluster and sub-cluster label proposals from an assist run: `result.proposal` (top class, agreement, vote distribution, new-class proposals by name, attribute summary) with an agreement gate (at least 3 answers, `min_agreement`), `scope_now` on every read (membership overlap against the members the run resolved, so a re-refine shows as a changed scope), `GET /assist/runs` for a cluster or sub-cluster, and `POST /assist/runs/{run_id}/apply`: the explicit, dry-run-first action that labels the scope's current members as a human would, skips locked and validated ones and refuses a changed scope (`409 scope_changed`). Assist class suggestions leave the item in its cluster.

- Assist runs, `POST /assist/runs` (dry run by default), `GET /assist/runs/{run_id}` and `POST /assist/runs/{run_id}/cancel`: one request shape sends a crop, a selection, a cluster, a sub-cluster or an item filter to the VLM, whole or as a seeded, size-scaled representative sample stratified by sub-cluster, with `classify` and `attributes` actions. Class answers go through the guarded VLM class writer (a locked, validated or holdout item keeps its class); every answer, a locked item's included, is stored in the item's new `assist` object (shown on the item wire), apart from the labels. One run per project (`409 assist_busy`); `OP_ASSIST_JOBS_DIR`.

- Prompt packs declare `attributes` (up to 16 free-form facts about an item or a box, with an optional closed vocabulary) and carry the `assist` (classify plus item attributes) and `attributes` (attributes alone) prompts. The labeler gains `assist_batch` and `attributes_batch`, and `POST /prompt_packs/test` accepts `call: assist` and `attributes`. Pack validation checks the attribute list and the prompts it needs (`pack_attribute_invalid`, `pack_attribute_duplicate`). The `vehicle_wheel` example pack declares `make`, `model`, `body_style` and a wheel `rim_material`.

- `GET /crops?cluster_subid=` and the item filter's `cluster_subid` select one AHC sub-cluster on the server, so a sub-cluster larger than a page can be listed whole.

- Detection-only ingest (#279): ingest policy `embedding.mode: "none"` stores boxes with no vector
  of any kind (the whole-frame vector included) and `clustering.automatic: false` keeps ingest and
  the embed scope from placing items in clusters, the `curation-cluster-refresh` daemon from
  refreshing the project and the auto-label worker's idle retrain from running. Embed and cluster
  later on demand. Cropwright's ingest-policy page offers both.

- The cluster-refresh daemon reads `OP_CLUSTER_REFRESH_INTERVAL_S`, `_GROWTH_THRESHOLD`,
  `_MAX_DEFERRAL_S`, `_RETRY_BACKOFF_S` and `_AUTO_LABEL` (#292); a command-line flag overrides
  each. No compose override file is needed.

- Pipeline modes guide: a recipe, run on public data, for "ingest without the VLM, cluster, name
  clusters by hand, then run the VLM for one cluster, filter or batch" (`vlm=<name>` per run).

- `./openprocessor` and `make` load an optional, git-ignored `docker-compose.local.yml` after the
  stock compose files: a second read-only source root, a changed `shm_size` or a mounted credentials
  file no longer need hand-built `docker compose` commands (#283).

- `./openprocessor curation up [service...]` and `make curation-up SERVICES="..."` start a subset of the
  curation services; a name that is not a curation service is refused (#285).

- `capture_docs_screenshots.py` requires `--public-projects` (`OP_CROPWRIGHT_PUBLIC_PROJECTS`), refuses
  a `--project` outside it, and refuses the pages that list every project (project list, combine,
  copy-settings, clone-from, model sharing) while the backend holds any project outside it (#284).

- `scripts/docs/check_docs_vs_code.py` checks `./openprocessor` commands and flags, `make` targets,
  `<Screenshot>` file names and `NAME=` lines in fenced blocks against the code; the version test
  scans the frontend docs; `docs.yml` also runs on `docs/**` and type-checks the site; a weekly
  `docs-links.yml` checks external links (#287, #293).

- `scripts/codegen/check_cited_paths.py` (pre-commit): a comment or docstring that cites a `docs/`,
  `scripts/` or similar file cites one that exists. Citations of design notes that left the tree
  in the frontend sit in a shrink-only baseline (#289).

- Bulk-ingest preflight (#278): `POST /curation/projects/{project}/ingest/bulk/preview`,
  `scripts/curation/bulk_ingest.py --preview` and a Preview button on the Cropwright Ingest page report,
  without ingesting anything, a folder's, manifest's, S3 prefix's or registered source's file count, total
  bytes, extension breakdown, a header-sampled megapixel histogram, unreadable directories, symlinks and
  missing manifest entries, and an estimate of the ingest time and the OpenSearch footprint. The estimate
  uses only figures measured in `docs/PERFORMANCE.md`, served (with the section each came from) in
  `GET .../ingest/bulk/config` under `preview`. The walk is capped (200,000 files, 60 seconds) and answers
  `partial: true` with the reason, stops when the client disconnects, and refuses an unreadable root.

- `docs/design/engineering_standards.md`: the portable standards and lessons from the repo cleanup
  (principles, the lint, type and test config that worked, every guard with its baseline format,
  `--tighten` workflow and plant-a-violation proof, an ordered port checklist for a sister repo,
  pitfalls, before/after numbers). `CONTRIBUTING.md` points to it.

- `scripts/bench/cluster_bench.py` (#218): times the production cluster pass at a chosen pool size
  (`--sizes`, `--methods`, `--reps`) on real public COCO embeddings in a throw-away project and
  records method, wall time and counts; a pass that did not cluster the whole pool is refused.
  `docs/PERFORMANCE.md` gains a summary table of the optimization milestone's results, the k-NN
  native-memory formula checked against the stored 100k data (#56) and the go / no-go of the
  write ceiling against 100 images/s (#230).

- Ingest from S3 and S3-compatible stores (#264): `--s3` and `--source-id` on
  `scripts/curation/bulk_ingest.py`, an `s3` or `source_id` start on
  `POST /curation/projects/{project}/ingest/bulk`, and registered ingest sources under
  `/curation/projects/{project}/ingest/sources` with a poll watcher, a cron schedule and an
  S3 event webhook (`.../events`), all feeding one durable per-source queue drained by the
  bulk runner. Objects are fetched and staged through `/ingest/objects`, referenced as
  `s3://bucket/key#etag=...`, bounded in flight (`OP_S3_*`), and skipped before download when
  already stored. S3 is off until `OP_S3_ALLOWED` is set; credentials come only from the `api`
  container's environment, a mounted file or a role. A dispatcher in the API acts on due
  triggers (`OP_INGEST_DISPATCH_S`). Guide: Ingest from S3 and watched sources.

- `scripts/bench/ingest_transport_bench.py` and the "Ingest transports (#263)" measurement in
  `docs/PERFORMANCE.md`: HTTP/1.1 multipart against `grpc.aio` streaming and unary, transport only, on
  public images. A gRPC ingest channel saves under 1.2 percent of the pipeline's API CPU per image and the
  ingest rate is GPU bound, so none is built (#263).

- `scripts/bench/vectordb/` and `docker/bench/vectordb/compose.yml`: a vector store benchmark on real
  PE embeddings of pinned public COCO images (exact filtered ground truth, recall-gated operating
  points, write, streaming, rewrite and delete phases) with adapters for OpenSearch, Milvus, Qdrant,
  pgvector and LanceDB. The result at 2k, 10k and 100k vectors, in `docs/PERFORMANCE.md` and
  `docs/benchmarks/vectordb/`, is that OpenSearch stays the single store; the Lucene engine and
  `ef_construction` 128 are follow-up candidates (#221, #230, #56).

- Bulk ingest of a folder or a manifest as a background run, one runner behind both entry points: the
  `POST`/`GET /curation/projects/{project}/ingest/bulk` routes (start or resume, progress, failures,
  cancel, `/ingest/bulk/config`) and the `scripts/curation/bulk_ingest.py` command line, a client of
  those routes, with Cropwright's "Bulk ingest" panel on `/ingest`. Batches go through the existing
  `/ingest/batch` route (so every data-path improvement applies and the work spreads over all API workers)
  with bounded concurrency; a per-run ledger makes a cancelled, crashed or partly failed run resumable and
  skips what is stored, content-hash dedup makes a re-run idempotent, five whole-batch failures in a row stop
  the run, and the run reports images per second, time left and seconds per stage. `/ingest/batch` accepts
  an optional `ingest_run_id`. A live run counts as a busy project job. `OP_BULK_INGEST_DIR` (#229).

- A checksum-pinned public benchmark set: `fetch_coco_subset.py --bench-set N` draws a seeded,
  license-filtered, all-class COCO 2017 set and pins per-image SHA-256 and bytes
  (`scripts/datasets/manifests/coco_bench_2000.json`); `--verify-only` re-hashes a download offline (#45).

- Ingest stage timers for the work that ran untimed: `hash`, `persist`, `letterbox`, `triton_request`,
  `whole_frame_preprocess`, `blur`, `doc_build`, `bulk_serialize` and `admission_wait` join the
  `op_pipeline_stage_seconds` stages, and `resize` is renamed `pe_preprocess` (it is the PE crop
  preprocessing). On 12-24 MP photos the timers name 93 percent of the API CPU, on 640 x 480 frames 54
  percent; the table and the native profile of the rest are in `docs/PERFORMANCE.md` (#210).

- `OP_CPU_POOL_THREADS` (default 8) and `OP_INGEST_INFLIGHT_MB` (default 1024): the threads per API
  worker for pixel work on large images, and the megabytes of decoded pixels a worker admits into
  ingest at once (#241).

- `scripts/bench/baseline_suite.py` and `suite_report.py`: one entry point that records the
  environment, ingest through `/ingest/upload` and `/ingest/batch`, Triton statistics,
  perf_analyzer points, endpoints and VLM throughput as one JSON; the v0.5.0 numbers are in
  `docs/PERFORMANCE.md` and `docs/benchmarks/` (#45, #40).

- Wave 0 full-pipeline throughput probes: `scripts/bench/ingest_sweep_suite.py` (client concurrency and
  batch sweep, Triton instance-count, queue-delay and preferred-batch arms applied and restored
  through the model store, per-endpoint stage cost for faces, OCR and the combined analyze route,
  py-spy attribution of the API container, per-GPU clocks, power, foreign load and host CPU),
  `scripts/bench/os_write_ceiling.py` (OpenSearch bulk write ceiling with the real mapping) and
  `ingest_sweep_report.py` (the tables). `scripts/datasets/fetch_hires_set.py` pins a 500-image set of
  12 to 24 MP public photos (`manifests/commons_hires_500.json`). Results and the binding resource
  per stage are in `docs/PERFORMANCE.md` ("Wave 0: full-pipeline throughput") (#45, #210, #230).

- `scripts/bench/parity.py` with `capture` and `compare` subcommands: the accuracy gate every
  v0.6.0 change passes. `capture` ingests the pinned COCO set into a fresh project and stores the
  per-stage outputs (detector boxes, crop rectangles, PE crop and whole-frame vectors, cluster
  assignments and geometry, labels, optional MobileCLIP, face, OCR and VLM probes) as
  `capture.json` plus a float16 NPZ, with hardware, git sha, image digests, engine record and
  dataset manifest hash. `compare` measures a candidate against a reference (box matching, cosine,
  neighbour overlap, cluster agreement and purity against the COCO ground truth, label agreement),
  applies the thresholds of `scripts/bench/parity_gates.json` and exits non-zero on failure. The
  FP32 against FP16 PE engine results are in `docs/PERFORMANCE.md` (#208).

- Measured INT8 evaluation of the PE image encoder on Ampere (RTX A6000 and RTX 3080 Ti), recorded in
  `docs/PERFORMANCE.md` and `docs/benchmarks/int8_pe_eval.json`. Result: explicit Q/DQ INT8 is
  1.2-1.4x faster than FP16 but fails the parity gates (crop cosine median 0.94-0.99 against 0.999,
  neighbour overlap 0.52-0.82 against 0.95), and weight-only INT8 passes the gates with no speed or
  size gain. INT8 is not offered; FP16 stays the only PE precision and no code changed (#213).

- Measured system shared memory between the API and Triton for the detector and PE image batches,
  recorded in `docs/PERFORMANCE.md` and `docs/benchmarks/shared_memory_transport.json`. Result: it
  removes about 6 ms of client CPU per frame when the transport is measured alone, but ingest API CPU
  per image falls 0 to 3 percent (inside the 8 to 10 percent run-to-run spread) and Triton's user CPU
  rises by more than the kernel time saved, so the package is closed as measured and not adopted; the
  wire stays the only transport and no code changed (#215).

- `scripts/bench/embed_missing_bench.py`: re-embeds a project's crop and frame vectors through the
  `embed` reprocess scope (what embed-missing runs) and records images per second, the PE engine batch
  histogram and the API CPU (#216).

- Data-parallel PE image encoding: `TRITON_GPU_ID` takes a comma list (`0,2`) and `pe_image_encoder`
  runs one instance on every listed card behind one dynamic-batcher queue; every other model stays on
  the lowest listed card. Two RTX A6000 reach 44.6 images/s on the pinned COCO set against 23.4 for one
  (1.91x), an A6000 with an RTX 3080 Ti 43.7, and the stored vectors are bit-identical whichever card
  serves a request. `openprocessor gpu plan` explains the placement and exits 1 for a missing or
  repeated card, mixed compute capabilities, or a card without room; the installer takes
  `--gpu-plan triton=0+2` and refuses the same cases. `scripts/bench/pe_gpu_parity.py` compares
  embeddings of the same crops per card (#228).

- GPU decode measured and planned (`docs/design/gpu_decode_plan.md`, numbers in
  `docs/PERFORMANCE.md`): on 12-24 MP photos the CPU JPEG decode caps ingest at about 26 photos/s on
  this host; GPU decode cuts the decode's host cost 3.7x and a GPU decode cut API CPU per photo by
  65 percent through the stack, at unchanged images/s until faster GPU kernels land; COCO frames gain
  nothing. GPU decode changes the decoded pixels and fails the parity gates against today's
  references while AP and kNN precision are unchanged, so it waits for an owner decision. New probe
  tools `scripts/bench/gpu_decode_bench.py` and `scripts/bench/gpu_decode_parity.py` with tested
  kernels and helpers (#217). No product code changed.

- GPU decode for photos, opt-in with `OP_INGEST_GPU_DECODE` and gated by
  `OP_INGEST_GPU_MIN_MEGAPIXELS` (3.0): the `gpu_image_prep` Triton model decodes each JPEG once on the
  GPU (nvJPEG with GPU Huffman decoding), builds the detector letterbox and the PE squares with fused
  uint8 kernels, runs the detector and PE, computes the blur sums and encodes the crop JPEGs. On 12-24
  MP photos: 1.3x the images/s with detection and embedding, 1.55x detection only, 2.5x for one client,
  a third of the host CPU. Smaller images and any file the GPU decode declines (progressive, truncated,
  not a baseline JPEG) take the CPU path, counted in the new `op_ingest_decode_total{route}`. It changes
  the decoder's numerics once, AP-neutral on COCO (0.4378 against 0.4376); `scripts/bench/detector_capture.py` gains a gpu_decode mode and the
  benchmark suites an `--embedding-mode` (#217).

- The installer stamps the PE engine it builds (precision actually built, TensorRT version, GPU compute
  capability, ONNX sha256, builder flags) in `.install/precision.tsv` and rebuilds it when the stamp is
  missing, built as a fallback precision, or no longer matches the GPU architecture or the exported ONNX,
  instead of skipping it as up to date. `openprocessor models status` lists the stamps. Only the PE group
  is stamped; the other groups are a follow-up (#209).

- `scripts/bench/ingest_write_path.py` (the ingest write path alone at offered rates, with k-NN queries
  running next to it), `scripts/bench/store_parity.py` (ANN overlap against exact search, cluster
  agreement and purity for two engines on the product stack) and `--noise 0` for
  `os_write_ceiling.py` (real vectors only). Results in `docs/PERFORMANCE.md` and
  `docs/benchmarks/stage4_*.json` (#248, #254, #230).

### Changed

- **Behavior change**: a project calls no VLM until it activates one (#282). Before, with
  `OP_VLM_URL` set, every project that never activated an endpoint labeled with the env endpoint
  and `curation-vlm-worker` labeled every embedded item in the background. Now `GET
  .../vlm/endpoints/active` answers `source: "off"` for a project with no activation, the VLM
  worker and the auto-label VLM stage skip it, and `PUT /settings` `defaults.vlm: null` means off.
  New projects are created with an explicit off. Projects created by an earlier release are
  pinned once at the first start of this version to what they inherited (`env` when `OP_VLM_URL`
  was set, else `off`), so their behavior does not change; a `default` project created by a fresh
  install is pinned the same way. A run that names an endpoint (`vlm=<name>`) still works.
  `scripts/release/acceptance_run.sh` activates the env VLM in its `vlm_label` phase.

- `./openprocessor profile <name>` now sets `GPU_PROFILE` and `OP_INGEST_GPU_DECODE` in an existing
  `.env` and names the real restart command. `setup.sh` no longer writes `docker-compose.override.yml`,
  and `TRITON_WORKERS`, `MAX_BATCH_SIZE` and `SHM_SIZE` (read by nothing) are gone from `.env`,
  `env.template`, the profile JSON and the docs (#281).

- `curation-evaluator` moved from the `curation` profile to its own `evaluator` profile, so
  `--profile curation up -d` no longer reserves a GPU for it. Start it with
  `./openprocessor curation up curation-evaluator` or `docker compose run --rm curation-evaluator` (#285).

- In a checkout, `./openprocessor` with no `COMPOSE_PROJECT_NAME` in `.env` uses the documented default
  project `openprocessor` and says so, instead of exiting 3. An install directory still refuses (#291).

- `bulk_ingest.py` defaults `--api-base` to `localhost:8000` inside the container and `localhost:4603`
  on the host (#288).

- `docs-site/.nvmrc` follows the Node version of `docs-site/Dockerfile` (#289).

- Repo cleanup, PR 9a (typing): mypy now runs with `disallow_untyped_defs`, `disallow_incomplete_defs`
  and `warn_return_any` over `src scripts docker export` (`tests/` is outside its scope), and the
  nine-error-code relax override for the ML modules is gone. 328 errors were fixed with real types
  (route return annotations that match each `response_model`, `Protocol`s for the FAISS index and the
  ingest outcome, typed mixin attributes); the OpenAPI contracts are unchanged.

- Repo cleanup, PR 6 (backend split by concern): every `src/` and `scripts/` file of 600 lines or more
  is split into cohesive modules (routers, `src/main.py` into `src/app/`, the Triton and PE clients,
  curation, projects, training and config-store services, `src/config/curation.py`, three scripts),
  moved verbatim and imported from the new home with no re-exports; route order, the OpenAPI
  contracts and behavior are unchanged. Twenty-three functions over complexity 15 are decomposed behind
  characterization tests and leave the complexity baseline. `duplicate_detection/__init__.py` no
  longer holds logic, and the two exporters share `export_models` and `export_writers`.

- **BREAKING**: the Cropwright variables are now `OP_CROPWRIGHT_*`: `CROPWRIGHT_IMAGE`,
  `CROPWRIGHT_BIND_ADDRESS`, `CROPWRIGHT_PORT`, `CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `CROPWRIGHT_DATASET_UPLOAD_MAX_MB` became `OP_CROPWRIGHT_IMAGE`, `OP_CROPWRIGHT_BIND_ADDRESS`,
  `OP_CROPWRIGHT_PORT`, `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (the live-test and docs-screenshot helpers moved the same
  way). A `.env` that still sets an old name is refused: `./openprocessor` and
  `setup-openprocessor.sh` exit 2 and print the new name, and the cropwright container exits
  at start. Rename the keys in `.env` and run `./openprocessor restart`.

- Every Dockerfile base image is pinned by digest (`image:tag@sha256:...`); the bump procedure is
  in `docs/releases/RELEASE_CHECKLIST.md`. The evaluator and segmenter images build their Python
  environment in a separate stage (no compilers or pip cache in the evaluator runtime; the
  segmenter keeps gcc for `torch.compile`), the fake VLM test image runs as `nobody`, and the
  api image copies only the `scripts/` it runs (`scripts/curation`, `scripts/datasets`, six shell
  libraries) instead of the whole tree. The root `.dockerignore` also excludes `artifacts_local/`,
  `docs-site/`, `frontend/`, `.claude/`, `.install/` and `export_*/`.

- `check_docs_vs_code.py` requires an assignment line in `env.template` for every compose
  `${VAR}` (a prose mention no longer counts) and gains a `template` check: a non-`OP_` setting
  that no compose file, script or code reads is rejected. The unread `LOG_LEVEL` and the unread
  `OP_CROPWRIGHT_TAG` documentation are removed.

- Repo cleanup, PR 5b (duplicates): one `now_iso()` (`src/utils/timeutil.py`, UTC, microsecond
  precision) replaces 21 private timestamp helpers with three different bodies; the class-history
  and edit-history entries used `timespec='seconds'` and now carry microseconds like every other
  stored `*_at` string (old entries keep their shorter form; both sort the same lexically). The
  paged read-merge-conditional-bulk retry loop exists once (`occ_bulk_rounds` in
  `src/clients/occ_bulk.py`): `occ_update_bulk`, the region batch writer and the box-embedding
  writer are callbacks over it, and the region batch writer now backs off with jitter between
  retry rounds like the others. `clients.triton_client.get_triton_client` is
  `get_sync_triton_client`. `src/routers/curation_train/`, `curation_images.py` and
  `curation_umap.py` moved under `src/routers/curation/` (`train/`, `images.py`, `umap.py`),
  `src/services/clustering.py` to `src/services/visual_search/clustering.py`; routes and the
  OpenAPI contract are unchanged. `requirements-dev.txt` is gone (no consumer).

- Environment variables are read through one typed module, `src/config/env.py`
  (`env_str`/`env_int`/`env_float`/`env_bool`/`env_path`), and ruff `TID251` bans
  `os.environ`/`os.getenv` in `src/`. Behavior change: a variable that is set but malformed or
  out of range (`OP_DATASET_IMPORT_CHUNK=abc`, `OP_SELECT_MAX_N=0`, a boolean that is not one of
  `1/true/yes/on/0/false/no/off`) now refuses startup, or the request that reads it, with an error
  naming the variable; before, most of these silently fell back to the default and a mistyped
  boolean read as false. A blank value still means "use the default" (so a blank
  `OP_PROJECT_INDEX_PREFIX` is now the default prefix, not an empty one).

- Repo cleanup, PR 7: the oversize export scripts, the trainer and OCR model modules, the
  shell programs (`openprocessor`, `scripts/setup.sh`, `scripts/lib/config.sh`, `export.sh`,
  `export_paddleocr.sh`, `acceptance_run.sh`) and 19 oversize test files are split by concern into
  smaller modules and libraries. No behavior change; `tests/test_validate_models.py` (a live CLI,
  not a test) moved to `scripts/validation/validate_models.py`.

- Frontend hygiene (`frontend/CHANGELOG.md` has the detail): one accessible `Modal` for all dialogs, one
  home for duration, byte and time formatters, one SSE reconnect helper, the deprecated SvelteKit `alias`
  option replaced, dead exports removed with `knip` in CI, the standalone-repository release scripts, compose
  files and hooks under `frontend/` deleted, and `frontend/CLAUDE.md` cut to current rules.

- Tests and scripts are named by behavior, not by the pass that wrote them: the activation probes are
  `tests/curation/activation/` (nine files), the clone probes `tests/projects/test_clone_settings_real_flow.py`
  and friends, `scripts/bench/wave0_*.py` are `scripts/bench/ingest_sweep_*.py` (the published
  `docs/benchmarks/v060_wave0_*.json` keep their names), and the review-id file and test names under
  `tests/curation/` lost their suffixes. Comments and docstrings no longer carry wave, round or
  work-package ids (`scripts/codegen/check_process_ids.py` now enforces that with an empty baseline).

- The region field that keeps the status an item had before a region requeue is now
  `region_status_before_requeue` (was `region_status_legacy`). Values already stored under the old
  name are not read; they only recorded a past requeue.

- Repo guards, the first step of the repo cleanup (`docs/design/repo_cleanup_plan.md`). Hooks:
  pre-commit-hooks 6, gitleaks 8.30, bandit 1.9, shellcheck 0.11, hadolint 2.15 and ruff 0.17
  (the hook id is now `ruff-check`; Dockerfile health checks use the JSON form hadolint wants).
  mypy runs from the project interpreter with the pydantic plugin and `warn_unused_ignores` over
  `src`, `scripts`, `docker` and `export` (the isolated hook environment had no numpy, fastapi or
  pydantic types and missed real errors); bandit now covers `scripts/` and `export/`; ruff
  lints `models/`, enables `PTH123`, `S110` and `S112`, and each `# noqa: CODE` needs a reason.
  New ratchets with shrink-only baselines in `scripts/codegen/baselines/`: file size over all
  first-party code and `CLAUDE.md` (700 and 400 lines), import layering, per-function complexity,
  per-file broad excepts, work-package ids in comments and file names, and unused code (vulture).
  Commit messages are checked as Conventional Commits. The offline suite no longer measures
  coverage by default; CI enforces a coverage floor, a per-test timeout and a CHANGELOG entry for
  backend changes. The version check reads releases that end a sentence and covers
  `SECURITY.md`, `CONTRIBUTING.md` and the docs site; the naming scan no longer lets a directory
  exemption hide a private name; every `${VAR}` in a root compose file is in `env.template`.

- `scripts/curation/ingest_walker.py` is replaced by `scripts/curation/bulk_ingest.py` (`--folder` instead of
  `--root`, no progress file: the run resumes from the server). The parallel directory walk moved to
  `src/services/curation/bulk_ingest/walk.py`.

- The detector engines (`trt`, `trt_end2end`, YOLO26 and dual-head exports) take uint8 pixels and do
  the `/255` in the TensorRT graph, so a detector request carries a quarter of the bytes of the FP32
  tensor it replaces (4.9 MB to 1.2 MB per image). `export/uint8_input.py` puts the cast and divide in
  front of the ONNX after the FP16 bake; the shipped `config.pbtxt` files declare `TYPE_UINT8`. The
  FP32 detector request path and `infer_yolo_batch` (no callers) are removed. Upgrading: rebuild the
  detector engine (`./openprocessor models repair`); a model whose plan and config disagree on the
  input type does not reach READY, so the installer rebuilds it. Promoted trained models (ORT,
  `output0`) and the bake-off engines keep float32 input (#214).

- The PE image encoder takes uint8 pixels and applies `(x / 255 - 0.5) / 0.5` in the TensorRT graph
  (`build_pe_trt.sh` and `build_pe_ort_fallback.sh` run `export/uint8_input.py` after the FP16 bake),
  so a PE request carries a quarter of the bytes of the FP32 tensor it replaces (10.0 MB to 2.5 MB
  per image). `fp32_images_input`, the PE normalize lookup table (`normalize_chw`, `normalize_into`)
  and the `PE_MEAN` / `PE_STD` constants are removed; `pe_preprocess` now stops at resize, center-crop
  and the CHW layout. Rebuild the engine with `./openprocessor models repair`. On the pinned COCO
  set the request bytes to Triton fall 75 percent (14.9 to 3.7 MB per image), API CPU per image 47 to
  49 percent (0.118 to 0.062 CPU-s), and images/s rise 10 to 12 percent (19.1 to 21.0 upload); the
  gates pass against a rebuilt FP32 control, and rebuilding the detector engine alone already moves
  detections past the box gate of the v0.5.0 reference (`docs/PERFORMANCE.md`) (#214).

- `ocr_pipeline` ships two Python instances instead of one, and the installer profile now sets
  its count (`ocr_pipeline_instances`: minimal 1, standard 2, full 4). The Python BLS model runs
  one request per instance, so OCR was capped at about 21 images/s; Wave 0 measured 42 with two
  instances and 80 with four. A warm instance costs about 256 MiB of GPU memory (measured on a
  12 GB card); `GPU_MIB_PER_INSTANCE` in the model config and `python_backend_budget_mib` per
  profile bound the count, and `tests/test_triton_instance_budget.py` enforces it (#240).

- Response serialization no longer uses FastAPI's deprecated `ORJSONResponse` (about 15
  routers, the error handlers and four routes that built it directly). Routes with a response
  model serialize through Pydantic straight to bytes; the curation routes that return a
  hand-built wire dict (review, crops, regions, search and others) render with orjson directly
  (`src/core/wire_json.py`) and skip `jsonable_encoder`, so a 100-item review page serializes in
  about 4 ms instead of about 69 ms and the acceptance log no longer repeats the deprecation
  warning. Response bytes are unchanged; the one contract change is that
  `POST .../datasets/imports/{import_id}/undo` now documents its response schema (#153).

- Ingest on 12-24 MP photos is no longer bound by one event-loop thread per worker. Decode, the
  detector letterbox, PE and whole-frame preprocessing, blur scoring and crop encoding of a large image
  run on a bounded per-worker thread pool (work under 4 MiB of pixels stays in place: a pool hop cost
  more CPU than it saved on small frames), and a request waits at a first-in first-out gate until its
  decoded megabytes fit under `OP_INGEST_INFLIGHT_MB`. On the 500-photo set at 8 images per request
  throughput is 21.5, 27.3, 23.6 and 24.1 images/s at 8, 16, 32 and 64 clients against 5.2, 8.7, 10.8
  and 4.9, and no longer falls past 32 clients (#241).

- API CPU per 640 x 480 frame is down 29 to 33 percent (0.170-0.192 to 0.113-0.136 CPU-s; the 40 percent
  target was not met) with no change to any stored value: vectors reach OpenSearch through
  `ndarray.tolist()` and an orjson serializer (34 to 1 ms per image), PE normalization is a lookup table
  that returns the same float32 bits (25 to 10 ms), the blur score takes exact integer sums of a 16-bit
  Laplacian from RGB (the float64 BGR path took 398 ms on an 18 MP frame), the letterbox tensor is built
  in one lookup pass, the OpenSearch project guard parses only the action lines of a bulk body and
  checks each distinct index once, and the API container keeps freed buffers instead of trimming them
  (`MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_`, `MALLOC_MMAP_THRESHOLD_` in `docker-compose.yml`,
  up to about 128 MB resident per worker) (#211).

- Triton runs with `--log-verbose=0` instead of logging an allocation and a free for every tensor of
  every request (#211).

- The PE image encoder engine is 17 to 25 percent faster (181 to 225 images/s through Triton at batch 16, same
  output: crop cosine median 0.99996, every `precision` parity gate passes). `export/pe_rope_layout.py`,
  the last step of `export/export_pe_image_encoder.py`, permutes the query and key channels of every
  head so the rotary embedding works on contiguous halves instead of interleaved pairs; TensorRT spent 23
  percent of the engine time on the pair arithmetic. No build flag, optimization profile, batching,
  instance count or CUDA-graph setting beat the shipped build. Upgrading: rebuild the engine
  (`./openprocessor models install --only pe`); a plan built earlier keeps working (#227).

- The `embed` reprocess scope (embed-missing, "embed all") embeds 16 images at once and works through
  64 images per chunk instead of one image at a time in chunks of 20, so Triton's dynamic batcher packs
  their crops: 6.3 to 14.1 images per second on 500 images, PE mean batch 3.7 to 13. A client-side
  cross-image coalescer for ingest was measured and not adopted: ingest is already at the engine's rate
  (PE mean batch 27.7 of 32) and the coalescer changed nothing beyond noise (#216).

- Triton runs with `CUDA_DEVICE_ORDER=PCI_BUS_ID`: CUDA's default fastest-first order would otherwise
  put the `gpus: [ 0 ]` models on a faster card with a higher host index instead of the lowest listed
  one (#228).

- The bulk-ingest default concurrency is 16 batches in flight (was 8). One RTX A6000 plateaus at 16 clients
  (29.1 images/s against 27.6 at 8 and 22.0 at 4; two A6000 reach 55.1, against 44.6 before the half-split
  encoder engine); no detector engine variant, Triton instance count,
  queue delay, preferred batch size or API worker count moved images per second by 3 percent or more on a
  GPU-bound card, so those defaults stay (#226, `docs/PERFORMANCE.md`).

- Cluster pass plumbing, output-preserving (#218): the write-back sends its guarded updates 8 requests at
  a time (1,000 documents each, 429 retried with backoff) instead of one 2,000-document request after
  another, the fetch decodes responses with `orjson` and converts a page to a matrix in one call, and
  the pass reports `stage_seconds` (fetch, fit, write_back). Same guarded script, same stored result; the
  clustering methods and the refinement are untouched. At 100k real vectors the IVF pass goes from 311 s
  to 138 s, the write-back from 175 s to 32 s. `scripts/bench/cluster_plumbing_bench.py` measures it;
  `tests/curation/test_cluster_plumbing_golden.py` pins every method's stored output. The geometry stage
  after the pass reads the clustered vectors once, by point-in-time slices, writes only what changed and
  does it 8 requests at a time (10k: 143 s to 11 s, same stored geometry); assign-only reads through
  slices and skips documents that already store the result.

- Ingest decodes each image once: the whole-frame PE square is resized from the frame decoded for the
  detector (Pillow `BILINEAR`, shorter edge to 336, centre crop) instead of a second 1/8-scale OpenCV
  decode, so whole-frame vectors move to a new space (re-embedding and backfills use the same square);
  JPEGs decode through libjpeg-turbo straight into an array (`simplejpeg`, a new dependency: identical
  pixels at about half of Pillow's CPU), and `exif_transpose` no longer copies an upright frame. A
  truncated JPEG is still refused. Upgrading: rebuild the API image for the new dependency (#217).

- Ingest writes are coalesced per API process: the documents of images that finish near each other go to
  OpenSearch as one images bulk, one `mget` and one items bulk of up to 1,000 documents, with 4 flushes in
  flight, 429 backoff and a result per image (a refused document is reported in its own image, and a
  failed flush answers every caller). At the GPU-bound 26 images/s nothing changes end to end; one process
  that used to stop at about 26 images/s now sustains 100 (and 175 to 187 at 200), with 62 percent less
  API CPU per image at 100 and k-NN p95 under the same writes down from 449 to 28 ms at 25. The upsert
  moved to `src/clients/occ_upsert.py` and returns an outcome per document (#248).

- New projects build their vector fields on the Lucene engine with `ef_construction` 128 (was faiss 512):
  the items index is 48 percent smaller on the product stack, filtered recall stays near 1.0, the cosine
  score is unchanged, and the review-default overlap@10 against faiss is 0.992 (gate 0.95) with cluster
  agreement and purity inside run-to-run noise. Existing projects keep their faiss fields; there is no
  migration, re-ingest to move one (#254). Write ceiling at 100,000 real vectors on this mapping: 1,980
  documents/s with 4 writers, 4,426 with 8 (#230).

- The GPU decode (`gpu_image_prep`, #217) is now on by default (`OP_INGEST_GPU_DECODE`),
  with the 3.0 MP size gate unchanged. It follows the hardware: each installer profile carries an
  `ingest_gpu_decode` flag (`full` true, `minimal` and `standard` false, since the GPU decode adds
  about 8.5 GB to the Triton card) that `setup.sh` and the installer write to `.env`, an explicit
  `.env` value wins, and `openprocessor gpu plan` prints whether it is on and why, warning when it
  is on for a card without room. A GPU decode that cannot load leaves the other models and CPU
  ingest working.

- The GPU decode stage of ingest was called the "front end"; it is renamed and nothing else changes:
  `OP_INGEST_GPU_FRONTEND` is now `OP_INGEST_GPU_DECODE` (profile key `ingest_gpu_frontend` is now
  `ingest_gpu_decode`), and the Triton model `image_frontend` is now `gpu_image_prep`. There is no alias:
  an existing deployment renames its `.env` key and its `models/image_frontend` directory.

- Documentation overhaul. `docs-site/docs/` is the single source of truth for user and operator
  docs and `docs/CURATION.md` is a short map into it. New guides cover choosing a path, ingesting
  a large folder, pipeline modes, upgrade and backup, and the Cropwright audit page. The README
  is an overview with a first result. Wrong or stale statements are corrected (source-root
  mounts, GPU profile keys, worker defaults, OpenSearch heap sizing, `bulk_ingest.py` usage
  inside the container). Screenshots are refreshed and added for the new pages, and
  `make docs-screenshots` regenerates them.

- Layering cleanup, the fourth step of the repo cleanup (`docs/design/repo_cleanup_plan.md`): services
  and clients no longer import routers, services no longer import FastAPI, and clients no longer
  import services. The import-direction guard has no baseline now; the one permanent exception, the
  guarded OpenSearch client factory, is listed with its reason in `scripts/codegen/check_layering.py`.
  Wire models moved to `src/schemas` (`curation/`, `bakeoff/`, `embed`, `ingest`, `train_promote`),
  pure rules and field vocabularies to the new `src/domain`, and the auto-label run, the training
  preflight and the promote gates to services (`src/services/curation/auto_label_run.py`,
  `src/services/training/preflight_run.py`, `src/services/training/promote_run.py`), each split
  below complexity 15. A service that refuses a request raises `RequestRejectedError`, answered with
  the status and body the old `HTTPException` carried. No route, status code or response body
  changed. An auto-label job queued before the upgrade names the old function path and fails to
  resolve it: requeue it.

- The frontend's oversize files are split by concern: `api.ts` into per-domain `api_<domain>.ts`
  modules, the review, train, export, clusters, cluster-detail and classes pages into a controller
  plus components, `types.ts`, the slot-config parser, the large vitest files, `e2e/conftest.py`
  (now a `harness/` plugin package) and `frontend/scripts/capture_docs_screenshots.py` (now the
  `docs_screenshots/` package). Behavior is unchanged; details are in `frontend/CHANGELOG.md`.

### Removed

- `POST /vlm/verify_regions`: use `POST /assist/runs` with action `verify` on a `crops` or `boxes` target.

- The hard-coded `make` and `model` VLM outputs: the reply keys, `VlmClassPrediction.make/model`, the combined reply's `make/model`, and the `vlm_item_make` / `vlm_item_model` item fields (never on the wire). A prompt pack declares such facts as `attributes` instead; they are stored in the item's `assist` object by assist runs. Existing values in `vlm_item_make` / `vlm_item_model` stay in old documents and are not read.

- `POST /vlm/label_cluster/{cluster_id}`: use `POST /assist/runs` with a `cluster` target (and `sample.mode: "all"`), or `?cluster_id=` on `auto_label/start` for the whole-cluster job. Cropwright's cluster-page "Run VLM" and the dashboard's "Run VLM on cluster" dialog are replaced by **Assist…** on the cluster page, which uses the assist run.

- The region-profile fields `aspect_min` and `aspect_max` (and `OcrRegion.is_region_shaped`, which was
  their only reader and had no caller): from the profile dataclass, the profile editor schema, the
  license plate example, the docs and the OpenAPI contract. A stored profile that still carries
  either key is rejected by name and skipped with a logged warning when the registry loads, so
  re-save it without them. `OP_REGION_DETECTION_ASPECT_MIN` and `_MAX` no longer exist.

- Dead code, found by the new vulture guard (`scripts/codegen/check_vulture.py`) and the plan's
  list: `src/services/cluster_maintenance.py`, the unused `ImageService`, the unused
  `region_lean` module (and the `paddleocr` requirement only it imported), the unused
  face-ingest, identity and person-assignment service methods and their schemas, unused
  Triton client and pool methods, the `/clusters` `AlbumInfo` model, `crop_blur`/`is_blurry`
  and other helpers only a test called, and the `src.utils` package re-exports (import from the
  submodule). Reviewed dynamic-dispatch cases are in `scripts/codegen/vulture_whitelist.py`
  with a reason each.

- The `scripts/curation/region_worker_main.py` compatibility entry point: start the detection
  worker with `python -m scripts.curation.worker` (the compose file already does).

- `regions.by_human` in `GET /curation/projects/{project}/stats/dataset`: it was the old name of
  `regions.by_human_drew`.

- The retired region statuses `pending` and `pending_verify`: queries, the worker and the queue
  gauges now match only the `RegionStatus` values, which is all any writer has emitted since the
  rename.

- The `check-no-literal-region-fields` hook and `scripts/codegen/check_no_literal_region_fields.py`: the
  naming-leak scan and `tests/test_no_legacy_region_scalars.py` cover the same ground.

### Fixed

- Bulk ingest of large photos was held back by its own admission gate and by file reads on the event loop (see `docs/design/ingest_write_path_investigation.md`). The per-process gate now charges a photo the GPU decode takes its encoded size, not the decoded pixels it never holds in the API (a 16-photo request of 20 MP counted 915 of 1,024 MiB, so a second request on the same worker waited, 41 percent of request time in the 100k 20 MP run). `/ingest/batch` and `/ingest/image` read their files in parallel on a per-process pool (`OP_INGEST_READ_THREADS`, default 8) instead of one after another on the loop thread.

- Ingest no longer fails a JPEG that Pillow reads but libjpeg-turbo's header read refuses (`tjDecompressHeader3(): Could not determine subsampling level`, 2 of 100,000 Open Images files, `decode_failed`): that error alone sends the image to the Pillow decode; a damaged file still fails.

- Dispatcher-started bulk-ingest runs (poll, cron, webhook) never started: the tick ran in a worker thread and both the run and the poll called `asyncio.create_task` there (`ingest_dispatch_failed`, `no running event loop`). The tick now runs on the loop. A run whose spawn fails is marked `failed` instead of staying `queued` (which kept every later start, and the project's delete, answering 409), and `POST /ingest/bulk/{run_id}/cancel` finalizes an orphan (a run `queued` past 10 s with no task, or `interrupted` after a restart) as `cancelled`.

- `DELETE /projects/{p}` (and archive) answering `409 project_busy` right after an ingest finished (#249): the detection worker refreshed its in-flight count only every 15 s, so the last batch read as busy for up to that long after it had landed. The worker now rewrites a project's liveness within a second of its count changing, and the `project_busy` message names each running job and says when a retry is the answer.

- `make pe-build-trt` (`export/build_pe_trt.sh`, #277) no longer ships an FP32 engine silently: a failed or FP32-falling-back FP16 bake, a failed FP16 build or a failed uint8 input step now exits 4 with the cause. `ALLOW_FP32=1` opts in to an FP32 engine knowingly.

- `POST /reprocess` with a filter target and `limit` / `sample` capped only the image scopes; the `region` and `vlm` scopes ran on every match. They now act on the capped, seeded selection, and the dry run counts it.

- CI stability: the offline suite no longer builds its app-lifespan OpenSearch client against the in-cluster
  hostname, which resolved slowly on the runner (10 to 15 s per lookup, several per startup) and made integration
  test setup hit the 400 s timeout, doubling the suite's run time. Tests now default `OPENSEARCH_URL` to a refused
  loopback port. The stubbed e2e harness gains a default 404 for `GET /vlm/endpoints/active`.

- `PUT /ingest/policy` dropped the `clustering` block: saving `clustering.automatic: false` answered 200 with `true` and stored `true`, so detection-only clustering could never be switched off.

- The auto-label VLM stage no longer reports `completed` with `predicted: 0` when it could label
  nothing: it adds `failed` and `unreadable` counts, and fails the job when every selected crop
  failed (an unreachable VLM, or source images the worker cannot read).

- `docs-site` `npm run typecheck` passes: `baseUrl` (deprecated, TS5101) is dropped for `paths` alone,
  and the missing `@types/react-dom` is added (#293).

- Monitoring alerts (#290): the Grafana rules **Triton Model Not Ready** (`nv_model_ready_state`),
  **API High Error Rate** (`http_requests_total`) and **OpenSearch Cluster Unhealthy**
  (`opensearch_cluster_status`) queried series nothing exports and could never fire; the first and last are
  removed (no exporter has the data) and the error rate reads `http_request_duration_seconds_count`.
  **High GPU Temperature** read the missing `nv_gpu_temperature` and now reads DCGM
  `DCGM_FI_DEV_GPU_TEMP`. `tests/test_monitoring_metrics.py` now checks the Grafana rules against the
  recorded exported names, not only the dashboards and Prometheus rules. The alert folder `Visual AI Alerts`
  is renamed `OpenProcessor Alerts` (an existing Grafana keeps the old, now empty, folder until you delete
  it), and the two contact points are renamed `unconfigured-default` and `unconfigured-critical` because
  they post to a localhost address nothing listens on: nobody is notified until you configure a receiver
  (`monitoring/README.md`, `docs-site/docs/operations/monitoring.mdx`).

- A bulk-ingest folder walk that was stopped (a cancelled run, a closed walk) kept listing the rest of the
  tree and waited for a stuck directory listing before returning; it now stops at once.

- Starting a bulk ingest on a folder the API cannot read is refused (`bulk_ingest_invalid_source`, "not
  readable") instead of completing with zero images discovered.

- The auto-label, cluster-refresh and VLM workers no longer log `Unclosed client session` on
  shutdown: each opened a second OpenSearch client for its project registry that nothing closed.
  `script_project_registry` now takes the worker's own client, which the worker already closes.

- Visual-search ingest (#318): a face response with fewer landmark entries than faces no longer
  raises `IndexError` and fails the whole batch. Only the affected image is refused, with the
  reason `face_landmarks_length_mismatch`; `detect_faces`, `recognize_faces` and the single-image face paths
  report the same reason.

- App shutdown (#319): each lifespan shutdown step (background tasks, pools, executors, Triton and
  OpenSearch clients) now runs independently; a failing step is logged as `shutdown_step_failed`
  with its step name and no longer skips the steps after it.

- `make cluster-gpu` renders again on Compose 2.29.7 (#315): the auto-label worker states its
  2 GB memory floor under `deploy.resources.reservations`, which the GPU overlay extends, instead of
  `mem_reservation`, which Compose rejects next to it. A new test renders every compose file
  combination the Makefile and CLI use.

- The `vlm use` interrupt test passes when pytest is started in the background (#304): the child
  inherited an ignored SIGINT, which bash cannot trap; the test now restores the default.

- An outage no longer reads as an empty answer. Project counts (`/projects`, `/projects/{project}/stats`
  `images`, `items`, `pending_detection`, `holdout_items`) are `null` when OpenSearch could not be
  counted, not `0`. Training preflight warns "pending ingest could not be counted" instead of "no
  ingest backlog" and blocks on an unreadable export `manifest.json`. An unreadable class registry
  stops VLM activation and the probe job instead of passing as "no classes". The index bootstrap
  records a project as bootstrapped only when every migration succeeded (a migration that reports
  `acknowledged: false` counts), so the next request retries. The core visual-search OpenSearch client
  (k-NN and OCR search, cluster reads and writes, duplicate checks) raises an error the API answers
  with `503` and `reason: opensearch_unavailable`, not `[]` or `0`. `GET/DELETE /query/image/{id}`
  treat only a missing document or index as "not found". The test-holdout freeze refuses (`503`)
  when it cannot check for an existing holdout, and the residual-parking and false-positive counts of
  a cluster run raise instead of returning `0`. A crashed background job is logged at shutdown and
  the ingest dispatch tick runs off the event loop. About thirty best-effort OpenSearch cleanup
  handlers now catch only OpenSearch errors.

- A job state file that exists but cannot be read counts as a running job in every start guard
  (`FileJob.is_live`, and the auto-label guard), so a second job is not started beside one it cannot
  see (#161).

- The cluster-refresh daemon keeps its per-project growth state (items at the last retrain, the job
  in flight, the previous poll's count) in the project's settings document, so a restart neither
  retrains a project that was just retrained nor starts a retrain in the middle of an ingest (#235).
  An audit-gate `409` from `auto_promote` no longer stops the retrain from being queued (#280).

- An auto-label job still queued after `queue_max_age_seconds` (one hour) fails with "auto_label
  worker not running" and its trigger is withdrawn; the status serves `queue_age_seconds` and
  `queue_max_age_seconds` (#236).

- An unreachable VLM endpoint no longer leaves the VLM worker spinning with a full queue and nothing
  reported. `POST /curation/projects/{project}/vlm/label_batch` answers `503 vlm_unreachable` when no crop
  got an answer (nothing is written, no crop is marked failed); the worker releases its in-flight crops,
  backs off (poll interval, doubling to 60 s; the same for an unreachable API) and resumes by itself when
  the endpoint answers. The stall reason is logged and served in the worker's heartbeat, so the compose
  healthcheck output reads `ok: ... stalled: VLM endpoint unreachable: ...` while the worker stays healthy.

- The VLM worker skips a project that has no class to label as, so its crops are never claimed in flight
  and no longer fill the queue and starve the other projects; it logs the change once per project and
  picks the project up on the next poll after its first class.

- An image that does not decode reports `not a decodable image` (or Pillow's own error for a damaged
  file) instead of `No module named 'pi_heif'` from the Ultralytics `Image.open` patch (#297).

- `scripts/bench/gpu_decode_parity.py` unpacked the decoded frame as a tuple, which the decoder has not
  returned since it became `DecodedImage`; the script now reads `.pil`.

- An oversize upload answers `413` with `{"detail": "File too large. Maximum: <N>MB", "max_file_size_mb": <N>,
  "request_id": ...}` instead of a 500 and a traceback (the exception was raised inside a middleware
  function, where the exception handlers never see it), and `MAX_FILE_SIZE_MB` caps each uploaded file
  rather than the `Content-Length` of the whole multipart request, so a batch of large photos is no longer
  refused for its total. A body larger than the larger of the cap and `OP_UPLOAD_MAX_BYTES_PER_REQUEST`
  is still refused before it is read. `MAX_FILE_SIZE_MB` is documented in `env.template` (#239).

- The MobileCLIP image encoder now builds as an FP16 engine on TensorRT 11.1 instead of falling
  back to FP32. The build stopped at `Could not find any implementation for node
  .../reparam_conv/Conv + PWN(...)`: TensorRT 11.1 has no FP16 kernel for a depthwise conv with a
  channel multiplier, so `bake_fp16_onnx` keeps those four convs in FP32. The engine is 75 MB
  against 147 MB, 1.5x (batch 8) to 2.1x (batch 32) faster per image, cosine similarity to the FP32
  engine at least 0.9998 on 200 COCO images (#224).

- The `curation-vlm-worker` no longer polls every project each cycle and takes a 409
  `vlm_not_configured` from the ones with no VLM (#207, about 2.7 idle cores at 18 projects). Each
  cycle it asks the registry and each project's activation which projects have an active VLM,
  searches and calls only those, and with none active sleeps `--poll-interval` doubling up to 60 s.

- The FP16 bake (`bake_fp16_onnx`) now produces an ONNX that TensorRT 11.1 parses: `Einsum` stays in
  FP32 and mixed FP32/FP16 operands left by explicit `Cast(to=FLOAT)` nodes are reconciled with casts.
  The PE image encoder builds as a real FP16 engine (0.64 GB against 1.27 GB, 5.5 ms against 13.7 ms
  per embedding, ingest 17.4 against 8.9 images/s on the 2,000-image COCO set, cosine similarity to
  FP32 0.9997 mean). Before, the FP16 build failed at ONNX parse and the installer silently shipped
  the FP32 engine.

- The installer no longer reports a precision fallback as a clean success: the FP32 retry warns with
  the model, the FP16 failure reason and the consequence, is recorded in `.install/precision.tsv`,
  marks the model group `degraded` (a re-run retries FP16) and shows under "Degraded precision" in
  `./openprocessor models status` and in the install summary.

- `frontend/scripts/capture_docs_screenshots.py` no longer aborts after the first image when `--out` is
  outside `frontend/` (it printed the path with `relative_to`, which raised `ValueError`).

- The installer's PE image encoder build now puts the uint8 input prefix in front of the FP16-baked
  (and the FP32 fallback) ONNX, as `export/build_pe_trt.sh` does, so a fresh install, repair or
  upgrade no longer leaves `pe_image_encoder` UNAVAILABLE with "unexpected datatype TYPE_FP32 ...
  expecting TYPE_UINT8". `export/check_input_dtype.py` compares the built input datatype to
  `config.pbtxt` and fails the install on a mismatch; the build stamp records `input=uint8`, so an
  engine built before this fix is rebuilt on the next `models install`.

- `./openprocessor models install|repair` in a checkout without `.install/state.json` no longer exits
  silently: it logs that every model group will be built and goes on (#270).

- The committed `yolov11_small_trt_end2end` config declares the FP16 build's `det_scores` datatype, so a
  default export leaves the tree clean; a test compares each committed exporter-written config with its
  renderer. The installer no longer builds the unused standard `yolov11_small_trt` engine, and that
  directory is git-ignored for `make export-models`.

- Cropwright's top bar and `/projects` header no longer widen the page past a 430 px viewport when the
  project has a long display name: the project switcher is capped at 55 percent of the viewport and the
  "Open <project>" link on `/projects` truncates (#274). The 430 px e2e sweep now serves a long display
  name and a long slug, so it fails on that header without the fix.

- Deleting a project now also removes its bulk-ingest runs, ingest sources (definitions and queues) and
  reprocess jobs on the shared jobs volume, which it used to leave behind (found by the live S3 check, #264);
  the dry run lists those directories too.

- An S3 source's queue could hold two rows for one key after a `retry-dead` and a scan (the replaced
  object's old and new etag); the run answered once and recorded one row as `no result returned`.
  The batch sender now matches answers by key and version and settles every row of the object (found by
  the second live S3 check, #264).

## [0.5.0] - 2026-10-09

The monorepo release. The backend and the Cropwright frontend (`frontend/`, formerly a separate
repository) are now built, tested, pinned and released together from this repository, with one
documentation site. It also delivers label confirmation (#119), the one-port gateway (#93), the
detector hint for VLM labeling (#61 item 2), a refreshed dependency set and the file splits of
\#168.

**BREAKING CHANGES.** (1) The compose service `yolo-api` is renamed `api` (#62): every
`docker compose exec|logs|restart yolo-api`, `./openprocessor logs|restart yolo-api`, custom
override file, script and dashboard that names the old service must change, and an existing
install needs `docker compose up -d --remove-orphans` (the CLI, the installer, `make up` and
`scripts/setup.sh` now pass it themselves). (2) The unread `ocr_det_model`, `ocr_det_version`,
`ocr_det_input_size` and `ocr_det_prob_floor` region profile fields are removed (#181): a stored
or submitted profile that still carries one is rejected with `profile_field_unknown`, and
`region_text_engine_version` is now stamped `<rec model>:<version>`. (3) `POST /clusters/auto_promote`
and the auto-label auto-promote stage are gated on the accuracy audit (#119), so the
`curation-cluster-refresh` daemon promotes nothing until the audit clears a class. (4) The
experiment-tracking server and the trainer move to MLflow 3 (an existing `mlflow_data` volume
upgrades in place), and browsing MLflow by a DNS name needs `MLFLOW_ALLOWED_HOSTS`.

### Added

- The Cropwright frontend lives in `frontend/` (#85), merged with its scrubbed history (no squash;
  the `cropwright-v0.1.0` and `cropwright-v0.1.1` tags are kept). It is an opt-in `cropwright`
  compose profile on the stack's own network (UI bind follows `OP_UI_BIND_ADDRESS`, or
  `CROPWRIGHT_BIND_ADDRESS` for it alone), built from `frontend/Dockerfile` by
  `docker-compose.dev.yml`, and its tests read the generated `contracts/` directory through a
  `$contracts` alias instead of a vendored copy. Frontend checks, tests, e2e and the changelog
  rule run from the root workflows, path-filtered to `frontend/**` and `contracts/**`, and
  Dependabot covers `frontend/`. The Cropwright documentation is a section of `docs-site/`.
- Gateway mode (#93): `OP_GATEWAY_SUBPATHS=true` makes Cropwright's nginx serve Grafana,
  Prometheus, OpenSearch Dashboards and MLflow under `/grafana/`, `/prometheus/`, `/dashboards/`
  and `/mlflow/` of its one published port, so the UIs stay on `127.0.0.1`. One switch in
  `docker-compose.yml` starts each UI serving from its sub-path, the API serves path-relative
  `resource_links` and MLflow run links (an explicit `OP_*_URL` still wins and a `0` port still
  hides the link), and nginx upgrades Grafana Live websockets and forwards `Host` and
  `X-Forwarded-*`. With the switch off the four sub-paths answer 404. Set it in `.env`; there is
  no installer flag. The link audit is in the monitoring guide.
- Per-project VLM scope policy (#119): `GET/PUT /vlm/policy` sets which crops the automated VLM
  class writers (the `curation-vlm-worker` and the `auto_label` VLM stage) may label: `scope`
  `all` (the default, unchanged behaviour), `uncertain`, `representatives` or `off`, plus
  `max_crops_per_day` and `sample_frac`. Explicit requests (`/vlm/label_cluster/{id}`, a
  `cluster_id`-scoped run) are never limited. `auto_label/start` and `POST /pipeline/auto_label`
  accept a `vlm_scope` override. The policy is cloned with the project.
- Items keep the detector's own answer (#119): `detector_class_name` (registry-name form),
  `detector_confidence` and, when the label is a registry class, `detector_class_id`, written at
  ingest whatever the `class_resolution` and never by a VLM, classifier or human relabel. Served
  on the item wire; existing indexes get the three fields mapped on the next bootstrap. Items
  ingested before this change have no detector fields (no backfill).
- Review tab `detector_disagreements` (#119): unvalidated items whose VLM class differs from the
  detector's own class, listed by `GET /review/tabs` and `GET /review/{tab}`.
- Accuracy audit (#119): `POST /audit/start` draws a stratified sample (per detector class,
  deterministic) of machine-labelled crops, `GET /audit/queue` lists those still waiting for a
  human, and every human label on a drawn crop stamps `audit_outcome` (`agree`, `detector_wrong`,
  `vlm_wrong`, `both_wrong`). `GET /audit/report` gives per-class detector and VLM precision with
  Wilson 95% intervals, the confusion matrix and an `insufficient_sample` flag.
- Label confirmation in Cropwright (#119): a VLM scope panel on `/settings`; the detector's own
  class and score beside a VLM-sourced label, with the label source worded "VLM suggestion",
  "Human-confirmed" or "Auto-validated"; a Detector Disagreements tab on `/review`; a new `/audit`
  page (draw a sample, per-class precision with intervals, confusion matrix, queue of crops
  waiting for a human); and `/export` states how many crops are validated and that only validated
  crops are exported.
- Detector hint for VLM labeling (#61 item 2): a prompt pack's `detector_hint_min_confidence_pct`
  (int 0-100, 0 = off, the default) adds each item's stored detector class name and confidence to
  the VLM prompt as a one-line hint when the detector confidence is at least that percent. Served
  in the pack schema as `kind: "int"`; a new `pack_field_out_of_range` validation code. Measured
  on a public COCO oracle (gemma-4-e4b, 200 images, 539 scored crops) it raised overall accuracy
  from 0.7755 to 0.8534 and accuracy when answered from 0.8496 to 0.9182 (0.7846 to 0.8478 in a
  second project seeded with validated classes); run-to-run noise is about 0.5 point. Caveat: the
  detector is COCO-trained and the oracle is COCO ground truth, so the gain may be optimistic for
  other domains.

### Changed

- The cluster-refresh daemon no longer runs the full cluster retrain inside an API request every
  200 new crops. It queues the retrain as the background auto-label job (run by the auto-label
  worker) once ingest is quiet, waits at most `--max-deferral-seconds` (default 1800), merges
  repeated requests into one, never starts a second retrain for a project, retries a lost job
  after `--retry-backoff-seconds`, and cancels its job when the project is paused. The method,
  parameters, seed and pool are unchanged, so the cluster assignment is identical (#212).
- The shipped proposal-name denylist also covers the scene and quality words a live COCO oracle
  run produced (#193): `abstract*`, `*_background`, `*_object`, `scene*`, `empty*`, `blank_*`,
  `*_image`, `shadow*`, `outdoors` and similar. The text-free generic pack and
  `examples/prompt_packs/vehicle_wheel.json` carry it too, tested against the COCO class names so
  no glob eats a real class. Strict-glob proposal noise measured 1-3% on the main arms and 4.9%
  on the seeded arm with the hint on.
- **Breaking:** the compose service `yolo-api` is renamed `api` (#62). The Prometheus job and Loki
  service label are `api` too. The container name (`<project>-api`), the `op-api` network alias
  and all data volumes are unchanged. An existing install is upgraded by `./openprocessor upgrade`
  (or `docker compose up -d --remove-orphans`), which replaces the old container; every start
  path (`start`, `make up`, `scripts/setup.sh`, the installer's control-plane-only path) now
  passes `--remove-orphans`, because the old container holds the same name and would otherwise
  make the new one fail to create.
- **Behaviour change:** `POST /clusters/auto_promote` (and the `auto_label` auto-promote stage) is
  gated on the audit (#119): a class is promoted only with enough audited crops and an audited
  detector precision of at least `promote_min_precision` (default 0.95); otherwise `409
  audit_required` or `409 audit_precision_low` lists the classes and nothing is written.
  `force=true` bypasses the gate (logged); a dry run is never gated. `curation-cluster-refresh`
  promotes nothing until the audit clears a class.
- `region_text_engine_version` is stamped `<rec model>:<version>` (was `<det>:<ver>+<rec>:<ver>`)
  after the unread detection fields were removed (see Removed).
- The backend and frontend dependency sets are refreshed (#151 and the Dependabot groups it
  superseded): FastAPI 0.143 and Pydantic 2.14 (contracts regenerated; the route walks use
  `iter_route_contexts` because FastAPI wraps included routers), SvelteKit 3 with
  `@sveltejs/adapter-static` 4 on TypeScript 6 (options now in `sveltekit.options.js`),
  Playwright 1.63, the backend group (#170: opencv-python-headless, pytest 9.1, pytest-playwright,
  playwright), `aiohttp>=3.14.4`, `locust>=2.46.7`, nginx-unprivileged 1.31 for the docs and
  Cropwright images, TypeScript 6.0.3 in `docs-site`, and the GitHub Actions group. Pydantic
  models use `ConfigDict` and `SettingsConfigDict` (#156). `onnx` (needs `nvidia-modelopt[onnx]`
  with `onnx~=1.21`) and `huggingface-hub` 2.x (`tokenizers` requires <2) are deliberately held
  back; Dependabot ignores both with the reason in its config.
- The experiment-tracking server and the trainer client move to MLflow 3.17 together (#120). The
  server image is `ghcr.io/mlflow/mlflow:v3.17.0` and the trainer pins `mlflow>=3.17,<4`. An
  existing `mlflow_data` volume upgrades in place on first start: runs, artifacts and registered
  models from 2.x stay readable. MLflow 3 answers `403 Invalid Host header` to any `Host` outside
  its allowed list, so `docker-compose.yml` now sets that list: the in-network service and
  container names plus the localhost and private-IP defaults. Browsing MLflow by a DNS name needs
  `MLFLOW_ALLOWED_HOSTS` (it replaces the whole list; see `env.template`).
- The segmenter image moves to PyTorch 2.14.1 (`pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime`,
  superseding dependabot #147) and `alpine/git` v2.54.0. The new base is Ubuntu 24.04, so the
  image now runs Python 3.12 (was 3.11), installs with `PIP_BREAK_SYSTEM_PACKAGES=1` and replaces
  the base's `ubuntu` user so `appuser` keeps uid 1000. SAM 3 outputs match the previous image.
  Rebuild the segmenter image to pick this up.
- The release flow builds Cropwright from `frontend/`: it is the sixth built image in
  `scripts/lib/image_keys.sh` (`cropwright`, pushed as `davidamacey/cropwright:<version>`), so
  `make release` pins its digest in `images.lock` with the other images. `cropwright.lock`, the
  `CW_*` variables, the `<project>-cw` second compose project and the staging of Cropwright files
  into the deploy bundle are gone; the `cropwright` tier is a profile of the main compose project
  and its port and bind address go in the install `.env`. `make release-verify` now uses a
  throwaway compose project (it failed whenever a stack was running), and an installer run from a
  release directory verifies itself against that release's `SHA256SUMS`.
- The version is `0.5.0` everywhere the version-consistency test checks, and the Cropwright
  `package.json` and image build argument follow the monorepo version (its standalone numbering,
  0.1.x, ends here).
- No source file under `src/` or `scripts/` is over 700 lines, and the size hook has no
  exemptions (#168, #62): `opensearch.py`, `curation_opensearch.py`, `end2end_export.py`,
  `vlm_labeler.py`, the worker runner, the train router, `jobs.py`, `triton_promote.py`, the
  ingest and search routers, `cascade_detect`, the clustering orchestrator, `visual_search`,
  `face_identity` and `duplicate_detection` are split into cohesive modules or packages. The job
  state helpers moved onto `FileJob`. No route, wire name or behaviour changes.
- The SARIF Trivy scan honours the CRITICAL/HIGH gate (`limit-severities-for-sarif`).

### Removed

- The region profile fields `ocr_det_model`, `ocr_det_version`, `ocr_det_input_size` and
  `ocr_det_prob_floor` (#181): nothing read them since `PaddleOcrRegionDetector` was deleted
  (#174). They leave `DetectionProfile`, the `/region_profiles` body and schema (and the
  `ocr_det_models` `choices_from` value), `examples/region_profiles/license_plate.json`, the
  contracts and Cropwright's fixtures. A stored or submitted profile that still carries one is
  rejected with a message naming it (`profile_field_unknown`); delete the keys from the document.
  `OCR_DET_MODEL` (the `/ocr` endpoint's Triton model) is unchanged.
- Dead code (#174): `PaddleOcrRegionDetector` (the module `cascade_detect/paddle_det.py`),
  `ITEMS_CLUSTER_INDEX` and `assign_cluster_to_crop`, with their imports and stale docstrings.
- The seven mlflow 2.x CVEs are no longer in the Trivy allowlist.
- The standalone `cropwright-docs` service: the docs are a section of the one docs site.

### Fixed

- A clean install left the default detector `yolov11_small_trt_end2end` UNAVAILABLE: the installer seeds an FP32 output config while the TensorRT 11 NMS engine builds with FP16 `det_boxes` and `det_scores`, and the exporter keeps a differing config. A kept config now takes the built engine's output dtypes (found by the 0.5.0 acceptance run).
- VLM scope `representatives` is bounded (#192): a labelled representative moving to its class
  cluster no longer pulls in the next-nearest members. Each cluster's reps are claimed once and
  stored (`vlm_scope_reps`), so total attempts stay within `per_cluster` per original cluster
  across refreshes, restarts and policy edits.
- The `detector_disagreements` review tab lists the least confident VLM answers first (no recorded
  confidence, then `low`, `medium`, `high`) instead of the keyword order high, low, medium; locate
  follows the same order. The "Uncertain only" VLM scope description now matches the selector
  (detector confidence below the limit or not recorded; no cluster-disagreement clause) (#195).
- Config-store writes (prompt packs, region profiles, open-vocabulary sets, VLM endpoints,
  activations) now wait for an index refresh (`refresh=wait_for`), so a clone followed at once by
  a GET no longer answers 404 (#196).
- The dashboard's "Last clustering" card no longer shows "-" for When and Method while clusters
  exist (#197). The served `clusters.last_run_at` and `method` came only from the auto-label
  job's state file, which the cluster-refresh daemon's synchronous `POST /pipeline/auto_label`
  never writes. Every residual-clustering run now records itself (`clustering/last_run.py`) and
  the stats serve that record.
- The VLM worker and the `auto_label` sweep no longer select frozen-holdout or excluded items
  (#119). Before, only a `cluster_id`-scoped run left them out, so the sweep paid VLM calls for
  items the label lock then refused or that were meant to be out of the pipeline.
- No Cropwright page overflows horizontally at 430 px (#184): the project top bar wraps to two
  rows below 768 px, `/review`'s tab strip and queue counter wrap instead of squeezing the tabs,
  and on `/projects` an `sr-only` table header no longer widens the page. This is covered by the
  stubbed e2e suite; it has not been checked against a live backend.
- `scripts/lib/download.sh` and `export_paddleocr.sh` looked for the running container by its bare
  service name (`api`, `triton-server`) while containers are named `<project>-<service>`, so the
  check never hit and the temporary-container branch always ran; both now resolve the service
  through compose with an explicit project (#187).
- Cropwright's nginx answers redirects with relative `Location` headers (`absolute_redirect
  off`); the `/OpenProcessor` redirect used to name the container port 8080.
- `/health` and `/projects/{p}/health` took a constant ~3 s whenever the optional VLM was not
  running (the probe went through the labeling retry loop), so every UI page waited before
  painting. The probe makes one attempt: 3.05 s to 0.02 s on a live stack.
- The documented dev setup installed `faiss-cpu` and `faiss-gpu-cu12` together and broke the
  faiss tests; `CLAUDE.md` and `CONTRIBUTING.md` now use the CI recipe.
- The docs-vs-code and link checkers read untracked local files; they now read tracked files only.
  The `api-contracts-drift` hook ran the system Python and crashed; it now prefers `.venv/bin/python`.
- The Cropwright clusters page clipped its toolbar at narrow widths; the class sidebar now stacks
  above the content below `md`.

### Security

- Gateway mode fails closed: with `OP_GATEWAY_SUBPATHS=true` the monitoring UIs refuse to start
  when published beyond loopback, and Grafana refuses the default or an empty admin password.
  Prometheus and MLflow still have no authentication (`SECURITY.md`).
- Unchanged and stated plainly: the API has no authentication, and Grafana keeps the default
  `admin` password on LAN-only installs (change it before exposing the stack).

## [0.4.1] - 2026-10-04

Patch release on 0.4.0: repaired CI, operator metrics and dashboards, promote as a
background job, label-confirmation quick wins, installer and VLM-switch fixes, a
scripted release acceptance run, real documentation screenshots, and the fixes found
by live verification of all of it on a running stack. Behaviour changes to know about:
`POST .../train/promote/{job_id}` now answers `202` by default (`?wait=true` keeps the
old blocking `200`), and `DELETE .../models/{name}` refuses a project's own ingest
detector without `force=true`. Cropwright 0.1.1 requires this backend.

### Added

- Fourteen operator `op_*` metrics for the Grafana dashboards (#94): per-project
  ingest images and items, queue depth and oldest-item age, embedding state,
  worker heartbeat and up, segmenter hit/miss/error counts and latency, detection
  worker items, VLM tokens and latency, and OpenSearch shards and store bytes per
  project. `op_plan_cost_units_total` is not added: no plan-cost accounting exists.
- The detection, VLM and auto-label workers are now scraped by Prometheus, and
  Alloy ships the worker and segmenter container logs (`job="worker"`).
- Overview, Ingest and API dashboards gain panels for the new series.
- `POST /curation/projects/{project}/train/promote/{job_id}` now returns `202` with a `promote_id` and runs the
  export/load/warm-up as a background job; poll the new
  `GET /train/promote/{job_id}/jobs/{promote_id}` for its phase. `?wait=true` keeps
  the previous synchronous `200` response. A repeat promote of a run with an active
  job returns that job. `GET /train/status/{job_id}` gains a nullable `promote`
  field (#87).
- `POST .../train/promote/{job_id}` accepts `force` as a query parameter as well as
  the body field (additive; the OpenAPI contract gains one optional query
  parameter), and the docs and the 422 `override` text say so (#128).
- Prompt packs take an optional `proposal_denylist` (glob patterns); matching
  new-class proposals such as `blurry_*` or `*_scene` are dropped. The generic
  pack ships a starter list (#61).
- Cluster cards serve `label_agreement` (equal to `label_purity`) so label
  quality is not read from the geometric `purity` (#61).
- `scripts/release/acceptance_run.sh` (`make acceptance`): a scripted end-to-end release
  acceptance run (health, docs, ingest, cluster, VLM label, confirm, holdout, export,
  train, bake-off, promote, inference, delete, metrics, log noise, VLM switch, installer
  lifecycle, teardown) against an isolated install, with a JSON report and a cleanup
  trap that always removes the throwaway project and promoted models (#54).
- Docs: the label confirmation plan and market research and competitive analysis,
  linked from the docs index.
- Docs: replaced the Cropwright "Screenshot pending" placeholders with 24 real captures
  from the public COCO sample projects (#43).
- The installer refuses an explicit `--gpu-plan triton=N` onto a card with under
  16 GB free (the API runs the engine exports on Triton's card) unless `--force`,
  and the automatic plan warns (#111).

### Changed

- **Behaviour change:** `POST .../train/promote/{job_id}` answers `202` unless
  `?wait=true` is sent (see Added). Clients that read the model result from the first
  response must poll the job, or add `?wait=true`.
- `DELETE /curation/projects/{project}/models/{name}` now refuses a project's own ingest
  detector with 409 `detector_in_use` unless `force=true`, so a delete cannot silently break
  ingest (#75).
- Docs: promote serves the model as `<project>__<requested triton_name>` and returns the
  final name as `triton_name` in the result and job status; the `PromoteRequest`
  `triton_name` schema description says so (description-only contract change) (#129).
- Docs: project delete is asynchronous (`202` `deleting`, then `404` a few seconds later),
  a deleted slug is retired and cannot be reused, and `n_unembedded` on `GET .../crops` is
  returned only for `order=diverse` or `core_first` (#130).
- The COCO car manifest pin test no longer skips or claims the manifest is
  missing; the tracked `coco_car_60.json` is always checked (#103).
- Developer guide: a "restart after pulling or updating" note (`make dev-restart`, stale
  modules can raise an `ImportError` until the API restarts) (#75).
- CI: the offline suite installs `opensearch-py[async]` so `AsyncOpenSearch` imports, the
  pre-commit job installs the app dependencies for the OpenAPI contract hook, and the Trivy
  steps honour `scripts/release/trivy-allowlist.txt`; docs-site pins patched `lodash-es`,
  `serialize-javascript` and the `sockjs` uuid (#121).
- CI: the offline-suite requirements now cover every dependency the not-live tests use and pin
  the FastAPI and pydantic versions the committed OpenAPI contract is generated from (#121).
- The installer dry-run test drives the placeholder-lock refusal with a fixture lock, and a new
  test asserts the committed `images.lock` and `cropwright.lock` are fully pinned (#121).
- Version bumped to 0.4.1 (`VERSION`, `pyproject.toml`, compose image tags, installer
  and CLI).

### Fixed

- A CUDA out-of-memory during an export step (TensorRT's `CUDA initialization
  failure with error: 2`) is a permanent `oom` failure with a `--gpu-plan` hint,
  not retried as transient (#111).
- Startup legacy-project repair logs at info only when it repaired rows; a worker
  that re-checks a clean project after the lock is released no longer repeats the
  line per project (#92).
- The queue, embedding-state and OpenSearch shard/store gauges now populate: the
  refresh loop binds each project (and the registry-admin scope for
  `_cat/indices`, by concrete index name) instead of running unbound and being
  refused by the project guard (#123).
- `op_ingest_*` counters carry the real project slug instead of `other` when this
  process's registry snapshot lags; `other` is still only beyond
  `OP_METRICS_MAX_PROJECT_LABELS` (#124).
- `op_ingest_*` and the other `project`-labelled metrics rank only live projects for
  the `OP_METRICS_MAX_PROJECT_LABELS` cap; deleted-project tombstones no longer use
  the cap up and fold every live project into `other` (#124).
- Prompt-pack create, save, clone and validate keep `proposal_denylist`, validate
  it (list of strings, no blank pattern, at most 500 patterns of 200 characters)
  and the pack editor schema lists it as a `list` field (#125).
- `openprocessor vlm use|probe` on an install without `OP_LOCAL_VLM_ENDPOINT`
  explains how to enable the in-compose VLM; documented in the VLM guide and
  `INSTALLATION.md`.
- A `?wait=true` promote no longer stops mid-load when the client or a proxy drops
  the connection; docs say to use the `202` job and polling behind a proxy
  (`wait=true` needs a client timeout of at least 300 s).
- `openprocessor vlm use` credits the running VLM container's own GPU memory when it
  checks free VRAM, so a legitimate switch is no longer refused (#126).
- The `vlm use` pause sentinel records its owner and the GPU arbiter reconcile loop
  leaves a sentinel it did not create alone (a stale one still expires after
  `OP_PAUSE_SENTINEL_TTL_S`, default 1800 s), so workers stay paused during the
  model load (#127).
- Trainer status writes use a unique temporary file per writer, so the heartbeat thread can no
  longer race the terminal status write (fixes a flaky cancel test).

### Security

- The API image no longer ships pip, whose vendored msgpack, setuptools and urllib3
  were flagged by the Trivy image scan (#121).

## [0.4.0] - 2026-10-04

OpenProcessor 0.4.0 is the first release that is a generic, any-domain backend
for computer-vision dataset curation and training, with the fast Triton
inference API underneath. Isolated projects each have their own indexes,
classes, settings and jobs. A stock full-vocabulary detector (80 COCO classes)
or SAM 3 text prompts propose regions, a vision-language model (VLM) suggests
labels that people confirm, datasets can be imported, combined and exported, and
models are trained, compared, promoted to Triton and shared between projects.
A digest-pinned installer manages install, upgrade, rollback and uninstall. The
`contracts/` directory freezes the HTTP wire for any frontend, including the
optional Cropwright 0.1.0 UI that ships staged in the deploy bundle.

### Breaking changes and migration from 0.3.0

- No data migration. The curation wire is new (`/curation/projects/{project}/...`,
  260 operations in `contracts/openapi/curation.json` against 109 routes in 0.3.0):
  existing 0.3.0 `op_*` indexes are not migrated, so re-create projects and re-ingest.
  `./openprocessor upgrade` takes a backup first.
- `default` is an ordinary project (created at first boot, can be archived, never
  deleted). The `OP_*_INDEX`, `OP_ITEMS_INDEX_OVERRIDE`, `OP_REGISTRY_PATH`,
  `OP_EXPORT_ROOT`, `OP_UPLOAD_ROOT` and `OP_BAKEOFF_EVAL_ROOT` variables are gone.
- Class identity is by name: `class_id` is no longer a query parameter on the review,
  search, crops, regions and clusters list routes (use `class_name`, repeatable).
- `OP_INGEST_PRIMARY_CLASS_IDS` is retired and ignored (a warning is logged); use the
  per-project detect filter. Remove it from `.env`.
- `GET /settings` `monitoring_links` is replaced by `resource_links`.
- The single-box region routes (`PUT /crops/{id}/region`, `PUT /crops/batch_region`) and
  the item-level per-box region scalars are removed; use `PUT /crops/{id}/regions`.
  Frontends that still call them need the update (#104).
- Region routes with no active profile, and the seed and ingest-policy errors, answer
  a structured `{error, message}` body instead of a string detail.
- Activation calls: a missing `expected_active` answers 409 `active_conflict` when
  something is already active.

### Known issues

- Accepted Trivy CRITICAL classes, each allowlisted per CVE with a reason in
  `scripts/release/trivy-allowlist.txt` and re-checked every release: libxml2
  `CVE-2026-6653` (Debian trixie, no fixed version); `linux-libc-dev` kernel headers
  (headers only, no kernel runs in a container, no upstream fix); the trainer image's
  `mlflow` 2.x pin (`mlflow>=2.18,<3`, needs a 3.x move of client and server together, #110).
- VLM labels are unvalidated suggestions: they are never trainable or holdout-eligible
  until a human validates them. The continuous VLM worker labels every unlabelled
  embedded crop by default. Pause it per project with
  `POST /curation/projects/{project}/pause`, or stop the `curation-vlm-worker`
  service. A per-project scope policy and accuracy audit are planned for 0.5.0 (#119).
- VLM catalog entries other than the `tested` ones are `Unverified (experimental)` and
  are never auto-selected.
- The first open of a very large cluster can be slow until the background
  `cluster_distance` backfill finishes (#118).
- Export can run out of memory when Triton and the API share a 12 GB card (#111).
- Grafana keeps the default `admin` password on LAN installs.
- Safari can show a stale cached UI bundle after an upgrade; a hard refresh fixes it.
- With Cropwright installed, the `/cropwright/` documentation route answers 502 unless
  its `docs` compose profile is enabled (the installer does not enable it).

### Security

- Grafana keeps the default `admin` password for LAN-only installs. Change it before exposing the stack beyond a trusted LAN (`GF_SECURITY_ADMIN_PASSWORD` is overridable from `.env`).
- Remote VLM endpoints need an explicit acknowledgement because crops leave the host; endpoint secrets live in `./secrets/vlm`, mounted read-only. `SECURITY.md` records the SSRF residual risk (#101 tracks pinning the connection to the validated IP).
- Only the human-facing UIs are published on `OP_UI_BIND_ADDRESS`; OpenSearch, Triton, the VLM and the segmenter stay on `OP_BIND_ADDRESS`.
- The release gate fails on any CRITICAL not on the allowlist, and scanner errors or timeouts are errors, not findings (#107).
- Dependency fixes in the triton image (`anyio>=4.14.2`, starlette).

### Deprecated

- None.

### Verified

- Installer acceptance on 4 Oct 2026: clean install, lifecycle, upgrade/rollback and teardown, plus the installed-stack end-to-end run (ingest, cluster, VLM, export, train, promote, inference, delete).
- Full gate on the release commit: 6,943 tests passed (12 skipped), `pre-commit run --all-files` and `generate_contracts.py --check` clean.
- Measured on the public COCO set (2,000-image subset, one run): 13.39 images/s, 0 failed, 1.37 crops per image (`docs/PERFORMANCE.md`).

### Added

- Every compose service rotates its logs (`json-file`, 10 MB x 5) and has a `mem_reservation` (OpenSearch reserves its heap size).
- Installer warns when `vm.max_map_count` is below 262144, with the fix.
- Optional `docker-compose.docs.yml` overlay serving the documentation site locally (port 4613); new "Memory, disk and storage" page.
- Release gate: the seven `mlflow` 2.x CVEs in the trainer image (fixed only in 3.x) and the seven `linux-libc-dev` kernel-header CVEs (headers only, no upstream fix) are allowlisted per CVE with a reason (#110).
- Cropwright 0.1.0 ships staged inside the deploy bundle: `cropwright.lock` pins release `v0.1.0` (image digest and the sha256 of its `SHA256SUMS`), and `build_deploy_bundle.sh` with `CW_RELEASE_DIR` puts its `docker-compose.yml`, `.env.example` and `SHA256SUMS` in the tarball under `cropwright-release/v0.1.0/`. The installer uses them with no network fetch (the standalone Cropwright repository is private until the 0.5.0 monorepo, #85) and still verifies them against `cropwright.lock`.

- `OP_UI_BIND_ADDRESS` (default: `OP_BIND_ADDRESS`) publishes only the human-facing
  UIs (Grafana, Prometheus, OpenSearch Dashboards, MLflow) on a separate address, so
  LAN browsers can follow resource links without exposing OpenSearch, Triton, the VLM
  or segmenter APIs. `GF_SECURITY_ADMIN_PASSWORD` is now overridable from `.env`.

- Served facts for the thin client. `POST /region_profiles/test` answers `testable` and a
  `reason` sentence (from `region_scope.out_of_scope_reason`, the worker's own
  parent-class predicate, now case-insensitive and proposal-aware instead of the
  route's old exact match). `GET /config/vocabulary` carries a `reprocess` block
  (scopes, filter fields, job statuses, lock reasons with text). Dataset-import jobs carry
  `actions.{can_cancel,can_resume,can_undo}` each `{allowed, reason}`, computed by the
  same blockers `resume` / `undo` enforce.
- Region list rows (`/regions`, `/regions/training_candidates`,
  `/regions/suspected_false_positives`, region clusters) carry a required,
  non-empty `row_key` (`<crop_id>#<region_box_id>` or `<crop_id>#item`),
  unique within a query. `region_box_id` stays null on item-level rows (it is
  the box write key); `crop_id` repeats across the per-box rows of one item by
  design. Every other item list returns one entry per distinct item.
- By-name class resolution is one function
  (`src.utils.class_names.resolve_class_by_name`): an active class always wins
  over a deprecated one with the same name, a deprecated-only match is an
  explicit `deprecated` result (never assigned to), and ties break on exact
  spelling then lowest id. Creating an active class with a deprecated class's
  name is allowed; two active classes can no longer share a name, compared by
  the same normalization (`Car` vs `car`). Used by the registry add/rename/
  restore checks, `ensure_class_by_name`, import mapping suggestions, import
  adopt-existing and detector seeding.
- Served facts so the frontend stops computing or hardcoding them:
  `GET /export/status` gains `can_export` / `blocking_reasons` (same cohort
  query and message the export's 422 uses); `GET /methods` export entries serve
  `dedup_threshold_default` / `_min` / `_max` (export requests now reject a
  `dedup_threshold` outside 0..1) and the `diverse` overlay serves `max_k` /
  `select_max_k`; `GET /settings` serves `resource_links`
  (see Changed); `GET /viz/projection` now answers
  `404 projection_not_built` vs `503 projection_unavailable` (was `200
  {"status": "not_built"}` for both) with a typed 200 body.
- `POST /curation/projects/{project}/classes/seed_from_detector`: create registry classes from the ingest detector's labels by name (dry run by default, idempotent, labels with spaces become slugs).
- `GET /curation/projects/{project}/ingest/config` returns a `detector` block (model, label list with raw name and slug, `assigns_class`) and the project `policy`.
- `embedding_state` on every item (`embedded`, `failed`, `deferred`, `not_selected`; null for older items). An encoder failure at ingest is now marked `failed` and counted (`n_embedded`, `n_not_embedded` per image and in the batch summary) instead of silently storing a vectorless item.
- `unembedded_in_scope` on text search, `n_unembedded` on outlier and diverse orderings, an `embedding` block in dataset stats, `items_embedded` in project counts, `unembedded` in the pipeline snapshots.
- `docs/PERFORMANCE.md` "Ingest cost per image" baseline and `scripts/bench/ingest_cost_probe.py`.
- Baseline tooling (`docs/PERFORMANCE.md` "Baseline protocol"): `scripts/bench/select_baseline_set.py` (seeded, checksummed image-set manifests, COCO license sidecar), `scripts/bench/run_baseline.py` (one-command ingest run with per-stage timing, GPU, bytes and storage report, and `--compare`), and the `op_pipeline_stage_seconds` / `op_pipeline_stage_bytes_total` metrics for decode, crop, JPEG encode, resize, embed and OpenSearch write.
- Per-project ingest policy (`GET/PUT /curation/projects/{project}/ingest/policy`, `POST .../ingest/policy/preview`): a detect filter (classes by name, confidence, box area, N largest per image), an embedding mode (`all` default, `selected`, `lazy`), `detect.class_resolution` (`proposal` or `by_name`) and an optional per-project detector (validated against Triton). Revisioned (409 on a stale write), copied by project clone with the `settings_defaults` axis. Ingest and the SAM 3 runner both follow it; `n_filtered` is reported per image and in batch summaries.
- One shared item filter (`ItemFilter`, one query builder) on crops, review, text search, class and dataset stats, clusters, regions and the new `GET .../detections/summary` (embedding breakdown per detected label plus a `suggested_reprocess` body).
- "Run on selection": `crop_ids` or a `selection` (filter, `limit`, `sample`, `seed`) plus `dry_run` on batch exclude, unexclude, label and move; `item_filter` on YOLO export (recorded in the manifest) and on pipeline start.
- Item-unit embedding in reprocess (`embed: {only_missing, parts}`, `targets.limit/sample/seed`, dry-run counts and an estimated vector size) and an `embed_missing` auto-label stage. Human-drawn or moved region boxes get their vectors through one shared refresh and answer `vector_refresh {embedded, pending}`.
- `docs/CURATION.md` "Ingest policy", "Filter, select, act" and embedding use cases; `docs/PERFORMANCE.md` policy-mode cost rows (computed, not measured).
- Full-image SAM 3 detection (open-vocabulary pass). A project-level prompt set
  (config axis `open_vocab`; routes under `/open_vocab`, with revisions, clone,
  activation and project clone) lists text prompts; SAM 3 runs each on the whole
  image and every hit becomes a normal item (`class_source: open_vocab_proposal`,
  `class_detector: sam3`, `source_prompt`, `open_vocab_set`, `open_vocab_revision`,
  `mask_polygon`). Run it with the new `open_vocab` reprocess scope (dry run with
  a call and minutes estimate; image-level selectors `all_images` and
  `open_vocab_status`), try one unsaved target with `POST /open_vocab/test`, or
  opt in per set with `run_on_ingest` (off by default). Idempotent, under the
  lock rule, with a segmenter outage never reported as "no hit".
- One segmenter gate (registry rules, optional vision-model yes/no, optional
  hit-rate sampling) shared with the crop region stage, with Prometheus
  counters; `VlmLabeler.prompt_visible`.
- `GET /crops` filters `open_vocab_set` and `source_prompt`; item wire fields
  `source_prompt`, `open_vocab_set`, `open_vocab_revision` and `mask_polygon`
  (list rows send the outline as null; `GET /crops/{id}` and `/context` carry it); class-source role `open_vocab`.
- Segmenter client `segment_image` (per-call prompt, score floor and mask
  polygon); `ensure_class_by_name`, the one name-to-id path for classes created
  as a side effect.
- `docker-compose.gpu-clustering.yml` with `make cluster-gpu` / `make cluster-cpu` (#66):
  gives the auto-label worker one GPU (`OP_CLUSTER_GPU_DEVICE`, default 0) for cuML
  clustering and recreates only that worker. The worker image needs `cuml` and `cupy`
  (the probe reports `backend: cpu` without them). Docker cannot strip a device from a
  running container, so there is no restart-free "GPU off" target.
- Combine preview warnings `embedding_model_mismatch` (a source's stored vectors have
  another dimension than the target encoder; they are not copied, the items are deferred
  for re-embedding) and `region_profiles_differ` (#55). The dimension check already had a
  test.
- Docs: "Importing other formats" in `docs/CURATION.md` (conversion recipes; the
  `format_undetected` message points to it), per-project shard cost in
  `docs/opensearch_schema_design.md`.
- Training specs reject a top-level spec field (`include_classes`, ...) placed inside
  `hyperparameters` (422) instead of ignoring it (#64).
- `capacity` (on `GET /curation/projects`, the 409 `shard_budget_exceeded` and the
  `shard_budget_high` warning's new `detail`) names the binding limit (`limit_source`)
  and the total after a create (`shards_after_create`) (#53). A project is six shards
  (six single-primary, no-replica indexes); `active_shards` counts every index in the
  cluster.
- `ocr_error` on `/analyze` and `/analyze/batch` results when OCR failed (#60).
- `ProjectWarning.detail` (structured facts behind a lifecycle warning).
- `python export/export_models.py --overwrite-config`: `--generate-config` now writes
  `config.pbtxt.generated` beside a tracked `config.pbtxt` that differs instead of
  replacing it (#59).
- Open-vocabulary follow-ups: images of the pass run concurrently up to
  `OP_OPEN_VOCAB_CONCURRENCY` (default 4); a reprocess job reports `images_done`
  and `updated_at` after every image; the dry-run estimate uses the measured
  per-call latency instead of a fixed 3 s; a sweeper (`OP_OPEN_VOCAB_SWEEP_S`,
  default 120, 0 = off) finishes ingest-time passes a restart left `pending`.
- A target with a `class_name` writes `class_source: open_vocab_target`: the VLM
  never relabels it and its answer is kept as the name-only suggestion
  `vlm_proposed_class_name`. A discovery hit stays `open_vocab_proposal`.
- Region stage cost control (GH #46): optional per-class hit-rate gate on the
  crop segmenter (region profile fields `gate_hit_rate`, `gate_hit_window`,
  `gate_hit_miss_threshold`, `gate_hit_sample_floor`; off by default, never for an
  item whose class a human owns or validated). A skipped item is written as
  `no_region_box` with the new item field `region_gate_skip` and re-run with the
  reprocess filter `region_gate_skipped`. `GET /region_stage`,
  `POST /region_stage/pause` and `POST /region_stage/resume` (under
  `/curation/projects/{project}`) pause only the region stage of a project
  without losing data and report pending and skipped counts plus the re-run
  request. Worker metrics `op_region_segmenter_calls_total` and
  `op_region_segmenter_seconds_total` (profile, class, hit or miss).

- Contract completeness (every curation response that gained a field in 0.4.0 is typed in
  `contracts/openapi/curation.json`, and `tests/test_contract_typed_responses.py` fails for any
  untyped JSON body not on its justified allowlist):
  - Open-vocabulary enums with served labels: `OpenVocabStatus` (`pending`, `done`,
    `skipped_gate`, `failed`; the reprocess filter `open_vocab_status` now rejects any other
    value), the test hit `drop_reason` (8 values) and the gate `reason` (4 values).
    `GET /open_vocab/schema` serves them as `vocabulary {statuses, drop_reasons, gate_reasons}`
    (`{value, label}` rows).
  - `GET /open_vocab` serves `segmenter {configured, reachable}`; `GET /models/status` always lists
    one segmenter row (`kind: external`; status `not_configured`, `unavailable` or `ready`), also when
    no region profile names a segmenter.
  - `GET /review/tabs` serves `filter_specs` for every filter a tab honours (kinds `enum`,
    `multi_enum`, `class_names`, `bool`, `number`, `integer`, `text`; labelled options for `origin`,
    `embedding_state` and `review_status`; ranges for confidence and size), and `empty_state` carries
    `has_unembedded_items` and `suggested_reprocess` so an empty queue can offer the embed action.
  - Ordered `GET /crops` views (`outliers`, `core_first`, `diverse`) return `suggested_reprocess`
    beside `n_unembedded`.
  - `batch_exclude` and `batch_unexclude` return `updated_ids` (what `batch_label` and `move` already
    returned), and count only the items they changed.
  - `n_embed_failed` per image and in the batch summary, apart from `n_not_embedded` (which also
    counts policy skips).
  - `GET /crops/{id}/context` items carry `mask_polygon`.
  - Response models for search (`unembedded_in_scope`), dataset stats (`embedding`, with the legacy
    `unknown` state a typed, documented key), the region writes (`vector_refresh`), the selection
    writes and their dry runs, `review/{tab}` and its locate route, the auto-label job state and
    `open_vocab/validate`.
  - Typed error bodies `{error, message, ...}`: 409 `no_active_profile` on every region route, seed
    503 `detector_unavailable` and 422 `unknown_detector_names` (`unknown_names`), ingest policy PUT
    422 `detector_not_servable` (`reasons: string[]`), 503 `detector_unavailable` and 409
    `revision_conflict`.
  - `ValidationIssue.field` documents its path format (`targets[2].prompt`,
    `gating.tier3_hit_rate.window`); `ReprocessScopeResult.detail` is typed `int | float | bool | str`.

### Documentation

- Full v0.4.0 documentation pass, accurate to the code: `README.md`, `CLAUDE.md`,
  `INSTALLATION.md`, `docs/CURATION.md`, `docs/ARCHITECTURE.md`,
  `docs/opensearch_schema_design.md`, `docs/design/curation_api_contract.md` (every
  path in `contracts/openapi/curation.json`) and `docs/design/curation_design_rationale.md`.
  They cover isolated projects, the config store and per-project settings, prompt
  packs, region profiles, multi-box regions, keymaps, VLM endpoint selection and the
  `openprocessor vlm` CLI, dataset import, unified `/reprocess`, combine projects,
  test-on-crop routes, the lock rule, class identity by name and the car-to-wheel
  example.
- Docs site: new Guides and About sections (13 guides plus a Vision and goals page),
  rewritten configuration and API reference pages, and refreshed diagram specs.
  Cropwright walkthroughs are marked `Screenshot pending: Cropwright`. The site build
  was not run (no `node_modules` offline).
- New `scripts/docs/check_docs_vs_code.py` (tests: `tests/test_docs_vs_code.py`,
  `tests/test_doc_links.py`) fails when a doc names a route that is not in the
  OpenAPI contract or the app, an `OP_*` variable no code reads, or a link or
  anchor that does not resolve.

### Changed

- OpenSearch heap default is now half of host RAM, 2 GB minimum, 30 GB cap (was RAM/8, 1 to 8 GB); the shard budget follows the heap. A heap set in `.env` is kept.
- Unverified VLM catalog entries are labelled "Unverified (experimental)" in the catalog and installer output; the verified default is unchanged and they are never auto-selected.
- Release decisions recorded as DECIDED in `docs/releases/RELEASE_CHECKLIST.md`: `latest` ships with 0.4.0, control-plane-only stays optional, docs on GitHub Pages plus a local container (#63).

- `GET /settings` `monitoring_links` is replaced by `resource_links`, one typed
  list of `{id, label, url, kind: service|docs, status: configured|not_configured,
  hint, reachable}`: `swagger`, `redoc`, `openapi_json` (path-relative `/docs`,
  `/redoc`, `/openapi.json`) and the service UIs `grafana`, `prometheus`,
  `opensearch_dashboards`, `mlflow`, `triton_metrics`, `dcgm_metrics`. A service
  URL is the explicit `OP_*_URL` verbatim, else `<host the client used>:<service
  port>` (`OP_*_PORT`, from `Host` / `X-Forwarded-Host` / `X-Forwarded-Proto`),
  so LAN clients never get `localhost`. `mlflow_run_url` and `/health`
  `mlflow_public_url` follow the same rule. `reachable` is a cached background
  probe from the server (`null` until probed). `make dev-up` passes the stack's
  ports; `make dev-monitoring-up` adds the monitoring profile.
- `/docs` and `/redoc` are self-hosted (vendored Swagger UI and ReDoc under
  `/docs-assets`, no CDN or web-font request), so they work offline.
- Open-vocabulary dedup compares labels: a hit's label is its class name or its
  prompt, an existing item's label is its class name or the detector's own label.
  A box with no label no longer absorbs a hit, and two discovery prompts no longer
  suppress each other.
- The VLM stage (worker and auto-label sweep) works on embedded items only; one shared clause (`embedding_state.embedded_clause`) now defines "has a vector" for every consumer.
- The quick start, README and `env.template` no longer tell users to set `OP_INGEST_PRIMARY_CLASS_IDS`; the stock detector keeps its full 80-class vocabulary, stored as unlabeled proposals.
- Class identity is by name on every list route: `class_id` is no longer a query parameter of
  `GET /review/{tab}`, `GET /review/{tab}/locate`, `GET /search/text`, `GET /crops`, `GET /regions` and
  `GET /clusters` (use `class_name`, repeatable; `GET /classes/{class_id}/crops` is unchanged). The
  review tab catalog no longer lists `class_id` in `filters`.
- A region route with no active region profile answers 409 `{error: "no_active_profile", message}`
  instead of a plain string detail; the seed and ingest-policy errors above change from a string (or a
  list of reasons) to the same `{error, message, ...}` shape.
- `OP_INGEST_PRIMARY_CLASS_IDS` is retired and ignored (a `retired_env_ignored` warning is logged); use the per-project detect filter instead. Remove it from your `.env`.
- `/review/regions` with the region profile off now answers an empty queue with an explanatory reason instead of stale rows (#51).
- `classifier_class_sources()` always includes the primary detector's `_model` source, so by-name resolved classes count as machine labels.
- Unsharing a project that uses a detector as its own ingest detector is refused like any other active use.
- `PUT /models/{name}/sharing` publishes typed OpenAPI bodies for its 409 (`in_use`
  with `projects[]` and `used_by[]` rows of `{project, profile}`, or `revision_conflict`)
  and 503 `config_store_unavailable` errors; force semantics are unchanged.
- `AppliedRuntime.vlm` is explicit: `null` when a worker never reported a VLM axis, an
  empty `{name, revision}` when it reported none. `profile` and `pack` are unchanged.
- `RegionProfileSchema` docs: a field `type` can be `enum`; its choices are in the
  sibling `enum` (static) or `choices_from` (dynamic source).

### Fixed

- Installer sets `OP_SEGMENTER_URL` for the API when the segmenter tier is installed, so `/models/status` shows `sam3` as running (#113).
- Installer: the API image now ships `config_templates/`, so the `preflight_profile` step works without a source checkout (#105).
- Installer: the `/curation/health` functional probe no longer requires a `registry` key (#106).
- Release gate: Trivy scans use `--scanners vuln`, a configurable `TRIVY_TIMEOUT`, and report scanner errors/timeouts as errors instead of CRITICAL findings (#107).
- Installer: a re-run subtracts the install's own VRAM from the GPU plan, keeps the installed VLM and segmenter placement unless asked, and `--dir` defaults to `.` inside an install dir (#108).
- Installer: fresh installs set `OP_INGEST_PRIMARY_DETECTOR_MODEL` so `/ingest` works.
- `Dockerfile.triton` holds the TensorRT packages before `apt-get upgrade`, making cold builds deterministic (#109).
- `Dockerfile.triton` upgrades `anyio>=4.14.2` next to the starlette fix, clearing CVE-2026-63374 in the triton image (#110).
- Release gate: `CVE-2026-6653` (libxml2, Debian trixie, status `affected`, no fixed version) is allowlisted as an owner-accepted recurring item; re-check each release (#110).
- Trainer status reports the host GPU id (through `OP_TRAIN_GPU_ORDER`) instead of the container-local index (#112).
- Creating an open-vocabulary set named after a shipped template now says so in the 409, and `validate` does too (#114).
- Region-profile and prompt-pack activate re-read the store before 404ing, so a clone made through another API worker is found (#115).
- Auto-label's `vlm` stage reports `skipped` with an explicit `reason` when it selects nothing or `run_vlm` is off (#116).
- ReDoc no longer loads its footer logo from `cdn.redoc.ly`; a test scans the vendored bundles for external fetches (#117).

- The config-store poll no longer logs a 404 WARNING per request for projects that never wrote `meta:config_revision`: optional documents (revision counter, activations, curation settings) are read through one shared reader that treats a miss as absent without a transport error, and an absent revision is remembered for one poll interval (`OP_CONFIG_POLL_S`).
- `resource_links` no longer lists `triton_metrics` and `dcgm_metrics` (and `OP_TRITON_METRICS_*` / `OP_DCGM_*` are gone): they are Prometheus scrape endpoints bound to localhost, not browser UIs; Grafana and Prometheus show their data.
- API `/metrics` now aggregates every uvicorn worker: compose sets `PROMETHEUS_MULTIPROC_DIR` to a tmpfs on `yolo-api`, so the `op_*` and request metrics behind the ingest and API dashboards reflect the whole API instead of one worker.
- Items written before `embedding_state` existed now have `embedded` recorded at startup when they hold a vector, so the item wire, the stats breakdown and the filter agree (`unknown` stays only for truly unknown items).
- `stats/dataset` (and the detections summary) no longer 400 on projects whose `embedding_state` is a dynamic text field: `by_state` is one filtered count per state through the shared state clause, which the `embedding_state` item filter also uses, and `unknown` is the remainder (#88).
- The startup embedded-state backfill and region-class repair run once per project (a non-blocking per-project lock across uvicorn workers), count first, throttle the `update_by_query` (single slice, rate limited) and retry 429 with backoff; one `legacy_project_repair` log line per project (#89).
- A project whose active profile predates region-class registration gets its class on the next start (the config snapshot is loaded before the profile is read), and a region class's `kind` no longer flips with the process answering: it follows the stored `region` group or the active profile name (#90).
- The region test `reason` names the item's proposal name when the item has no class instead of `(none)` (#91).
- Activating a region profile, or the worker applying a stored or env profile, registers the profile's region class (kind region, group region) in the project registry; re-activation is a no-op and deactivation never deletes a class.
- `stats/dataset` and the combine preview read their own writes after ingest: each ingest call (single or batch) refreshes the images and items indexes once at its end, never per item.
- The reprocess embed dry run reports `images_to_embed` from the same targets and work test the applied run uses, so it equals the applied `queued`; images with nothing to write are no longer read or counted as queued.
- Global `DELETE /models/{name}` (GH #86) addresses the exact directory name `/models/status` lists, through one shared resolver also used by load; a project-promoted model answers a typed 409 `project_owned_model` with `owner_project` instead of 404.
- `GET .../stats` serves real counts: `holdout_items` counts the frozen `test_holdout` items (the old field name never matched, so it was always 0), `promoted_models` counts the models the project owns, and `classes` reads the class registry instead of the lagging OpenSearch mirror.
- The API no longer logs every OpenSearch client request at INFO (the per-project `config_revision` poll was about 64% of all lines); the client loggers stay at WARNING and above.
- Project delete soft-deletes the project's MLflow experiment over the tracking server's REST API (`MLFLOW_TRACKING_URI`, now set on the API service) instead of importing a module the API image does not have, and `project.deleted` reports `mlflow_cleanup` (`done`, `skipped_not_configured` or `failed` with a reason).
- `POST /train/start` and `/train/start_campaign` with `force=true` no longer get past an empty validation split: it is a hard `422 empty_val_split` (balance and size warnings stay forceable). The dataset-import guide states that the dataset location is `source.path` (there is no `root` request parameter) and the accepted COCO layout.
- Combine preview: every issue (`source_not_found`, `duplicate_source`, `target_is_source`) carries a human `message`, and `unclassed_items` is counted after dedup so it equals the finished target.
- The served `Any` option (`""`) of an enum filter spec is accepted as unset on every route that serves it: `on_negative_frame=` / `dataset_split=` on `/crops` and `/review/*` no longer 422 (one shared validator).
- `POST /ingest/policy/preview` no longer counts a label given after ingest as embedding a stored vectorless item (`embedded_because_labeled` only covers items that already have a vector), so preview matches what really happens.
- `POST .../cluster/umap/rebuild` no longer 500s on small pools: UMAP components and neighbours are clamped below the item count with random init, and a pool under 32 items is a typed `422 too_few_items` (`min_items`). One size guard (`pool_size`) serves every clustering entry point.
- The route guard and `GET /projects/{project}` read one registry lookup, which confirms a `building`/`deleting` status at the project doc, so a finished combine no longer answers `409 project_building` after the GET reads `active`.
- `GET /review/tabs` filter specs carry `default` (read off the filter models) and `allows_unset`; an enum whose default is null (`on_negative_frame`, `dataset_split`) lists an explicit `{value: "", label: "Any"}` option (omit the parameter when chosen); `region_status` now defaults to `all` on the wire.
- `POST /ingest/policy/preview`: `by_class` names are class names (`traffic light`), and `embedded_because_labeled` separates items that embed only because a human or validated label always embeds.
- `embedding.by_state` counts a pre-`embedding_state` item that has a vector as `embedded`, matching `embedding.embedded`.
- Cloning a template no longer inherits its description, and `cloned_from` has no `@-` when the source has no revision.
- Combine preview `target` serves `projected_images`/`projected_items`/`unclassed_items` (replacing `images`/`items`); unclassed items are copied, so they are now counted.
- Promote warm-up covers batch 1 and `max_batch_size`, so `cold_start_expected_on_first_inference: false` holds for batched requests; single-class promotes write the project's class name into `labels.txt`.
- `422 detector_not_servable` has a short `message` and distinct `reasons`; validation reports, combine previews and import previews serve a unique `id` per issue (`code[:subject]`, `#2` on a repeat); `GET /ingest/config` `detector.labels` skips id gaps, empty and repeated names; every structured error detail carries a `message`.
- `GET /models/status` lists one row per Triton model name; typed error bodies omit fields their code does not carry.

- Activating a config on any axis (prompt pack, region profile, open-vocabulary set, VLM)
  with no `expected_active` answered 409 `active_conflict` even when nothing was active,
  because an explicit off (stored `{name: null}`) never equalled a missing value (#73).
  The one shared compare-and-set now treats never-activated and explicitly-off as the same
  "nothing active" state; it still answers 409 when something is active and
  `expected_active` is missing or differs. The VLM axis used to remember an explicit off
  for this check and no longer does.
- The 409 `active_conflict` message now spells out the `expected_active` shape
  (`{"name": <string or null>, "revision": <integer or null>}`) for every axis, from one
  shared builder; `POST .../region_profiles/deactivate` no longer fails with an unexplained
  conflict.
- The open-vocabulary sweeper took 10 to 12 minutes to recover images an API restart left
  `pending` (fixed 600 s window). The window is now the setting `OP_OPEN_VOCAB_STALE_S`
  (default 240 s, two sweep ticks; floor 30), so recovery takes 4 to 6 minutes (#74).
- `GET .../open_vocab` and `GET .../region_profiles` describe `include_templates` in their
  OpenAPI parameter (templates are listed only with `include_templates=true`).
- Auto-label `embed_missing` stage embedded nothing because its Triton pool was never initialized (#69); any stage reporting `status: error` now ends the job `failed` (naming the stages, result kept) instead of `completed`. The worker writes its heartbeat before the `running` state, so a fresh run is no longer briefly reported as `heartbeat missing`.
- Stored region profiles carrying the retired empty `class_ids` field are read and validated again (dropped on read, one shared function); the pinned-body warning stops and a GET body POSTs into another project (#70). A non-empty `class_ids` is still rejected.
- `GET /search/text` answers 400, not 503, for `conf_min` above `conf_max` (#71).
- `env.template` documents that new projects inherit the env region profile and how to turn it off; `POST /export/yolo` takes no `dry_run` (design plan corrected).
- **The combine job reports completed only after its target is active** (#47). The job
  used to write `completed`/`done` and only then move the target out of `building`, so
  the served next step (`POST /cluster/umap/rebuild`) could 409 `project_building`.
  `run_combine` now awaits one `settle` callback (`lifecycle.finish_building`) before the
  terminal status; a failed settle fails the job.
- `examples/region_profiles/license_plate.json` sets `parent_classes` (`car`, `truck`,
  `bus`, `motorcycle`); empty meant every item (people, food) went to the segmenter
  (#48). `tests/test_example_region_profiles.py` checks every example profile selects
  by class name. The shipped default stays region-off.
- `GET /region_profiles/active` and `/prompt_packs/active` with `source: env` now name
  the env/file default the worker applies (`active.name`, no revision) instead of a
  nameless "off"; only an explicit deactivation, or no env default at all, is nameless.
  The name comes from the resolver the worker uses, so `active` and `applied[]` agree.
- Cross-project "who uses X" listings (`active_in` on `/vlm/endpoints`, model-sharing
  `used_by`/`in_use`, the VLM delete guard) count only projects that exist and are not
  being deleted. A tombstoned project used to count as running `env` and could block
  `DELETE /vlm/endpoints/{name}` with 409 `in_use`.
- k-NN indexes are created with OpenSearch's derived source again (the setting that
  turned it off is removed), cutting every vector from about 25 KB to 8.4 KB on disk
  (3x). The per-box vector scan (box clustering, false-positive centroids) now reads
  `region_box_embeddings.box_id/bbox_norm/embedding` instead of the bare nested path,
  the only form that returned the number `1` instead of a vector. Tests fail if a kNN
  index disables derived source or a search names the bare nested path. Existing
  indexes created with the old setting need recreating (fresh stacks only).
- `POST /models/{name}/unload` goes through the same unload guard as the delete routes
  (403 for the configured detector and the OCR models even with `force`, 409 for core
  models without `force`; it gained the `force` query parameter). It unloaded the OCR
  models unguarded.
- `SegmenterClient.segment()` raises `SegmenterRequestFailed` like `segment_multi` when a
  request fails, and the text-hint sub-crop re-pass leaves the crop pending when the
  segmenter is unavailable. A failed request used to be recorded as `text_hint:miss`.
- Undoing a dataset import whose ledger predates per-box ledgering no longer raises
  `KeyError: 'bbox_norm'`; such a box is kept.
- The detector's input size read from Triton metadata is re-read every 30 s instead of
  cached for the life of the process, so a model re-promoted under the same name at
  another size is picked up without restarting the API workers. The ingest/analyze
  YOLO+CLIP path (`infer_yolo_clip_cpu`, `/analyze`) now letterboxes to that size too
  instead of a hard-coded 640. Paths that pre-letterbox to a fixed 640 (the batched
  `infer_yolo_batch` input in visual search and `cpu_preprocess`) are unchanged.
- The installer script reports the current release version (it printed 0.2.0).
- `POST /prompt_packs/{name}/activate`, `POST /region_profiles/{name}/activate` and
  `GET /region_profiles/active/impact` declare typed responses in the OpenAPI contract.
- `GET /ingest/region_drain` exposes `stall_reason` for a segmenter-only region profile
  too (it reported no dependencies, so the reason stayed null while the segmenter was
  down).
- While OpenSearch is down the client's per-request tracebacks (one per poll per worker)
  become one `opensearch unreachable` warning with doubling backoff up to 60 s.
- Installer and CLI wording: an `images.lock` that still holds a development placeholder
  digest says so (this checkout is not a release; install one or pass `--image-tag`), and
  `openprocessor vlm status` prints the requested model on its `desired:` line (it printed
  the served model's id).
- `class_mapping_invalid` says what is wrong and how to fix it (`nope: class_mapping_invalid
  (this dataset has no class with that name; ...)`) instead of repeating the bare code.
- VLM catalog: `qwen3-vl-4b` (measured about 14 GiB resident, multi-box verified live) is
  `tested` like `gemma-4-e4b`, so a 36 GB card auto-picks it; the catalog test now requires
  every tested row to carry a measured size note instead of exactly one tested row.
- `/detect` and `/detect/batch` letterbox to the input size the model was exported at,
  read from its Triton metadata and cached per model (they always used 640, so a model
  promoted at another size failed with a Triton shape error).
- Default training preflight no longer blocks on the active region profile's class: that
  class (seeded into every project) labels sub-boxes and has no per-item samples, so
  `include_classes: null` now resolves to the item classes only. Nothing seeds a
  domain-specific class by itself; the seeded class always comes from the active profile.
- **Public `DELETE /models/{name}` has the same guard and `force` as the project-scoped
  unload route.** It deleted the primary detector's files without a question. Both routes
  now call one `check_unload` (`src/services/model_unload_guard.py`): the configured
  detector and OCR models are 403 even with `force`, other core pipeline models are 409
  unless `?force=true`, and nothing is deleted when any model of the family is refused.
- `GET /region_profiles/schema` is no longer a placeholder (#39): one typed row per
  profile field (`int`, `float`, `bool`, `string_list`, `int_list`, `float_pair`, `rgb`),
  its group, range, default, choice source, `applies_when` and `advanced` flag, with a
  typed `RegionProfileSchema` response model.
- **Dataset format auto-detection** (#39): `images/` next to `annotations/*.json` (no
  `labels/` directory) is detected as COCO instead of YOLO; a `labels/` directory still
  marks YOLO. The docs no longer say a COCO layout must name its format.
- `POST /reprocess` with `scope: region` and `missing_status` queues, and counts, only
  the items whose class is one of the active profile's parent classes (it used to count
  every item with no region status) (#39).
- `PUT /models/{name}/sharing` fills `used_by` from every other project's live active
  detection profile (read-only, one project at a time, configs index only) instead of
  always `[]`. Unsharing a model another project runs on is `409 in_use` (naming the
  projects) unless `force`; if a project cannot be read it is `503 config_store_unavailable`
  unless `force` (#39).
- **Release version is 0.4.0 everywhere** (#39, #50): `VERSION`, `pyproject.toml`,
  `docs-site/package.json` (and its lockfile), the compose default image tag, the roadmap
  and the installer test double all say 0.4.0. Public releases v0.2.0, v0.2.1 and v0.3.0
  already exist, so the first-generic release is v0.4.0 (the prep had used 0.1.0).
  `tests/test_version_consistency.py` pins them together.
- `make opensearch-reset-indexes` is removed: it called `DELETE /index` and
  `POST /index/create`, which have never been routes. `tests/test_makefile_routes.py`
  checks that every API route a Makefile target calls exists.
- The changelog entry for the removed item keys now says 106 item keys remain
  (`contracts/json/item_wire.json`), not 88.
- **W9 follow-ups** (#38).
  - A malformed `OP_VLM_URL` port (`http://h:abc`) means "no env endpoint" instead of a
    500 from `/vlm/endpoints` and `vlm_configured()`.
  - Probe docs are read page by page (`search_after`) so more than 1000 no longer drop
    off the registry, and a probe doc with no `probe_key` is skipped with a warning.
  - A labeler the cache evicts keeps its HTTP client open while anything still holds it
    (a long auto-label job) and is closed once the last reference is gone, replacing the
    fixed close delay.
  - The endpoint host check (DNS) runs in a worker thread: `assert_may_connect` for the
    VLM routes, the auto-label job and the model-status probe, and the labeler's own
    pre-send re-check no longer resolve on the event loop.
  - `openprocessor vlm use` undoes its pause and `.env` edit on Ctrl-C or SIGTERM, and
    recreates the running API and workers when the model's image cap
    (`OP_VLM_MAX_IMAGES_PER_CALL`) changes, not only on the first alias migration.
- **A settings-document `prompt_pack` key no longer overrides the active pack**
  (#32). `prompt_pack`, `detection_profile` and `vlm` defaults are owned by the config
  store's activation record: `resolve_effective_default` never reads a settings-doc
  key for them, and `GET /settings` drops any leftover one, so a run that omits
  `prompt_pack` always uses the pack `GET /settings` reports.
- **Combine's served next step** is now `POST /cluster/umap/rebuild` under the project
  mount (it was the unscoped core route `POST /clusters/train`, which 404s from a
  project client). Every `next_steps` entry a job report serves is built in
  `src/services/curation/next_steps.py`, and one test resolves each against the
  published OpenAPI.
- `GET /prompt_packs/active`, `GET /region_profiles/active` and their rollback and
  deactivate responses publish the typed `ActiveConfigResponse` schema.
- **W5/W6/W10 review fixes** (`w5_w6_review_2026-10-01`).
  - **`POST /region_profiles/test` prompt override.** `segmenter_text_prompt`
    on the default (active-profile) path is now validated by the same
    `validate_profile` call as the named and draft paths: over 200 characters,
    multiple lines or empty answers 422 `profile_invalid` and nothing reaches
    the segmenter (it used to forward any length).
  - **`crop_ids` is capped** at 64 on `POST /prompt_packs/test`
    (422 `too_many_crop_ids`, checked before any lookup), and
    `region_verify` checks the per-call image capacity before decoding any box.
  - **A malformed segmenter reply** (bad `mask_polygon`, non-numeric `score` or
    box) is a `SegmenterCallError`, so the test route answers 502
    `segmenter_error` instead of a 500.
  - **`on_negative_frame` review filter.** `GET /review/{tab}` and its locate
    twin take `on_negative_frame` (true = only items on an imported
    reviewed-negative frame, false = hide them) on every tab, served as a
    `filter_specs` entry on `GET /review/tabs`; `GET /crops` shares the one
    clause.
  - **Fixture tooling** refuses an image `file_name` that carries a path
    (`build_import_fixture.py`, `fetch_coco_subset.py`); two guards no caller
    needed were removed (`select_negatives` `exclude_ids`, the `status`
    check in `eval_regions_vs_gt.py`).
  - **Tests.** The region-route tests now cover the external-VLM
    acknowledgement refusal, segmenter and VLM `test_busy`, `test_timeout`,
    `vlm_transport_error` and `detector_error`. The wheel E2E asserts the
    provenance stamps, text-free boxes and `detector == 'sam3'`, performs a
    human edit through `PUT /crops/{id}/regions`, and runs `POST
    /train/preflight` on the export. A fixture test checks COCO class names
    against the YAML names independently of the builder.
  - **Pinned manifests.** `scripts/datasets/manifests/coco_car_60.json` and
    `coco_import_88.json` were generated live (88, not 96: val2017 has only 20
    CC BY trucks); `test_pinned_manifest_is_sixty_cc_by_cars` runs against the
    car pin. The plan's `region_set_complete: false` car and the export's
    `skipped_incomplete_sets` manifest key are not in the E2E: neither the
    worker nor the export has a code path for them yet, so there is nothing to
    assert offline.
- **W10 round-3 review fixes** (`w10_p4_review_2026-10-01`).
  - **`data.yaml` tagged scalars.** `names: [!!bool abc]` (KeyError) and
    `[!!timestamp abc]` (AttributeError) escaped `load_bounded_yaml` and made
    `POST /datasets/preview` a 500; any constructor error now raises
    `YAMLError` and answers `data_yaml_invalid`.
  - **Non-finite coordinates.** A NaN or infinite YOLO label value or COCO
    bbox is a per-row scan issue (`label_row_malformed` /
    `coco_bbox_out_of_image`) instead of a box that failed its whole chunk.
  - **Combine** re-checks its claim right before writing `completed`, after
    the long holdout step, so a worker taken over inside it cannot complete
    the job.
  - **Undo reinstate** of a reconcile-removed item uses `create`: a doc that
    reappeared since the check is kept, never overwritten.
  - Tests pinned: the resume heartbeat ticker keeps the claim live across a
    rescan longer than the stale window; `FileJob.update` waits for the
    state lock another process holds.
- **W10 finish and combine confirmation-review fixes** (round 2 of
  `w10_p4_review_2026-10-01`).
  - **Import resume takes the project start lock.** `POST
    /datasets/imports/{id}/resume` claims the job (`queued`) under the same lock
    a start and an undo take, before the dataset rescan, and keeps the claim's
    heartbeat alive during it. Two resumes, or a resume and an undo, can no
    longer both pass the check (two workers; resume overwriting `undoing`);
    the loser gets `409 import_not_resumable` / `import_not_undoable`. A
    resume that fails before its worker runs puts the job back as it was.
  - **One "an import is still the sole owner" test** (`is_human_owned_item` in
    `occ_locks`) for undo of an import-created item and for reconcile: a
    curator holdout freeze (unless the import itself froze it), a human accept
    of the region set (`validated` + `verifier == human`), a human class and a
    human box all keep the item. Both paths used narrower tests and deleted
    such items.
  - **One live worker per combine job.** `resume` refuses while this process
    still holds a live task for the job, even when its heartbeat has gone
    stale. Every worker writes a fresh `claim` into the job state when it
    starts and re-checks it before each chunk and before it finishes: a worker
    that was taken over stops (no chunk mark, no state write, and its caller
    does not settle the target). Across processes the check and the write
    after it are not atomic, so a fenced worker can finish the chunk it is in
    (idempotent writes: repeated work, not duplicates).
  - Tests pinned: a conflicting delete is retried then reported skipped, never
    swallowed; the combine resume source gate asserts its own error code; a
    cancelled combine resumed through `service.resume` runs to completion.
  - **Malformed dataset input.** A `data.yaml` scalar the YAML constructor
    rejects (`2001-13-45`, a 5000-digit integer) answers `data_yaml_invalid`
    instead of a 500; `load_bounded_yaml` now raises only `YAMLError` /
    `YamlTooComplexError`. A COCO or OpenProcessor-export JSON nested past the
    interpreter stack is a clean issue / an absent file, not a
    `RecursionError` (one shared `loads_json`).
  - **Tests: the cross-project leak sweep is deterministic.** `ConfigStore.
    ensure_fresh` skips the config read while a snapshot is under a second
    old, so the number of `configs` operations a route issued (which the sweep
    compares between projects) depended on wall-clock speed. The sweep
    fixture pins the window to zero; nothing it asserts changed. (Red under a
    clock that jumps 0 or 2 s per reading, green with the pin.)
  - **Minors.** The startup upload sweep refuses an upload dir marked for
    another project and survives a `.incoming` file that vanishes mid-scan;
    a job dir is created and marked in one step (`ensure_marked_dir`);
    `FileJob.repair_if_stale` re-checks staleness under a per-job state lock
    (`update` takes it too), so a resume claim that lands between the check
    and the write is no longer overwritten with `interrupted`; the redundant
    liveness test in `check_undoable` is gone.
- **W10 finish and combine review fixes** (review `w10_p4_review_2026-10-01`).
  - **Delete-time lock re-check.** `item_delete.delete_items` is the one delete
    path: it re-reads each document, asks the caller whether it is still
    deletable, and deletes with `if_seq_no`/`if_primary_term` (retrying on a
    version conflict), reporting `skipped` ids. Import undo (items and the
    images it created), reprocess `detect` and reconcile use it, so a human edit
    made after the decision is no longer destroyed. Undo applies its update
    path to a skipped item.
  - **YAML alias bomb.** `data.yaml` is parsed by `safe_yaml.load_bounded_yaml`,
    which rejects every alias and caps nodes (50,000) and depth (32); class
    names and split entries must be scalars. A hostile file is a
    `data_yaml_invalid` issue. Only the dataset-import reader changed; the
    operator scripts under `scripts/curation` still use `yaml.safe_load`.
  - **Stale imports.** `FileJob.repair_if_stale` lazily rewrites a job whose
    heartbeat aged out to `interrupted`; imports (on open and list), the resume
    check, `job_wire`, reprocess jobs and combine jobs use it, so a stale
    `running` import is resumable and undoable.
  - **Undo vs import.** Undo claims the import under the project start lock and
    returns 409 `import_busy` while another import is live (dry runs only check
    that the import is undoable).
  - **Combine resume** takes a per-job claim (a second concurrent resume is
    409), runs the same `resolve_sources` gate as preview and start, and
    refuses with 409 `preview_stale` when a source changed since the preview.
    The duplicate-hash scan and the file copy run off the event loop.
  - **Combine duplicates.** A duplicate image's region boxes are attached to the
    target copy instead of dropped; a box the copy already holds is not added
    twice, and a validated region set is never rewritten (the box becomes a
    standalone region item). The same rule now applies to a first copy.
  - **Archive upload.** Tar and zip directory members count against the member
    cap and nesting is capped at 64; the sweep removes `.incoming` leftovers
    idle for an hour; a re-upload restarts the TTL; two uploads of one archive
    no longer remove each other's extraction; `__MACOSX` no longer hides a
    single root folder. The COCO annotation cap is 128 MiB (was 1 GiB).
  - **Smaller fixes.** Combine resolves a stored image path before judging it
    against the upload root (a `..` could hard-link outside it). Undo clears
    only a holdout flag the import set (the ledger row records `froze_test`).
    A reprocess of `detect` over more than `OP_REPROCESS_SYNC_MAX` images
    together with `region` or `vlm` is a 422 instead of reordering them.
    `is_human_marker` is public; the region requeue uses `region_locked_clause`
    and `region_set_locked`.
  - **Project dir marker.** Import, upload and reprocess-job dirs carry a
    `.project` marker; a dir marked as another project's raises
    `ProjectDirMismatchError`.
  - **Tests** now fail when removed: undo of a human verdict on an untouched
    import box, combine embedding-dimension mismatch (`embeddings_dropped`) and
    unclassed items.
  - Not changed: `images_already_indexed`, the `near_duplicate_pairs_estimate`
    stub, sequential detector calls in `propose`, the read-time export-root
    check in `image_load.stored_path`, and pruning of combine job dirs.
- **W8-cleanup items 3-6 review fixes.**
  - **Breaking (response keys):** every region clustering count names its
    unit. `POST /regions/cluster` job result: `n_regions` -> `n_boxes`,
    `assigned` -> `n_boxes_changed` (boxes whose cluster changed; `0` on a
    re-run over unchanged data) plus `n_items_written`. Refine
    (`POST /regions/clusters/refine/{id}` -> `n_boxes`, `n_boxes_updated`;
    `POST /clusters/refine/{id}` -> `n_items`, `n_items_updated`; was
    `n_members` / `n_updated`, which counted boxes and items respectively
    under the same names). FP centroid build: `n_members` -> `n_boxes` (also in
    the persisted centroid metadata and `GET /regions/fp_centroids/status`);
    auto FP pull: `n_scanned` / `n_moved` -> `n_boxes_scanned` /
    `n_boxes_moved`. `write_box_edits` reports `items_*` / `boxes_changed`, and
    its `unchanged` tally no longer double counts conflict retries.
  - `GET /regions*` pages carry `rows_truncated` (an item matched more boxes
    than `index.max_inner_result_window`, so some of its rows are missing).
  - Cluster-only box writes (partition, refine, FP sub-typing) no longer
    advance `region_revision`, so a recluster no longer 409s an open editor;
    any write that changes a box's state, geometry or text still does.
  - `GET /crops/{id}/region_thumbnail` is `no-cache` with an `ETag` (a moved
    box is no longer shown from a one-hour public cache; an unmoved one is a
    304).
  - A human move or delete of a box (`PUT .../regions`, `PUT
    /crops/batch_regions`) and `requeue --clear-detection` prune that box's
    `region_box_embeddings` entry immediately; a stale (moved-box) entry is
    now dropped by every embedding write too.
  - A whole-set confirm that no box can satisfy answers an actionable 422
    (`no_accepted_box: ... accept ... one by one with PATCH
    /crops/{crop_id}/regions/{box_id}`) instead of the bare code.
  - Live harness: seeded `region_box_embeddings` entries carry `bbox_norm`
    (built with the production `entry_for`), so the live clustering and FP
    scenarios no longer see every vector as stale; the live region tests send
    `region_label_source` (the request models forbid `label_source`) and
    un-mark a false-positive item per box.
  - Docs: dropped the deleted `OP_REGION_FIELD_BBOX_NORM` override and the
    removed `region_text` meta field.
- **W8-cleanup Items 4-6 fixes** (also the open minors from the Items 1-2
  review):
  - `GET /regions`: every box filter (`detector`, `min_score`,
    `max_score`, `text`, `region_cluster_id`, `region_cluster_subid`,
    `box_state`) now applies to the SAME box in one nested clause
    (`m2`; before, each was its own nested query, so `detector=a` AND
    `min_score=0.8` matched an item whose a-box scored 0.5 and whose
    b-box scored 0.9).
  - `region_eval` scores a rejected box whose reason is `sanity_reject:*`
    as `detection_failed`, not `verify_rejected` (`m3`).
  - A refine, FP sub-typing or auto FP pull can no longer overwrite a box
    a human moved, re-stated or locked while the model was fitting: every
    cluster write is an OCC merge over the live box list, re-merged on a
    version conflict (up to 3 attempts) instead of dropped.
  - `GET /crops/{id}/region_thumbnail` requires `?box_id=`
    (`422 box_id_required`, `404 unknown_box_id`); it no longer serves "the"
    item region.
  - `/vlm/verify_regions` verifies every open (proposed/accepted, not
    human-owned) box and writes each verdict onto its own box (it used to
    read one item-level box); a verdict is dropped when its box moved or was
    locked while the VLM call was in flight.
  - `occ_skip_on_conflict_bulk` returns `skipped_ids` next to
    `skipped_due_to_conflict`.
  - `ensure_items_inner_result_window` reads `GET /{index}/_settings` (the
    project guard allowlists that shape only).
- **W8-cleanup Item 3: bugs the PUT-region test migration surfaced in the
  box routes** (`region_box_edits.py`, new; shared by every human box
  writer): a parent-frame box on `PUT /crops/{id}/regions` was projected
  through the item's region box instead of the item crop's own
  `bbox_norm`; a moved box kept the machine's detector/score instead of
  becoming human geometry (and an unmoved one, within float noise, now
  keeps its stored coordinates and provenance); a human "no region
  visible" (`boxes: []`) wrote the pipeline status `no_region_box`
  instead of `no_region_visible`; bbox range/degenerate validation, a
  required `bbox_norm` on a new box and duplicate `box_id` are now 422s;
  a box moved into / out of `false_positive` is parked in / released from
  the FP cluster per box on every writer, and any state change clears a
  stale per-box `rejection_reason` (review minor m5); `POST
  /crops/{id}/region/undo` now bumps `region_revision` (a stale
  `expected_region_revision` across an undo is a 409); the request bodies
  are `extra='forbid'` and carry `region_label_source`.
- **W9 review fixes (VLM model selection).**
  - A probe is stored per `name@revision`: probing a new revision no longer
    erases the running revision's probe (which flipped its JSON mode and
    provenance stamps), and rolling back to the previous revision of the same
    endpoint works. The worker's rebuild marker reads the same key.
  - `POST /vlm/endpoints/validate?probe=true` and `.../{name}/probe` refuse to
    contact (or resolve a key for) an endpoint outside the deployment that has
    no `allow_external`, one denied by `OP_VLM_EXTERNAL_POLICY`, or a body
    with an out-of-range field (a huge `max_images_per_call` built the
    request on the event loop); the probe also clamps the cap itself. A draft
    named `env` with the `env:` key reference is a validation error, not a
    500, and a draft's probe is recorded only for the revision it equals.
  - A credential in `OP_VLM_URL` is dropped when the `env` endpoint is built,
    so no route, log line or labeler sees it (use `OP_VLM_API_KEY`).
  - Profile validation asks the endpoint registry whether a VLM is
    configured, not `OP_VLM_URL`.
  - Every labeler re-checks its endpoint (never-allowed addresses,
    `OP_VLM_EXTERNAL_POLICY`, `allow_external`) when built and before sending,
    at most every 30 s, and fails closed; this covers the worker's long-lived
    labeler and cached ones. The connection itself is still not pinned to the
    checked address (`SECURITY.md`).
  - URL policy: 6to4 (`2002:...`) addresses are judged by the IPv4 address
    they carry, and host names are NFKC-folded (full-width names).
  - Tests: `tests/test_compose_contract.py` is restored to its 41 contract
    tests plus the vlm argv tests (the VLM change had replaced the file);
    new tests cover the per-run acknowledgement and the clone refusal, which
    no test failed without.
  - Docs: "Choosing a VLM" in `docs/CURATION.md`, the VLM routes in
    `docs/design/curation_api_contract.md`, the catalog in `ATTRIBUTION.md`.
- **W10 dataset-import foundation fix pass (post-review).** An
  independent review of the W10 foundation slice below found 4 majors;
  all fixed before any route is wired to `import_dataset()`:
  - **Sparse YOLO `names` dict crossed class indexes** (`yolo.py`): a
    `data.yaml` `names` dict with a gap (e.g. `{0: car, 2: truck}`, a
    class pruned from training) built a dense list by sorted-position, so
    index `1` silently resolved to `truck` instead of being rejected —
    the exact index-crossing bug this wave exists to close. Now parsed
    into `dict[int, str]` and looked up by key; a missing index is a
    clean `label_class_out_of_range` (new info issue
    `data_yaml_names_sparse` flags the gap).
  - **Re-import over an existing item could overwrite a locked (human or
    validated-import) class, keeping `class_source: human`** (`job.py`):
    `import_dataset()` now mgets existing docs first and drops any
    `is_locked_item()` match from the write set, reported as a conflict
    (`DatasetImportReport.conflicts`/`items_locked_skipped`), never
    applied. `import_ids` is appended, not replaced. The region-box
    write path had the same hole (`_region_merger` unconditionally
    overwrote the box list) and is fixed the same way
    (`regions_locked_skipped`).
  - **The class-identity E2E test could not detect index-crossing**
    (`tests/integration/test_class_identity_e2e.py`): every hop compared
    values derived from the same map, so a deliberate car/truck name
    swap still passed. Rewritten to tie each box's specific geometry to
    its specific class name at every hop (import, export through the
    real `GenericYoloExportService`, promote, predict) — verified to
    fail against the reversed-names reproduction.
  - **Lock-rule call sites**: `exclusion.py`'s legacy un-exclude branch
    now checks `_is_human_marker` instead of the broader `is_locked_class`
    (a `test_holdout` item with a machine class was incorrectly restored
    as validated); `_merge_preserving_human` (`occ.py`) now gates the
    `class_source`/`label_source` guards on `is_locked_class`, not a bare
    per-value marker check, so an unvalidated ("suggestion") import is no
    longer incorrectly locked on re-ingest — correcting the "Re-ingest ...
    now respects it" claim below, which previously only preserved
    provenance strings, not the class value; `revert_class_cluster_
    promotions.py` now reports frozen-`test_holdout` skips as their own
    counter instead of silently folding them in.
  - **`scripts/curation/import_labeled_dataset.py`'s default (labeled)
    mode was broken two ways** (posts forbidden fields to
    `/ingest/batch`, and to the deleted `/import_labels/batch`) with its
    own test deleted and no replacement. It now fails loudly and
    immediately when invoked without `--images-only` instead of 422ing
    deep in a request; `--images-only` is unaffected. Fixed every stale
    doc pointing at the removed `/import_labels(/batch)` routes.
  - Narrowed the `auto_promote.py` `class_validated: True` AST-gate
    allowlist (`test_class_label_single_writer.py`) to the specific
    `_merge_promote` function, not the whole file.
- **W10 dataset-import R2 fix pass (second confirmation round).** A
  follow-up review of the fix pass above found the region-box fix
  introduced one new major (R2-M1) plus minors; all fixed:
  - **R2-M1: a first validated import wrote zero region boxes**
    (`job.py`): `_region_merger`'s lock check read `is_locked_class` off
    the parent item's *current* OpenSearch state — which, on a first
    import, is the `class_source: external_label` /
    `class_validated: True` this same import just wrote to the parent
    moments earlier via `class_label_fields`. Under the default
    `label_trust='validated'`, every region box was therefore dropped
    and reported as a false "region boxes locked" conflict against the
    importer's own write (`boxes_written=0` on a fresh dataset).
    `_region_merger` now decides the lock from pre-import state only:
    whether the parent item was already in `_split_locked_items`'s
    `locked_ids` (locked by something other than this import), plus any
    already-locked existing region boxes — never `is_locked_class` on
    the current doc. New regression test
    `test_first_validated_import_writes_region_boxes`
    (`test_job_import.py`) seeds fresh items with no prior human/
    validated state and asserts `boxes_written` is nonzero.
  - **Fixed the wrong-items-index test bug that let R2-M1 slip through**
    (`test_job_import.py`): tests passed a hardcoded
    `items_index='op_curation_items'` string instead of the bound
    project's real `get_curation_config().items_index` — `FakeOpenSearch`
    routes bulk/update writes by comparing against the real config value,
    so a mismatched literal silently misrouted writes. All three existing
    tests plus the new one now use `get_curation_config().images_index` /
    `.items_index`.
  - `import_labeled_dataset.py`'s labeled-import mode: the dead
    `_relabel` method, `label_txt_path` posting branch, disagreement-
    report generation, and their CLI flags (`--relabel-duplicates`,
    `--label-source`, `--no-detect-mismatches`, `--no-verify-labels`,
    `--skip-class-check`) are deleted, not just gated off — the guard
    that fails loudly for non-`--images-only` invocations is the only
    labeled-mode-related code left. The module docstring and `--help`
    text now describe `--images-only` as the only working path instead
    of still documenting the disabled labeled mode as if it worked.
  - `main()` now skips `bind_script_project()` (which contacts
    OpenSearch to resolve the project) when `--images-only` was not
    passed, so the disabled-mode guard fails immediately/cheaply instead
    of after an OpenSearch round-trip.
- **W8-cleanup Items 1-2 confirmation-review fix pass (round 3).** A
  third independent confirmation review of the round-2 N1/N2/N3 fixes
  found one residual: `region_writes.reason_only_box_write`'s N3 fix
  restored the item-level `region_rejection_reason` whenever the item
  had no *rejected* box, instead of when it had no box at all — so a
  reason-only PATCH on an accepted-only `detected` item, an FP-only
  item, or a proposed-only item incorrectly stored the reason, bringing
  back N1's exact symptom. The condition is now `not new_boxes`, the
  same box-less guard `human_status_box_write` uses for M1(a). Also
  updated `human_status_box_write`'s docstring, which still described
  the pre-N1/N2 mirror rules.
- **W8-cleanup Items 1-2 confirmation-review fix pass (round 2).** An
  independent confirmation review of the round-1 fix pass found the M2
  mirror redesign (moving the legacy per-item mirror into
  `region_boxes.boxes_write_fields`) introduced three new regressions;
  all fixed:
  - **N1: a `detected` item with one accepted box and a rejected sibling
    stored a `region_rejection_reason`**, so the labeler rendered a red
    "Rejection" row instead of "needs human confirmation" on ordinary
    multi-box items. `rejection_reason` is now only mirrored when there
    is no accepted-or-false_positive representative on the item.
  - **N2: a higher-scoring false-positive box could outrank an accepted
    box for the mirror.** `_mirror_representative` now always prefers
    the best accepted box, falling back to the best false-positive box
    only when no accepted box exists.
  - **N3: a reason-only PATCH on a box-less item (`no_region_visible`)
    wiped the reason M1(a) had just stored**, because
    `boxes_write_fields([])` always re-derives `rejection_reason=None`
    from an empty box list. Added `region_writes.reason_only_box_write`,
    which restores the item-level reason when there's no rejected box to
    carry it; `regions_edit.py`'s reason-only PATCH branch now routes
    through it instead of writing `F.rejection_reason` directly.
  - **Minor:** documented, at the `no_accepted_box` raise in
    `boxes_with_status`, that a whole-set human reject followed by
    CONFIRM now 422s (pre-W8: 200) — intentional, matching M3's "never
    reopen a human-rejected box" rule; a per-box and whole-set human
    reject share the same reason and can't be told apart.
- **W8-cleanup Items 1-2 review fix pass.** An independent review of the
  items-1-2 port (see `docs/design/openprocessor_internal/
  w8_cleanup_items1_2_review_2026-09-28.md`) found the default regions-tab
  sort silently broken on any real W8-written index plus five majors; all
  fixed:
  - **Blocker: `review_sorts.py`'s `region_score` sort never matched what
    the worker writes.** Nothing in the W8 worker writes `region_score`/
    `region_candidate_score` (only dead code and human single-box paths
    do), so every W8 item tied on `missing: '_last'` and fell back to the
    `crop_id` tiebreak — a 0.95-score item could sort dead last behind a
    0.2-score legacy row. Now sorts on the flat `region_max_score` (every
    box writer maintains it via `boxes_write_fields`, covering a
    rejected-only item's own score too, so no second sort key is needed).
    Removed the `region_score`/`region_candidate_score` fixture
    dual-writes in `test_review_locate.py` / `test_review_regions_rejected_router.py`
    that hid this in production-shaped-looking tests.
  - **Major: a `no_region_visible` reject with a reason dropped the
    reason entirely**, and a reason-only PATCH updated the box but not
    the item-level mirror the labeler reads as authoritative. Both fixed
    in `human_status_box_write`.
  - **Major: the legacy per-item mirror (`bbox_norm`/`score`/`detector`/
    ...) went stale in three ways** — a `verify_rejected` write kept a
    prior confirm's box/score, every writer other than
    `human_status_box_write` (per-box PATCH, `PUT .../regions`,
    `POST regions/batch_box_state`, requeue, the worker) never touched
    it, and it mirrored the first accepted box instead of the
    best-scoring one. Fixed by moving the mirror computation into
    `region_boxes.boxes_write_fields` itself (every box writer routes
    through it), always deriving from the highest-scoring
    accepted-or-false_positive box (never a rejected one — `bbox_norm` is
    an accepted region to every reader) with `rejection_reason` mirrored
    from the highest-scoring rejected box independently.
  - **Major: a whole-set CONFIRM reopened every rejected box**, including
    ones a human rejected per-box or the sanity gate rejected — overriding
    a human's own earlier verdict and turning degenerate sanity-rejected
    geometry into an accepted training box. Now only reopens a box the
    *verifier* rejected (`region_visible_elsewhere` / `verifier_no_verdict`);
    a `detection_failed` item whose only box is sanity-rejected 422s
    again, matching pre-W8.
  - **Major: the `low_conf_correct` training cohort admitted a primary
    box the verifier rejected**, as long as some other accepted box
    existed on the item. Added the same same-box `state == 'accepted'`
    nested filter `detector_blind_spots` already used.
  - **Major: the region-embeddings backfill stopped selecting
    false-positive items**, starving the FP centroid store
    (`build_region_fp_centroids`) of its inputs — the classic
    VLM-rejected/human-marked-FP hard negative was never embedded.
    Selection now matches `state in [accepted, false_positive]` (like
    every other ported W8 reader); the representative crop falls back to
    the highest-scoring FP box when there's no accepted one.
  - **Minor: `/stats/dataset`'s `region_detectors` agg counted boxes, not
    crops** — an item with 2 accepted boxes from the same detector
    counted twice. Added `reverse_nested` so a crop counts once
    regardless of how many of its boxes match.
  - **Guard test gaps:** `tests/test_no_legacy_region_scalars.py` was a
    no-op for `export_single_class_rows.py`'s `f = self.fields` local
    alias, and missed `get_region_fields().<attr>` inline calls and bare
    wire-name string literals. Strengthened to catch all three (still
    excluding a legitimate wire-name collision with a Pydantic model
    field name in `regions_edit.py`).
- **W8-cleanup Items 1-2: seven production files silently read retired
  item-level region scalars instead of `region_boxes`.** The current
  box-list worker only ever writes per-item `region_bbox_norm`/
  `region_score`/`region_detector`/`region_text*`/`region_detected_at`/
  `region_candidate_*` on the pre-W8 `PUT /crops/{id}/region` write chain
  (unchanged this pass); every other reader of those fields was silently
  scoring/filtering/aggregating against permanently-empty data for any
  item processed under the current pipeline. Ported off them, onto
  `region_boxes` nested queries/reads:
  - `scripts/curation/backfill_region_embeddings.py` (selection + crop
    bbox now from an accepted box; picks the highest-score one as the
    interim single-embedding representative — per-box embeddings are
    Item 5, not done this pass).
  - `region_eval.py` (`region_record` → `region_records`, one record per
    box; a box-less item falls back to the item-level `region_status`,
    which the worker still writes). Removed
    `test_unknown_frame_is_refused` / `test_cli_unknown_frame_exits_3`:
    `region_boxes` entries are always source-frame (every writer
    projects before appending), so the frame-refusal scenario they
    exercised is now structurally impossible.
  - `review_queries.py`'s `regions` review tab (has-a-box / rejected-
    candidate / text-search clauses; `region_reason()`'s rejection
    reason now reads the item's rejected box).
  - `regions_fp.py`'s `GET /regions/clusters` cluster-membership filter.
  - `export_single_class_rows.py`'s region-mode row collector (every
    accepted box on an item now becomes its own label line/row entry,
    not just the first — a natural side effect of reading the list).
  - `stats.py`'s `/stats/dataset`: `region_detectors` (now a nested agg),
    `region_boxed`, and `regions_validated_by_human`'s "drew a box"
    clause.
  - `regions.py`'s `GET /regions` browse + `GET
    /regions/training_candidates` (default filter, min/max score,
    detector, text search, all five training-cohort modes, and the
    `region_detected_at` sort — now a nested sort with `mode='max'`).
    `cluster_id`/`cluster_subid`/`cluster_distance` deliberately left
    item-level and unchanged: still actively written by the region-FP
    clustering job (Item 5's per-box clustering wasn't attempted this
    pass, so there is nothing stale to port here).
  - `PATCH /crops/{id}/region_meta` / `POST /regions/batch_status`:
    ported onto `region_boxes.boxes_with_status` (new
    `region_writes.human_status_box_write`) rather than deleted — both
    keep a legitimate whole-item purpose. Reopens a verifier-rejected
    candidate box on a human CONFIRM (the pre-W8 candidate-promotion
    reversal `boxes_with_status` doesn't do on its own) and keeps the
    legacy per-item mirror fields (`bbox_norm`/`score`/`detector`/...)
    `wire.py` still serves additively in sync with the box list instead
    of letting them go stale.
  New `tests/test_no_legacy_region_scalars.py`: a scoped ratchet guard
  (see its module docstring for exactly what it does and does NOT cover)
  against these eight files regressing back to the scalars just removed
  from each.

  (The deletions this entry deferred, and the legacy mirror fields, landed in
  the Items 3-6 entries below.)

### Added

- **W5: test a draft on stored crops.** `POST /prompt_packs/test` and `POST
  /region_profiles/test` run a draft or saved pack / profile / VLM endpoint
  against crops already in the project and return what the worker would
  decide, without writing anything.
  - Pack test: the production VLM labeler runs on the chosen crops through
    the one VLM gate (mode `test`); the response carries the exact request
    text and reply (a capture of the worker's own call, not a copy of its
    prompt code), whether the reply parsed, and per crop the parsed answer and
    the `ItemDoc` the worker would write.
  - Profile test (one crop): the detector leg (Triton) and the segmenter leg
    (with mask polygons), each with every candidate, whether it was selected
    and why it was dropped (floor / NMS / cap), using the worker's own
    selection; an optional `verify` leg sends the selected boxes to the VLM.
    `preview_basis` says whether VLM verdicts or the plain selection decided
    what is accepted in the returned `preview_item`.
  - Guards: read-only (nothing is indexed, updated or enqueued), project
    scoped (a crop id from another project is `crop_not_found`), at most 4
    concurrent segmenter calls and 2 concurrent VLM runs
    (`429 test_busy`), a 60 s bound (`504 test_timeout`), and a crop cap
    (`422 too_many_crops`).
  - New error codes: `crop_not_found`, `test_busy`, `test_timeout`,
    `vlm_transport_error`, `no_box_to_verify`, `too_many_crops`, `pack_invalid`,
    `profile_invalid`, `segmenter_error`, `detector_error`; `ConfigErrorDetail`
    gains `crop_ids`.
  - The segmenter service accepts `return_masks` and returns a simplified
    `mask_polygon` (at most 256 points) per candidate.
  - Not implemented in the profile test: the OCR text-hint leg and the
    `read_text` leg. A profile that reads text previews boxes only; its text
    is left to the worker.
- **W6: the wheel example, offline and live.**
  - `make sample-coco-cars` (60 CC BY COCO car images, pinned by
    `scripts/datasets/manifests/coco_car_60.json`; the manifest itself is
    generated on a host with network access and is not yet committed),
    `examples/bakeoff/vehicle_wheel/profile.json`, and a `max_regions_per_item`
    of 4 on the `vehicle_wheel` region profile example.
  - `tests/integration/test_wheel_example_e2e.py`: create a project through
    `POST /curation/projects`, import the fixture through `/datasets/imports`,
    activate the example profile and pack through the config routes, run the
    region worker, export wheels; asserts the `default` project is never
    written and that class identity holds by name at every hop (fakes only at
    the OpenSearch, Triton, segmenter and VLM boundaries).
  - `scripts/examples/wheel_example_live.py` and a walk-through in
    `docs/CURATION.md` for the live stack (not run in CI).
- **Import fixture tooling** (`make sample-coco-import`).
  `fetch_coco_subset.py` gains `--val-only` and `--negatives N` (frames with
  no box of the chosen classes; their other annotations stay in
  `coco_gt.json`, and crowd boxes are now kept in it, flagged `iscrowd`).
  `scripts/datasets/build_import_fixture.py` writes four layouts of one
  dataset (`yolo/`, `coco/`, `yolo_region/`, `yolo_region_only/`) and a
  `FIXTURE.json` of expected counts and issues, checked against the real
  dataset scanner in tests. The wheel boxes in the region layouts are
  synthetic geometry derived from car boxes, not annotations.
- **Import review and browse.**
  - `GET /review/imported` lists validated labels a dataset import wrote, with
    `import_id` and `dataset_split` filters and a served empty reason
    (`/review/tabs` also serves `empty_state.has_imported_labels`).
  - `GET /crops` gains `import_id` (labels or proposals of that import),
    `dataset_split`, `on_negative_frame` and `proposed_by_import`.
  - `GET /stats/dataset` gains `validated_by_import`, `labeled.by_import` and
    `regions.{by_import,verified_by_import,validated_by_import}`. An import no
    longer counts as the VLM in `regions.verified_by_vlm`, and an imported
    label is no longer in `labeled.other`.
  - The item wire serves `origin_project`, `origin_item_id`, `origin_image_id`,
    `origin_split`, `combine_conflict`, `combine_conflict_origins` and
    `combine_merged_origins`.
  - `eval_regions_vs_gt.py --import-id` scores exactly the frames of a
    dataset import (cohort read from the import's entries route; ground truth
    from the dataset's label files).
- **W8-cleanup Items 5-6: per-box embeddings, clustering and FP, and row
  shapes** (`docs/design/openprocessor_internal/any_domain_plan.md`
  W8.10 / W8.12):
  - `region_box_embeddings` (nested sibling of `region_boxes`):
    `[{box_id, bbox_norm, embedding}]`, one PE vector per accepted or
    `false_positive` box; `bbox_norm` is the geometry the vector was
    computed from, so a box a human moved is recognised as stale and
    re-embedded. Written only by the worker embed stage (after the bulk
    write, keyed to the final box ids) and `scripts/curation/
    backfill_region_embeddings.py` (every missing box; resumable), through
    `write_box_embeddings` (OCC; never touches the box list or revision).
  - Region clustering is over boxes (`clustering/region_box_rows.py`,
    `region_box_clustering.py`, `region_cluster_jobs.py`):
    `cluster_id` / `cluster_subid` / `cluster_distance` live on each box;
    the KMeans partition reads accepted boxes, `build_region_fp_centroids`
    is fed by false-positive boxes only, `auto_assign_fp_from_centroids`
    flips matching boxes to `false_positive` and re-derives the item
    status (a sibling accepted box keeps the item `detected`). The AHC
    core is shared with item refine (`refine_members`). The guard on
    automated writers is one definition (`human_final_clauses`): a
    human-final item (human label source / verifier, or validated) or a
    locked box is never touched. Deviation from the plan: these writes are
    Python OCC mergers over `boxes_write_fields`, not painless scripts, so
    one `derive_status` stays the only status implementation.
  - `ensure_items_region_boxes_fields` (one `_region_boxes_mapping()` behind
    both the index body and the ensure step) and
    `ensure_items_inner_result_window` (raises
    `index.max_inner_result_window` to `limits.max_boxes_per_write`, never
    lowers it).
  - Row shapes (`region_rows.py`, `RegionRowPage`): `GET /regions`,
    `/regions/training_candidates`, `/regions/suspected_false_positives`,
    the representatives of `GET /regions/clusters` and the items of the
    batch routes are rows — the full wire item plus `region_box_id` (`null`
    for an item-level row). A box-selecting request is one row per matching
    box (matched boxes are asked of OpenSearch via nested `inner_hits`);
    `total` counts items, new `total_rows` counts rows. `GET /regions`
    gains the `box_state` filter; cluster cards gain `size` (items),
    `box_count` (boxes), `representatives` and `representative_box_ids`;
    `POST /regions/batch_box_state` returns one row per targeted box.
    The training modes `detector_blind_spots`, `low_conf_correct` and
    `false_positives` are per box; `disagreement` and `human_corrected`
    per item. The suspected-FP route scores and pages boxes.
  - The review `regions` tab gains the `has_rejected_box` option
    (`region_rejected_count >= 1`, whatever the item status); `verify_rejected`
    is relabelled "Items with only rejected boxes".
  - Export: the region stratum key is the first accepted (positive) or
    `false_positive` (hard negative) box's cluster.

- **W9 VLM model selection: a registry of VLM endpoints, a per-project `vlm`
  axis, a local model catalog, and one place every model choice is served.**
  See `docs/design/openprocessor_internal/any_domain_plan.md` W9.
  - **Endpoint registry** (deployment-wide, stored in `op_global_configs`,
    never per project): `GET/POST /curation/vlm/endpoints`,
    `GET /vlm/endpoints/schema`, `POST /vlm/endpoints/validate`,
    `GET/PUT/DELETE /vlm/endpoints/{name}`, `.../revisions[/{revision}]`,
    `POST .../{name}/clone`, `POST .../{name}/probe`. Every save is a new
    immutable revision (numbers are never reused); a probe (synthetic
    images only) records the served model root, context length, image
    cost, image cap and JSON-mode support, and belongs to the revision and
    body it tested. The `env` built-in (`OP_VLM_URL`/`OP_VLM_MODEL`) is listed
    first, read-only.
  - **Activation per project** (`/curation/projects/{project}/vlm/endpoints/
    active`, `.../{name}/activate`, `.../active/rollback`, `.../deactivate`),
    `PUT /settings` `defaults.vlm`, and a per-run `?vlm=`
    (+ `acknowledge_external`) on `/vlm/label_batch`, `/vlm/verify_regions`,
    `/vlm/verify_region_batch`, `/vlm/region_visible_batch`,
    `/vlm/label_cluster/{cluster_id}`, `/pipeline/auto_label` and
    `/pipeline/auto_label/start`. All of them go through ONE gate
    (`enforce_vlm_gate`); `tests/curation/test_vlm_selection_paths.py`
    walks each with an input that must be refused. `/start` pins the
    resolved `(name, revision)` into the job.
  - **Hot switch**: the detection worker follows a project's VLM at its
    quiesce points (queues drained) from one pinned registry store shared by
    every project; an activation, a re-probe or a rollback swaps the
    labeler, a new revision of the active endpoint changes nothing until it
    is activated.
  - **Safety**: URL policy (`vlm_url_policy`) refuses this stack's own
    services, link-local / metadata / unspecified addresses in any notation,
    for the literal host and every resolved address; keys are references
    only (`secret:<slug>` files under `./secrets/vlm`, written by
    `openprocessor vlm key set <slug>`), never stored, served or logged;
    no client to an endpoint follows a redirect; an endpoint outside this
    deployment needs an acknowledgement (`OP_VLM_EXTERNAL_POLICY=deny`
    refuses them outright) that is recorded per `name@revision`.
  - **Pairing** (`vlm_pairing_issues`): context-size estimate per labeler
    call, the server's own image cap, multi-box and text-reading
    verification, JSON mode; it runs on VLM activation, pack activation,
    profile activation, per-run selection, and a combined `PUT /settings`
    pairs with what the request will change (not what it replaces).
  - **Local model catalog** `examples/vlm/catalog.tsv`, read by the
    installer/CLI's bash and by `src/services/labeling/vlm_catalog.py`;
    `GET /curation/vlm/catalog`, `GET /vlm/local`,
    `POST /vlm/local/select` (records the DESIRED model; the API never
    restarts vLLM), `DELETE /vlm/local/select`; and the host CLI
    `openprocessor vlm status|use <id> [--force] [--yes]|apply|probe`
    (fit check, training-lock and pause handling, `.env` rewrite with
    restore on failure, wait for the new model, probe, unpause).
  - `GET /config/vocabulary` serves a `model_choices` table
    (`src/services/curation/model_choices.py`) and its `vlm` block comes
    from the registry; `GET /methods` gains a `vlm` axis with each
    endpoint's status, locality and acknowledgement flags;
    `GET /regions/vocabulary` offers every endpoint's resolved model as a
    verifier.
  - Items gain `vlm_endpoint` and `vlm_model` (which endpoint and resolved
    model answered), stamped per task at call time; `vlm_prompt_pack` is
    now on the item wire.
  - `clone_settings` gains the `vlm_activation` axis (an acknowledgement is
    never copied); global SSE event `vlm.changed`.
  - Compose: the `vlm` service is parameterised by `VLM_*` (defaults
    reproduce the previous command argument for argument);
    `yolo-api`, the detection worker and the auto-label worker mount
    `./secrets/vlm` read-only; `SECURITY.md` records the SSRF residual risk.
- **W10.11 reconcile.** Importing a different dataset version over images an
  earlier import labeled removes the earlier import's items the new version no
  longer has, unless a human or a holdout freeze touched them, a box the
  dataset still has (even one mapped to `skip`) matches them, or the frame has
  no label file. The whole document is kept in the new import's ledger row and
  undoing that import reinstates it. Region boxes written by an earlier import
  are not reconciled. Wire: `items_reconciled_removed` on the import report and
  `items_reinstated` on the undo report (`contracts/openapi/curation.json`).

- **P4 combine projects: `POST /projects/combine` builds a new project from
  1 to 8 existing ones.** `/projects/combine/preview` (writes nothing; returns
  errors, warnings, `suggested_mapping`, counts, duplicate and conflict
  numbers, bytes to link and a `preview_sha`), `/projects/combine` (start,
  `expected_preview_sha`, `202 {job_id, target}`), `/projects/combine/{job_id}`
  and `/cancel`, `/resume`; progress is also published as `combine.progress`.
  The sources are only read (bound read-only); the target is `building` while
  it fills, then `active` (`failed` on an error; deleting it is a complete
  undo). `src/services/projects/combine/` plus
  `dataset_import/project_source.py`, W10's project reader (a source project
  as a `ScanEntry` stream).
  - Class identity: each source class maps to a target class BY NAME with
    W10's `map` / `create` / `skip` / `region` rows and completeness rule
    (`unmapped_class`, `mapping_target_invalid`); the target owns its ids and
    nothing numbered in a source (class ids, class-id history, clusters)
    crosses. `tests/integration/test_class_identity_combine.py` extends the
    identity E2E through combine, export, remap, promote and predict.
  - Dedup by content: byte-identical images (imohash candidate, full sha256
    confirmed) are copied once from the first-listed source; boxes of the
    other copy merge by IoU and target class (human > import > VLM > model;
    ties keep the priority source), and a box with a different class keeps the
    priority label and is flagged `combine_conflict` (new
    `GET /review/*?combine_conflict=true` filter; the `all` tab includes them).
  - Provenance: `import_ids` = the job, `origin_project` / `origin_item_id` /
    `origin_image_id`, `label_source` preserved; upload files are hard-linked
    into the target. Frozen test splits are kept by union
    (`holdout: preserve_union`, with a freeze record) or recomputed (warns).
  - Jobs are file-backed under `OP_COMBINE_JOBS_DIR`, chunked
    (`OP_COMBINE_PAGE_SIZE`), reconciled to `interrupted` on startup and
    resumable from the persisted plan; a live combine marks its source and
    target projects busy.
  - `create_project` gains `origin` and `activate=False`, and a public
    `finish_building`.
- **W10 dataset import: `/datasets/imports` (preview, start, status, cancel,
  list, resume, undo), archive uploads and the OpenProcessor-export reader.**
  A chunked, persisted, resumable importer on the shared jobs volume
  (`dataset_import/{prepare,runner,chunk,store,undo,upload,op_export}.py`):
  - Class identity is the name in the project's registry; every dataset class
    needs a `map`/`create`/`skip`/`region` decision, pinned in `mapping.json`
    and consumed (not re-resolved) on resume. `import_key` (project, source
    hash, name-based mapping, write-affecting options) makes a repeated
    request idempotent (`reused`); one import per project at a time.
  - Labels are written through `class_label_update` / `ItemLabel.imported`; a
    human edit between plan and write still wins (the merger re-checks the
    lock inside the OCC write). A write-ahead ledger keeps `created` vs
    `updated` truthful across a mid-chunk crash; undo restores each class
    snapshot or region `edit_history`, deletes created items (and crops),
    deprecates created classes, and a second undo reports zeros.
  - Negatives, splits, `test` holdout freeze, `processing: propose` (the
    shared `detect_items` path), region class labels with `parents: detect`,
    and backpressure on the region worker (`OP_DATASET_IMPORT_MAX_PENDING`).
  - Uploads: only regular files and directories, member-count / bytes-written
    / compression-ratio caps, content-addressed extraction, 413 on the stream
    cap; every path is checked after symlink resolution.
  - A thin `scripts/curation/import_labeled_dataset.py` client replaces the
    old labeled mode. New env vars are documented in `env.template`.
- **W10 unified `POST /reprocess`** (scopes `detect|region|vlm|embed`)
  replaces the requeue route, `clear_detection` and the retry endpoints;
  larger detect/embed runs are file-backed jobs. `ActivationImpact` gains
  `suggested_reprocess`.
- **W10 export**: negative frames, split pinning and the frozen test-holdout
  record; items and regions carry `locked` / import provenance on the wire.
- **W10 dataset import (earlier slice): the lock rule, class-name mapping.**
  See `docs/design/openprocessor_internal/any_domain_plan.md` W10 for the spec.
  - `src/clients/occ_locks.py` (new): `is_locked_class` / `is_locked_box`
    / `is_locked_item` / `_is_locked_marker` — the lock rule. Replaces
    `is_human_owned_class` (superset semantics: also locks validated
    imported labels and `test_holdout` items). Re-ingest and
    `/vlm/label_batch` now respect it.
  - `src/services/curation/class_label.py` (renamed from
    `human_label.py`): `ItemLabel` (`.human()`/`.imported()`),
    `class_label_fields()`, `class_label_update()` — the single writer
    every human AND dataset-import class-label write goes through
    (`tests/test_class_label_single_writer.py` gates it).
  - New `src/services/curation/dataset_import/` package: `scan.py` /
    `yolo.py` / `coco.py` (format detection + reading), `mapping.py`
    (`suggest_mapping`/`resolve_mapping` — class mapping is always by
    NAME, never by index; exported for P4's combine-projects wave),
    `issues.py` (the served issue catalog).
  - `tests/integration/test_class_identity_e2e.py`: two YOLO fixtures
    with the same class names in different `data.yaml` index orders (one
    with an extra class) import → export (dense remap) → stub-train
    (`class_remap.json`) → promote (`labels.txt`) → predict, asserting
    `(class_id, class_name)` pairing at every hop.
  - `src/services/projects/busy.py`'s `_dataset_import_jobs()` (the P2
    busy-inventory hook) reports a project's live import.

### Changed

- **W9 (wire changes; see the Cropwright delta list).** `region_verifier`,
  `text_engine_version` and the class `detector`/`labeler` provenance now
  record the resolved model of the endpoint that ran (the probe's model
  root), not the process's `OP_VLM_MODEL`. `GET /models/status` VLM rows are
  one per registered endpoint with `kind: "vlm"` (was `external`), named by
  endpoint, with `active` and `active_in` (the bound project only; other
  projects' use is on `GET /vlm/endpoints`). The `vlm` compose service
  starts through a shell entrypoint so one file serves every catalog model.
  `POST /pipeline/auto_label` now also refuses a bad `?vlm=` when no VLM
  stage runs, as `/start` does. `GET /health` and `/curation/health` report
  the active endpoint.
- `DetectedItem` (`item_doc.py`) gains an optional `label: ItemLabel`
  field; `build_item_doc()` applies `class_label_fields(item.label)` on
  top of the detector-class defaults when set (`None` is a no-op for
  every existing caller).
- `confident_class_sources()` (`ingest_class_sources.py`) now includes
  `LABEL_IMPORT_CLASS_SOURCE` (`external_label`).
- Re-ingest keeps a locked item's whole class state (`class_source`,
  `class_validated`, `test_holdout`) -- fixes #31; a pruned `names` map with
  `nc == max + 1` is accepted.

### Removed

- **W5: the render-only behaviour of `POST /prompt_packs/test` and `POST
  /region_profiles/test`.** The old handlers rendered the draft's prompts, or
  its effective legs and validation report, and never touched a crop; the
  routes now run on stored crops (see Added), with new request and response
  models, and the old `PackTest*` models and the profile route's
  `RegionProfileValidateRequest` body are gone from them.
- **W8-cleanup Items 4-6 (breaking, no back-compat): every item-level
  per-box region scalar is gone** — from `RegionFields` (`bbox_norm`,
  `bbox_frame`, `bbox_correct`, `score`, `confidence`, `source`, `detector`,
  `detector_version`, `text*`, `candidate_*`, `embedding`, `cluster_id`,
  `cluster_subid`, `cluster_distance`, `*_legacy` bbox/score), from the
  items mapping, from `boxes_write_fields` (it no longer mirrors the
  representative box onto the item; the item-level `rejection_reason`
  mirror stays, only for an item with no accepted or false-positive box),
  and from the wire: `region_bbox_norm`, `region_bbox_frame`,
  `region_bbox_correct`, `region_score`, `region_confidence`,
  `region_detector`, `region_detector_version`, `region_source`,
  `region_text` / `region_text_raw` / `region_text_confidence` /
  `region_text_source` / `region_text_engine_version` / `region_text_vlm` /
  `region_text_ocr` / `region_text_disagreement` / `region_text_choice` /
  `region_text_vlm_invalid`, `region_candidate_*`, `region_cluster_id` /
  `region_cluster_subid` / `region_cluster_distance`,
  `region_bbox_in_parent`, `region_candidate_bbox_in_parent` and the
  item-level `region_thumbnail_url` (106 item keys now). Nothing in this
  repository reads them: the data is an element of `region_boxes[]`
  (`bbox_in_parent`, `thumbnail_url` per box). The `crop.region_verified`
  event carries `region_count` instead of `region_text`. The worker no longer
  mirrors a candidate onto the item, and its legacy detector fallback is
  gone.
- The legacy repair tools `region_provenance_restore` /
  `scripts/curation/restore_region_provenance.py`, `region_validation_repair`
  / `scripts/curation/repair_region_validation.py` and
  `cascade_detect.region_provenance` (fresh build, nothing to repair);
  `rederive_region_text.py` now re-derives per box.
- The VLM reply keys `region_bbox_correct` / `region_confidence` /
  `region_text` are unchanged: a fixed protocol of the prompt packs
  (`REPLY_*_KEY`).
- `tests/test_no_legacy_region_scalars.py` is now a full-repo guard over
  `src/` and `scripts/` (AST: attribute access on any `RegionFields` value
  including locals, parameters and inline `get_region_fields()`, plus
  wire-name literals), with a two-entry allowlist: the VLM reply keys in
  `region_overlay.py` and the served review-sort id `region_score`.
- **W8-cleanup Item 3 (breaking, no back-compat): the legacy single-box
  routes `PUT /crops/{id}/region` and `PUT /crops/batch_region` are
  deleted outright (no 410), with their whole write chain in
  `region_writes.py` (`region_box_write`, `region_box_doc`,
  `region_confirm_doc`, `same_box`, `candidate_promotion`,
  `human_status_fields`, the `candidate_*` helpers, `fp_cluster_fields`,
  `RegionWriteError`) and the dead pre-W8 worker write builders
  (`verify._region_write_doc` / `_region_reject_doc` /
  `candidate_reject_doc` / `_verify_with_vlm`, `no_verdict.
  cascade_no_verdict` / `no_verdict_reject_doc` and the process-wide
  cascade counter). Box edits go through `PUT /crops/{id}/regions` /
  `PUT /crops/batch_regions` / the per-box routes. `ItemRegionRequest` /
  `ItemBatchRegionRequest` are removed from the OpenAPI contract.
  The one-off same-box-confirm repair tool (`region_provenance_restore.py`
  - `scripts/curation/restore_region_provenance.py`) is deleted with the
  route whose bug it repaired: it only restored detector provenance on
  legacy scalar docs, and a same-box confirm on the box routes now keeps
  provenance (tested below); a fresh build has no such data to repair.
  Coverage migrated, each test proven red against a mutation: same-box
  confirm (provenance kept, stored coordinates kept, within float noise,
  in the parent frame), a moved box is human geometry, accepting a
  false-positive box, the rejected-box reversal (whole-set confirm and
  per-box accept, provenance kept, undoable), parent-frame projection,
  bbox validation, undo.
- **W9: the detection worker's `--vlm-url` flag and the process-wide
  `VlmLabeler` singleton** (`_get_vlm_labeler._insts`). The `env` built-in
  endpoint (`OP_VLM_URL`) is the one remaining environment path; every
  labeler is built by `vlm_factory`.
- **W10 (breaking, no back-compat): `POST /import_labels` and
  `/import_labels/batch`, deleted outright (no 410).** Importing an
  already-labeled dataset is `POST /datasets/imports`. `src/services/curation/
  label_import.py` (the parallel, non-OCC item writer these routes used)
  is deleted entirely, along with `IngestBatchItem.label_txt_path`,
  `IngestBatchRequest.label_source`/`detect_mismatches`, and the
  matching response fields (`labels_imported`, `mismatches`,
  `missed_labels`, `unmatched_detections`, `disagreements`). The
  `labels_confirmed` OpenSearch index/mapping stay (mappings are never
  dropped) as documented legacy — nothing writes it anymore.
- **W4 region-profile CRUD and vocabulary.** Full per-project region-profile
  lifecycle mirroring W3's pack CRUD:
  `src/services/config_store/{profiles,profile_validation}.py`,
  `src/routers/curation/{_region_profile_models,region_profiles,
  config_vocabulary}.py`, `src/services/curation/region_impact.py`.
  Routes: `GET/POST /region_profiles`, `/schema`, `/validate`,
  `/validate_segmenter_prompt`, `/test`, `/{name}`,
  `/{name}/revisions[/{revision}]`, `/{name}/clone` (`from_project`
  read-only, pinned by a test mirroring W3's), `PUT/DELETE /{name}`,
  `/active`, `/active/impact`, `/{name}/activate`, `/active/rollback`,
  `/deactivate`; `GET /config/vocabulary`.
  `src/services/training/promoted_models.py` (moved off
  `routers/curation/models.py` in the W3 pass) backs the new
  `detector_model_not_shared` / `detector_model_other_project` /
  `detector_model_classes_unmapped` sharing checks in
  `profile_validation.py`, using `model_classes.py`'s by-name matching.
  `region_impact.py` aggregates the items index by `region_profile` (+
  revision) plus validated/pending counts for the activation-impact
  response; per glue G2, `ActivationImpact` ships WITHOUT
  `suggested_reprocess` (W10 had not merged when this wave was built --
  whichever of W4/W10 merges second adds the field per the coordinator's
  merge-order call). `regions_requeue.py` / `region_requeue.py` /
  `reprocess.py` are untouched, per G2.
  `pipeline_params.py`'s `DETECTION_PROFILE_REJECTED` reworded off
  `OP_REGION_PROFILE` (E7) to name the config-store activation route.
  Every new route registered in the leak-sweep, with its own
  PREPARE-resets-to-revision-1 hook mirroring W3's.
- **W3 prompt-pack CRUD.** Full per-project prompt-pack lifecycle on top
  of W2's config store: `src/services/config_store/{packs,pack_validation}.py`,
  `src/services/config_store/activation_view.py` (shared active-config
  response builder for packs and, later, region profiles),
  `src/routers/curation/{_prompt_pack_models,prompt_packs}.py`. Routes:
  `GET/POST /prompt_packs`, `/schema`, `/validate`, `/test`, `/{name}`,
  `/{name}/revisions[/{revision}]`, `/{name}/clone` (with the one
  legitimate cross-project read in this wave, `from_project`, bound
  read-only and pinned by a test), `PUT/DELETE /{name}`, `/active`,
  `/{name}/activate`, `/active/rollback`. `REPLY_KEY_CONTRACT` and
  `FORMATTED_PLACEHOLDERS` added to `vlm_prompts.py`; the W8 list-shape
  multi-box pairing check (`pack_multi_region_keys_missing`) is a
  warning everywhere except activation pairing, where it is a
  never-bypassable error. `CLONEABLE_AXES` gained `prompt_packs`
  (every stored pack, current revision only) with a matching
  `_clone_prompt_packs` in `src/services/projects/clone.py`.
- **W4 prep: promoted-model discovery moved to a service module.**
  `src/services/training/promoted_models.py` (`discover_promoted_models`,
  `project_owns_model`) moved out of `src/routers/curation/models.py` so
  service code (region-profile validation) can use it without importing
  a router; `models.py` re-imports both under their old private names.
- **W8 multi-box regions (partial, foundational slice).** Laid the core
  storage primitives for the per-item region-box list
  (`src/services/curation/region_boxes.py`): `RegionBox`, `read_boxes`,
  `boxes_write_fields`, `next_box_id` (never reuses an id after a delete),
  `derive_status` (fixed accepted > false_positive > proposed > rejected >
  empty precedence), `box_query`/`has_any_box_query` nested-query helpers,
  and `BOX_STATES`. Added the new `RegionFields` attributes for the list
  and its item-level summary fields (`region_boxes`, `region_box_embeddings`,
  `region_count`, `region_rejected_count`, `region_max_score`,
  `region_set_complete`, `region_revision`, `region_box_seq`,
  `region_boxes_migrated_at`, `region_legacy_scalars`).
  Added the served per-box `box_states` vocabulary with a semantic `tone`
  field (W8.7 pin) to `GET /regions/statuses`. Added the served,
  operator-tunable write-size abuse guard `region_max_boxes_per_write`
  (env `OP_REGION_MAX_BOXES_PER_WRITE`, default 500), served on
  `region_profile.limits.max_boxes_per_write` (`/health` and
  `/regions/vocabulary`).
  The worker pipeline rewrite (candidate selection, numbered VLM
  overlay, verdict-to-storage) landed in the later "W8 pipeline wiring"
  entry below; removal of the old scalar routes/fields, embeddings, and
  clustering remain open (W8c) — see the handback report.
- **W8a multi-box region human edit routes.** New, additive routes
  alongside the existing single-scalar ones (legacy fields/routes NOT
  removed this pass -- the worker pipeline still writes them
  exclusively; see the handback report):
  - `PUT /crops/{crop_id}/regions` -- sets the full per-item box list,
    sibling-preserving (an element with only `box_id` leaves that box
    untouched); `box_id: null` mints a new box defaulting to `accepted`
    when `state` is omitted (W8 pin 2); `frame: "parent"` projects into
    the source frame server-side (W8 pin 1); optional `region_status`
    applies a whole-set status to the built list in the same write (W8
    pin 3; Enter confirms only `proposed` boxes, never boxes already
    settled); a stale `expected_region_revision` is 409
    `region_conflict` (current revision + box ids + item); over
    `region_profile.limits.max_boxes_per_write` is 422 `too_many_boxes`.
  - `PUT /crops/batch_regions` -- same new-boxes-only semantics across
    many crops (`box_id` must be `null`, else 422 `box_id_in_batch`).
  - `PATCH /crops/{crop_id}/regions/{box_id}` -- per-box `state`/`text`
    patch; every sibling box is left untouched (per-box states persist
    independently).
  - `POST /regions/batch_box_state` -- one state on many `{crop_id,
    box_id}` targets across items (region-gallery triage), never
    touching a target's sibling boxes (contrast `batch_status`, which
    flips every box of each item).
  - `src/services/curation/region_boxes.py` gained `apply_put_boxes`
    (the sibling-preserving merge) and `boxes_with_status` (the W8.7
    whole-set table: `detected` accepts every `proposed` box and 422s
    `no_boxes`/`no_accepted_box` when empty/still-empty-of-accepted;
    `false_positive` flips every box; `verify_rejected` rejects every
    box with `rejection_reason: human`; `no_region_visible` clears the
    list).
  - `serialize_item`/`ItemDoc` now carry `region_boxes` (list) plus the
    item-level summary fields `region_count`, `region_rejected_count`,
    `region_max_score`, `region_set_complete`, `region_revision`,
    additive alongside the existing per-box scalar wire keys.
  - New module `src/routers/curation/regions_boxes_edit.py` (kept
    separate from `regions_edit.py` to stay under the 700-LOC module
    ceiling); added to `tests/curation/test_cross_project_leak.py`'s
    route/body/prepare maps.
  - **Not done** (deferred to W8b/W8c, see the handback report):
    deleting the legacy scalar `RegionFields` attrs/mappings/routes,
    `test_no_legacy_region_scalars.py`, and updating
    `POST /crops/{id}/region/undo` to restore the box list (pin 4) --
    undo still only restores the legacy scalar snapshot today.
- **W8b multi-box region infrastructure (candidate selection, VLM
  overlay, verdict-to-box mapping) — standalone, NOT yet wired into the
  worker's streaming pipeline.** `src/services/detection/
  region_candidates.py` (new): `select_region_candidates()` — floor /
  deterministic tie-break / greedy class-agnostic NMS / cap over a list
  of `RegionCandidate`, the one function every candidate leg (detector,
  segmenter, text-hint re-pass) and `POST /region_profiles/test` will
  use once wired. `src/services/labeling/region_overlay.py` (new):
  `draw_region_overlay` (numbered red-rectangle tags, 1-based, one code
  path for N=1..N), `overlay_description`, `render_region_block`,
  `VlmBoxVerdict`, `box_verdicts`. **D-B (owner decision, 2026-09-26):**
  the pre-W8 flat VLM reply shape is dropped — list shape only (N=1 is a
  list of one); a reply lacking the list key raises
  `MultiRegionKeysMissingError` (`code=pack_multi_region_keys_missing`),
  not a flat-shape fallback. `scripts/curation/worker/verify.py` gains
  `TaskBoxInput` and `verdicts_to_boxes` — maps a combined reply's
  per-box verdicts onto a `list[RegionBox]` (every entry carries its own
  `box_id`, Cropwright C3/Q15), applying the sanity gate per box and the
  no-verdict retry/force-resolve split from the single-box cascade.
  **Superseded by the W8 pipeline-wiring pass below** — these primitives
  are now the live worker's only code path; this bullet is kept for the
  historical record of what W8b added standalone.
  `src/config/region_rejection.py` gains `REJECT_REASON_HUMAN`
  (a human reviewer's per-box rejection is now a labelled catalog
  entry); `src/config/region_state.py` gains `BOX_STATE_ROUTES`, served
  as `box_state_routes` on `GET /regions/statuses`.
- **W8 pipeline wiring: the multi-box primitives now drive the live
  detection worker end to end.** `scripts/curation/worker/runner.py`'s
  streaming stages (`stage_a_consumer`, `stage_a_sam_consumer`,
  `stage_b_combined`) now select N candidates per item
  (`select_region_candidates`, new `DetectionProfile` fields
  `region_nms_iou`/`max_regions_per_item`, the latter renamed from
  `region_max_candidates` and defaulted to 1 by the correctness pass
  below -- multi-box is opt-in per profile, never silently on), render
  one numbered VLM
  overlay per crop (`render_region_block`) instead of a single-box
  prompt, and map the reply's per-box verdicts onto `RegionBox` entries
  (`verdicts_to_boxes`) written via `boxes_write_fields` — every write
  path (`stage_b_combined`, the segmenter high-confidence skip,
  `accept_without_vlm`) now produces `region_boxes`/`region_count`/
  `region_revision`/`region_box_seq`, not the legacy scalar fields.
  `RegionDetector` gained `detect_multi`/`detect_batch_multi` (decode
  every anchor above the confidence floor, not just top-1, capped to
  300 before NMS); `SegmenterClient` gained `segment_multi` (the
  segmenter's HTTP response already returned every candidate; `segment`
  only ever kept the top one). `VlmLabeler.label_combined`/
  `label_combined_batch` take `region_bboxes_norm: list[...]` (was a
  single `region_bbox_norm`) and `VlmCombinedReply.region_boxes:
  list[VlmBoxVerdict]` (was flat `region_bbox_correct`/`region_text`/
  `region_confidence`); `vlm_prompts.py`'s built-in packs
  (`GENERIC_ITEM_PACK`, `GENERIC_REGION_PACK`) and the
  `examples/prompt_packs/vehicle_wheel.json` example were rewritten to
  ask for the nested `region_boxes` shape the parser now requires (a
  real gap from the W8b pass: the prompts still asked for the old flat
  shape while the parser demanded the new one).
  Deleted `scripts/curation/worker/combined.py` and
  `cascade.py::_process_crop` (dead: the streaming pipeline never had a
  legacy two-call cascade fallback; every candidate always went through
  one combined VLM call). Their test coverage was ported onto the real
  pipeline (`tests/curation/test_region_cascade_integrity.py`'s
  `_drive_worker` harness) rather than deleted outright, including a
  full re-port of `tests/curation/test_region_worker.py`'s per-routing-
  row cascade tests; a few rows describing pre-W8 intra-pass fallback
  behaviour (detector/verify reject -> immediately try the secondary
  segmenter in the same pass) were replaced with tests asserting the
  new, correct invariant instead: a combined-verify reject is terminal
  (`verify_rejected`) for that pass, not a same-pass fallback trigger.
  **Not done this pass** (see the handback report): deleting the legacy
  scalar `RegionFields` routes/fields (W8c), per-box embeddings/
  clustering/FP matching, undo-snapshot simplification to box-list-only,
  review-queue/stats/export per-box row shapes, and segmenter service
  `min_score`/candidate-cap config.
  **Correctness note (2026-09-27):** an independent review of this exact
  wiring found a blocker (a `pending_verification` item's stored
  candidate/sibling boxes were read from the wrong source and then
  discarded on write) and 8 majors (stale-revision/box-id reuse under
  concurrent writes, item-level verify/auto-confirm fields silently
  dropped, the region embedding could source a rejected box, multi-box
  silently on by default, a VLM text-echo filter and a text-free-profile
  leak fix each ported incompletely, two more packs still on the flat
  reply shape, and weak N>1 test coverage that let 5 of 6 targeted
  mutations survive the suite). All fixed in the pass documented under
  `### Fixed` below — this bullet's "every write path... now produces"
  claim above was accurate for the happy path only.
- **W8: explicit OpenSearch mapping for `region_boxes` /
  `region_box_embeddings`.** `_items_body()` now maps the W8 nested list
  and its sibling per-box-embedding field explicitly (fixed element-key
  properties, not dynamic-inferred), plus the item-level summary fields.
  No separate `ensure_items_*` step (stacks are re-created).
- **W8: `RegionBoxWire` gains `bbox_in_parent` and `thumbnail_url` per
  box** on the item wire (`region_boxes_to_wire`), so a client can render
  and link a box without a second geometry projection or an extra
  `crop_id` round-trip.
- **W2b: per-project configurable keymap.** `src/config/keymap_actions.json`
  (+ a pydantic model) is the action registry: contexts, groups, defaults,
  `modifiable`, and the wire grammar (combo syntax, locked keys, browser-
  reserved combos, `max_combos_per_action: 3`). Every project stores its
  own override map in its `configs` index; a project with no stored doc
  serves the built-in defaults (`is_default: true`). Routes (all
  project-scoped, no global alias): `GET/PUT {prefix}/keymap`,
  `POST {prefix}/keymap/validate` (dry-run, always 200), `POST
  {prefix}/keymap/reset` (all-or-listed actions). Every write is OCC'd
  (`expected_revision`/`If-Match`). The validator enforces the CW-K §3.1
  codes (unknown action, locked action/key, grammar, too-many-combos,
  browser-reserved, context collision, overlay-must-have-a-key) as 422
  `validation_failed`; a clash with a class hotkey is a separate 409
  `class_hotkey_conflict` with an explicit `unbind_conflicting_class_hotkeys`
  opt-in that clears the conflicting classes' hotkeys in the same write and
  echoes `unbound_class_hotkeys`. `reserved_hotkeys` is now derived from the
  active keymap (`RESERVED_HOTKEY_LETTERS` deleted); `PUT /classes/{id}`
  reports `hotkey_reserved` (422, with the blocking `actions[]`) and
  `hotkey_taken` (409) as typed `ConfigErrorDetail`. `config.changed` gained
  the `keymap` axis (event-only). `CLONEABLE_AXES` gained `keymap`
  (`clone_settings` copies the source's overrides, validated against the
  target's class registry -- a clash is dropped from the copy, never a
  silent unbind). W8's per-box actions
  (`review.region.accept_box`/`reject_box` on `y`/`r`, `box_edit.next_box`
  on `tab`, `box_edit.delete_box`) ship now, served `available: false` on
  a project with no region profile. Exported to
  `contracts/json/keymap_actions.json` via `generate_contracts.py`.
- **`op_global_configs`: the global (non-project-scoped) config store
  (W2 review M3, 2026-09-27).** `src/services/config_store/store.py`
  gains a sibling to the per-project `ConfigStore`: `global_configs_index()`
  (env `OP_GLOBAL_CONFIGS_INDEX`, default `op_global_configs` --
  mirrors `src.services.projects.registry.projects_index()` for
  `op_projects`), `GLOBAL_CONFIGS_INDEX_BODY` + `ensure_global_configs_index()`
  (idempotent create-with-mapping, wired into
  `startup_bootstrap_config_store_safe()` alongside the existing
  per-project index bootstrap), and `get_global_config_store()` -- a
  process singleton cached in its own dict (`_GLOBAL_STORE`, never
  conflated with the per-project `_STORES` cache), reusing
  `src.services.config_store.index`'s existing doc-id/OCC/revision
  primitives unchanged (they were already index-parameterized, not
  project-specific). It never consults
  `src.config.project_context.current_project` -- no project binding is
  required, and calling it while a project happens to be bound has no
  effect on which store it comes back as. This is the foundation W9's
  VLM endpoint registry (a `local_vlm:desired`-style global axis) builds
  on; no CRUD routes exist yet. The project guard needed no code change:
  `op_global_configs` is an unowned index by construction (not
  `op_projects`, not `op_prj_*`-prefixed), so it already passes the
  existing unowned-index rule -- readable/writable unbound, refused for
  a request already bound to a project -- the same shape
  `visual_search_*` already uses and the shape W9's global-router routes
  will run under.
  Tests: `tests/curation/test_global_config_store.py` (new) -- a global
  write is invisible through any project's own `ConfigStore` and vice
  versa (sharing one fake OpenSearch client), the global store requires
  no `bind_project`, it is a singleton regardless of bound state, and
  it's never the same object/index as a project store;
  `tests/projects/test_opensearch_guard.py::test_global_configs_index_is_a_legitimate_unowned_index`
  (new) covers the guard recognition explicitly, alongside the existing
  `op_projects` case. `tests/curation/_fake_config_opensearch.py`'s
  `_FakeIndices` gained `exists`/`create` for the new index-bootstrap
  test.

### Changed

- **W8 (breaking): `region_text` removed from `PATCH
  /crops/{id}/region_meta`.** D decision (owner, 2026-09-26): it was
  always a per-box value riding on an item-level route.
  `ItemRegionMetaRequest` no longer has the field at all
  (`extra='forbid'` 422s a stale client that still sends it, whether or
  not the profile reads text) — per-box text now goes through `PUT
  /crops/{crop_id}/regions` / `PATCH /crops/{crop_id}/regions/{box_id}`
  (W8a), which gained the same text-free-profile guard (422
  `region_text_disabled`) and human-provenance stamp
  (`text_source='human'`, `text_confidence=1.0`,
  `text_choice='human'`) per box that `region_meta` used to apply at the
  item level. No back-compat window.
- **W8 pin 4: `POST /crops/{id}/region/undo` restores the box-list
  snapshot, not just the legacy scalar.** `edit_history.py`'s snapshot
  set gained the per-item box-list fields alongside the pre-W8 per-box
  scalars (additive, not a replacement — the worker still writes only
  the legacy scalars this pass).

### Fixed

- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 7 (independent
  Opus review, 2026-09-28): 1 blocker + 1 major (new, both introduced by
  round 6's `pipeline.py` 3-way split) + 1 minor test-quality gap + 1
  major (pre-existing, mirror of R6-2).** Fixes every finding of the
  round-7 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R7-1, the worker's IVF auto-retrain self-trigger crashed
    on every run):** `scripts/curation/auto_label_worker.py`'s
    `_IVF_PIPELINE_PATH` still pointed at `pipeline:pipeline_auto_label`
    — round 6's split made that name the thin PUBLIC route wrapper,
    which has no `progress` parameter, while the worker always calls
    `pipeline_fn(opensearch=, progress=, **args)`. Every IVF centroid
    auto-retrain the idle worker fired ended `status: failed`, so
    centroids never refreshed and the worker re-fired (and re-failed) on
    every idle check. Fixed: point the constant at the internal
    `pipeline:_run_auto_label` instead. Regression:
    `tests/curation/test_r7_fixes.py` binds every pipeline path the
    worker can resolve (the IVF constant and `_run_auto_label`'s own
    `_pipeline_import_path`) against the worker's real call shape.
  - **Major (R7-2, with `prompt_pack` omitted and a legacy settings-doc
    default, the job ran a different pack than it echoed):** R6-1b's
    `(None, None)` re-resolution (dodging the store-active-pack TOCTOU)
    fired for EVERY omitted-pack case, including a legacy
    `settings.defaults.prompt_pack` override or a plain env/file
    default — neither of which has any staleness to dodge. The job's
    `summary`/echoed `prompt_pack` kept reporting the settings-doc name
    while the VLM labeler silently ran `active_prompt_pack()` (the
    env/file default) instead. Per-item `vlm_prompt_pack` stamps stayed
    correct (they read `labeler._pack` directly); only the job-level
    summary and operator expectation were wrong. Fixed: new
    `omitted_pack_is_store_active()` (`pipeline_params.py`) scopes the
    omitted signal to "the echoed name really is the config store's own
    active pack" — both `/start` and the direct-call branch in
    `_run_auto_label` now gate `prompt_pack_omitted` through it before
    passing it to `labeler_resolution_args`. Regression:
    `tests/curation/test_r7_fixes.py` (legacy-settings-doc-default case
    at both call sites, plus the store-active TOCTOU case still holds).
  - **Minor (R7-3, the production line applying R6-1b's `labeler_
    resolution_args` inside the job had no test driving the real
    execution path):** the landed R6-1b tests checked that `/start` sets
    the flag and that the helper maps it in isolation, but nothing drove
    the actual VLM stage through it — a re-implementation of the
    selection logic in `test_r6_worker_process_cold_store` stayed green
    even with the production call site reverted. Regression:
    `tests/curation/test_r7_fixes.py` runs `/start`'s real trigger args
    through `_run_auto_label(..., run_vlm=True)` for both the
    active-pack-switch and direct-call shapes, spying on the actual
    labeler instance obtained, plus a unit-level spy confirming the
    direct-call branch invokes `omitted_pack_is_store_active` at all.
  - **Major (R7-4, pre-existing, mirror of R6-2: clone copies the
    profile but not an env/file pack, and the target's fallback pack was
    never gated):** R6-2 fixed clone skipping PROFILE validation when
    the source has no real stored profile. This round's reviewer found
    the mirror: when the PROFILE axis is cloned but the source's PACK is
    an env/file default (`revision=None`, never written to the store —
    `_clone_activations` skips it), the gate's `pending_sibling` for the
    cloned profile was still the SOURCE's pack body, not the TARGET's
    actual post-clone fallback pack — so a valid source pairing (e.g. a
    full multi-box pack + a 3-region profile) could pass the gate while
    the target actually goes live with ITS OWN stripped pack under that
    same cloned 3-region profile, a pairing nobody checked. Fixed:
    `clone_activation_gate.py` gained `pack_will_be_cloned`, mirroring
    `profile_will_be_cloned`'s exact condition; when the pack won't be
    cloned, the profile-cloned branch validates against
    `resolve_prompt_pack()` bound to the target instead of the source
    body. Also closes Item 4's over-rejection Nit: the pack-only branch
    now returns early when the pack itself won't be cloned either (was
    previously always validating a pack body that would never land).
    Regression: `tests/projects/test_r7_clone_pack_mirror.py`.
  - Nits: `pipeline_public.py`'s OpenAPI `description` restored to
    describe the public contract (it had regressed to describing
    internals after the round-6 split); the internal notes moved to a
    comment. CHANGELOG's round-5 R5-2 entry corrected (it said the fix
    keyed off `prompt_pack is None`; the landed fix actually used the
    dedicated `prompt_pack_resolved` signal). Round-5's m-c/m-d gaps,
    previously undocumented, now noted under the round-5 entry below.
  - Landed as permanent tests: `tests/curation/test_r7_fixes.py`,
    `tests/projects/test_r7_clone_pack_mirror.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 6 (independent
  Opus review, 2026-09-28): 1 blocker (two halves) + 1 major + 4
  test-quality fixes.** Fixes every finding of the round-6 section
  appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R6-1, both halves required together):** `/start` jobs run
    in the `auto_label_worker` container, a SEPARATE process from the
    API that received `/start` — round 4/5's fixes were validated only
    in-process, where the config-store snapshot is naturally warm/shared,
    which masked this entirely.
    - **(a) Cold store in the worker:** nothing on the job path ever
      refreshed that process's config-store snapshot, so a pinned
      `(name, revision)` resolved at `/start` time 404'd
      (`ValueError: unknown prompt pack`) the moment `_run_auto_label`
      (the renamed internal implementation, split from the public route
      below) called `_get_vlm_labeler` — for every VLM auto-label run on
      a stored pack, including an explicit `@rev` pin (broken since
      round 4's fix, not just this round). Fixed with a
      `get_config_store().ensure_fresh(opensearch)` at the top of
      `_run_auto_label`, scoped to `prompt_pack_resolved=True` (a
      `/start`-originated job trigger) — the synchronous public route
      runs entirely in-process and doesn't need it; adding it
      unconditionally there was proven, by a genuine
      `test_cross_project_leak.py` regression, to add a real (if
      TTL-gated) extra OpenSearch call with no correctness benefit.
    - **(b) The omitted-pack case still served an un-activated draft
      once the store is warm:** the job's `(active_name, None)`
      placeholder for an omitted `prompt_pack` only redirects to the
      pinned body while `active_name` is STILL the active pack —
      reactivating a different pack between `/start` and the VLM stage
      actually running (a window spanning the whole pre-VLM pipeline,
      not a tight race) makes it silently serve the old name's
      un-activated CURRENT doc (round-1 B1, reachable again once (a) is
      fixed). Fixed with a new `prompt_pack_omitted` signal, computed
      from the raw query param before resolution and threaded through
      the job trigger separately from the echoed `(prompt_pack,
      prompt_pack_revision)` (kept for `summary`/job-status display);
      `labeler_resolution_args()` (`pipeline_params.py`, directly
      unit-tested) resolves the VLM labeler against `(None, None)` —
      always "whatever is active right now" — whenever this is set,
      instead of the echoed name.
    - Regression: `test_r6_worker_process_cold_store` (both the omitted
      and explicit-`@rev`-pin shapes, cold-store simulated via
      `reset_config_stores()` between `/start` and the job) and
      `test_r6_omitted_job_after_active_switch_serves_draft`
      (in-process, an activation change during the run).
    - `pipeline.py`'s `POST /pipeline/auto_label` and
      `POST /pipeline/auto_label/start` routes split into
      `pipeline_public.py` / `pipeline_start.py` (700-LOC ratchet,
      needed once this fix's code landed) — `pipeline.py` keeps only the
      internal `_run_auto_label` implementation, re-exporting
      `pipeline_auto_label` for existing direct-call test sites.
  - **Major (R6-2, the clone pack axis was ungated in the target's own
    context):** R5-3's gate skipped ALL cross-axis validation whenever
    the source's `detection_profile` activation wasn't itself going to
    be cloned (`off`, or an env/registry profile with no stored
    revision) — `_clone_activations`'s own skip condition requires a
    NON-`None` activation revision (env/registry ids never carry one);
    the gate's condition didn't check that, so it also (wrongly) treated
    "a body merely resolved for validation" as "will be cloned." In both
    trigger cases, the target falls back to its OWN existing/default
    profile, and nothing validated the cloned PACK against that. Fixed:
    `check_activation_pair_in_target_context` now matches
    `_clone_activations`'s exact "will this axis be copied" condition,
    and when the profile axis won't be copied, runs the pack's
    cross-axis-only checks (`check_multi_region_keys`, `_check_text_mode`
    — deliberately NOT the full `for_activation` gate, which would also
    re-run intrinsic completeness checks against pre-existing source
    packs never validated end-to-end, the same scoping reasoning R5-3
    itself used) against the target's real post-clone profile
    (`_resolve_profile(None)`, bound to the target project context this
    function already runs in). Regression: `test_r6_clone_pack_only_gap`
    (both trigger variants).
  - **Test-quality fixes** (all previously vacuous — mutation-proven to
    stay green when the fix they claimed to guard was reverted):
    1. The walk-all-writers test's combined-PUT entry now asserts 422
       specifically and that the bad pairing never went live, instead of
       accepting either 409 or 422 for ANY reason.
    2. The landed R5-3 clone test now patches Triton READY (matching
       `test_r6_clone_cause.py`'s pattern) and asserts the exact error
       code set, so it can no longer pass because Triton was simply
       unreachable rather than because the ownership check fired.
    3. Landed guards for 3 previously-untested fixes: the pack-side
       `pending_sibling` override (`{pack, off}` over-rejection,
       `test_r6_combined_stripped_with_profile_off_is_accepted`), m-a's
       rollback `ensure_fresh`
       (`test_r6_rollback_refreshes_snapshot_before_gating`), and the
       `GET /active` source-label fix for a deleted-but-still-activated
       pack (`test_r6_active_label_stored_for_deleted_but_still_
       activated_pack`).
    4. `prompt_pack_resolved`/`prompt_pack_revision` are no longer
       reachable from an HTTP request at all (previously hidden
       `Query(include_in_schema=False)` params directly on the combined
       route, settable via `?prompt_pack_resolved=true` to skip the
       unknown-pack 422) — real Python-only params on `_run_auto_label`
       now, set only by `/start`'s resolved pin and the worker's direct
       call; the public `pipeline_auto_label` route always forces them
       off.
  - Landed as permanent tests: `tests/curation/test_r6_probes.py`,
    `tests/projects/test_r6_clone_cause.py`; `tests/curation/
    test_r5_probes.py` and `tests/projects/test_r5_clone_probes.py`
    updated in place for items 1 and 2 above.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 5 (independent
  Opus review, 2026-09-28): 2 blockers + 1 major + 1 structural test +
  3 minors.** Fixes every finding of the round-5 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R5-1, introduced by round 4's own m1 fix — combined
    pack+profile `PUT /settings` checked each axis against the OTHER's
    OLD stored value, not its PENDING one):** `run_activation_gate` gained
    an optional `pending_sibling` override; `PUT /settings` now resolves
    BOTH axes' target bodies first (`_resolve_config_store_axis`, the
    gate-free half of the old `_prepare_config_store_axis`), then gates
    each axis using the OTHER axis's PENDING target from the SAME
    request (`_pending_sibling_for_gate`) when both are set in one call.
    Before this fix, a single `PUT /settings` could pair a multi-box-
    stripped pack with a multi-region profile even though `/activate`
    (with `force`) still correctly 422s that exact pairing standalone.
    Regression: `test_r5_two_axis_put_cannot_pair_stripped_pack_with_
    multi_profile` (both key orders).
  - **Blocker (R5-2, round-4's own R4-3 fix missed the no-pack-specified
    default path — the common/Cropwright case):** `pipeline_auto_label`
    now re-resolves on the dedicated `prompt_pack_resolved` signal (`/start`
    sets it `True` unconditionally, for every shape of its request), not
    `prompt_pack_revision is None`. `/start`'s truly-omitted-pack path resolves to `(active_
    name, None)` at request time — `revision=None` there means "follow
    the active pack's PINNED body dynamically" (`get_prompt_pack`'s
    active-name redirect, B1 round-2), not "unresolved." Keying the job's
    re-resolution off the revision re-entered the N7 "bare name -> latest
    saved revision" branch on that already-resolved name, silently
    running an un-activated draft — the original round-1 B1 bug, reachable
    again via the default path since the job no longer crashes.
    Regression: `test_r5_start_job_runs_what_the_request_resolved[-1]`
    (the omitted-query case; the two explicit-pack cases were already
    covered by R4-3's own tests).
  - **Major (R5-3, project clone never routed through the gate at all):**
    `run_activation_gate` gained an optional `body` override (skips the
    name-based `build_record` lookup, validates a caller-supplied body
    instead) so a caller can validate one project's body bound to a
    DIFFERENT project's context. `_validate_clone` now re-resolves the
    source's active `detection_profile` body and runs the gate bound to
    the TARGET (its own class registry, Triton state, `project_slug`)
    before any write, using the source's active pack as
    `pending_sibling` when the pack axis is cloned alongside it. Scoped
    to `detection_profile` (the axis with today's actual target-specific
    condition, `detector_model_not_shared`) rather than also re-running
    full `prompt_pack` `for_activation` validation, which would reject
    pre-existing source packs on unrelated completeness checks with no
    reported gap behind it. Regression:
    `test_r5_clone_activates_source_private_detector_in_target`.
  - **Structural test (asked for in round 4, still missing per round 5):**
    `test_r5_walk_every_activation_writer_rejects_gate_failing_pair`
    enumerates every real activation-writing call site — direct activate
    ×2, settings-bridge ×2 axes + the combined-request case, rollback ×2,
    and clone — against the SAME gate-failing pack+profile pair, so a
    future caller that skips the gate on any of these paths turns it red.
    Confirms `detection_profile` rollback rejects the pair too (round 5
    found it worked but had no landed test — see the m4 correction
    below).
  - **Minor (m-b, rollback to a deleted pack/profile resurrected it as
    active, and `GET /active` mislabeled its `source` as `'env'`):** the
    gate validates the immutable `<kind>:<name>@<rev>` revision-copy doc,
    which survives a `DELETE` of the CURRENT doc, so a target deleted
    while it was `previous` used to come back active. `rollback_axis` now
    refuses (`LookupError('previous_deleted')` -> 409 `previous_deleted`,
    new `ConfigErrorDetail` code) when the target's revision was
    genuinely stored (M6: env/file ids never carry a revision) but is no
    longer in the store's current names. `activation_view.py`'s `source`
    field fix (a non-`None` revision alone now implies `'stored'`) is
    kept as defense in depth for any activation state the rejection
    doesn't cover. Regression: `test_r5_rollback_to_deleted_pack`.
  - **Minor (m-a, rollback never refreshed its snapshot before gating):**
    `rollback_axis` now calls `store.ensure_fresh(client)` before reading
    the cross-axis gate inputs or the deleted-target check above.
  - **Known limitation (m-c, residual): a two-axis `PUT /settings` can
    still half-write if the SECOND axis's *apply* hits an
    `ActiveConflictError` after the first axis's already committed.**
    The gate (R5-1) now runs both axes' checks against each other's
    pending target before either write, so a genuinely invalid pairing
    is rejected up front — this is only the narrower window where the
    second axis's OWN OCC check fails after that. Documented, not fixed:
    apply both axes under one shared OCC token to close it fully.
  - **Known limitation (m-d, inherent): concurrent single-axis
    activations on different axes can each pass against the other's old
    (not pending) state.** OCC here is per axis, so a `prompt_pack`
    activation racing a `detection_profile` activation (each via its own
    direct `/activate` route, not the combined `PUT /settings` R5-1
    covers) can land a pairing neither request's own gate check saw
    together. This needs a genuine race to trigger, so it's rated minor.
    Documented, not fixed: either axis's write condition would need to
    include the other axis's activation `etag`.
  - **Minor (CHANGELOG over-claims from round 4):** corrected — see the
    round-4 entry above, now flagging that clone was not routed through
    the gate and that only `prompt_pack` rollback had a landed test.
  - Landed as permanent tests: `tests/curation/test_r5_probes.py`,
    `tests/projects/test_r5_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 4 (independent
  Opus review, 2026-09-28): 1 blocker + 2 majors + 5 minors.** Fixes every
  finding of the round-4 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R4-1, rollback bypassed the activation gate — the 4th
    round of "fixed the probed caller, missed a sibling"):** consolidated
    the `for_activation` gate into ONE shared function,
    `run_activation_gate` (new `src/services/config_store/
    activation_gate.py`), and routed every DIRECT activation writer
    through it: `POST /prompt_packs/{name}/activate`, `POST
    /region_profiles/{name}/activate`, `PUT /settings` (the round-3 N1
    fix, now delegating to the shared function instead of its own copy),
    and — the previously ungated path — `POST /prompt_packs/active/
    rollback` / `POST /region_profiles/active/rollback` (wired into the
    shared `rollback_axis` in `activation_apply.py`, so both axes'
    rollback get it in one place). Rollback runs the gate with no
    `force`, mirroring the settings bridge. A rollback target naming a
    revision that is no longer the STORED CURRENT one (e.g. superseded by
    a later, never-activated PUT) is still resolvable: the gate accepts
    an optional OpenSearch client and falls back to the immutable
    `<kind>:<name>@<rev>` revision-copy doc when the in-memory snapshot
    only has the current revision. One test,
    `test_r4_rollback_bypasses_multibox_gate`, plus the settings-bridge
    N1 probes, now walk activate/settings/rollback with a gate-failing
    revision — **round-5 review found this was still incomplete: project
    clone (a separate activation writer, `_clone_activations` ->
    `index.activate`) was never routed through the gate, and only the
    `prompt_pack` axis of rollback had a landed test, not
    `detection_profile`. Both closed in the round-5 fix pass below.**
  - **Major (R4-2, `expected_active` shape bug, same class as round-3's
    N3a but in `settings.py`):** `_activate_config_store_axis` (now split
    into `_prepare_config_store_axis`/`_apply_config_store_axis`, see
    m1 below) folded an explicit deactivation (`'off'`) into Python
    `None` when building `expected_active` — but `index.activate`'s OCC
    only treats `None` as "no doc has ever been written"; an explicit
    deactivation stores a real `{'name': None, 'revision': None}` doc.
    Every `PUT /settings` after one deactivation 409'd `active_conflict`
    on both axes. Fixed to map `'off'` to the real doc shape.
  - **Major (R4-3, predates this branch; `/pipeline/auto_label/start`
    jobs crashed, and the pin was discarded):** `pipeline_auto_label`
    (`routers/curation/pipeline.py`) now accepts a hidden
    `prompt_pack_revision` param — `/start`'s background job trigger was
    already putting it in the job args, and the function had no such
    parameter, so every `/start` job raised `TypeError`. When the caller
    supplies it (i.e. `/start` already resolved-and-pinned), the function
    uses it as-is instead of re-running `resolve_run_prompt_pack` on the
    bare name, which (after N7) would silently re-pin to the LATEST
    saved revision instead of the one the request actually pinned.
  - **Minor (m1, two-axis `PUT /settings` half-applies):** resolving +
    gating both config-store axes now happens BEFORE either is activated
    (`_prepare_config_store_axis` / `_apply_config_store_axis` split), so
    a second axis's 422 can no longer leave the first axis's activation
    committed.
  - **Minor (m2, N3 name-collision check read a stale/cached target
    store):** the activations-axis "target already has a stored config
    under this name" check in `clone.py` now reads the specific doc
    straight from the client instead of the 1s-TTL `ConfigStore`
    snapshot, closing (most of) the narrow cross-worker race window.
  - **Minor (m3, the landed N4 test was vacuous):**
    `test_r3_rollback_transient_error_status` now asserts on the STORED
    `activation:*` doc (`get_activation`) instead of `GET /active`'s
    in-process snapshot, which was stale in both the pre-fix and
    post-fix worlds and so passed either way.
  - **Minor (m4, missing test coverage):** landed
    `test_r4_n1_profile_settings_gate` (profile axis of the settings-
    bridge gate), `test_r4_n5_profile_pinned_copy_missing` (profile side
    of the pinned-copy fail-open fix), and
    `test_r4_settings_reactivate_after_off` (on→off→on through
    `PUT /settings`, both axes).
  - **Minor (m5, test hygiene):** fixed stale "Round-3" docstrings on the
    now-permanent round-3 probe files; gave
    `test_r3_r1_far_past_revision` real assertions (both a
    revision-that-once-existed-but-is-no-longer-current/active AND a
    never-saved revision now assert the specific 422 wording, instead of
    only printing the outcome); tightened
    `test_r3_existing_target_previously_deactivated` to require success
    (not "success or a clean 409"); made `_apply_clone`'s
    `target_activations` parameter required (no more silent
    "assume the target is empty" default a future caller could
    reintroduce N3a through).
  - Landed as permanent tests: `tests/curation/test_r4_probes.py`,
    `tests/projects/test_r4_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 3 (independent
  Opus review, 2026-09-28): 1 blocker + 2 majors + 4 minors + 1 nit.**
  Fixes every finding of the round-3 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (`PUT /curation/settings` bypassed activation validation):**
    `_activate_config_store_axis` (`routers/curation/settings.py`) now
    runs the same `for_activation` `validate_pack`/`validate_profile`
    gate `POST /{name}/activate` runs, before activating a
    `defaults.prompt_pack`/`defaults.detection_profile` value — a
    multi-box-stripped revision that `/activate` correctly 422s (even
    with `force`) can no longer go live through the Cropwright
    default-pack dropdown's settings route instead. No `force` support on
    this bridge — any blocking error always 422s.
  - **Major (wrong provenance stamp on a per-run draft pin):**
    `get_prompt_pack(name, revision=N)` now tags the resolved
    `PromptPack` instance with the exact revision it served;
    `prompt_pack_stamp` prefers that tag over re-deriving from the
    store's *active* ref, so a per-run `name@<draft rev>` pin (never
    activated) stamps VLM writes with the draft's own revision, not
    whatever happens to be currently active. Also fixes the same-shaped
    bug for a per-run bare `name` (no `@rev`), which now correctly
    resolves to the *latest* saved revision per any_domain_plan.md §3.7
    instead of the active one (`resolve_run_prompt_pack` pins the current
    stored revision explicitly for that case) — the "default/omitted"
    path (no `prompt_pack` param at all) is unchanged and still serves
    the active pinned body.
  - **Major (`clone_settings_into` half-writes before a 409):**
    `_validate_clone`'s `activations` axis check now (a) captures the
    target's REAL existing activation doc (including a
    previously-deactivated `{'name': None, 'revision': None}` one) and
    threads it through as `_clone_activations`'s `expected_active`
    instead of assuming an empty target, and (b) refuses up front when
    the target already has a STORED (even never-activated) pack/profile
    sharing the source's active name for either axis — both cases the
    old `existing.get('name')`-only check missed, which used to write
    settings/keymap/pack/activation docs before a spurious 409.
  - **Minor (500 after a committed activation):** `activate_axis`
    (`store.py`) and a new shared `rollback_axis` (replacing
    `rollback_pack`/`rollback_profile`'s own write-then-resolve calls
    into `index.rollback`) now resolve the pinned body BEFORE writing the
    activation doc, so a transient error on that read aborts cleanly with
    nothing committed instead of surfacing a 500 after the write already
    landed.
  - **Minor (pinned-copy 404/decode failure fails open):**
    `active_prompt_pack()` / `get_active_region_profile()` no longer fall
    back to the unvalidated current doc when the ref names a revision and
    the pinned copy is missing or malformed — only when the current doc
    genuinely IS that same revision. Otherwise falls back to the env/file
    default and logs an error, closing the other half of round-2's B1
    fix.
  - **Minor (circular import in the `vlm_prompts`/`vlm_prompt_resolution`
    split):** `vlm_prompt_resolution.py`'s module-level import of
    `PromptPack`/`BUILT_IN_PACKS`/`_BUILT_IN_NAMES` is now `TYPE_CHECKING`
    plus per-call-site lazy imports, so importing it before `vlm_prompts`
    in a cold interpreter no longer raises `ImportError`.
  - **Nit (misleading 422 message):** the per-run `name@<far-past
    revision>` 422 no longer says "unknown revision" (the revision can
    genuinely exist in history) — it now says the revision isn't
    resolvable in this process, and names the actual scope: the current
    saved revision or the currently-activated revision only, not a full
    historical lookup.
  - Landed as permanent tests: `tests/curation/test_r3_activation_probes.py`,
    `tests/projects/test_r3_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass (independent Opus
  review, 2026-09-28): 2 blockers + 5 majors + isolation gaps.** Fixes
  every finding of
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker 1 (activation revision pin ignored):** `ConfigSnapshot`
    gained `active_pack_body`/`active_profile_body` (`store.py`), resolved
    at activation/rollback time from the immutable `<kind>:<name>@<rev>`
    revision copy, not the current-by-name doc. `active_prompt_pack()`
    (`vlm_prompts.py`) and `get_active_region_profile()`
    (`profile_registry.py`) now serve that pinned body. A `PUT` on the
    active pack/profile still writes a new revision (per
    any_domain_plan.md §4.4) but no longer changes what's running until a
    separate `/activate` call re-validates it — closing the path where a
    PUT could silently bypass the "never-bypassable" multi-box check.
  - **Blocker 2 (default clone 409s after partial writes):** `_clone_activations`
    (`services/projects/clone.py`) now reuses the revision
    `_clone_prompt_packs`/`_clone_regions` already wrote for the same
    name instead of re-`save_config`-ing with `expected_revision=None`,
    so the default (all-axes) clone from a source with an active stored
    pack no longer 409s `target_not_empty` partway through.
  - **Major (name validation bypassed by PUT/clone):** PUT now 404s an
    unknown name (creation is POST's job) and runs `_check_name`; clone
    validates `new_name` the same way, both for packs and region profiles.
  - **Major (template pack activation lies):** `POST /prompt_packs/{name}/activate`
    now 403s a template, mirroring the region-profile route's existing guard.
  - **Major (`ActivationImpact.items_total` capped at 10k, untested):**
    `region_impact.py` sets `track_total_hits: True`;
    `tests/curation/test_region_impact.py` pins every field's arithmetic
    against a seeded fake response (previously no test asserted any
    number).
  - **Major (`from_project` clone 500s on a stale-target name collision):**
    both clone routes now refresh the target's own store after the
    source's read-only bind exits, and map `RevisionConflictError` to 409
    `name_conflict` instead of a bare 500.
  - **Isolation gaps:** `test_cross_project_leak.py`'s marker set now
    includes `f'{slug}-model'` (the pattern `_stored_prompt_pack`/
    `_stored_region_profile` already seed), so a config-store *content*
    leak into a list response is now detectable; a new
    `test_from_project_clone_reads_source_index_only_under_the_real_guard`
    drives `from_project` through the real guarded transport for both
    clone routes, pinning that the source `configs` index is only ever
    read, never written.
  - **Refactor:** the duplicated from-project clone-source resolution in
    both routers is now one shared `services/config_store/clone_shared.py`.
    `src/routers/curation/models.py`'s compat re-import of
    `discover_promoted_models`/`project_owns_model` under old private
    names is gone (no-shims rule) — `_core_models()` moved down into
    `services/training/promoted_models.py` so the service no longer
    depends back on the router it was extracted from; all call sites
    updated. Removed dead code: `packs.RESERVED_NAME_ERROR`,
    `pack_source`/`profile_source`, the `get_activation` re-export from
    `packs.__all__`, the `del check_multi_region_keys` breadcrumb, and
    `region_profiles.py`'s duplicate `store2`.
  - **Deferred (documented, not fixed this pass):** `GET
    /region_profiles/schema` is left as an explicit `TODO` (still a
    placeholder — every field types as `'string'`/`'advanced'`/`enum:
    None`) rather than implemented, since it's out of scope for a
    blockers/majors fix pass; activating a stored pack/profile by an
    explicit past `revision` number remains unreachable (`build_record`
    returns `None` for a non-current revision) — request field kept,
    not wired; deleting a pack/profile that is only an activation's
    `previous` (not the current active) is still allowed.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 2 (independent
  Opus review, 2026-09-28): the round-1 fix pass above left B1 and B2
  only partly fixed.** Fixes every round-2 finding of
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker 1 remaining (activation pin bypassed by other callers):**
    round 1 pinned `active_prompt_pack()`/`get_active_region_profile()`,
    but the API's own VLM write routes (`/vlm/label_batch` and 3
    siblings, via `_get_vlm_labeler(await _default_pack_name(...))`) and
    the pipeline's omitted-`prompt_pack` default still resolved the
    active pack BY NAME, serving the un-activated current doc under the
    activated revision's stamp — the original bug via a new call site.
    `get_prompt_pack()` (`vlm_prompts.py`, resolution logic split into
    the new `vlm_prompt_resolution.py` to stay under the 700-LOC ratchet)
    now redirects a by-name lookup of the store's currently active pack
    to the same pinned body `active_prompt_pack()` serves, and resolves
    an explicit `name@<rev>` against the pinned-active revision's copy
    too when it isn't the current one (fixes the R1 regression below in
    the same change). A transient pinned-revision fetch failure in
    `_resolve_active_body` (`store.py`) no longer falls open to the
    unvalidated current doc: only a genuine 404 means "nothing to pin"
    now — any other exception propagates so `refresh()` marks the
    snapshot `stale` and keeps the last known-good pinned body.
  - **Blocker 2 (clone partial-write 409 + activation-skip regression):**
    the round-1 fix only passed its own test because that test called
    `_apply_clone` directly, skipping `_validate_clone`'s store warm-up —
    in the real `clone_settings`/`clone_settings_into` flow the target
    store's 1s cache TTL hid `_clone_prompt_packs`'s just-written pack
    from `_clone_activations`'s `already_cloned` check, so a clone
    finishing inside that window (the typical case) still 409'd
    `target_not_empty` after settings/classes/keymap/packs had already
    landed. `_clone_prompt_packs` now returns what it wrote
    (`{name: StoredConfig}`) and `_clone_activations` takes that as an
    explicit argument instead of re-reading the target store's cache —
    never needs to see what was just written, so the race is gone
    entirely (no sleep needed to make the real flow pass). The round-1
    fix also activated the source's *current* pack body instead of its
    *activated* one when a sibling axis had already written that name,
    undoing W2 Minor 2 and opening a clone-shaped activation-gate bypass;
    `_clone_activations` now always activates the source's fetched
    ACTIVATED body, reusing the sibling axis's write only when it's
    byte-identical, else saving the activated body as an additional
    revision so the target lands in the same current-vs-activated split
    state as the source.
  - **Regression (R1, introduced by this round's own B1 fix):**
    `resolve_run_prompt_pack` (`pipeline_params.py`) now validates
    `name@<rev>` at request time via `get_prompt_pack` (422 for a
    genuinely unknown revision) instead of accepting any syntactically
    valid pin and only failing the background job later — fixes
    `?prompt_pack=name@<the-still-active-but-superseded-revision>`
    (exactly B1's motivating case) 202-then-job-failing.
  - **M1b (missing safety-net test for the read-only clone-source
    guard):** confirmed live-correct but untested — removing
    `read_only=True` from any of the four `bind_project(source,
    read_only=True)` binds in `clone.py` or the one in
    `clone_shared.py`'s `read_source_record` left the whole suite green.
    New `tests/projects/test_source_read_only_write_guard.py` plants a
    real write attempt (via the guard's own `check_request`) inside each
    of the five source binds and asserts `ProjectReadOnly` stops it;
    manually confirmed each test goes red when its corresponding
    `read_only=True` is removed.
  - Round-1's probe tests (`test_p*`/`test_c*`) are landed as permanent
    regression tests: `tests/curation/test_w34_round2_activation_regression.py`,
    `tests/projects/test_w34_round2_clone_regression.py`.
- **W8 pipeline-wiring correctness fixes (independent Opus review,
  2026-09-27): 1 blocker + 8 majors.** Fixes every finding of
  `docs/design/openprocessor_internal/w8_pipeline_review_2026-09-27.md`
  against the W8 pipeline-wiring pass above.
  - **B1 (blocker, data loss):** `pending_verification` re-verification
    now reads its candidate from the item's stored `region_boxes` list
    (whichever boxes are `state=='proposed'`, keeping their `box_id`),
    never the legacy single scalar. The write path merges the resolved
    verdict boxes back into the CURRENT stored list (`region_boxes.
    merge_boxes_for_write`) instead of replacing it outright, so an
    untouched sibling box (already accepted/rejected, or a second
    proposed box) is never silently discarded (`_ItemTask.pending_merge`,
    opt-in only for this path — every fresh-detection write keeps its
    pre-existing replace behaviour, unchanged).
  - **M1 (stale revision/box-id reuse):** the box-list write
    (`region_boxes`, `region_count`, `region_revision`, `region_box_seq`,
    ids) is now computed inside `bulk_writer._merge`, against the live
    doc `occ_skip_on_conflict_bulk` re-reads immediately before the
    write, never the task's own fetch-time snapshot. Fresh candidates
    get a placeholder id (`region_boxes.new_box_placeholder`) at
    selection time and a real one only at write time
    (`region_boxes.finalize_box_ids`, minted against the CURRENT
    `region_box_seq`), so a concurrent write's ids can never collide and
    the revision only ever increments forward.
  - **M2 (item-level verify fields dropped):** `region_verified`/
    `region_verifier`/`region_verifier_version`/`region_verified_at`/
    `region_validated`/`region_auto_confirmed` are written again on
    every box-list write (`verify.item_verification_fields`).
    `region_auto_confirmed`'s box-aware rule: at least one accepted box,
    and every accepted box independently passes the pre-W8 2-of-2
    auto-confirm policy (`verify.boxes_auto_confirmed`). The skip-verify
    and no-VLM-configured paths stay `verified=False`/
    `auto_confirmed=False`, matching pre-W8 behaviour.
    **Correctness note (2026-09-28 re-review confirmation):** the fields
    were genuinely restored, but `verified`'s reconstructed rule
    (`reply is not None`) was wrong -- true even for a VLM rejection or
    a not-visible answer, contradicting the pre-W8 write and the
    existing `test_region_status_invariants.py` invariant. Corrected in
    the fix pass below (R-M4): `verified` now requires at least one
    ACCEPTED box.
  - **M3 (embedding from a rejected box):** the region-embedding source
    (`_ItemTask.candidate_in_crop`) now syncs to the first ACCEPTED box
    (`runner._sync_accepted_candidate`), never `candidates[0]` (the
    top-scored candidate, which the VLM may have rejected while
    accepting a lower-scored sibling).
    **Correctness note (2026-09-28 re-review confirmation):** the
    selection logic itself was correct, but moving the box-list's status
    write into `bulk_writer._merge` (M1's fix, same commit) removed
    `F.status` from `t.update_doc` before `region_embed_stage.
    _eligible_tasks` and `bulk_writer._publish_region_events` ever read
    it, so this fix had NO OBSERVABLE EFFECT: no region embedding and no
    `crop.region_verified` event were produced for ANY worker output,
    including the single-box case that worked before this whole pass.
    The gate didn't catch it because the embed stage is disabled by
    default in `_drive_worker` and the M3 test spied on
    `_sync_accepted_candidate` instead of asserting the real written
    output. Fixed below (R-M1), with a real end-to-end test replacing
    the spy.
  - **M4 (multi-box silently on by default):** `DetectionProfile.
    region_max_candidates` renamed to `max_regions_per_item`
    (any_domain_plan.md W8.4/W8.9's name), default changed 3 -> 1.
    Multi-box is now opt-in per profile.
  - **M5 (echo-suppression filter dropped):** `region_overlay.
    box_verdicts`/`_clean_text_reply` gained an `echoes` parameter (the
    reply's picked class name, `make`, `model`, and their join);
    `vlm_labeler._combined_reply_from_entry` computes and passes it,
    restoring the pre-W8 flat parser's `_clean_combined_region_text`
    suppression on the new per-box path. Also restored the full 7-value
    sentinel set (`unreadable`/`-` were missing from the W8 rewrite's
    4-value set).
  - **M6 (text-free leak, rejected boxes):** the prior pass's
    `_box_with_resolved_text` leak fix only ran on accepted boxes. New
    `region_text_stage.resolve_rejected_box_text` runs on every
    rejected/no-verdict box too (both the ordinary reject path and the
    no-verdict-cap-reached path): drops the raw VLM text entirely on a
    text-free profile, and holds it to the same `region_text_rules` an
    accepted box's reading is held to on a text-reading profile.
  - **M7 (flat-shape prompt bug, 2 more files):** `data/
    prompt_pack.example.json` and `docker/test/fake_vlm.py` rewritten to
    the nested `region_boxes` shape (the built-in packs and
    `examples/prompt_packs/vehicle_wheel.json` were already fixed by the
    prior pass).
  - **M8 (weak N>1 test coverage):** `_drive_worker`'s `primary`/
    `segmenter` params now accept a list of raw candidates (not just 0 or
    1), and new tests drive 2-3 candidates through the detector leg, the
    segmenter leg, and the combined VLM stage, asserting per-box outcomes
    (state, score, id, text) distinctly — confirmed to catch the review's
    "cap forced to 1" and "skip-verify guard removed" mutations by
    reproducing them against the new tests.
  - **Flaky test fix:** `test_region_no_verdict_cap.py::
    test_real_verdict_before_the_cap_writes_normally_and_clears_the_count`'s
    harness (`_drive_worker`'s `_stopper`) used a FIXED 500 x 10ms poll
    budget (5s) regardless of actual wall-clock elapsed; under load
    `asyncio.sleep(0.01)` can itself take longer than 10ms, so a
    multi-retry scenario (6 combined-VLM round trips across 2 write
    cycles) could run out of budget one retry short of the cap and stop
    the worker early (~1/12 standalone failure rate, reproduced). Changed
    to a deadline-based wait (18s, still well under the outer 30s
    timeout) — 0/12 failures after the fix; this was a harness
    time-budget issue, not a pipeline logic bug (the B1/M1 fixes above
    were unrelated, separately reproduced and fixed bugs found while
    investigating).
  New tests: `tests/curation/test_region_pending_verification_b1.py`,
  `tests/curation/test_region_write_occ_m1.py`,
  `tests/curation/test_region_multi_box_pipeline.py`; extended
  `test_region_auto_confirm.py`, `test_text_free_worker.py`,
  `test_region_cascade_integrity.py`, `test_vlm_prompts.py`,
  `test_verdicts_to_boxes.py`, `test_detection_profile.py`.
- **W8 pipeline-wiring fix pass 3 (re-review confirmation, 2026-09-28):
  1 blocker + 3 majors introduced/left open by the previous fix pass.**
  Fixes every new finding of the "Re-review 2026-09-27, fix-pass
  confirmation" section appended to
  `docs/design/openprocessor_internal/w8_pipeline_review_2026-09-27.md`.
  - **R-B1 (blocker, livelock):** in merge mode (Path 1 re-verifying a
    stored `proposed` box), a `region_visible=False` combined-VLM reply
    now resolves each re-verified candidate to a `rejected` box (keeping
    its id, reason `region_visible_elsewhere`) via `derive_status` over
    the full merged list, instead of writing an empty box list.
    Previously `merge_boxes_for_write(stored, [])` never touched the
    stored box's id, so it stayed `proposed` forever: every poll made
    another VLM call and bumped the revision, unbounded --
    `docker/test/fake_vlm.py` defaults `region_visible` to `false`, so
    this would have hit immediately in the dev/E2E stack. Fresh-detection
    writes (no stored box to lose) are unchanged: still an empty list,
    terminal `no_region_visible`.
  - **R-M1 (major regression, silent):** restored a PROVISIONAL
    `F.status` directly onto `t.update_doc` in `runner._box_list_doc`
    and `region_text_stage.accept_without_vlm` (computed the same way
    `derive_status` would from this task's own boxes, so it can only
    ever under-report eligibility, never over-report it) so
    `region_embed_stage._eligible_tasks` -- which runs BEFORE
    `bulk_writer._merge` -- can see it again. `bulk_writer._merge` now
    also corrects `task.update_doc[F.status]` to the REAL merged status
    once it's known, so `_publish_region_events` (which runs AFTER the
    merge) reads the accurate value. Region embeddings and
    `crop.region_verified` events are written/published again for every
    worker output, not just the ones this pass happened to also touch.
  - **R-M2 (major regression):** `region_text_stage.accept_without_vlm`
    now reuses `cand.box_id` (the stored box's own id, set when the
    candidate came from a stored `proposed` box) instead of always
    minting `new_box_placeholder(0)`. The no-VLM Path-1 accept used to
    leave the human's stored box `proposed` forever AND mint a brand-new
    duplicate `accepted` box for the same geometry.
  - **R-M3 (M1 residual):** `region_boxes.merge_boxes_for_write` gained
    an optional `baseline` parameter (the task's fetch-time
    `stored_boxes` snapshot); `bulk_writer._merge` now passes it. A box a
    human moved or deleted DURING its own VLM re-verification call is
    detected per-box (baseline vs. the live re-read doc) and the human's
    newer state wins -- a move is no longer silently reverted to the
    stale geometry the VLM verified against, and a delete is no longer
    resurrected by the pass's now-stale verdict.
  - **R-M4 (M2 semantics):** `verified` is `reply is not None AND at
    least one box accepted`, never `reply is not None` alone -- a VLM
    rejection or a not-visible answer is a real reply but never a
    confirmed region. Restores the pre-W8 semantics and the
    `test_region_status_invariants.py` invariant this contradicted.
  - **Nit:** corrected the `_stopper` deadline-fix comment
    (`test_region_cascade_integrity.py`) -- it described the flake's
    cause backwards (a slower `asyncio.sleep(0.01)` makes a fixed
    500-iteration budget take MORE wall time, not less); the real cause
    is plain wall-clock variance against a fixed ~5s budget under xdist
    CPU contention.
  New tests: `tests/curation/test_region_not_visible_terminal_r_b1.py`,
  `tests/curation/test_region_no_vlm_reuses_box_id_r_m2.py`,
  `tests/curation/test_region_merge_concurrent_edit_m1.py`; rewrote
  `test_region_multi_box_pipeline.py`'s M3 embedding test to drive the
  real embed stage + event publisher end-to-end (asserting the written
  `F.embedding` and the published event) instead of spying on
  `_sync_accepted_candidate`; extended `test_region_rejected_candidate.py`
  and `test_region_no_verdict_cap.py` with `verified is False` assertions
  on rejected writes. **Not fixed this pass, confirmed pre-existing and
  left for W8c** (per the review's r1): a requeue from a terminal status
  to `pending_detection`/`pending_verification` still runs in "replace"
  mode against any stored boxes, including human-sourced ones -- the
  requeue boundary itself, plus the legacy-scalar readers listed in the
  original W8 pipeline review, remain W8c scope.
- **W8c pass 1 (r1 requeue fix, per-route box-state validation,
  segmenter `min_score`/128-candidate config).** Partial pass -- the
  legacy scalar field/route deletion and the per-box embeddings/
  clustering/FP-matching work this wave was scoped for are NOT done
  this pass; see the handback report for the exact remaining list.
  - **Requeue query ported off the deleted-in-spirit legacy scalars.**
    `region_requeue.requeue_query` filtered on item-level `F.detector` /
    `F.rejection_reason` / `F.bbox_norm`, none of which a W8 worker
    write ever populates -- so requeueing a W8-written cohort by
    detector/reason, or to `pending_verification`, silently matched
    nothing. Now a nested `region_boxes` query
    (`region_boxes.box_query`/`has_any_box_query`); `requeue_breakdown`'s
    aggregation is a nested agg over the same path (counts BOXES, not
    items, for the by-detector/by-reason breakdown only -- `total`
    still counts items).
  - **r1 wipe-on-replace fix, both ends (CORRECTED below -- see "W8c
    slice 1 fix pass"; this bullet's "never a human's" claim only ever
    covered a human-CREATED box, `source == 'human'`, not a human's
    per-box accept/reject VERDICT on a machine-created box, which this
    pass's own edit routes leave no trace of -- that gap, M3, is closed
    by the later pass, not this one).** `region_requeue.apply_requeue`
    with `clear_detection=True` drops only this pass's MACHINE-sourced
    boxes from `region_boxes` (`source != 'human'`). Separately (and
    required regardless of the requeue tool, since a fresh-detection pass
    can also follow a raw/direct status edit): every fresh-detection path
    in the streaming worker (`runner.py` Path 2/Path 3 and the text-hint
    re-pass they can fall into) now sets `_ItemTask.pending_merge = True`,
    so its own candidates MERGE onto whatever is live at write time
    (`region_boxes.merge_boxes_for_write`, the same primitive Path 1's
    B1 fix already uses) instead of replacing the box list wholesale --
    a no-op for the common case (no stored boxes at all). **This
    "merge" semantic for a fresh detection was itself wrong (M1) and is
    replaced by the later pass below.** Red-then-green on
    `tests/curation/test_region_write_occ_m1.py` (a concurrently
    human-added box now survives a fresh-detection write instead of
    being silently discarded) and a new
    `query_fakes.py` `nested` query/aggregation double (query + agg;
    additive, every existing test unaffected).
  - **Per-route box `state` validation (prior-pass gap).**
    `BOX_STATE_ROUTES` (`src/config/region_state.py`) was served on `GET
    .../regions/statuses` but never enforced on write. New
    `region_boxes.validate_box_state(route, state)`, wired into all four
    W8a box-write routes (`PUT /crops/{id}/regions`, `PUT
    /crops/batch_regions`, `PATCH /crops/{id}/regions/{box_id}`, `POST
    /regions/batch_box_state`) -- an unrecognized `state` is now a 422
    instead of being written verbatim into `region_boxes`.
  - **Segmenter `min_score` + the 128-candidate ceiling
    (`docker/segmenter/`).** Verified against the upstream source (no
    `docker run`; the `sam3` package isn't installed in this
    environment, so this is a read of the public
    `facebookresearch/sam3` GitHub source, not a live probe):
    `Sam3Processor.__init__(..., confidence_threshold=0.5)` is SAM 3's
    only score threshold, read as a plain instance attribute by both the
    upstream `_forward_grounding` and this repo's mask-disabled patch;
    `build_sam3_image_model`'s decoder defaults to `num_queries=200`, so
    a 128-candidate top-K ceiling never asks for more than the model can
    produce. `SegmentRequest`/`BatchSegmentRequest` gain `min_score:
    float | None` (sent to the server; `None` = the processor default);
    `max_candidates`'s `le` rises from 32 to 128
    (`sam3_backend.MAX_CANDIDATES_CAP`). `ProcessorPool.acquire(
    min_score=...)` sets the leased processor's `confidence_threshold`
    for just that call and restores the prior value on release (even on
    error), so no per-instance state leaks between callers. `GET
    /health` now serves `max_candidates` and `default_min_score`. Scope
    note: this is the segmenter-server half of `any_domain_plan.md`
    W8.4 only -- the client-side half (`DetectionProfile.
    segmenter_min_score`, `SegmenterClient` sending `min_score`,
    `region_candidates.py`, the detector-leg port) is separate, larger
    W8.4 scope and is NOT done this pass.
  New/extended tests: `tests/curation/test_region_requeue.py` (rewritten
  onto a `region_boxes`-shaped corpus), `tests/curation/query_fakes.py`
  (`nested` query/agg support), `tests/curation/test_region_write_occ_m1.py`,
  `tests/curation/test_region_no_verdict_cap.py` (one scenario's manual
  requeue helper updated to clear `region_boxes`, matching what the real
  `apply_requeue(clear_detection=True)` now does), `tests/curation/
  test_regions_boxes_edit.py` (4 new per-route invalid-`state` tests),
  `tests/curation/test_segmenter_service.py` (2 new: `min_score`
  filters-and-restores, `max_candidates` at/over the new cap).
- **W8c slice 1 fix pass (independent Opus review response, 2026-09-28):
  reverify-vs-fresh-detection semantics, requeue-to-pending_verification,
  human-touch protection scope, empty-batch validation, requeue breakdown
  reconciliation.** Fixes every finding in
  `docs/design/openprocessor_internal/w8c_slice1_review_2026-09-28.md`
  (1 blocker, 3 majors, 1 minor, 1 nit).
  - **B1 (blocker) + M1: `pending_merge` was overloaded across two
    unrelated meanings.** The prior pass's `_ItemTask.pending_merge = True`
    on every fresh-detection task (see the corrected bullet above) was
    also read by `runner.py`'s `region_visible=False` combined-verify
    branch to mean "this is Path 1's re-verify" -- so a FRESH item (no
    stored boxes) that got a not-visible VLM reply was misrouted into the
    re-verify branch and wrote a phantom `rejected` box with the
    misleading reason `region_visible_elsewhere` instead of the correct
    empty `no_region_visible`. The dev/test stack's `fake_vlm` defaults to
    `region_visible=False`, so this was not an edge case. Separately (M1),
    "merge" was the wrong semantic for a fresh detection in the first
    place: a fresh detection is a new answer to "where are the regions?",
    but merging let a stale MACHINE box from a prior pass (left behind by
    the documented default `clear_detection=False` requeue) accumulate
    forever and keep overriding the new pass's own derived status (e.g. a
    requeued `detection_failed` item that now finds nothing landed in
    `verify_rejected` from the stale box instead of `no_region_box`).
    Fix: a new `_ItemTask.reverify: bool = False` (`state.py`), set ONLY
    at Path 1 (`runner.py`, next to `pending_merge = True`), and read at
    the not-visible branch instead of `pending_merge`. `bulk_writer._merge`
    now branches three ways: `reverify` -> `merge_boxes_for_write`
    (unchanged Path 1 behavior); `pending_merge` (fresh detection) -> keep
    only stored boxes `region_boxes.is_human_owned` recognizes and REPLACE
    every machine-sourced one with this pass's own findings; neither ->
    plain replace (unchanged for every other write path, e.g.
    `accept_without_vlm`'s sanity-reject branch). Red-then-green: reverted
    `runner.py`'s `if t.reverify:` back to `if t.pending_merge:` turns
    `test_region_fresh_detection_replaces_machine_b1_m1.py`'s B1 test red;
    reverted `bulk_writer._merge`'s `pending_merge` branch back to
    `merge_boxes_for_write` turns 3 of that file's 4 tests red.
  - **M2: the ported `pending_verification` requeue query selected items
    with nothing to re-verify.** A `REQUEUEABLE_STATUSES` item's box(es)
    are always `rejected` (never `proposed` -- `derive_status` would
    already report `pending_verification` if one were), so the worker's
    Path 1 guard (`proposed_stored or t.detector_region_in_source is not
    None`) always failed for a requeued item and it silently ran a fresh
    detection pass instead -- the documented operator action ("Re-verify
    boxes the previous verify prompt rejected") did something else
    entirely. Fix: `apply_requeue`, for `target=pending_verification`,
    now rewrites each non-human `rejected` box to `state='proposed',
    rejection_reason=None` before flipping the item's status; an item
    left with no `proposed` box after that (its only box(es) are
    human-owned, or it has none at all) is skipped rather than moved to a
    mismatched `pending_verification` with nothing to re-verify. The
    false claim at `runner.py` ("reaching this line already proved
    `region_status` is a pending_detection alias") is corrected and now
    logs `region_pending_verification_fallthrough` if that invariant is
    ever violated (stale/pre-fix data, a direct write). Red-then-green:
    `tests/curation/test_region_requeue.py` (3 tests) and a new
    `tests/curation/test_region_requeue_then_worker_m2.py` (requeue, then
    drive the real streaming worker end-to-end and confirm Path 1 runs,
    not a fresh detection) all go red against the un-fixed query/merge.
  - **M3: `clear_detection` (and the fresh-detection replace above) only
    protected human-CREATED boxes, not a human's accept/reject VERDICT on
    a machine-created box.** The W8a per-box edit routes (`PATCH
    /crops/{id}/regions/{box_id}`, `POST /regions/batch_box_state`, and a
    `PUT .../regions` patch of an existing box) change `state` but left
    `source`/`detector` exactly as the machine wrote them, so
    `source == 'human'` alone never recognized the human's action.
    Fix: those three write paths now also stamp
    `rejection_reason=REJECT_REASON_HUMAN` when the human sets `state=
    'rejected'` (matching `boxes_with_status`'s whole-set path); new
    `region_boxes.is_human_owned(box)` (`source == 'human' or
    rejection_reason == REJECT_REASON_HUMAN or text_source == 'human'`)
    is now the shared criterion both `apply_requeue`'s `clear_detection`
    box-drop and `bulk_writer._merge`'s fresh-detection replace use,
    replacing the narrower `source == 'human'` check both had. The
    CHANGELOG wording above is corrected accordingly -- "never a human's"
    was only ever true for a human-created box.
  - **m4: an empty batch skipped validation on two routes.**
    `batch_set_crop_regions` (`PUT /crops/batch_regions`) and
    `batch_set_region_box_state` (`POST /regions/batch_box_state`) both
    returned 200 for an empty `crop_ids`/`targets` list before their
    `_check_box_states`/`validate_box_state` call ever ran, so a bogus
    `state` alongside an empty target list was silently accepted. Fix:
    validation now runs unconditionally, before the empty-input early
    return (which still short-circuits to a 0-updated no-op once
    validation passes).
  - **Nit: the requeue breakdown's numbers didn't reconcile with its own
    item total, and a boxless cohort rendered an empty breakdown.** A
    nested aggregation has no element to bucket a zero-box item under (not
    even `NONE_BUCKET`), so a cohort of entirely `no_region_box`/
    `no_region_visible`/unseeded items showed nothing where the
    pre-nested-query version showed an explicit `(none)` bucket -- a real
    regression, now fixed with a new `no_box` field (a sibling, non-nested
    `filter` aggregation counting ITEMS, so `total - no_box` is exactly
    the item count with at least one box). The by-detector/by-reason
    buckets still count BOXES and can still exceed `total - no_box` for a
    genuinely multi-box item with boxes in different buckets -- documented
    in `requeue_breakdown`'s docstring as inherent to box-level bucketing
    (an exact per-bucket item count would need `reverse_nested`, not worth
    the complexity for a dry-run report), not a bug. The CLI's dry-run
    header is relabeled "items selected" (was "regions selected", which
    read as boxes given the per-detector/reason lines directly below it).
  New/changed tests: `tests/curation/test_region_fresh_detection_replaces_
  machine_b1_m1.py` (new -- B1, M1 stale-machine-replace, and the combined
  human+machine case), `tests/curation/test_region_requeue_then_worker_m2.py`
  (new), `tests/curation/test_region_requeue.py` (3 new + 1 extended +
  `no_box`/relabel assertions), `tests/curation/test_region_boxes.py`
  (`is_human_owned` unit tests + an `apply_put_boxes` reject-stamp test),
  `tests/curation/test_regions_boxes_edit.py` (6 new: 2 empty-batch
  validation, 2 empty-batch no-op, 2 human-reject-reason stamping),
  `tests/curation/test_region_write_occ_m1.py` (seeded box now carries
  `source='human'`, matching what a real concurrent PUT stamps -- the
  fresh-detection fix now keys survival off that, not off being merely
  unrecognized as machine-owned).
- **W2b-finish: independent re-verification of the Opus review fix pass
  (2026-09-27), plus merging in W2's reviewed config-store hot reload.**
  Merged `main` (W2 config store hot reload, `op_global_configs`, P3F
  finish passes 2-4, P3 review fixes) into `cutover/keymap`; confirmed
  `scripts/curation/worker/{runtime.py,runner.py}` now match `main`
  exactly (no diff), so this branch inherits W2's real per-project
  hot-reload worker unchanged. Then independently reproduced every one
  of `w2b_review_2026-09-27.md`'s own probes against commit `f418a357`
  ("W2b Opus review fixes -- B1/B2/B3 blockers + majors") instead of
  trusting its commit message -- B1 (atomic unbind-then-save
  rollback), B2 (all-or-nothing keymap clone), B3
  (`get_active_region_profile()`-backed `available`), M1 (reserved-
  hotkey `actions[]` from the project's own overrides), M2 (canonical
  combo grammar, rejects `shift+ctrl+z`/`ctrl+ctrl+z`/`alt+meta+x`), M3
  (`keymap_class_hotkey_conflict` as a real `ValidationIssue`, folded
  into `POST /keymap/validate`'s `ok`), M4 (validate uses PUT's replace
  semantics), M5 (`If-Match: "keymap:N"` accepted), M6 (`save_keymap_doc`
  calls the real atomic `bump_config_revision`, no parallel bump path)
  and M7 (`test_put_keymap_422_on_collision` implemented, not a `pass`
  stub; `keymap_combo_invalid`/`keymap_focus_key`/
  `keymap_class_hotkey_conflict` all have real validator tests; the
  alpha/beta keymap and class-hotkey isolation probes are permanent
  `leak_env` tests) were all genuinely fixed, not just claimed. Found
  and fixed two real gaps the merge with `main` surfaced that the
  original fix pass's narrower test run never caught:
  - `tests/projects/conftest.py`'s `FakeLifecycleOpenSearch.update()`
    (used by the project-lifecycle/clone unit tests, a different fake
    from `tests/curation/_fake_config_opensearch.py`'s
    `FakeConfigOpenSearch`) had never been taught M6's painless-script
    `bump_config_revision` shape, so any `create_project(...,
    clone_settings_from=...)` that clones the `keymap` axis raised
    `TypeError('unexpected keyword argument retry_on_conflict')`. Taught
    it the same real create-vs-bump distinction the other fake already
    had (see M6's own guidance: the fix belongs in the fakes, not a
    parallel production path). Red-then-green:
    `test_create_with_bad_clone_source_burns_no_slug_and_leaves_no_indexes`
    failed with that `TypeError` before this fix.
  - `tests/projects/test_clone_settings.py`'s
    `test_clone_keymap_axis_copies_overrides_and_reports_class_conflicts`
    asserted the pre-B2 partial-copy behavior (drop only the
    conflicting action, copy the rest) -- stale since B2's fix (landed
    in the same `f418a357` commit) made the axis all-or-nothing.
    Renamed to `test_clone_keymap_axis_all_or_nothing_reports_class_conflicts`,
    fixed its assertion, and added a sibling
    `test_clone_keymap_axis_copies_overrides_when_no_conflicts` for the
    clean-copy case its old docstring described but never actually
    exercised post-B2.
  - Resolved the `main` merge's textual conflicts (`CHANGELOG.md` --
    both sides' distinct entries kept; `contracts/openapi/curation.json`
    and `_config_common_models.py`'s shared `ErrorCode` Literal --
    both sides' new codes kept; `projects.py`'s `clone_settings_route`
    -- now both publishes `project.updated` (`main`) and returns
    `keymap_clone_conflicts` (this branch); `test_cross_project_leak.py`
    -- kept `main`'s more correct fake `_update` handler, which
    distinguishes a fresh upsert from an existing doc's script-driven
    increment matching real OpenSearch upsert semantics, over this
    branch's own less-correct version; `test_project_lifecycle_routes.py`
    -- kept both branches' new tests).
- **Review focus-item #5: create-time keymap clone conflicts are now a
  `ProjectWarning`, not just a log line.** `create_project`'s
  `clone_settings_from` clone could silently drop a keymap override on
  a class-hotkey conflict, logging
  `project_create_keymap_clone_conflicts` but leaving the 201 response's
  `warnings` empty (`ProjectLifecycleResponse.keymap_clone_conflicts` is
  the standalone `POST clone_settings` route's field, always `[]` on
  create). `create_project` now appends one `ProjectWarning` (code
  `keymap_clone_conflict`) per conflicting action to the `(record,
  warnings)` pair every caller already unpacks. Red-then-green:
  `test_create_project_surfaces_keymap_clone_conflicts_as_warnings`
  (new) failed with an empty `warnings` list before this change.
- **W2-finish review fix-on-fix pass (2026-09-27), including a
  fix-on-fix confirmation re-review.** Addresses the independent review
  of the W2-finish pass (`w2_finish_review_2026-09-27.md`), which came
  back MERGE AFTER FIXES on commits `8f472157`/`707e7ee7` (MJ1, MJ2, m1,
  m2, m3 below), and the follow-up re-review at `bbc82fe8` (range
  `707e7ee7..bbc82fe8`), which confirmed all five of those closed and
  found one new major left over from MJ1 (MJ3, below) before returning
  MERGE:
  - **MJ1** (major): the config-store poll task never actually started
    in production. `startup_bootstrap_config_store_safe()`
    (`src/services/config_store/store.py`) used to also call
    `get_config_store(mode='live')` + `store.refresh(client)` to "warm
    the bound project's store" -- but `src.main`'s lifespan runs
    unbound by design, so that call always raised `ProjectNotBound`,
    which the function's own broad `except` swallowed, silently
    returning `None` (no poll task) on every real deployment. Dropped
    the unreachable warm-up; `ensure_global_configs_index` still runs
    first, and the function now returns
    `_poll_all_active_projects(...)`'s task directly -- its own first
    tick binds and refreshes every active project. Red-then-green:
    `test_startup_bootstrap_config_store_safe_starts_poll_task_unbound`
    (new, `tests/curation/test_config_store.py`) reproduced the
    reviewer's exact probe (`assert task is not None` failed with
    `config_store_bootstrap_skipped` logged) against the unfixed code.
  - **MJ3** (major, found in the re-review of this same pass; fix-on-fix):
    MJ1's fix still ran `ensure_global_configs_index` inline before
    `create_task`, inside a broad `except` that returned `None` on any
    failure there -- an unreachable OpenSearch at startup, or a lost
    index-create race surfacing as `resource_already_exists_exception`
    before `indices.exists` sees the winner's index. Both are realistic
    on a cold stack start (production `yolo-api` has no
    `opensearch: service_healthy` gate ahead of its 32 workers), and
    nothing ever retried, so that worker had no poll task for its entire
    lifetime -- M4 stayed inert there, contrary to what MJ1's own
    docstring claimed ("`_poll_all_active_projects`'s own first tick
    still runs once OpenSearch recovers"). Fixed by mirroring
    `src.services.projects.bootstrap.startup_bootstrap_project_registry_safe`'s
    retry-then-poll shape: `startup_bootstrap_config_store_safe()` now
    always returns a real task -- it tries the index-ensure once inline,
    and on any failure hands off to a task that retries with backoff
    (1s, doubling to a 30s cap) until it succeeds, then runs
    `_poll_all_active_projects` forever. Corrected the function's
    docstring to state this plainly instead of asserting a recovery path
    that didn't exist. Red-then-green:
    `test_startup_bootstrap_config_store_safe_retries_until_opensearch_reachable`
    (new, `tests/curation/test_config_store.py`) makes `indices.exists`
    raise a connection error on the first 3 calls, then succeed --
    failed with `assert task is not None` against the unfixed code
    (`None`, no task), passed once the retry-then-poll wrapper landed.
  - **MJ2** (major): the new unprefixed `op_global_configs` index broke
    the live verify harness's `verify_`-prefix safety guard
    (`tests/live/conftest.py`'s `harness_safety_guard`). The code
    already read the index name from `OP_GLOBAL_CONFIGS_INDEX`
    (`global_configs_index()`, `store.py`) rather than hardcoding it, so
    this was purely a compose-file gap: `docker/test/compose.yml` now
    sets `OP_GLOBAL_CONFIGS_INDEX=verify_global_configs` alongside the
    existing `OP_PROJECTS_INDEX=verify_projects`, and
    `tests/live/conftest.py`'s `INDEXES` map gained a `global_configs`
    entry (a hardcoded `verify_global_configs` literal, so its own
    static `verify_`-prefix check always passes and does not itself
    verify the compose file and the map agree -- the real protection is
    the harness's live stray-index scan against `_cat/indices`, which
    does check the two agree).
  - **m1** (minor): the guard test for `op_global_configs` isolation
    (`tests/projects/test_opensearch_guard.py::test_global_configs_index_is_a_legitimate_unowned_index`)
    now builds its URLs from the real `global_configs_index()` resolver
    instead of a hardcoded `'op_global_configs'` literal, so it would
    catch the index resolving into a project's own namespace. Verified:
    mutating `global_configs_index()`'s default to
    `op_prj_default__configs` now turns this test red (it previously
    stayed green against the hardcoded literal).
  - **m3** (minor): minor 5's four `vlm_called = True` call sites had no
    test coverage beyond the bulk-writer gate test -- removing all of
    them left the full suite's pass/fail outcome unchanged except for
    that one test. Added `tests/curation/test_vlm_called_call_sites.py`
    with one test per path (the cascade verify path via
    `verify.py::_verify_with_vlm`, the combined single-crop path via
    `combined.py::_try_combined_class_region`, the Stage A visibility
    batch and the Stage B combined batch, both in `runner.py`) plus one
    negative test (the high-confidence secondary-segmenter auto-skip
    path must NOT set `vlm_called`). Red-then-green: removing the four
    production `vlm_called = True` assignments turned the four positive
    tests red while the negative test and the pre-existing gate test
    stayed green, confirming the new tests close the gap the reviewer
    found.
  - **m2** (minor, documented not fixed -- W9's call): reading the
    global store while a project is bound silently degrades to an
    empty, stale snapshot (the project guard refuses the I/O; `refresh`
    treats that like any other failure). Added a docstring note on
    `get_global_config_store()` making this explicit, per the review's
    guidance that the actual read-while-bound rule is W9's decision, not
    this pass's.
- **W2-finish minors pass (2026-09-27).** Closes 4 of the W2 review's 7
  minors the prior fix pass left open or didn't fully close (`w2_review_2026-09-27.md`):
  - **Minor 2** (G1 copied the current body, not the activated
    revision): `_clone_activations` (`src/services/projects/clone.py`)
    now reads `config_doc_id(kind, name, activation['revision'])` --
    the immutable revision copy that was actually active -- instead of
    `config_doc_id(kind, name)` (whatever the source has saved since,
    which diverges once a pack/profile is saved again after being
    activated). Red-then-green:
    `test_clone_activations_copies_the_activated_revision_not_the_current_body`
    (new) failed with the stale body (`{'v': 2}` instead of `{'v': 1}`)
    against the unfixed code.
  - **Minor 3** (the `except (NotFoundError, KeyError)` test-double
    accommodation in `clone.py`): re-assessed and fixed, reversing the
    prior pass's "too risky" call. `tests/projects/conftest.py`'s
    `FakeLifecycleOpenSearch.get()` now raises `NotFoundError` on a
    missing doc like the real client (and like
    `tests/curation/_fake_config_opensearch.py`'s `FakeConfigOpenSearch`
    already did) instead of returning a `{'found': False}` body --
    contained, because every production caller of `client.get()` in
    `registry.py`/`bootstrap.py` already handles BOTH shapes
    defensively (checked by running the full `tests/projects/` suite,
    367 passed, after the fake change alone). `clone.py`'s three
    `except (NotFoundError, KeyError)` sites are now real-404-only:
    two collapse entirely (`get_activation` already maps a 404 to
    `None` itself, so nothing there could still raise), the third
    (a raw `client.get()` for the activated revision copy) keeps
    `except NotFoundError`, dropping `KeyError`. Verified by the full
    `tests/projects/` suite (367 passed) and `tests/projects/test_clone_activations.py`
    (5 passed) after the change.
  - **Minor 4** (`GET /settings` hid `detection_profile: off`):
    `_config_store_axis_defaults` (`src/routers/curation/settings.py`)
    now reports `'off'` explicitly instead of skipping the axis --
    "never activated" (absent from `defaults`) and "explicitly turned
    off" (`'off'`) are distinct per the store's own `AxisRef` docstring.
    Applies to both config-store axes uniformly (`prompt_pack`'s `null`
    deactivation surfaces as `'off'` too, not just `detection_profile`'s).
    Red-then-green:
    `test_put_detection_profile_off_and_on`/`test_put_prompt_pack_null_deactivates`
    (updated) failed against the unfixed code (`'detection_profile' not in
    defaults` / `'prompt_pack' not in defaults` no longer held once the
    assertions were flipped to expect `'off'`).
  - **Minor 5** (the worker stamped `vlm_prompt_pack` on every region
    write, even when no VLM call contributed to it): `_ItemTask`
    (`scripts/curation/worker/state.py`) gains `vlm_called: bool = False`,
    set at every point a VLM call actually ran for that task this pass
    (`verify.py::_verify_with_vlm`, `combined.py`'s combined-cohort call,
    and `runner.py`'s two batched VLM stages -- call-site-only diffs per
    non-negotiable 8). `bulk_writer.py`'s `_merge` now gates the
    `vlm_prompt_pack` stamp on the per-task `task.vlm_called`, not just
    the per-batch resolved pack -- a deployment with no VLM configured,
    or a write path that skipped the VLM (e.g. the high-confidence
    secondary-segmenter auto-skip), no longer claims a VLM ran.
    Red-then-green: `test_bulk_write_stamps_region_profile_and_pack`
    (existing) failed with `KeyError: 'vlm_prompt_pack'` once the gate
    landed, until updated to set `task.vlm_called = True`; new
    `test_bulk_write_does_not_stamp_pack_when_no_vlm_call_happened`
    covers the previously-missing case.
  - **Minor 6** (`registry_reclassify.py`'s docstring/code mismatch):
    the docstring said the default pack is "the active pack"; the code
    called `resolve_prompt_pack` (env/file default only, never
    store-aware). Now calls `active_prompt_pack`, matching the
    docstring and W2's B4 fix elsewhere. Red-then-green:
    `test_default_pack_resolves_through_the_store_not_the_env_file_default`
    (new) failed (`active_prompt_pack` never consulted) against the
    unfixed code.
  - **Minor 7** (the leak sweep's `_FakeTransport` couldn't run the
    painless `bump_config_revision` script, so it had no real coverage
    of the config-store write path): re-assessed and fixed.
    `tests/curation/test_cross_project_leak.py`'s `route_bodies()` now
    puts a config-store axis (`prompt_pack: GENERIC_ITEM_PACK.name`) in
    `PUT /settings`'s body instead of an empty `defaults`, and
    `_FakeTransport`'s `_update` action now models the real
    create-with-upsert-vs-script-bump distinction (mirroring
    `_fake_config_opensearch.py`'s `FakeConfigOpenSearch.update`).
    Red-then-green: `test_every_scoped_route_stays_inside_the_bound_project`
    failed with `500 ... KeyError` for both project orderings against
    the unfixed fake, once the route body change alone landed.
  - **Not addressed, left as documented (minor 1):** `name@rev` pinning
    is still a no-op -- explicitly deferred to W3 in the original W2
    commit message; out of scope for this pass per the brief.
- **W2 review fix pass (2026-09-27).** Addresses the independent W2
  review's 5 blockers and 7 majors (`w2_review_2026-09-27.md`):
  - **B1** the real worker never held a runtime per project. The
    producer loop now iterates `project_registry.active_projects()`
    every cycle, binding each in turn (`_sync_project_runtime`) so each
    project's `ConfigStore` and `RegionRuntime` are built/refreshed
    under that project's own context. `ProjectNotBound` is never
    suppressed -- store creation only ever happens inside a real
    `bind_project(record)`. Every per-item stage (`stage_a_consumer`,
    `stage_a_vlm_visible`, `stage_a_sam_consumer`, `stage_b_combined`)
    now resolves `rt = _rt_for(t)` (raises
    `RegionProfileNotConfiguredError`, caught by the stage's own
    exception handler as a drop-and-retry, for a project with no
    runtime yet) instead of reading process-wide `detector`/`segmenter`/
    `ocr_recognizer`/`vlm`/`profile`/`pack`/`text_rules` closure
    variables. `RegionDetector`/`PaddleOcrTextRecognizer`/
    `SegmenterClient`/`VlmLabeler` are passed into `build_runtime` as
    parameters (never imported fresh), so a real
    `test_two_project_worker_alpha_activation_swaps_alpha_only` test
    drives `worker.run()` with two real projects end to end and
    confirms alpha's detector-construction count increases on an
    alpha-only activation while beta's stays put.
  - **B2** pinned mode could never swap past the first cycle
    (`refresh()` only staged `pending_snapshot`; the check compared
    `store.current`, which pin_active() alone moves). `maybe_hot_reload`
    now reads `pending_snapshot or current`, and `quiesce_and_swap`
    pins strictly between the drain and the build.
  - **B3** the store silently ended up in `live` mode in a `--project`
    deployment (an earlier default-mode `get_config_store()` call
    stuck). The store is now always created pinned inside
    `_sync_project_runtime`, the first thing to touch it for a given
    project. The writer's `out_q.task_done()` no longer fires at
    dequeue time -- it fires once per item inside `_flush()`, only
    after that item's write actually completed, so `quiesce_and_swap`'s
    drain (`out_q.join()`) is now a real guarantee that every
    old-runtime item is durably written (and stamped with the store
    state that was current when it was flushed) before the swap
    proceeds.
  - **B4** a pack activation rebuilt with the env/file pack
    (`resolve_prompt_pack`) instead of the activated one. Both the
    initial build and every swap now resolve via `active_prompt_pack`.
    `profile_revision`/`pack_revision` are computed from the resolved
    object's own name matching the activation ref (`_revision_for`), so
    a fallback to the env default never inherits a stale revision.
  - **B5** the snapshot could pair a fresh revision (read via realtime
    `GET`) with a stale near-real-time `_search`. `_load_snapshot` and
    `_next_revision` now force `indices.refresh(index)` before
    searching. `tests/curation/_fake_config_opensearch.py` gained
    `NearRealTimeConfigOpenSearch`, a fake that actually models the lag,
    reproducing the reviewer's probe #8 as a real red-then-green test.
  - **M1** `runtime:detection_worker:<host>` docs are now written (once
    per project, throttled to 60s, immediately on the first sync of a
    project) via `upsert_project_runtime_doc`.
  - **M4** the API's background poll loop (`_poll_all_active_projects`)
    now fans out over every active project's own store each tick,
    not just the one bound at lifespan startup.
  - **M5** `clone_settings`'s `activations` axis now refuses a target
    that already has its own active pack/profile up front
    (`target_not_empty`, before any write), and additionally maps a
    `RevisionConflictError`/`ActiveConflictError` from the write itself
    to a structured 409 as defense in depth.
  - **M6** the settings bridge now resolves a stored pack/profile's own
    current revision before activating it (never `None` for a real
    stored config), and `_axis_ref` no longer coerces a genuinely-`None`
    revision (an env/file id) to `0` -- two processes reading the same
    activation now agree on its revision.
  - **M7** `text_hint_on` (plus `vlm_available`, `item_text_enabled`,
    `item_text_min_conf`) moved onto `RegionRuntime`, computed fresh in
    `build_runtime` from the runtime's OWN profile/segmenter -- a swap
    to a profile with different text-hint settings no longer keeps the
    old gate.
  - **Cropwright W3 UI (C2/Q5).** `ActiveConfigResponse` gained
    `source` (`'stored' | 'env' | 'off'`), `activated_at` and
    `applied: list[AppliedRuntime]` per any_domain_plan.md §7.2/§7.3
    (`AppliedRuntime` is new). No route serves this yet (W3/W4 land the
    CRUD routes); this is the shared model Cropwright's contract already
    expects. Contracts regenerated.
  - **Not done, recorded as remaining work (M3): since closed.** At the
    time of this pass, the `op_global_configs` global store (for W9
    endpoints / `local_vlm:desired`) did not exist yet and
    `ConfigStore`/`get_config_store` were project-scoped only. Built by
    W2 review M3 (2026-09-27) -- see the `op_global_configs` entry under
    Added, above.
  - **Minors not addressed: four of five since closed.** At the time of
    this pass: `name@rev` pinning was still a no-op; `GET /settings`
    hid `detection_profile: off`; the worker stamped `vlm_prompt_pack`
    even when no VLM ran; `registry_reclassify.py` had a docstring/
    behavior mismatch; and `_clone_activations`'s
    `except (NotFoundError, KeyError)` test-double accommodation was
    unchanged. The W2-finish minors pass (above) closed all of these
    except the first: Minor 4 (`detection_profile: off`), Minor 5
    (`vlm_prompt_pack` gating), Minor 6 (`registry_reclassify.py`
    docstring) and Minor 3 (the `except` accommodation, reversing this
    pass's "too risky" call). **Still open, deferred to W3 by design:**
    `name@rev` pinning remains a no-op.
- **Docs site: one-line installer.** New `getting-started/installer` page
  (tiers, `--unattended`, verifying `SHA256SUMS` with integrity-not-
  authenticity wording, the Cropwright LAN default and `--local-only`,
  OpenSearch heap sizing, upgrade / rollback / uninstall, exit codes).
  `quick-start` now leads with the installer, with install-from-source below;
  `deployment/security` covers LAN access.
- **Installer docs.** README Quick Start is now the one-line installer
  (tiers, `--unattended`, verifying `SHA256SUMS`, the LAN/Cropwright
  network decision), with "Install from source" below it. `INSTALLATION.md`
  documents every installer flag and consent variable, upgrade / repair /
  rollback / uninstall, offline `--release-dir` bundles, OpenSearch heap
  sizing and troubleshooting by exit code. `SECURITY.md` states that release
  checksums prove integrity, not authenticity. Static tests pin the network
  wording and that every `--help` flag is documented.

### Changed

- **OpenSearch heap is sized from host RAM in one place.** New
  `scripts/lib/opensearch_heap.sh` (`opensearch_heap_for_host`: RAM/8,
  clamped to 1-8 GB; `opensearch_shard_budget`) is used by both
  `setup-openprocessor.sh` and `scripts/lib/config.sh`. `config.sh` no
  longer takes the heap from the GPU profile, keeps an `OPENSEARCH_HEAP`
  the user already set on a forced regeneration, and its compose override
  interpolates `${OPENSEARCH_HEAP}` instead of a baked value. The
  installer summary prints the heap and the soft shard budget (heap GB x
  `OP_SHARDS_PER_HEAP_GB`, new advanced knob, default 20).

### Fixed

- **P3F finish pass 4 (2026-09-27).** Closes the pass-3 confirmation
  re-review's two remaining small items (F1, F2) plus a nit (n-f):
  - **F1 (the important one -- a genuine data-loss bug under the real
    production topology)**: pass 3's `delete._FINISH_IN_PROGRESS` guard
    is per-WORKER-PROCESS only, and `yolo-api` runs `--workers=32`. A
    retried DELETE that lands on a different worker (31 times out of 32
    in production) had its own, empty copy of that guard and could not
    see that a finish for the same slug was already running elsewhere.
    The review's cross-worker probe showed the exact failure: finish A
    timed out on its drain wait and rolled the record back to `active`,
    while finish B -- on the simulated second worker, unaware of A --
    went on to unload the project's models and delete all 7 of its
    indexes anyway, refusing only at the very last step (the tombstone
    write), by which point the data was already gone. Fix:
    `delete_project_finish` now claims exclusive ownership of the finish
    with a real cross-process primitive, right after the drain succeeds
    and before the first irreversible step (model unload) --
    `_refetch_for_write(expect_status='deleting')` followed by an
    OCC-guarded `write_record`. A peer finish that already moved the
    record off `deleting` (e.g. a sibling's rollback) makes this claim
    raise 409 `invalid_transition` before anything destructive runs; two
    finishes whose claim reads race each other resolve via ordinary
    OpenSearch document-version OCC (`RevisionConflictError` -> 409
    `revision_conflict`). This works across all 32 worker processes
    because it is backed by OpenSearch's own document versioning, not an
    in-memory set any one process can see. The now-inaccurate
    "process-wide" wording describing the pass-3 guard (`delete.py`,
    `_FINISH_IN_PROGRESS`'s docstring, and this file's own pass-3 entry
    above) is corrected to say what it actually protects: one worker
    process, not the deployment.
  - **F2 (known gap, documented + best-effort cleanup)**: a losing
    resurrection attempt -- a create that loses the MA1
    `expect_status='building'` race on its final `active`/`failed` write
    because a concurrent stale-`building` DELETE won and tombstoned the
    slug first -- can leave up to 7 freshly created
    `op_prj_<slug>__*` indexes unreachable under a now-retired slug
    (needs a create running past `_BUILDING_STALE_SECONDS`, 120s, with a
    DELETE landing inside that exact window; rare, and it costs only
    shards, never a correctness bug). This was previously silent.
    `create_project` now logs `project_create_orphaned_after_delete`
    with the exact orphaned index names whenever this fires, and
    best-effort deletes them itself (any failure to do so is logged and
    swallowed -- this is cleanup, not a correctness path) since the
    retired slug can never own them again anyway.
  - **Nit (m5 job.json label parsing)**: `_train_job_label` (`busy.py`)
    guards against a `job.json` that is valid JSON but not an object
    (e.g. a bare list) -- it used to call `.get(...)` unconditionally and
    raise `AttributeError`, failing the busy preflight (and with it
    delete/archive) for a hand-edited or corrupted `job.json`. Now
    treated the same as missing/unreadable: falls back to the job id.

- **P3F finish pass 3 (2026-09-27).** Closes the "MERGE AFTER FIXES"
  re-review's two majors and its m-a path-escape gap:
  - **MA1**: a status-transition write now re-validates the status it
    still owns, not just the storage-level OCC token. `_refetch_for_write`
    takes an `expect_status` argument and raises 409 `invalid_transition`
    if a fresh re-read is no longer in that status -- applied to create's
    `active`/`failed` writes (`expect_status='building'`) and
    `delete_project_finish`'s drain-timeout rollback and tombstone
    (`expect_status='deleting'`). Without this, a re-read taken
    immediately before a write always has a trivially-current seq/term
    (nothing else was writing at that exact instant), so OCC alone never
    caught a slow create's late `active` write resurrecting a slug a
    stale-building delete had already tombstoned. `delete_project` itself
    now reads the record ONCE (`_get_mutable_record`) and runs every
    precondition check plus the write against that same read's seq/term,
    instead of checking against a possibly-stale registry snapshot and
    then re-reading fresh only at write time. A new `delete._FINISH_IN_PROGRESS`
    guard (plus a router-level `_BACKGROUND_DELETE_TASKS` keyed by slug)
    also ensures only one `delete_project_finish` genuinely runs to
    completion per slug at a time -- **within one worker process**. As
    pass 4 below found, this guard is per-worker-process only and does
    NOT protect across `yolo-api`'s `--workers=32`; the real cross-process
    fix landed in pass 4.
  - **MA2**: `delete_project_finish`'s model-unload step (and
    `dry_run_delete`'s `promoted_models` report) now enumerate EVERY
    model a project owns (`_owned_models`, keyed on
    `promote.json.project`), not just the `shared=True` subset
    (`_shared_model_users`, now used only for the `in_use` refusal). A
    project's own models -- private ones included, the common case --
    are always unloaded on a normal delete; `force` only bypasses the
    `in_use` 409 for the shared subset, never whether unload runs.
  - **m-a**: the delete path-escape guard (m1, previous pass) covered
    only `train_jobs_dir`/`autolabel_dir`. The other 6 of the project's
    8 dirs still accepted `path == shared_root` itself (a corrupted
    resources record pointing at the multi-project root could wipe every
    sibling project's dir tree). One guard
    (`_require_project_scoped_path`) now covers all 8, each requiring a
    strict `<shared_root>/<slug>`-rooted path, always raising
    `path_escape`. Path validation (`_validate_delete_paths`) also now
    runs as a preflight in `delete_project_finish`, before the drain
    wait and the irreversible index delete -- previously it ran only
    inside dir removal, itself after indexes were already gone, so a
    `path_escape` left the record wedged `deleting` forever.
  - **m5 (partial, from the prior pass)**: a train job's `JobRef.label`
    is now its submitted `mlflow_run_name` (read from the companion
    `<job_id>.job.json`) when one was set, falling back to the internal
    job id only when it wasn't -- documented explicitly rather than
    always silently treating the job id as a human label.

- **P3F finish pass 2 (2026-09-27).** Closes every item the P3 re-review
  still marked open (verdict FIX-FIRST):
  - **M4 retry**: a re-issued `DELETE ?confirm=<slug>` on a record already
    `deleting` (a prior finish attempt's index or model-unload step
    failed) now answers 202 and re-triggers the finish, instead of 409
    `invalid_transition`.
  - **N1**: a `building` record left by a mid-create failure no longer
    wedges forever. `create_project` catches a failure in its own initial
    `write_record` (distinguishing a genuine storage-level slug conflict,
    propagated untouched, from its own `bump_revision` failing after the
    doc landed, which now flips the record to `failed`). A delete-side
    escape hatch also allows deleting a `building` record whose
    `updated_at` is stale (>120s); a fresh one still 409s.
  - **B2(a) residual**: `create_project` now calls `registry.refresh_strict()`
    (raises) right after the `building` write, and verifies every one of
    its own indexes actually exists before ever writing `active` --
    `_ensure_indexes` is itself fail-open, so refresh_strict alone did
    not close the gap that let a live create return `active` with zero
    real indexes.
  - **M5 step 4**: `delete_project_finish` now unloads the project's own
    promoted, shared models via P2's `unload_triton_model` primitive
    (after the drain wait, before index deletion); `dry_run_delete`
    reports them in `promoted_models` instead of a hardcoded `[]`.
  - **B2(b)**: the `FakeLifecycleOpenSearch`/`_noop_ensure_indexes` test
    stub across `tests/projects/*` now really creates the bound
    project's indexes (`fake_ensure_indexes`), so `create_project`'s
    index-verification check has real state to check, and a genuine
    `indices.create` failure (simulated) is proven to still end the
    create `failed`.
  - **Minors**: m1 (the delete-path directory guard for
    `train_jobs_dir`/`autolabel_dir` was checked against a root derived
    from the same path, which could never refuse anything -- now guards
    against the real shared root with a `path_escape` refusal), m2 (every
    status-transition write rebuilds its doc from a fresh read, not a
    stale closure snapshot, so a concurrent write landing during a
    delete's up-to-60s drain wait is no longer silently discarded), m5
    (`JobRef.started_at` is now a real timestamp or `null`, never an
    always-`''` filler), m7 (the 10s capacity cache is now busted on
    every create/delete), m8 (heap sum excludes non-data nodes; the warn
    message no longer rounds 0.5 GB down to "0 GB"), m10 (dry-run index
    counts report `null`, not `0`, when uncountable). m4 (cross-document
    races on `_last_active_check`) and m12 (`GET /projects`'s per-project
    `validated_count` N+1) are documented as deferred, not fixed --
    both need infra (distributed locking; a cross-index aggregation the
    test fakes don't model) this pass does not add.
- **P3 review fix pass (2026-09-27).** Addresses the independent P3 review's
  blocker and majors:
  - M1: `POST /projects` create is now storage-OCC-safe (`op_type='create'`);
    a concurrent create of the same slug 409s `slug_taken` for the loser
    instead of silently overwriting.
  - M7 / m9: every clone-on-create refusal (unknown axis, clone into itself,
    a source that is not `active`/`archived`) now runs *before* the first
    write, so a refused clone burns no slug, creates no indexes and leaves
    no `failed` record. Clone-into-itself is a clean 422 `combine_invalid`,
    not a 500 `SameFileError`. New error code: `clone_source_not_ready`.
  - M2: a read-only bind (archived project, or a stale registry) now
    refuses every non-safe HTTP method at bind time (409 `project_archived`
    / `project_read_only`) before the route handler runs, covering
    file-backed writes the OpenSearch guard never saw.
  - M6: `tests/curation/test_cross_project_leak.py`'s `leak_env` now seeds
    the shared `op_projects` registry doc, so the leak sweep's lifecycle
    mutations (PATCH/archive/unarchive/clone_settings) exercise a real
    write behind the real guard instead of 404ing before ever reaching it;
    added a create-then-real-delete pass asserting other projects' data is
    untouched.
  - Fixed the test suite's process-wide default project registry stub
    (`tests/conftest.py`) so it is never reported `stale` by M2's new
    read-only gate -- it is a deliberately frozen, authoritative-for-tests
    snapshot, not an instance that fell behind.

### Added

- **W2 finish pass (config store worker wiring, glue G1).**
  `scripts/curation/worker/runtime.py` gains a real `build_runtime`
  (extracted, testable Triton/segmenter/OCR/VLM construction),
  `RuntimeHolder` (one `RegionRuntime` per project slug -- activating a
  profile in one project never touches another's holder entry, backed
  by the config store's existing per-slug `ConfigStore` isolation), and
  `quiesce_and_swap` (drains the given queues, then rebuilds). The
  detection worker's bulk writer (`scripts/curation/worker/bulk_writer.py`)
  now stamps `RegionFields.profile`/`profile_revision` and
  `vlm_prompt_pack` on every region write -- the 4th (worker-side) stamp
  site, alongside the three route-level ones. `CLONEABLE_AXES` gains
  `activations`: cloning a project now optionally copies the source's
  active prompt-pack/region-profile config body and activation into the
  target (`src/services/projects/clone.py::_clone_activations`).
  `tests/curation/test_worker_hot_reload.py` (new) covers
  `RuntimeHolder`/`config_wants_swap` project isolation, `build_runtime`,
  `quiesce_and_swap`, and the write-path stamping (including a
  store-activated profile's revision vs. an env-registered profile's
  `None`); `tests/projects/test_clone_activations.py` (new) covers the
  clone axis. `test_folded_roles_by_id_only.py`,
  `test_configs_mapping_union.py` (including the "6 distinct indexes"
  glue-G1 check) and `test_axis_ids.py` were already present on this
  branch and verified green.
  **Producer-loop wiring (follow-up).** `build_runtime` now takes its
  four heavy-IO constructors (`region_detector_cls`, `ocr_recognizer_cls`,
  `segmenter_cls`, `vlm_cls`) as parameters instead of importing them
  fresh, so `runner.py` passes its own module-level names
  (`RegionDetector`, `PaddleOcrTextRecognizer`) and the
  `region_worker_main` shim's (`_wkr.SegmenterClient`, `_wkr.VlmLabeler`)
  -- the exact names `test_region_worker.py`/`test_region_text_worker.py`
  monkeypatch, so a rebuild honours the patch on every call, not just
  the first. `RuntimeHolder` now tracks synced `AxisRef` pairs
  (`get_synced_refs`/`set_synced_refs`) separately from a runtime's own
  always-populated `profile_ref`/`pack_ref`, and a new
  `maybe_hot_reload(...)` is the producer loop's per-cycle check: it
  refreshes the project's store and only drains + rebuilds when the
  store's served `(active_profile, active_pack)` pair actually differs
  from what was last synced -- never on object identity, never every
  cycle. `runner.py`'s producer loop calls it once per fetch cycle,
  reassigning the `profile`/`pack`/`detector`/`segmenter`/
  `ocr_recognizer`/`text_rules`/`vlm`/`item_text_enabled` closure locals
  via `nonlocal` when it returns a runtime. `test_worker_hot_reload.py`
  gained `test_build_runtime_uses_the_passed_in_constructors_not_fresh_imports`
  and `test_maybe_hot_reload_never_swaps_when_activation_is_unchanged`
  (asserts a constructor's call count stays at 1 across three
  no-activation-change cycles). All 62 targeted worker tests
  (`test_region_worker.py`, `test_region_text_worker.py`, and five other
  worker suites) pass with the wiring live -- no monkeypatch bypass, no
  per-cycle swap spam.
- **P3 finish pass, Cropwright backend asks (2026-09-27).** `GET
  {prefix}/models/status` now serves `owned: bool` (this route's own
  ownership check, never inferred client-side from `project`) and
  `sharing_revision: int | None` (only for an owned entry -- the value
  `PUT .../sharing` needs as `expected_revision`) on every entry; a
  foreign shared entry is served `unloadable: false`. `GET {prefix}/pause`
  now also reports `paused_by: list[str]` (`'project'` / `'gpu_training'`)
  and `reason: str | None` for the global GPU/training claim
  (`gpu_arbiter.read_training_lock`); `ProjectSummary.paused` lets `GET
  /projects` render a per-row paused chip with no extra reads.
  Pause/resume now publish `project.paused` / `project.resumed` on the
  global event stream (BA-P2-1, BA-P2-2, BA-P2-4, BA-P2-5, BA-P2-7).
- **P3 finish pass, final merge.** Merged `cutover/projects-workers`
  (through `fix(projects): refresh detection-worker liveness on a
  timer`) into `cutover/projects-lifecycle`: the detection-worker
  fairness scan now re-reads its liveness file on a timer instead of
  once at process start, plus a per-project worker-runtime regression
  test. No conflicts; `cutover/projects-foundation` had not moved past
  what was already merged. Full suite (4287 passed, 5 skipped),
  pre-commit, and contract generation all verified green post-merge.
- **P3F finish pass (projects lifecycle).** `delete`/`archive`'s busy
  check now runs through `src.services.projects.busy.running_jobs`
  (§5.4's real per-project job inventory) instead of a bespoke file
  scan; the 409 `project_busy` body carries typed `JobRef` objects
  (`kind`, `kind_label`, `id`, `label`, `started_at` -- Cropwright rev-3
  delta 11), not raw ids. `ConfigErrorDetail.jobs` is now
  `list[JobRefWire] | None`.
- Delete's §5.5 shared-promoted-model guard: a project that owns a
  model opted into cross-project sharing (`promote.json.shared`) is
  refused (409 `in_use`) unless `force=true`, which proceeds and logs
  `project_delete_forced_past_shared_models` distinctly. **Known gap**:
  the *dependent project* list this returns is the project's own shared
  model names, not consumer slugs -- there is no reverse index of
  "which project actually uses model X" yet (needs the not-yet-landed
  W4 profile-CRUD wave; see the `TODO(W4/profile_validation)` already in
  `_models_sharing.py`).
- `registry.write_record` raises `RevisionConflictError` on a losing
  OCC race (`if_seq_no`/`if_primary_term` stale); `lifecycle.write_record`
  translates that into the API's 409 `revision_conflict`, so a second
  concurrent writer never silently clobbers the first.
- `ProjectRegistry.stale`: true right after the most recent
  `ensure_fresh()` failed. The request binder (`_project_deps.py`) now
  binds read-only whenever the registry is stale, not just when the
  cached status is `archived` (P1R minor 10: a project flipped to
  `deleting` while OpenSearch is flaky must not bind writable off a
  stale snapshot).
- `src/services/projects/clone.py`: `clone_settings`/`clone_settings_into`
  split out of `lifecycle.py` (700-LOC ratchet); re-exported from
  `lifecycle` for existing callers.
- `ensure_region_class()` now also runs at the end of `create_project`,
  and inside `clone.py`'s `_apply_clone` whenever `'classes'` was not
  one of the cloned axes -- `bootstrap.py`'s startup seed only ever
  covered projects that existed when the process booted, so a project
  created (or cloned without its classes) afterward had an empty
  registry until the next restart.
- Confirmed already-correct and covered with new regression tests:
  delete's 202/background-completing shape (delta 10), and the
  registry's `search_after` pagination past OpenSearch's 1000-hit
  default result window (P1R minor 4).
- `GET /curation/projects/{project}/models/status?include_other_projects=true`
  also lists other projects' promoted models whose owner shared them
  (§5.5 #3). Every Triton entry now carries `project` (owner slug, null
  for base models), `shared` and `class_mapping: {mapped_count,
  unmapped}` (null for a model with no class list); external entries
  carry `project: null, shared: false, class_mapping: null`.
- `GET /curation/projects/{project}/models/{name}/class_mapping`: the full
  name mapping of a model onto the bound project's registry (`model`,
  `model_project`, `project`, `entries[{model_id, model_name, class_id,
  class_name, match}]`, `unmapped`, `not_covered`, `labels.match`), 404
  `model_not_found` for another project's unshared model (Cropwright
  delta 8).
- **Cross-project model sharing (§5.5, owner D1).** New
  `src/services/training/model_classes.py`: `model_classes()` reads a
  model's own classes from `promote.json.classes` (model order), else
  `labels.txt`; `model_class_mapping()` matches a model's classes onto
  the *consuming* project's registry by name (exact, then
  case-insensitive) -- runs for every model, own-project included, so a
  class renamed since training shows up as unmapped there too. Never a
  raw model id crosses a project boundary.
- `PUT /curation/projects/{project}/models/{name}/sharing` -- owner-only
  opt-in/opt-out (404 for a non-owner), optimistic concurrency via
  `promote.json.sharing_revision` (409 `revision_conflict`). The
  used_by/in_use cross-project detector-usage scan is a documented
  `TODO` (needs W4's per-project `DetectionProfile` read, not merged
  here); unsharing is never refused yet.
- `POST /curation/projects/{project}/pause`, `POST .../resume`, `GET
  .../pause` -- the write side of the `pipeline_paused.flag` file
  sentinel the multi-project workers already read.
- `src/services/projects/busy.py`'s `_detection_worker_inflight` reads
  the real per-project `runtime_detection_worker_<host>.json` liveness
  files `fairness.py` writes, instead of a `[]` stub.
- `triton_promote.py`'s `promote()` now writes `promote.json.classes`
  (== `labels.txt`, model order), `shared` (preserved across a
  re-promote) and `class_remap_source`.

### Fixed

- Bake-off queue docs (`docs/CURATION.md`, `env.template`, `bakeoff.py`,
  `bakeoff_runner._pending_job_files`) described
  `$OP_STATE_DIR/bakeoff_jobs` / `OP_BAKEOFF_JOBS_DIR` as the router's
  queue. Every project, `default` included, queues in
  `$OP_STATE_DIR/projects/<slug>/bakeoff_jobs`; the evaluator must watch
  `$OP_STATE_DIR/bakeoff_jobs` on the API's state-dir path to find them.
- `PUT .../models/{name}/sharing` answers its 404s through `api_error`
  (`{"detail": {"error": "model_not_found", "message", "project", ...}}`)
  instead of a bare string detail.
- `PUT .../models/{name}/sharing`'s revision check is atomic: the
  read-compare-write of `promote.json` holds a per-model `flock`
  (`job_lock.exclusive_file_lock`, new blocking sibling of
  `exclusive_start_lock`) and writes via temp file + rename
  (`src/services/training/promote_json.py`). Two concurrent PUTs on the
  same `expected_revision` now give one 200 and one 409
  `revision_conflict` instead of two 200s. A re-promote takes the same
  lock and keeps `sharing_revision` (it used to drop it back to 1).
- `src/services/projects/busy.py`'s `running_jobs()` now reports running
  probe, item-scores, selection and viz jobs (each module's own
  `state.json` + heartbeat busy rule, read for the given project), so a
  P3 delete/archive busy check cannot pass while one runs. A detection
  worker liveness file older than the worker heartbeat window
  (`worker_liveness.DEFAULT_MAX_AGE_S`) no longer counts as busy forever.
- `/train/preflight`, `/train/start` and `/train/start_campaign` refuse a
  `dataset_export_dir` outside the bound project's `export_root` with 422
  `{"detail": {"error": "export_outside_project", ...}}`, before any check
  reads the export; `force=true` does not bypass it. Previously another
  project's manifest, registry and label counts were read back into the
  report, and `start?force=true` queued the job.
- Merged the finished `cutover/projects-foundation` (P1) twice (once
  before, once after its final review-resolution pass): resolved P1's
  worker-script conflicts in P2's favour (already multi-project) and
  P1's guard/registry/context APIs in P1's favour, per R-6.
- Adapted to P1's `default` refactor (an ordinary registered project,
  `resources_for_new`-built, no env-derived special case):
  `gpu_arbiter.py`'s train-jobs-dir/bakeoff-jobs-dir resolution, the
  many job/status/manifest/heartbeat test fixtures that assumed an
  unnested default jobs dir, and `_project_owns_model`'s one deliberate
  exception (`default`'s `model_prefix` stays empty, unlike every other
  project, so pre-projects/core-pipeline models keep resolving as
  default's own).
- `scripts/curation/worker/runner.py`'s multi-project registry
  discovery opened a second, unmockable `AsyncOpenSearch` straight from
  `--opensearch`, so every region-worker end-to-end test silently
  discovered zero projects and processed nothing; now reuses the
  already-built (patchable) client.
- `GpuArbiterConfig.bakeoff_jobs_dir`'s `default_factory` read the
  *bound* project's config, which raises `ProjectNotBound` at API
  startup (before any request binds one) and silently killed the
  reconcile-loop task; reads `default`'s own resources directly instead.
- Adapted P1's cross-project leak sweep's autolabel fixture to P2's
  actual (already per-project-function, no module constants)
  `autolabel/job.py`, and registered `preflight_scan._scan_cache` with
  the sweep's process-cache-clearing fixture.
- P2 review fixes (`projects_p2_review_2026-09-27.md`): the GPU arbiter's
  `bakeoff_active()` now sees a bake-off queued in any project (it only
  watched `default`'s dir and restarted the GPU services under another
  project's running bake-off); the API reads `.trainer_capabilities.json`
  from the trainer's watch root, not the bound project's nested jobs dir
  (where nothing writes it); `_project_owns_model` refuses a model whose
  `promote.json` names another project, so `default` cannot inherit a
  project's models when it drops out of the registry snapshot. The route
  sweep no longer exempts 14 routes from its isolation checks.

### Changed

- **Merged the three projects-lifecycle branches (checkpoint 1: merges +
  adapt only).** `cutover/projects-foundation` (P1, default-is-an-
  ordinary-project + no unscoped alias) and `cutover/projects-workers`
  (P2, multi-project workers/busy.py/fairness runner) merged into
  `cutover/projects-lifecycle` (P3, project lifecycle API). Re-added
  `registry.get_record_with_seq`/`write_record` (P1 dropped them with
  `default_project_record`; P3's lifecycle.py still needs OCC-guarded
  writes, now delegating `bump_revision` to `bootstrap.py`'s OCC
  version). `lifecycle._get_mutable_record` no longer synthesizes a
  default record from env -- a missing registry doc is a genuine 404.
  `_project_owns_model` (model unload/status) no longer assumes
  `default`'s `model_prefix` is `''`; it's `'default__'` like any
  project's, so an unprefixed name (core pipeline models, pre-project
  promotes) is owned by `default` specifically rather than by every
  project. Registered P3's five lifecycle mutations (archive/unarchive/
  clone_settings/PATCH/DELETE) in the cross-project leak sweep's
  request-body and unbound-by-design tables.
- **Triton model names are env-overridable settings, not literals**
  (`TritonModelConfig` in `src/config/settings.py`): `FACE_DETECT_MODEL`,
  `ARCFACE_MODEL`, `CLIP_IMAGE_MODEL`, `CLIP_TEXT_MODEL`, `OCR_DET_MODEL`,
  `OCR_REC_MODEL` now read from `os.environ` like `YOLO_MODEL` already
  did, plus two new fields, `OCR_PIPELINE_MODEL` and `PE_IMAGE_MODEL`/
  `PE_TEXT_MODEL`. `triton_client.py`, `fast_face_client.py`,
  `pe_encoder.py` and `scripts/curation/bakeoff/sample.py` now read these
  instead of hardcoding the model name. Documented (commented, advanced)
  in `env.template`.
- **One probe-architecture registry.** `PROBE_ARCHITECTURES` (renamed
  from the private `_PROBE_ARCHITECTURES`) in
  `src/services/curation/probe_models.py` is now the single source of
  truth, imported by `scripts/curation/run_probe.py`,
  `src/services/curation/probe_predictions.py`,
  `src/services/curation/probe_job.py` and `src/routers/curation/probe.py`
  instead of each redeclaring its own copy of the tuple.
  `start_probe_job` now rejects an unknown `architecture` immediately
  (`ValueError`, `422` at `POST /probe/run`) instead of only failing deep
  inside the background task.

### Removed

- `opensearch_heap` from the GPU profiles (`config_templates/profiles/*.json`)
  and `PROFILE_HEAP` from `scripts/lib/gpu.sh`: the heap is a host-RAM
  fact, not a GPU fact.
- **COCO special-case in class-name resolution.** `class_names.py`'s
  `_STOCK_COCO_MODEL_NAMES` fallback (borrowing COCO's vocabulary for the
  stock YOLO11 detector names if `labels.txt` was ever missing) is gone —
  both stock detectors already ship their own `labels.txt`, so this was
  dead safety net that violated the class-identity invariant (names come
  from the model's own labels, never another model's).

### Changed

- **Project lifecycle finish pass (P3 binding inputs).**
  - `DELETE /curation/projects/{project}` documents typed responses:
    200 `DeleteDryRunResponse` (dry run) and 202
    `ProjectLifecycleResponse` (accepted). `ProjectsResponse.capacity` is
    the typed `ProjectCapacityWire` (was an untyped object).
  - Every projects-route error is the typed `ApiErrorResponse`
    (`{detail: ConfigErrorDetail}`), now in the OpenAPI contract;
    `ConfigErrorDetail.capacity` is `ProjectCapacityWire`, so a 409
    `shard_budget_exceeded` carries the full capacity block on the wire.
  - `ProjectSummary` serves `archivable` (status `active`) and
    `unarchivable` (status `archived`). Archive and unarchive refuse any
    other status with 409 `invalid_transition` (new error code;
    `detail.project_status` / `detail.action` name what was refused), and
    `clone_settings` refuses a non-active target the same way.
  - `POST /projects/{project}/clone_settings` checks status, revision,
    axes, source and target emptiness before writing anything and bumps
    the revision only after the copy; a refused clone never changes the
    revision (it used to bump it first, via PATCH).
  - `counts.validated` (items with `class_validated: true`) is computed
    on every route that serves project counts (list, get, lifecycle
    envelopes, `/stats`) and is `null` on all of them when it cannot be
    counted. `/stats` used to count a `label_validated` field no writer
    sets and served 0 on failure.
  - Deleting `default`: the dry run answers 200 with
    `blocking: ["project_protected"]`; a real delete is 409
    `project_protected` with or without `confirm`/`force` (it used to be
    422 `confirm_mismatch` without `confirm`).
  - The last-active-project rule is one helper used by the delete dry
    run and the real archive/delete guards: only other `active` projects
    count (the dry run used to count archived ones, the guards counted
    building/failed/deleting ones).
  - A malformed project slug in any `/curation/projects/{project}...`
    path is 404 `project_not_found`, not a 422 validation error.

### Fixed

- **Installer review round-3 follow-ups (s1-s5).**
  - The install summary no longer claims "every port is bound to
    127.0.0.1" when Cropwright is on the LAN; it names Cropwright as the
    exception.
  - A specific non-loopback `--bind <ip>` now narrows Cropwright to that
    interface instead of leaving it on `0.0.0.0` (`--local-only` still wins).
  - `build_deploy_bundle.sh` stages Cropwright's release files into
    `<out>/cropwright/<tag>/` when given `CW_RELEASE_DIR` (checked against
    `cropwright.lock`), so a `--release-dir` install of the cropwright tier
    is offline. Without them the installer now says it is fetching Cropwright
    from the network instead of doing so silently.
  - An `images.lock` line whose repo differs from the one
    `scripts/lib/image_keys.sh` names for that key is refused (exit 7, nothing
    pulled). This is a consistency check against a release-script mistake,
    not an authenticity check.
  - `--rollback` restores the newest backup of a *different* version, so a
    same-version re-run after an upgrade no longer makes rollback land on the
    version already installed.
- **Trainer capabilities are read from the trainer volume root.** The
  trainer writes `.trainer_capabilities.json` once at `OP_TRAIN_JOBS_DIR`
  (it serves every project), but preflight's `trainer_gpus` check and the
  heartbeat-based reachability probe read it from the bound project's
  `train_jobs_dir` (`.../projects/<slug>/`), so every project saw "no
  capabilities file" and GPU-scoping could never block. Both now read
  `src.config.projects.trainer_jobs_root()`.
- **Bake-offs are per project end to end.** The GPU arbiter only watched a
  flat `<state_dir>/bakeoff_jobs` (`GpuArbiterConfig.bakeoff_jobs_dir`)
  while the router enqueues into each project's own
  `projects/<slug>/bakeoff_jobs`, so a queued bake-off never kept GPU
  containers stopped. `bakeoff_active()` now scans every project's queue
  (`gpu_arbiter.all_bakeoff_jobs_dirs()`); `GpuArbiterConfig.bakeoff_jobs_dir`
  and the `OP_BAKEOFF_JOBS_DIR` / `OP_BAKEOFF_OUT_DIR` settings are
  removed. Results live in `<project bakeoff_jobs_dir>/out` for every
  project (`default` included), and `prune_training_runs.py` prunes only
  the bound project's results instead of every project pruning the one
  shared `bakeoff_out` dir. The post-export prune pins exports from the
  project's own training/bake-off job dirs, not flat env roots no job is
  written to, so a queued training run's export is never pruned.
- **`SegmenterClient.source_name` has no default.** The constructor no
  longer defaults to `source_name='sam3'`; every caller (the worker
  runner, tests) passes the active profile's `segmenter_name` explicitly,
  so a non-default segmenter name can never be silently mislabeled as
  `sam3` in stored candidate provenance.

### Added

- **Projects foundation (P1).**
  `src/config/projects.py` (`ProjectRecord`/`ProjectResources`,
  `resources_for_new`/`new_project_record`, slug validation),
  `src/config/project_context.py` (`ContextVar`-based `BoundProject`,
  `current_project()`/`bind_project()`/`set_bound_project()`,
  `bind_process_project()` for script entry points,
  `run_in_executor_bound()`, `project_jobs_dir()`, `project_env()`), and
  `src/services/projects/` (`registry.py`: the `op_projects` index
  snapshot, revision-gated `ensure_fresh()`/`poll_loop()`, exactly the
  stored records; `bootstrap.py`: idempotent `default` project create; `guard.py`: transport-level
  OpenSearch project guard — `CrossProjectAccess`/`ProjectNotBound`/
  `ProjectReadOnly`, `make_curation_opensearch()` and
  `make_script_opensearch()` as the only client factories;
  `capacity.py`: read-only shard/heap capacity check, no fixed project
  cap; `script_binding.py`: `--project` for scripts).
- **Every curation route is scoped under
  `/curation/projects/{project}/...`** (`src/routers/curation/_mounting.py`),
  binding the project for the request. There is no unscoped alias: an
  unscoped curation path is a 404. The only routes outside a project are
  `GET /curation/projects[/{project}]`, `GET /curation/health` and
  `GET /curation/events`. Served URLs (thumbnails, region thumbnails,
  training artifacts) are always the scoped form.
- **Global `GET /curation/health` and `GET /curation/events`** for
  project-less screens: deployment facts only, and only `project: null`
  events (`project.*` and `combine.*` with `target`). The scoped
  `{prefix}/health` keeps its shape plus `project`.
- `GET /curation/projects` serves `labels.status` and
  `limits.retired_slugs`; `GET /curation/projects/{project}` serves the
  project's counts and a typed `error`; `ProjectLifecycleResponse`
  (`{project, warnings}`) is the envelope P3's lifecycle routes answer.
- Isolation errors map to structured responses: `CrossProjectAccess` /
  `ProjectNotBound` → 500 `internal_isolation_error`, `ProjectReadOnly` →
  409 `project_read_only`.

- **Multi-project workers (P2).** One detection worker, VLM worker,
  auto-label worker and cluster-refresh daemon serve every active project:
  each cycle they list the active projects, skip paused ones, and bind
  each project only around its own work; `--project SLUG` narrows a
  worker to one project. The detection worker splits each fetch by
  deficit round-robin (equal quota, rotating start, leftover capacity to
  projects that filled theirs), caps each project's in-flight items at
  `ceil(pipeline capacity / active projects)`, backs idle projects off
  from 5 s to 60 s, keeps each batched VLM call to one project, classifies
  against the item's own project registry, and flushes one `_bulk` per
  project. The auto-label worker runs one job at a time across projects,
  oldest trigger first, and checks each project's IVF centroids for a
  retrain on its own interval.
- Per-project pipeline pause: `<project_state_dir>/pipeline_paused.flag`
  stops the workers' fetches for that project only (no route yet). The
  detection worker writes `runtime_detection_worker_<host>.json`
  (`inflight`, `applied`, `paused`) into each project's state dir.
- `prune_exports.py` and `prune_training_runs.py` prune every active and
  archived project under its own binding.

### Changed

- **BREAKING: `default` is an ordinary project.** It is created at first
  boot with the standard naming: indexes `op_prj_default__<role>`, class
  registry/exports/bake-off eval sets under
  `$OP_PROJECTS_DATA_ROOT/default/`, uploads and job state under
  `.../projects/default/`. It can be archived, never deleted. The
  `OP_*_INDEX` env vars, `OP_ITEMS_INDEX_OVERRIDE`, `OP_REGISTRY_PATH`,
  `OP_EXPORT_ROOT`, `OP_UPLOAD_ROOT` and `OP_BAKEOFF_EVAL_ROOT` are gone;
  existing `op_*` indexes are not migrated (re-create and re-ingest).
- **Unbound project-scoped config fails closed.** Reading a project-scoped
  `CurationConfig` field with no project bound raises `ProjectNotBound`
  instead of silently using `default`. Requests bind through their route;
  the API lifespan runs unbound and binds each active project in turn
  only for startup steps that touch project data; every
  `scripts/curation` entry point binds `--project` (default
  `$OP_CURATION_PROJECT`, else `default`) for its whole process, resolved through
  the registry so the stored status applies.
- Index names, the class registry, the index bootstrap flag, the UMAP
  reducer/projection state files, the eval-dataset roots, and the scores /
  probe / selection / projection job dirs resolve per bound project
  (`items_index()` and friends replace the frozen `CURATION_*_INDEX` /
  `ITEMS_INDEX` constants). `default` is now an ordinary project
  (`op_prj_default__*`), created with `resources_for_new('default')`;
  the env-derived special case is gone.
- The event hub stamps every event with the bound `project` and refuses
  an unbound publish or one naming another project; a scoped stream
  delivers only its own project's events, the global stream only
  `project: null` ones (`project.*`, `combine.*`).
- **The OpenSearch project guard fails closed by construction.** It
  allowlists the request shapes the codebase sends and requires every
  index they name (URL, multi-doc line, query body) to belong to the
  bound project; index-less searches, wildcards, `_all`, aliases,
  `_reindex`, `_sql`, unknown `op_prj_` names and cross-index bodies are
  refused. It is installed when the shared client is built.
- The IVF residual centroid store lives in each project's state dir
  (it was one global store shared by every project), the pipeline SSE
  stats cache is kept per project, and the auto-label trigger/state/
  heartbeat/cancel files resolve under the bound project's `autolabel_dir`.
- The pipeline SSE stream polls its own project's auto-label `state.json`
  (1 s) instead of waiting on a process-wide event that nothing signalled.
- Workers read OpenSearch only through the guarded client, against the
  bound project's indexes; `OP_ITEMS_INDEX_OVERRIDE` is gone.

### Removed

- `src/services/curation/autolabel/cli.py` (nothing launched it) and the
  unstarted auto-label `state.json` watcher.

### Added

- **Text-free region mode.** A region profile with `text_reader: "none"`
  stores region boxes and no region text: the region OCR reader never
  runs, a VLM reading is dropped, and `PATCH /crops/{id}/region_meta`
  answers 422 `{"error": "region_text_disabled"}` for a `region_text`
  edit. `GET /regions/vocabulary` then serves `text_rules: null` and
  `text_choices: []`, and the region-profile summary (also on `/health`)
  gains `reads_text` and `text_hint_enabled`. The `regions` review tab
  drops its `text` filter for such a profile, and the text-repair tools
  (`rederive_region_text.py`) exit cleanly with nothing to do.
- **Optional OCR text hint.** New profile fields `text_hint_enabled`
  (default `true`) and `text_hint_require_letters_and_digits` (default
  `false`). The text-hint re-pass after a segmenter miss runs only when it
  is enabled, an `ocr_pipeline_model` is set and the segmenter leg is on;
  otherwise the chain ends at `<segmenter>:miss`. The `OCR text hint`
  actor and the `segmenter_text_hint` region source are only listed in
  the vocabulary when the hint can run.
- **`parent_classes` region-profile field.** Restricts the region stage
  to items whose `class_name` or `proposal_name` matches (case-insensitive;
  empty = every item). Ingest seeds only matching items and the detection
  worker skips non-matching ones already pending.
- **Built-in text-free prompt pack `generic_region_v1`**, plus a public
  car -> wheel example: `examples/region_profiles/vehicle_wheel.json`
  (segmenter-only, text-free) and `examples/prompt_packs/vehicle_wheel.json`.
- **`GET /classes` exposes `merged_into`.** A class merged via `POST
  /classes/merge` has always tracked its `merged_into` target internally
  (`RegistryClassEntry.merged_into`), but the wire model never served it,
  so the frontend had no way to render "-> merged into X" without a
  second `GET /classes/{id}` round trip.
- **Fresh-start gaps batch B: compose and install portability.**
  - `yolo-api` and `curation-detection-worker` both mount a source-image root
    at the same container path (`${OP_SOURCE_ROOT_HOST:-./data/source}:/data/source:ro`,
    `OP_SOURCE_ROOT=/data/source`) and `./examples:/app/examples:ro`, so
    `OP_REGION_PROFILE_PATH=/app/examples/region_profiles/license_plate.json`
    (the env.template example) actually resolves in both containers.
  - `pe_image_encoder` is now in `triton-server`'s default `--load-model`
    list (CURATION.md already called it required, not optional). `make
    export-all`/`./scripts/setup.sh`'s automated export flow now builds it
    (weights download, image-tower ONNX, TensorRT with an ONNX Runtime
    fallback, text-tower ONNX) before Triton's first start — it needs this
    like every other listed model, since Triton's explicit
    `model-control-mode` exits at startup if a listed model fails to load.
  - New optional `vlm` compose profile (`docker compose --profile vlm up -d`):
    a pinned-tag vLLM service serving Gemma 4 E4B, configurable via
    `VLM_IMAGE`/`VLM_MODEL`/`VLM_SERVED_MODEL_NAME`/`VLM_DTYPE`/
    `VLM_MAX_MODEL_LEN`/`VLM_GPU_MEMORY_UTILIZATION`/`VLM_LIMIT_MM_IMAGES`/
    `VLM_GPU_ID`/`VLM_PORT`. `yolo-api` and `curation-vlm-worker` both carry
    `extra_hosts: ["host.docker.internal:host-gateway"]` so the
    `OP_VLM_URL=http://host.docker.internal:<port>/v1` (external VLM) example
    resolves on Linux, not just Docker Desktop.
  - New optional `docker-compose.gpu-arbiter.yml` overlay: mounts
    `/var/run/docker.sock` into `yolo-api` so `OP_GPU_ARBITER_CONTAINERS`
    coordination actually works, documented as an explicit opt-in with its
    security tradeoff spelled out. Without it, the arbiter now logs exactly
    one `arbiter_docker_unavailable` warning per outage (was: one per
    call) when it fails open.
  - `yolo-api` carries a network alias `op-api` so Cropwright's default
    `API_UPSTREAM=http://op-api:8000` resolves without an override; see
    `docs/CURATION.md` "Wiring up Cropwright" and the README's Cropwright
    paragraph for the exact env vars and docker network name.
  - `curation-trainer`'s `OP_TRAIN_GPU_ORDER` and `device_ids` are both
    interpolated from the same `OP_TRAIN_GPU_ORDER` env var (was hardcoded
    to `0` in `environment:`); a multi-GPU order still needs a compose
    override for `device_ids` (documented inline).
  - `scripts/setup.sh` gained `--force` (never overwrites an existing `.env`
    otherwise) and `--curation` (prints the curation-subsystem next steps:
    PE export, class registry, VLM, segmenter, `--profile`); its smoke tests
    and `unload_models_for_export`/`check_triton_container` now read the
    deployment's actual configured ports/compose-service state instead of
    hardcoded `4600`/`4603`/`4607` and a hardcoded `triton-server` container
    name.
  - `tests/test_full_system.py` reads `API_PORT`/`TRITON_HTTP_PORT`/
    `OPENSEARCH_PORT` from the environment; README's Testing section gained
    a Docker-only path (`docker compose exec yolo-api pytest tests/ -q`).
  - `tests/test_compose_contract.py` gained invariants pinning all of the
    above (no fixed project name, no hardcoded host ports, source root +
    examples mounted on both services, `pe_image_encoder` in the default
    load list).
- **S-2: heartbeat-based curation worker healthchecks.** The four
  curation background workers (detection, VLM, auto-label,
  cluster-refresh) now write a heartbeat file on their main loop —
  including while idle — checked by
  `python src/services/curation/worker_liveness.py check <name>
  --max-age 120`, replacing `pgrep -f <module>` (which can't see a
  deadlocked-but-still-running event loop). `yolo-api` gained its own
  `/health`-based healthcheck so `curation-vlm-worker` /
  `curation-cluster-refresh`'s `depends_on` can gate on
  `condition: service_healthy` instead of merely "container started."
  New `OP_HEARTBEAT_DIR` env var (container-local, no mount needed).
- **S-3: cross-process event bus.** `GET /events` SSE subscribers on any
  of `yolo-api`'s 8 uvicorn worker processes now see every published
  event, not just the ones published on the same process. Backed by a
  shared, bounded, rotated JSONL log
  (`{OP_STATE_DIR}/events/events.jsonl`) every process tails; new
  `OP_EVENT_BUS` (`file` default, `process` restores the old
  in-process-only behavior) and `OP_EVENT_LOG_MAX_BYTES` env vars.
  `curation-detection-worker` now sets `OP_EVENT_API_URL` so its
  `crop.region_verified` events reach every subscriber, not one
  arbitrarily-chosen worker; `bulk_writer.py`'s event-publish URL also
  falls back to `OP_API_BASE_URL`/`OP_API` when `OP_EVENT_API_URL` is
  unset. `GET /events/stats` now also reports `bus` and `log_path`.
- **Class deprecate/restore.** `POST /classes/{class_id}/deprecate` flips
  `deprecated` on a class nothing references (idempotent; refuses on a
  still-referenced class); `POST /classes/{class_id}/restore` undoes it
  (`404` unknown id, `409` if a non-deprecated class already uses the
  name) — a lighter-weight alternative to `POST /classes/merge` for a
  class that was never actually used.
- **Deployment-supplied training presets.** `OP_TRAIN_PRESETS_PATH` (a
  JSON list of the same shape as the built-in presets) appends
  deployment-specific `class_subset_presets` entries, served by
  `GET /train/presets` alongside the generic built-ins (`all`, and
  `all_except_region` / `region_only` when the active region profile
  sets `region_class_name`).
- **A background probe-inference job API**: `POST /probe/run` (resolves
  a finished training job's checkpoint, `409` if not `finished` or no
  checkpoint on disk; claims a GPU through the same arbiter
  `POST /train/start` uses), `GET /probe/status`, `POST /probe/cancel`
  — wraps `run_probe_inference` so a probe backfill runs as a tracked
  background job instead of blocking the request; one job at a time.
- **Review queues explain an empty result instead of just serving zero
  rows.** `GET /review/{tab}` computes `empty_reason` from live index
  state (for example, `"no probe predictions — run a probe"`,
  `"item scores never computed"`, `"no unclassified proposals"`, else
  `"no items match"`); `GET /review/tabs` gained
  `empty_state: {has_probe_predictions, has_item_scores}` so a client
  can word any tab's empty state without a per-tab round trip.
- **A naming-leak pre-commit guard** (`scripts/codegen/check_naming_leaks.py`,
  wired into `.pre-commit-config.yaml`): three `git grep` scans over the
  whole tracked tree catch a reintroduced company name, retired
  vendor/domain vocabulary, or private class-registry vocabulary before
  it ships, filtered through a reviewed, per-line allowlist
  (`scripts/codegen/naming_leak_allowlist.txt`) so a deliberate example
  or historical/negative-test mention doesn't need re-justifying on
  every commit.
- **Per-class model comparison.** Every export with a labelled test split is
  an eval dataset (`GET /bakeoff/eval_datasets`, class counts and
  test-split hashes computed from the files); finished training runs are
  contenders directly (`GET /bakeoff/trained_models?dataset_id=` with
  same-export / same-frozen-test / train-test overlap). The harness scores
  per class and overall (COCO mAP50, mAP50-95, micro P/R/F1), maps each
  model's classes onto the dataset's (run class remap, registry ids, names
  or an explicit map) and reports uncovered classes and unmapped
  predictions; rows rank on the classes every model covers.
- **Test-split identity and build identity in run lineage.** Export
  manifests record `frozen_test_sha` (which frames) and `test_label_sha`
  (which boxes); training job specs and run manifests record `dataset_sha`,
  `frozen_test_sha`, `test_label_sha` and `dataset_version_tag` separately,
  plus `code_versions.api_sha`, `trainer_sha` and `trainer_image_id`.
  `OP_BUILD_SHA` is baked into the API, trainer and evaluator images at
  build time (`build.args`, OCI revision label; `make build` passes it); a
  runtime value still overrides it.
- **VLM class-attempt fields** `vlm_class_attempted_at` (date) and
  `vlm_class_empty_reason` (keyword: `no_answer` / `no_match` /
  `invalid_index` / `unparseable`; `null` when the attempt answered) on items
  (mapped, migrated on boot, class-guarded) and on the item wire. The `all`
  review tab surfaces items whose last attempt was empty; the VLM worker and
  the auto-label sweep skip them for 24 h. Every VLM class write (label
  batch, auto-label sweep, the region worker's combined call) now records a
  full, restorable `class_id_history` snapshot, including writes onto a
  proposal with no class yet and `class_source`-only writes.
- `scripts/curation/repair_empty_vlm_answers.py` (dry-run default,
  `--apply`, OCC): restores items stamped `vlm_unmatched` for an empty VLM
  answer to the class source they had before (VLM, ingest proposal or
  classifier, recovered from the untouched class provenance; class history
  as fallback) and records the empty attempt.
- **Served detector/segmenter/VLM vocabulary**:
  `GET {prefix}/regions/vocabulary`
  serves `{detectors, region_sources, chain_actors}` (each entry `{id,
  label, role, filterable}`) built from the active `DetectionProfile` /
  ingest profiles / `OP_VLM_MODEL` — never a hardcoded model id — so the
  frontend stops keying a label/palette map on private ids
  (`lpr_nanov11_640`, `sam3`, `gemma-4-e4b`). `GET {prefix}/review/tabs`
  serves `{id, label, description}` for every review tab.
- `scripts/curation/backfill_region_embeddings.py` (dry-run default) and a
  shared region-embedding encode helper, so region false-positive clustering
  has embeddings to work with.
- `POST /curation/review/new_class_proposals/resolve` — bulk-resolves
  every pending `vlm_new_class_pending` item proposing a term in one call
  (map to an existing class or create one, `?dry_run=` to preview),
  instead of relabeling only the summary endpoint's capped
  `sample_crop_ids` one page at a time. Explicitly mapped
  `vlm_verify_completed_at` (`date`) on the items index — it was being
  written and range-queried but left to dynamic mapping.
- `GET /curation/train/gpus` — served training GPU picker (values, human
  labels, stop advisories, and the resolved default), so the frontend no
  longer hardcodes GPU ids/labels. `OP_GPU_ARBITER_CONTAINERS` entries may
  now carry a GPU scope (`name@2`, `name@0/2`); `OP_GPU_LABELS` and
  `OP_TRAIN_DEFAULT_GPUS` configure the option labels and default value.
- Curation operator tools: `run_probe.py` (probe-inference backfill),
  `reclassify_after_registry_growth.py`, `requeue_regions.py` (incl.
  `--missing-status` backfill), `seed_class_registry.py` (registry from ONNX
  `names`, `--check`), `cluster_raw_labels.py`, `ingest_upload.py` +
  `POST /curation/ingest/upload` (byte ingest with content dedup;
  persists content-addressed uploads server-side under
  `OP_UPLOAD_ROOT`), `GET /curation/ingest/config` (served upload/batch
  limits and accepted extensions so a client stops hardcoding them),
  `import_labeled_dataset.py` (incl. `--images-only`) and
  `eval_regions_vs_gt.py` (region cascade vs ground truth: recall, precision,
  IoU, background false-positive gate).
- `BakeoffProfile` + `GET /bakeoff/profiles` (with `default`/`default_profile`),
  optional `profile` on bake-off runs, a ported quantize leg.
- Ingest writes class provenance on every item, publishes `crop.created` SSE
  events, writes the backbone embedding from the secondary detector's feature
  map, and seeds `pending_detection` region status so the cascade picks new items up.
- `GpuArbiterConfig.from_env` (`OP_GPU_ALLOWED_IDS`, `OP_GPU_ARBITER_*`),
  `OP_VLM_MAX_IMAGES_PER_CALL`, `OP_SOURCE_PATH_ALIASES`, `OP_PROMPT_PACK_PATHS`
  (several selectable prompt packs), `OP_INGEST_PRIMARY_CLASS_IDS`.
- Per-run `?prompt_pack=` on auto_label (422 on unknown id, echoed in job args).
- `vlm_proposed_class_id` / `vlm_proposed_class_name` on every item;
  `GET /curation/class_sources`; `GET /curation/classes/{id}`; `GET /crops`
  `limit`/`sort`/`conf_min`/`conf_max`/`k`; `/export/datasets` `kind`/`profile_name`.
- Generated TypeScript `RegionStatus` contract (`contracts/ts/regionStatus.ts`)
  with a `--check` pre-commit drift hook.
- **Segmenter container (`docker/segmenter/`)**: a reference
  implementation of the detection cascade's segmenter leg — a FastAPI
  service wrapping Meta's SAM 3 that answers `POST
  /sam3/segment_plate` (alias `POST /segment`) and
  `/segment/batch` with candidate boxes in the submitted image's
  normalized frame. `text_prompt` is required per request with no
  server-side default, so the service carries no domain of its own.
  Ships behind its own `segmenter` compose profile (it needs a GPU and
  a HuggingFace token); the leg remains optional — an empty `SAM3_URL`
  still makes it a clean no-op. See
  [`docker/segmenter/README.md`](docker/segmenter/README.md).
- **Trainer container** (`docker/trainer/`, compose service
  `curation-trainer` behind the new `training` profile). Until now the
  API implemented only the control-plane half of the training file
  protocol and the repo shipped nothing that could answer it — a
  `/curation/train/start` had no counterparty outside the test harness's
  shell-script fake. The image watches `/jobs/` for `job.json`, runs
  each through Ultralytics, and writes `status.json` heartbeats,
  `run.log`, `best.pt` + `best.onnx`, and a `manifest.json` lineage
  envelope. Includes the subset/class-remap dataset rewrite,
  Albumentations stage-1 augmentation, cooperative cancel, CUDA-OOM
  batch backoff, multi-GPU AutoBatch, campaign auto-skip/auto-promote,
  and an optional side-by-side comparison against a served Triton
  model. Nothing domain-specific is baked in: dataset, class subset,
  hyperparameters, augmentation preset, orientation-sensitive class
  names and incumbent model all arrive via `job.json` or `OP_*` env.
- **`curation-mlflow`** compose service (port 4609) for optional
  experiment tracking of those runs.

### Changed

- **`docker-compose.yml` is now pull-only and deploy-safe** (one-line
  installer plan, Wave 0). It no longer has any `build:` block or any
  bind mount of `./src`, `./scripts`, `./export`, `./tests`,
  `./benchmarks`, `./test_images`, `./VERSION` or `./examples` — dropping
  it into an empty directory with no git checkout and running
  `docker compose pull && up -d` no longer gets Docker silently creating
  empty host directories that shadow the image's `/app/src`,
  `/app/export`, etc. Every `build:` block and every one of those source
  mounts moved to a new opt-in overlay, **`docker-compose.dev.yml`**,
  which restores today's checkout hot-reload workflow unchanged. `make`
  (via the `COMPOSE` variable), `scripts/setup.sh` and
  `scripts/openprocessor.sh` all detect a checkout (`src/main.py` next to
  the compose file) and add the dev overlay automatically — **no action
  needed for existing checkout users of `make`/`./scripts/setup.sh`.** A
  bare `docker compose` invocation now needs
  `-f docker-compose.yml -f docker-compose.dev.yml` explicitly to build
  from source or hot-reload; `docker compose up -d` alone now only pulls.
- **`Dockerfile` bakes in `export/`, `examples/` and a model-repo seed**
  (`/opt/openprocessor/model_repo_seed`, from the tracked `models/`
  config tree) so the deploy-safe compose file above doesn't need to
  bind-mount any of them. `docker/evaluator/Dockerfile` gains the same
  `examples/` copy (read by the opt-in bake-off baseline path).
- **Published ports default to loopback-only.** Every `ports:` entry in
  `docker-compose.yml` is now
  `"${OP_BIND_ADDRESS:-127.0.0.1}:<host-port>:<container-port>"`. The API
  has no auth and OpenSearch security is off by default, so this is a
  behavior change for anyone who was relying on the old bare
  `${PORT}:<container-port>` binding on `0.0.0.0` — set
  `OP_BIND_ADDRESS=0.0.0.0` (and put a reverse proxy with auth in front;
  see `SECURITY.md`) to restore the old exposure.
- **Custom images are pinned per-service and never fall back to `latest`.**
  `triton-server`, `yolo-api` (and its curation workers), the evaluator,
  segmenter and trainer images each gained their own override var
  (`OP_TRITON_IMAGE`, `OP_API_IMAGE`, `OP_EVALUATOR_IMAGE`,
  `OP_SEGMENTER_IMAGE`, `OP_TRAINER_IMAGE`), falling back to
  `${OP_IMAGE_REPO:-davidamacey}/<image>:${OP_IMAGE_TAG:-<VERSION>}` — the
  fallback tag now tracks the `VERSION` file instead of `latest`
  (`test_compose_default_tag_matches_version` pins this).
- **`env.template` gained a consolidated "Curation quick-config" block**
  (the handful of vars every curation tier actually needs to get
  running) plus `OP_BIND_ADDRESS` and the new per-service `OP_*_IMAGE`
  vars. `docs/CURATION.md`'s environment-variables section now links to
  that block instead of repeating scattered paragraphs.
- **Letters-and-digits text-hint rule is opt-in.** A text-hint candidate no
  longer has to mix letters and digits unless the profile sets
  `text_hint_require_letters_and_digits: true`
  (`examples/region_profiles/license_plate.json` does).
- **`examples/region_profiles/license_plate.json` is segmenter-only**
  (`detector_model: ""`) and sets its text-hint flags explicitly.
- Segmenter candidates carry the profile's `segmenter_name` as their
  source instead of a hardcoded `sam3`. New geometry rejects are recorded
  as `parent_bbox_unpack_failed` / `parent_bbox_degenerate` (were
  `vehicle_bbox_*`). `VlmLabeler.label_vehicle_batch` is renamed
  `label_item_batch`.
- The GPU arbiter now decides which containers to stop by **GPU scope**, not
  claim size: a single-GPU training claim that intersects a scoped
  container's GPU set stops that container (it no longer takes a multi-GPU
  claim to free a GPU that hosts a large sibling service). Unscoped
  containers keep the original "stopped only on a multi-GPU claim" behavior.
  `TrainJobSpec.cuda_visible_devices` / `TrainCampaignSpec.cuda_visible_devices`
  now default to the smallest `OP_GPU_ALLOWED_IDS` entry (or
  `OP_TRAIN_DEFAULT_GPUS` if set) instead of a hardcoded `'0'`, so a
  restricted allowlist that excludes GPU 0 no longer rejects the default spec.

### Fixed

- **Three Grafana/Prometheus monitoring panels/alerts queried metrics
  this Triton version never exports, so they were always empty and could
  never fire.** `monitoring/dashboards/triton-unified-dashboard.json`'s
  "Model Ready" panel and `monitoring/alerts/triton-alerts.yml`'s
  `ModelNotReady` alert both queried `nv_model_ready_state`, which
  Triton's `/metrics` doesn't export (confirmed against a live server's
  actual exposition) — removed; there is no honest Triton or
  DCGM/nvidia-exporter equivalent for per-model readiness (it's a
  Triton-internal concept, not a GPU one), so use `GET
  /v2/repository/index` or `/curation/health` instead. The "GPU
  Temperature" panel queried `nv_gpu_temperature` (also never exported)
  — switched to `DCGM_FI_DEV_GPU_TEMP` from the already-scraped
  `dcgm-exporter` service. Also found and fixed while auditing this: the
  "Model Track Latency Comparison" panel's P95/P99 lines used
  `histogram_quantile(...,
  nv_inference_request_duration_us_bucket)`, but
  `nv_inference_request_duration_us` is a plain counter, not a histogram
  (Triton exposes no `_bucket` series for it) — dropped, keeping only the
  Avg line. New `tests/test_monitoring_metrics.py` pins every
  dashboard/alert metric name against a fixture of metrics actually
  exported by this stack's pinned Triton/dcgm-exporter/node-exporter
  images (confirmed red against the old queries, green against the fix).
- **Alloy's log-collection filters never matched this compose's own
  containers.** `container_name` in `docker-compose.yml` has always been
  `${COMPOSE_PROJECT_NAME:-openprocessor}-triton` /
  `${COMPOSE_PROJECT_NAME:-openprocessor}-api`, never a bare
  `triton-server` or `yolo-api`/`pytorch-api` container, so
  `monitoring/alloy-config.alloy`'s old `/triton-server.*` and
  `/(yolo-api|pytorch-api).*` `discovery.relabel` regexes never matched
  under any `COMPOSE_PROJECT_NAME` — Loki only ever received a different
  stack's logs (or nothing) from the monitoring profile. Both regexes now
  match on the `-triton` / `-api` container-name suffix instead, which is
  independent of the project name. New `tests/test_monitoring_config.py`
  pins the fix (and confirms it fails red against the old patterns).
- **An empty `detector_model` no longer calls Triton.** It used to run
  inference against model `''` on every item, log `region_infer_failed`
  and append a `':miss'` trace tag with an empty actor; the detector leg
  is now skipped entirely.
- **Segmenter never became reachable on a stock install (F-75).** The
  `segmenter` service's `env_file: .env` loaded the host-port variable
  `SEGMENTER_PORT` (env.template default `4611`) straight into the
  container, and `docker/segmenter/main.py` read that same name as its
  uvicorn listen port -- so the container bound to `4611` while the port
  mapping, healthcheck and `OP_SEGMENTER_URL` all still targeted `8000`.
  The in-container variable is renamed `SEGMENTER_LISTEN_PORT` (default
  `8000`, also set explicitly under `environment:` so it beats
  `env_file`), and a new compose-contract test
  (`test_no_service_reads_a_host_port_var_as_its_own_container_config`)
  guards every other `env_file`-loading service against the same class of
  bug. An audit of the remaining host-port vars (`API_PORT`,
  `TRITON_*_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT`, `LOKI_PORT`,
  `DCGM_PORT`, `OPENSEARCH_PORT`, `OPENSEARCH_DASHBOARDS_PORT`,
  `MLFLOW_PORT`, `VLM_PORT`) found no other container reading its own
  host-port var name. **Requires rebuilding the segmenter image.**
- **Region-dependency health check never saw a healthy segmenter (V-1
  follow-up).** `check_region_dependencies` looked up the profile's
  segmenter (e.g. `sam3`) in Triton's repository index, but SAM 3 runs as
  the separate HTTP segmenter service (`OP_SEGMENTER_URL`), not in
  Triton, so `stall_reason` never cleared even with a healthy segmenter.
  Triton-served detectors still go through the Triton repository index;
  the segmenter dependency now does a `GET {OP_SEGMENTER_URL}/health`
  with a short timeout, requiring `loaded: true`.
- **Training couldn't start on a stock install (F-72 regression).**
  `OP_GPU_ARBITER_TRAINER_CONTAINER` defaulting to
  `${COMPOSE_PROJECT_NAME}-trainer` (see the F-72 entry below) meant
  `/train/preflight`'s trainer probe now always ran -- but the stock
  `yolo-api` container has no docker socket/SDK, so the probe
  unconditionally reported `block` ("docker SDK/socket unavailable"),
  422ing `/train/start` even with a perfectly healthy trainer. The probe
  (moved to `src/services/training/trainer_reachability.py`) now reads
  the trainer's own heartbeat file (`.trainer_capabilities.json`, which
  the trainer's watch loop refreshes every ~30s) as its primary signal --
  no docker socket needed. A fresh heartbeat is `ok`; a missing or stale
  one is `warn`, never `block`. The docker SDK/socket path (only present
  behind the `docker-compose.gpu-arbiter.yml` overlay) is now a purely
  optional, confirming extra: it's only consulted when the heartbeat
  itself is missing/stale, and only then may it upgrade the warning to a
  definitive `block`.
- **API image builds again.** `perception_models` is installed with `--no-deps`
  at a pinned commit (its requirements exact-pin `timm==1.0.15`, which
  conflicts with `open-clip-torch>=3.2`'s `timm>=1.0.17`); the PE encoder's
  real runtime deps (`einops`, `regex`) are declared in `requirements.txt`.
- **Triton serves a partial model set.** `triton-server` now runs with
  `--exit-on-error=false --strict-readiness=false`, so one missing or failed
  engine (the minimal setup profile skips OCR; setup continues past a failed
  export) leaves only that model unloaded instead of stopping the server.
  The minimal profile's export now also builds the PE-Core image encoder that
  curation ingest needs. `TRITON_GPU_ID` (default `0`) selects Triton's GPU.
- **`vlm` profile image pinned by digest** to the vLLM Gemma 4 build this
  stack is tested against (`vllm/vllm-openai:gemma4-cu130@sha256:0d1525...`);
  the earlier `v0.11.0` default predates Gemma 4.
- Run lineage recorded the frozen test-split hash as `lineage.dataset_sha`
  and nothing for multi-class exports; `code_versions.api_sha` /
  `trainer_image` were always null (read from the trainer's own env, which
  nothing set); the trainer's MLflow dataset tags read keys the job spec
  does not have and were always empty.
- The GPU arbiter did not see queued bake-offs on the default config
  (`bakeoff_jobs_dir` was unset while the router wrote to
  `<state_dir>/bakeoff_jobs`), and the router claimed hardcoded GPUs
  `0,1` and continued when containers could not be stopped: a GPU-resident
  container could be restarted under a running bake-off. The arbiter now
  defaults to the router's dir, and enqueueing answers 409 (job removed)
  when it cannot stop them.
- The bake-off evaluator could not read exports (no mount); compose now
  mounts `./data` read-only on `curation-evaluator`.
- **Most VLM class answers were read as empty and recorded as `vlm_unmatched`**
  (live: 2,927 of 3,102 `vlm_unmatched` items had `vlm_raw_class=''`). The
  class calls sent no JSON-object `response_format`, so against a vLLM server
  with a reasoning parser the answer landed in the reasoning channel and
  `content` was empty or a lone `]`. Class calls now request JSON-object mode
  (with a `{"results": [...]}` envelope) and fall back to the reasoning
  channel; the combined reply accepts a class name / `"3=name"` / numeric
  string instead of rejecting the whole entry. An empty class answer (empty,
  `null`, `-1`, out-of-range, unparseable) no longer becomes `vlm_unmatched`:
  the item's class fields are left untouched and the attempt is recorded;
  `vlm_unmatched` is kept for a real, non-empty label (with `vlm_raw_class`).
  A VLM call that never completed writes nothing.
- Freshly ingested items never reached `/review/all`, the VLM worker or the
  pipeline VLM sweep (queues gated on a nonexistent `embedding` field).
- Region/label fields fell to dynamic `text` mapping on fresh indexes, breaking
  aggregations; every field is now explicitly mapped and queries no longer
  target `.keyword` subfields.
- A generic proposer's class ids were looked up in the domain class registry.
- Labels imported in the same `/ingest/batch` call were silently dropped.
- Secondary-detector NMS no longer depends on an external YOLOv5 checkout
  (native implementation following YOLOv5's documented semantics).
- Fresh `/jobs` volumes are writable by the app user; the evaluator image builds again.
- Bake-off quantize jobs silently scored nothing (missing module).
- `crop.region_verified` events carry `region_status`; `/export/datasets` lists
  single-class exports; server-built URLs and scripts follow `OP_API_PREFIX`.
- Removed host-specific paths and a LAN hostname from public source and docs.
- A subset-trained run now propagates its `class_remap.json` into the
  checkpoint's `weights/` directory *and* the run manifest, and reports
  `class_remap_copy_failed` on the job status when it cannot. This is
  the trainer half of the promote fix already present on the API side
  (`resolve_class_remap`): without it, promoting a subset run silently
  wrote a `labels.txt` from the full class registry, mislabeling every
  class the served model emits.
- The curation VLM worker never processed anything (bare-script import
  failure swallowed); it now runs as a module and exits loudly on an
  unhandled task exception.
- Training runs failed at the final step because MLflow's artifact root was
  a local path the trainer couldn't write; artifacts now proxy through the
  tracking server (`--serve-artifacts`), and the trainer's MLflow client is
  pinned to the server's major version.
- Promoted Triton models could land outside the mounted model repository;
  the repo path/URL are resolved from env at promoter construction, and
  promoted models are reloaded on API startup after a Triton restart.
- Auto-promote validated classifier labels via class clusters (purity 1.0 by
  construction); it now only considers candidate clusters, skips excluded
  items, and reports a correct dry-run count. Operator repair script:
  `scripts/curation/revert_class_cluster_promotions.py`.
- Region false-positive distances were squared L2 read as plain L2, loosening
  every FP-clustering threshold; region k-means centroids are re-normalized.
- The GPU-arbiter pause sentinel writer and readers used different paths.
- `id_normalize` pulled excluded items back into their class cluster.
- The GPU arbiter fell back to a sentinel-only pause when it could not stop a
  container sharing the claimed GPU; `/train/start` and
  `/train/start_campaign` now refuse with 409 and preflight blocks
  (`gpu_arbiter` check). The `docker` SDK is now a dependency.
- cuML kNN graph self-loops dropped (parity with sklearn).

- `POST /crops/move` into a candidate cluster wrote the cluster id as a
  validated class id; it now only sets placement (a human-owned class is
  cleared, nothing is validated), and unassigned or unregistered targets
  get 400. Export manifests record rows dropped for unregistered class ids
  (`dropped_unregistered_class_ids`), and preflight warns on them.
- `POST /crops/batch_unexclude` returns an unvalidated item to the
  candidate cluster it was excluded from while that cluster still has
  members, instead of leaving it outside every cluster until a recluster.

### Changed (BREAKING)

- **Compose/install portability (fresh-start gaps batch B).** `docker-compose.yml`
  no longer hardcodes `name: openprocessor` or any `container_name:` — both are
  now interpolated from `COMPOSE_PROJECT_NAME` (default `openprocessor`, so an
  existing single-stack deployment behaves identically). **Migration hint:**
  if you script against container names directly (e.g. `docker exec yolo-api
  ...`, `docker logs triton-server`), switch to `docker compose exec
  yolo-api ...` / `docker compose logs triton-server` — those already resolve
  by service name regardless of the interpolated container name, and keep
  working the same way after this change. Every host port
  (`API_PORT`, `TRITON_HTTP_PORT`, `TRITON_GRPC_PORT`, `TRITON_METRICS_PORT`,
  `PROMETHEUS_PORT`, `GRAFANA_PORT`, `LOKI_PORT`, `OPENSEARCH_PORT`,
  `OPENSEARCH_DASHBOARDS_PORT`, plus new `MLFLOW_PORT`, `DCGM_PORT`,
  `SEGMENTER_PORT`, `VLM_PORT`) is now interpolated from `.env`/the shell
  instead of hardcoded, so a second isolated stack on the same host only
  needs a `.env` with a different `COMPOSE_PROJECT_NAME` and remapped ports.
  `env.template`'s `TRITON_HTTP`/`TRITON_GRPC`/`TRITON_METRICS` were renamed to
  `TRITON_HTTP_PORT`/`TRITON_GRPC_PORT`/`TRITON_METRICS_PORT` to match the
  Makefile's existing names — update any script/CI reading the old names.
  `Makefile`'s port variables now use `?=` and load `.env` (`-include .env`),
  so both `.env` and `make API_PORT=... TRITON_HTTP_PORT=... <target>` work.
- **One generic curation wire vocabulary.** Every region field is `region_<attr>`
  on the wire, fixed regardless of `OP_REGION_FIELD_*` storage overrides;
  `plate_thumbnail_url` → `region_thumbnail_url`; `gemma_*` → `vlm_*` and `v6_*` →
  `classifier_*` across item fields, `class_source` values, the `vlm_low_conf`
  review tab, auto_label params, `/health` and `/stats/dataset` (`plates` →
  `regions`); `coco_proposal_name` → `proposal_name`; ingest `n_plates` →
  `n_regions`. Region write bodies use `region_*` keys and reject unknown keys.
  Every item-returning endpoint (`/crops`, `/crops/{id}`, `/review/{tab}`,
  `/regions`, training candidates, `/search/text`) returns the same serialized
  item. Full old→new table: `docs/design/curation_api_contract.md` (B3).
- **Region detection is off by default, and no profile ships built in.**
  `src/services/detection/reference_profiles.py` is removed; the
  license-plate example profile is a data file,
  `examples/region_profiles/license_plate.json`, loaded via
  `OP_REGION_PROFILE_PATH=<path>`. `OP_REGION_PROFILE=<name>` now only
  resolves a profile a deployment's own startup code registered.
  `DetectionProfile` gains `region_class_name`, `display_name` and
  `display_name_singular` fields, served on `GET {prefix}/regions/vocabulary`.
- **`OP_DETECTION_*` is retired**; ingest detectors use `OP_INGEST_PRIMARY_*` and
  `OP_INGEST_SECONDARY_*` (leftover `OP_DETECTION_*` vars fail with a rename
  message). The secondary detector is now actually wired into ingest.
- **The ingest primary is a proposer by default** (`OP_INGEST_PRIMARY_ASSIGNS_CLASS=false`):
  its detections are unlabeled `<name>_proposal` items carrying the model's own
  label (`OP_INGEST_PRIMARY_LABELS_PATH`); the secondary assigns the class.
- **`detection_profile` is read-only**: `?detection_profile=` on
  `POST /pipeline/auto_label[/start]` and `PUT /settings` for that axis return
  422. `GET /methods` entries carry `settable: bool`.
- The detector bake-off harness is domain-neutral by default (`generic`
  `BakeoffProfile`; `--backend triton` requires a model); plate baselines moved
  to the `license_plate` example profile; paper-only scripts (a dedup-threshold
  sweep and a LaTeX-number generator that hardcoded a private model id and a
  live-deployment URL) removed from the public tree.
- **Model comparison (bake-off) API v2, generic and multi-class** (clean break,
  no compatibility fields; shapes in `docs/design/curation_api_contract.md`). Every
  `/curation/bakeoff/*` route is typed and result files carry
  `schema_version: 2` (older result files answer 409).
  `POST /bakeoff/run` takes `datasets: [{id}]` (`export:<path>`,
  `external:<group>/<name>`, or `run:<job_id>`) and `models[]` discriminated
  on `source` (`run` / `baseline` / `custom`), plus
  `quantize: {run_id, formats, n_calib, calib_split, throughput}`; removed:
  `dataset`, `datasets[].path/name`, `verify_frozen`, free-form model specs
  (`backend`/`profile`/`gt_class_id`/`gt_class_name`/`pred_class_id`/
  `lpdnet_variant`/`primary_classes`), `quantize.coreml`. Responses: eval
  datasets use `source` + `group` (no `n_test`/`frozen_sha`/`kind`);
  `trained_models` serves `trainer_map50` / `trainer_map50_split` (were
  `map50` / `map50_split`); comparison rows put metrics under `overall` /
  `common` with `per_class` and `coverage`; `results` takes `?dataset_id=`;
  matrix `best` values are lists of tied winners; job state adds `queued`.
- **`BakeoffProfile` loses `target_class_id` / `target_class_name`**: a
  profile scores every class in the eval split (`class_filter` narrows by
  name). `OP_BAKEOFF_PROFILE_TARGET_CLASS_ID` / `_NAME` are retired (startup
  fails with a pointer to `OP_BAKEOFF_PROFILE_CLASS_FILTER`). The
  license-plate profile, baselines, converters and the `lpdnet` /
  `open-image-models` backends moved to `examples/bakeoff/license_plate/`
  and load only by profile path; `GET /bakeoff/profiles` no longer lists
  example profiles and the default baseline registry is empty.
- The trainer's opt-in auto-quantize posts `POST /curation/bakeoff/run`
  (via `OP_API_BASE_URL` + `OP_API_PREFIX`) instead of writing a job file;
  `campaign.py` no longer reads `OP_BAKEOFF_JOBS_DIR` / `OP_BAKEOFF_OUT_DIR`.
- **Stored-data renames** (re-ingest required):
  - Items index kNN field `v6_embedding` → `backbone_embedding`
    (`CurationConfig.BACKBONE_EMBEDDING_FIELD`).
  - Images + items ingest-source field `hdd_source` → `source`; `GET
    /crops`'s `?hdd_source=` query param is removed (use the existing
    `?source=`).
  - Stored `region_source` / `candidate_source` provenance values:
    `sam3` → `segmenter`, `sam3_text_hint` → `segmenter_text_hint`, `lpr` →
    `detector`, `lpr_existing` → `detector_existing`.
  - `class_id_history[].writer` value `sam_worker` → `region_worker`.
  - `GET /curation/ingest/sam_drain` → `GET /curation/ingest/region_drain`;
    its response and `GET /stats/dataset`'s `in_progress.*` drop the legacy
    `pending`/`pending_verify` rollup keys (re-ingested data can never carry
    those short names).
  - Export manifest `dataset_kind` no longer accepts the alias
    `lpr_single_class`; only `single_class` is recognized.
  - No hardcoded model-id defaults: `OP_VLM_MODEL` has no default (was
    `gemma-4-e4b`) and `VlmLabeler` construction fails loudly when a VLM
    URL is configured without one; the reference license-plate profile's
    `detector_model` is the neutral example id `license_plate_detector`
    (was the proprietary Triton id `lpr_nanov11_640`).
  - `DELETE /curation/models/{name}`'s unload guard drops its hardcoded
    `lpr_` name prefix; a model is protected only via the active
    `DetectionProfile`'s configured model ids or the fixed `paddleocr_`
    prefix.
  - `OPENWEBUI_BASE_URL` / `OPENWEBUI_MODEL` / `OPENWEBUI_API_KEY` /
    `VLM_URL` / `GEMMA_URL` are retired; only `OP_VLM_URL` / `OP_VLM_MODEL`
    / `OP_VLM_API_KEY` are read now.
- **Wire surface renames**: `GET /curation/methods`'
  operationId is `get_methods_curation_methods_get` (was a
  company-initialed operation id); its `flags` keys drop the same
  company-initialed prefix (`scores_enabled`, `scores_shadow`,
  `select_diverse_enabled`, `viz_projection_enabled`,
  `semantic_search_enabled`); the
  `coco_blind_spots` review tab id and its default-sort id are renamed
  to `classifier_blind_spots` / `classifier_blind_spots_default`.
- **Env vars, clean break, no aliases.** A
  startup guard (`src/config/retired_env.py`, called from `src/main.py`'s
  lifespan and both worker `main()` entry points) now fails loudly,
  naming the replacement, if any of these are still set:

  | Old | New |
  |---|---|
  | `VLM_URL`, `GEMMA_URL`, `OPENWEBUI_BASE_URL` | `OP_VLM_URL` |
  | `OPENWEBUI_MODEL` | `OP_VLM_MODEL` |
  | `OPENWEBUI_API_KEY` | `OP_VLM_API_KEY` |
  | `VLM_IMAGES_PER_CALL`, `GEMMA_IMAGES_PER_CALL` | `OP_VLM_OPEN_IMAGES_PER_CALL` |
  | `VLM_HTTPX_MAX_CONNECTIONS`, `GEMMA_HTTPX_MAX_CONNECTIONS` | `OP_VLM_HTTPX_MAX_CONNECTIONS` |
  | `VLM_HTTPX_KEEPALIVE`, `GEMMA_HTTPX_KEEPALIVE` | `OP_VLM_HTTPX_KEEPALIVE` |
  | `SAM3_URL` | `OP_SEGMENTER_URL` |
  | `SAM3_URLS` | `OP_SEGMENTER_URLS` |
  | `SAM3_HTTPX_MAX_CONNECTIONS` | `OP_SEGMENTER_HTTPX_MAX_CONNECTIONS` |
  | `SAM3_HTTPX_KEEPALIVE` | `OP_SEGMENTER_HTTPX_KEEPALIVE` |
  | `SAM3_SKIP_VLM_VERIFY_SCORE`, `SAM3_SKIP_GEMMA_VERIFY_SCORE` | `OP_SEGMENTER_SKIP_VERIFY_SCORE` |
  | `SAM_WORKER_VLM_CONCURRENCY`, `SAM_WORKER_GEMMA_CONCURRENCY` | `OP_REGION_WORKER_VLM_CONCURRENCY` |
  | `SAM_WORKER_VLM_VISIBLE_CONCURRENCY`, `SAM_WORKER_GEMMA_VISIBLE_CONCURRENCY` | `OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY` |
  | `SAM_WORKER_METRICS_PORT` | `OP_REGION_WORKER_METRICS_PORT` |
  | `OP_REGION_DETECTION_SAM_TEXT_PROMPT` | `OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT` |
  | `GEMMA_CROP_CACHE_DIR` | `OP_CROP_CACHE_DIR` |

  Also: the region worker's `--gemma-url` CLI flag is now `--vlm-url`;
  the segmenter service's `/sam3/segment_plate` and
  `/sam3/segment_plate_batch` path aliases are removed (`POST /segment`
  and `POST /segment/batch` are the only paths now; the shipped client
  posts to `/segment`).
- **Prometheus metric name cleanup.** Every metric
  constant and name in `src/services/curation/metrics.py` moved off the
  legacy metric prefix onto `OP_*`/`op_*`, and
  domain/vendor-named metrics were renamed alongside the prefix swap
  (for example, the combined/separate VLM call counters, the
  segmenter-leg duration and circuit-breaker metrics, and the
  region-detector stage duration). Metrics that carried no domain name
  (`occ_retry_count`, `worker_skip_human_won`, `shm_crop_cache_*`,
  `source_image_*`, `thumbnail_cache_*`, …) kept their name and only
  gained the `op_` prefix.
- **Structured log events use a `curation_` prefix** instead of the
  retired company-initialed one, across the OpenSearch client, ingest,
  index bootstrap, and job/status logging.
- **Training run status fields renamed**: `TrainJobStatus`'s
  `best_metric` / `last_metric` pair is replaced by two distinct rows,
  `last_epoch_metric` (the true last training epoch's metrics) and
  `best_checkpoint_metric` (the best checkpoint's own re-validation
  metrics) — see `docs/design/curation_api_contract.md`'s "Training run
  status" section for why two fields are needed. `Job.migrate_status`
  drops the retired keys from any pre-rename `status.json` on read
  rather than migrating their values, since the two were never the same
  measurement.

### Removed

- `DETECTION_YOLOV5_FORK`; the bake-off CoreML leg and `OP_COREML_HOST`
  (`quantize.coreml` returns 400).
- **Regions never overwrite human data on a re-verify or a no-VLM accept** (#57). A
  re-verified stored box keeps its cluster placement, detector provenance and human-typed
  text (the verdict changes only state, verdict keys and rejection reason); a human or
  detector-less box adds no `human:*` entry to the detector chain; a pass whose verdict
  a human box edit invalidated writes nothing (no `region_verified`, verifier or
  embedding); the no-VLM accept resolves every proposed box instead of the first; a
  whole-set reject by a non-human `region_label_source` no longer takes the human reason
  lock. The requeue detector and reason filters must hold on the same box, and
  `skipped` counts every selected item left untouched.
- OCR failures are errors (#60): `/ocr/predict` is 422 for an unusable image and 502 when
  inference fails (it used to answer 200 `status: error`); the `error` body field is gone.
- An explicit `POST /models/{name}/unload` of a promoted model survives the periodic reload
  and a restart (`unloaded.marker`); a load, a promote or `POST /train/reload_promoted`
  clears it. A promote now runs one warm-up inference after the load (#60).
- `/health` and `/ready` `resources.gpu` is `resources.process_cuda_allocated_mb` and
  `process_cuda_reserved_mb`: it was this API process's CUDA allocation, not GPU use (#60).
- `OP_GLOBAL_CONFIGS_INDEX` inside the project index namespace, or equal to the registry
  index, fails startup (#58). A keymap clone with any class-hotkey conflict skips the whole
  keymap (the docs and warning said the action was dropped) and publishes `config_revision`
  with `keymap_revision`. Deleting a project that shares a model is refused naming the
  projects whose active profile uses it (`projects[]`, `used_by[]`), 503 when a project
  cannot be read.
- Segmenter and VLM 5xx errors no longer put the internal service URL in the 502 reason;
  `eval_regions_vs_gt.py --import-id` refuses an entry whose `rel_path` leaves the dataset
  root; `tests/test_full_system.py` deletes indexes only with `OP_TEST_ALLOW_INDEX_DELETE=1`
  and a safe `OP_TEST_INDEX_PREFIX` (#59).

## [0.3.0] - 2026-09-21

### Added

- **Curation subsystem (EXPERIMENTAL)**: a generic active-learning
  curation and labeling stack — class registry, item
  browse/label/move/exclude, clustering (AHC refinement +
  auto-promote), VLM-assisted region labeling/verification,
  review/active-learning queues, YOLO dataset export, and a
  training-job control API — mounted under `CurationConfig.api_prefix`
  (default `/curation`, 109 routes across 25 route groups as of this
  release). Configured through four dataclasses (`CurationConfig`,
  `RegionFields`, `DetectionProfile`, `RegionStatus`) rather than
  forked code. Ships opt-in behind the `curation` Docker Compose
  profile and disabled by default — see
  [`docs/CURATION.md`](docs/CURATION.md) for the user guide,
  `docs/design/curation_design_rationale.md` for the design rationale,
  and `docs/design/curation_api_contract.md` for the HTTP wire
  contract.
- **Curation ingest endpoints**: `POST /curation/ingest/image`,
  `/ingest/batch`, and `/import_labels(/batch)` — duplicate detection,
  a quality gate, crop-cache population, bulk OpenSearch indexing, and
  YOLO-format label import. Includes `scripts/curation/ingest_walker.py`
  for resumable bulk directory ingest.
- **Curation runtime companions**: `curation-detection-worker`,
  `curation-vlm-worker`, `curation-auto-label-worker`,
  `curation-cluster-refresh`, and an on-demand `curation-evaluator`
  bake-off container, all behind `docker compose --profile curation`.
  The detection cascade's segmenter leg is optional — a deployment may
  omit a segmenter entirely.
- **Class-selectable labeling assist**: the VLM prompt pack is
  deployment-supplied and loadable from a JSON file
  (`OP_PROMPT_PACK_PATH`); `GET /curation/methods` advertises the
  active detection profile and prompt pack, and dataset-export
  capability by kind.
- **Shared curation deployment settings**: `GET,PUT /curation/settings`
  — a durable, backend-stored shared default per strategy axis
  (cluster method, sort order, detection profile, prompt pack),
  replacing per-browser client defaults that reset on every reload.
- **Live write-path verification harness**: an isolated, disposable
  Compose stack (`docker/test/compose.yml`, project `op-live-verify`)
  plus a deterministic seed script
  (`scripts/curation/seed_live_harness.py`) and a `tests/live` suite
  (`-m live`) that exercises curation write endpoints against a real
  OpenSearch, a real file-based training protocol, and a fake
  OpenAI-compatible VLM/trainer — the first time any curation write
  endpoint has been run against a live stack rather than mocked
  clients. See `docker/test/README.md`.
- `.github/workflows/ci.yml` — runs the full pytest suite and
  `pre-commit run --all-files` on every PR and push to `main`.
  `requirements-test.txt` provides a CPU-installable dependency subset
  for the CI runner.
- `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, GitHub issue
  templates, a pull-request template, `CODEOWNERS`, and `dependabot.yml`.
- `docs/CURATION.md` — the previously-missing curation user guide.

### Fixed

- **Export/training artifact chain**: `class_registry.json` is now
  actually written by dataset export (it was declared but never
  produced), with a dense `export_id_map` so `include_classes`
  filtering on export is no longer inert. Export now does a
  stratified, group-aware split with image copy/resize, replacing an
  unstratified hash split that wrote labels but no pixels.
- **Persistence hardening**: orphaned running-job state is reconciled
  on API startup, and export-task tracking survives a restart instead
  of being lost.
- Restored CORS middleware and several `OP_*` env-var override paths
  (feature flags, crop-cache directory, region-field overrides) that
  had silently diverged between routers and services during the port.
- Removed private absolute host-path defaults from the bake-off
  harness.
- Renamed the reference deployment's company-initialed environment-variable
  prefix to `OP_*` (23 vars) and its matching Prometheus metric-name
  prefix to `op_*`, closing the last reference-deployment naming
  residue in the config surface.
- **Region wire-contract leak**: `GET /curation/crops/{id}`
  returned the raw OpenSearch `_source` (`RegionFields` storage keys,
  `region_*` by default) instead of the frozen `ItemDoc` wire contract;
  `PATCH /crops/{id}/region_meta`'s `updated_fields` echoed
  the same internal keys instead of the request's wire names; and
  `GET /review/{tab}` built its response dict using storage keys as
  literal JSON keys. All three now correctly emit `plate_*`. `ItemDoc`
  gained 11 previously-missing round-trip fields
  (`plate_status`/`plate_text`/`plate_detector`/`plate_verified`/etc)
  that `PATCH .../plate_meta` wrote but no `GET` ever returned. Found
  via a live cross-repo integration test against the Cropwright
  labeler frontend.
- **Shared settings could not be cleared**: `PUT /curation/settings`
  required every submitted value to be a currently-advertised strategy
  id, so once an axis was pinned there was no way back to "each
  endpoint uses its own tuned default" — a `null` value now clears
  that axis's override.

### Removed

- `docs/security/` and `docker/hardened/deepstream/` — an internal
  DeepStream CVE-hardening investigation unrelated to this product
  (the Triton half of that work is kept — see
  `docs/security/triton_cve_hardening.md` and
  `docker/hardened/triton/`).

### Changed

- **License: re-badged MIT → AGPL-3.0-or-later.** This project vendors
  an AGPL-3.0 Ultralytics fork (`src/ultralytics_patches/`); the whole
  repository is now correctly badged to match that copyleft obligation
  instead of the previous (incorrect) MIT badge. See `LICENSE`,
  `README.md`, `ATTRIBUTION.md`, and `pyproject.toml`.
- Test suite hardened: restored dropped OCC-invariant and
  write-guard tests, added coverage for previously-zero-coverage
  detection/clustering leaves, measured `scripts/` for coverage, and
  enforced a coverage floor.

## [0.2.1] - 2026-07-04

### Fixed

- Fresh-install path (`scripts/setup.sh`) on Triton 26.06: trtexec moved
  to `/usr/bin` and its `--fp16` flag was removed in TensorRT 11 — the
  PaddleOCR engine step now works out of the box.
- End2end `config.pbtxt` is written from the built engine's actual output
  dtypes (EfficientNMS_TRT precision varies across TRT releases/builds).
- Health checks in `setup.sh` accept the `/health` -> `/ready` status
  contract.
- CI: valid action pins (trivy-action v0.36.0, checkout v5,
  codeql-action v4) and a scan timeout suited to the image size.
- Endpoint suite: dual-family checks skip gracefully when the optional
  YOLO26 engine is not exported.

## [0.2.0] - 2026-07-04

### Added

- **YOLO26 support served alongside YOLO11** in the same Triton + API
  instance: native NMS-free export (`export/export_yolo26.py`), a
  detection-adapter registry that resolves each model's output contract
  from Triton metadata, `YOLO_MODEL` env for the default detector, and
  per-request selection via the existing `model_name` parameter.
- Dual export toolchains in one image: the proven YOLO11 EfficientNMS
  path keeps its exact pin (`ultralytics==8.3.253`) in an isolated
  `/opt/venv-y11`; `export_models.py` re-execs into it transparently.
- `/live` and `/ready` health endpoints with real per-dependency probes
  (Triton gRPC `is_server_live`, OpenSearch HTTP); `/health` is now an
  alias of `/ready`.
- Prometheus `/metrics` endpoint with an `http_request_duration_seconds`
  histogram labeled by route template.
- dcgm-exporter service + GPU Metrics Grafana dashboard (all host GPUs).
- `make scan` targets and a GitHub Actions Trivy workflow (filesystem +
  API image, SARIF upload, weekly cron).
- Integration test suites: 20 GPU-free pytest tests and a live endpoint
  suite (25 checks) including dynamic YOLO26 load/unload
  (`tests/test_endpoints.sh dual`).
- `docs/MIGRATION_TRITON_26.md` upgrade guide.

### Changed

- **BREAKING: Triton upgraded to 26.06 (CUDA 13.3, TensorRT 11.1)** —
  every existing TensorRT engine must be re-exported; see the migration
  guide. A build-time assertion keeps the server TRT and the
  `tensorrt-cu13` pip pin in lockstep.
- TensorRT 11 is strongly-typed: FP16 is baked into the ONNX at export
  (NVIDIA ModelOpt AutoCast / onnxconverter-common for EfficientNMS
  graphs). Text detection (`paddleocr_det`) defaults to FP32 for
  threshold robustness.
- Monitoring stack pinned (prometheus v3.12.0, grafana 13.1.0, loki
  3.6.12 non-root, node-exporter v1.10.2); Promtail (EOL 2026-03-02)
  replaced by Grafana Alloy v1.17.1.
- OpenSearch upgraded to 3.6.0 (3.0–3.2 carry known HIGH CVEs).
- Triton container runs as the non-root `triton-server` user; both built
  images apply apt security upgrades and scan clean of fixable
  HIGH/CRITICAL CVEs (Nsight Systems CLI removed from the runtime image).
- Triton batching: 25 ms max queue delay; instance counts are a 12 GB
  baseline with scale-up guidance in each `config.pbtxt`.
- gRPC message caps raised to 512 MB for large raw detector heads.
- `/detect` always applies its confidence filter (NMS-free engines emit
  all top-K candidates).
- Request-id context moved to `src.core.logging` (importable by worker
  processes); structlog `foreign_pre_chain` formatter bug fixed.

### Fixed

- `cluster_distance` sort no longer 400s on documents missing the field
  or on freshly created indices.
- Container HEALTHCHECK targets `/live` so a degraded downstream
  dependency cannot cascade restarts through `depends_on`.

## [Pre-release 0.1.0] - 2026-03-19

Initial private release: YOLO11 detection, SCRFD + ArcFace face
recognition, MobileCLIP embeddings, PP-OCRv5 OCR, OpenSearch visual
search, Triton 25.10 TensorRT serving, monitoring stack.
