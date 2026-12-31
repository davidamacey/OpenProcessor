# Curation and Active Learning

This page is a map. The user guides live in the documentation site
(`docs-site/docs/`). Each section below says what the topic covers and links to the
page that explains it. Headings that code, compose files and scripts cite are
kept, so those references still resolve.

> **Status: experimental.** The subsystem is working and tested, but its
> API can still change between releases. It ships opt-in, behind Docker Compose
> profiles.

## What this is

The curation subsystem is a domain-agnostic backend for building an image-labeling
dataset with active learning. You ingest or import images, detect items, optionally
find regions inside each item, cluster and browse, label by hand or with an
OpenAI-compatible vision-language model, review, export a dataset and train a
detector. What an "item" or a "region" is comes from data you own: a class registry,
a region profile, a prompt pack and a VLM endpoint, all stored per project.

Start with [the quick start](../docs-site/docs/getting-started/quick-start.mdx), or
[the path for your own domain](../docs-site/docs/guides/use-your-own-domain.mdx).

Companion documents:

- [`design/curation_api_contract.md`](design/curation_api_contract.md): the
  route-by-route wire contract.
- [`design/curation_design_rationale.md`](design/curation_design_rationale.md): why it
  is built this way.
- [`ARCHITECTURE.md`](ARCHITECTURE.md): services, data model, the config store and
  the lock rule in implementation terms.
- [`../contracts/openapi/curation.json`](../contracts/openapi/curation.json): the
  generated OpenAPI document. It is the source of truth for routes and schemas.

All curation routes sit under one fixed prefix (`/curation`) and
have no `/v1` twin. Every route that touches data is scoped to a project:
`/curation/projects/{project}/...`.

## The workflow

1. Create a project and define its classes.
2. Activate a region profile and a prompt pack (optional), and pick a VLM endpoint
   (optional).
3. Ingest images, or import an already-labeled dataset.
4. Let the workers run: item detection, region detection, VLM labeling, embeddings,
   clustering.
5. Review and label in Cropwright or through the API.
6. Freeze a test holdout, export a YOLO dataset, run preflight, train.
7. Promote the model, compare it in the bake-off, and feed disagreements back into
   review.

Operational view of the same loop:
[curation workflow](../docs-site/docs/operations/curation-workflow.mdx).

## Use your own domain

The whole path for a new domain: project, classes, region profile, prompt pack, VLM
endpoint, ingest, review, export. See
[Use your own domain](../docs-site/docs/guides/use-your-own-domain.mdx) and the worked
example, [wheels on cars](../docs-site/docs/guides/wheel-example.mdx). The example
files are in [`examples/`](../examples/). The cost checks that keep the region stage
cheap (parent classes, the visibility check, the hit-rate gate) are in
[Region profiles](../docs-site/docs/guides/region-profiles.mdx).

## Projects

A project owns its rows in the record store, files, uploads, class registry, settings,
config documents, jobs and embedding spaces. Create, rename, archive, delete, clone settings, pause workers:
[Projects](../docs-site/docs/guides/projects.mdx). In Cropwright:
[Projects](../docs-site/docs/cropwright/user-guide/projects.md).

Creating a project is a background job. `POST /curation/projects` checks the slug and the
clone source, claims the slug and answers **202** with the project
in status `building` and the `project_create` job in `job_id` (a repeat with the same
`Idempotency-Key` answers 200 with the first job). The job makes the directories,
copies the settings you asked to clone and ends the project `active`;
`project.created` follows on the global event stream, and `GET /curation/projects/{project}`
shows the status. A create that fails leaves the project `failed` with the reason in the
job; delete it to retire the slug. A slug that is taken, still being deleted
(`slug_deleting`) or retired is refused with 409 before anything is written. A delete
answers 202 and finishes in a worker; a delete whose finish never started or failed is
restarted by a sweep (after two minutes, then at most every ten minutes) until the
project is gone and its slug retired.

A project is a `workspace` (labeling and training, the default) or a `library` (a photo library).
The create request takes `kind`; the project summary serves it; it cannot be changed afterwards (a
`PATCH` that names it is a 422). Library routes on a workspace answer 409 `project_not_library`. A library hides trashed and hidden
photos only on its own `/library` routes, so the workspace routes that read photos (images, crops,
search, map, table, clusters, review, export, training and the rest) answer a library 409
`project_is_library`; a library keeps its settings, jobs, location policy, near-duplicates, ingest,
class registry and config documents.

**Who owns what.** A person's own libraries and projects belong to that person, and others see them only when
the owner adds them as members or shares them. The built-in library and the inference routes that store
results (`/ingest`, `/search`, `/query`, `/persons`, `/clusters` and the face routes with storage) belong to the
install owner. Other people use the inference routes that store nothing, and their own libraries. How people
are added and signed in: [Accounts and sign-in](../docs-site/docs/operations/accounts-and-sign-in.mdx).

## Photos that are several files

A photo can be several files: a RAW beside its JPEG (same folder, same name, capture times within two
seconds), an edited render (`IMG_E1234` for `IMG_1234`), a Live Photo's clip, an edit recipe or a sidecar.
They stay one photo in the timeline. The photo's info panel lists every file of it with the name, the kind
(JPEG, CR2, ...), the size and a Download link for each, as the files are stored: `GET
.../library/photos/{image_id}` serves `file_size_bytes` and `file_format` for the photo's own file and
`size_bytes` and `format` for each entry of `files`; `GET .../library/photos/{image_id}/files/{role}` sends
a member.

A camera RAW with no JPEG of its name beside it is a photo of its own. The library lists the files that
ExifTool reads as a camera RAW (CR2, NEF, ARW, DNG, RW2 and the other makers' formats, and a `.tif` or
`.tiff` whose content is a RAW, such as the `.TIF` of a Phase One back) as photos. What the library shows,
thumbnails, detects and finds on is the JPEG the camera stored inside the RAW when its long side is at least
3,000 px (made once per RAW and kept in the project's derived files), else the RAW itself, decoded in full by
the engine through LibRaw: neutral development with the camera's white balance, no crop. The preview is also
passed over when its shape differs from the frame's or a zoom, print or export asks for more pixels than it
has, so those decode the RAW in full. The 3,000 px bar is a constant (`RAW_PREVIEW_MIN_LONG_SIDE`), not a
setting. The photo is stored at the RAW's full size. The RAW stays the original, is the file the photo
records, and is what Download sends. A TIFF that is no RAW is read as the TIFF it is, and a file with a RAW name that
ExifTool reads as a JPEG, PNG, GIF, BMP, WebP or HEIF (a Raspberry Pi `.raw`, a phone's `.dng` that is a
JPEG) is that picture. A RAW with no JPEG inside, or only a small one (some Panasonic, Phase One and Canon
R5 Mark II files), is a photo like any other: it is decoded in full. A file ExifTool does not read as a
camera RAW is not made a photo: the run's failures name the file with the kind `not_a_raw` and the reason,
and a RAW stays an orphan file of the media pass. So does a RAW or a TIFF whose picture neither the JPEG
inside nor the engine's own decode can read (the kind `undecodable_picture`). A damaged preview is tried
once more with the RAW itself. `op_raw_decode_source_total{source,reason}` counts which of the two served each
photo. Erasing the photo erases the picture kept for it.

## Exclusion rules

A library can keep a person, a kind of object, a text read in the picture, a date range, a date of
every year, a place or an album out of what it shows and makes. Each rule has a level: `hide` takes
its photos out of every view (timeline, albums, smart albums, places, map, search, facets, trash) and
hides the person from the people list; `block` keeps them in the views but out of everything the library
makes (memories, featured photos, slideshows, renders) and out of a send to a project; `show_less` only
makes them less likely as a memory's cover. A rule applies on the next request and is fully reversible.
While a person rule exists, a photo whose faces are not yet detected and grouped is treated as covered
(the rule fails closed), and the rule's counts say how many photos still wait. A person rule covers the
faces placed on that person: assigned, confirmed, suggested or proposed by the face sweep. A face the face model
cannot match (mostly hidden behind a hand or a microphone, turned away) carries no evidence of who it is, so the
rule does not see it; confirm such a face to the person by hand and the rule covers its photo from the next request.

`GET /curation/projects/{project}/library/exclusions` lists the rules with their counts (at most 200
per library); `POST .../library/exclusions` adds one; `GET`, `PATCH` (with `expected_revision`, 409
`revision_conflict` on a stale one) and `DELETE .../library/exclusions/{rule_id}` read, change and
delete one. A delete is an operation in `GET .../library/operations`; its undo brings the rule and the
decisions made under it back. `POST .../library/exclusions/preview` counts what an unsaved rule would
leave out (`views`, `created`, `send_to_project`), `GET .../library/exclusions/{rule_id}/coverage`
says what a rule covers and what still waits, and `POST .../library/exclusions/reset` deletes every
rule after the count is confirmed (409 `confirm_mismatch`). A yearly date can be given by a holiday
name (`{"holiday": "Christmas Day"}`, a name from `GET {L}/holidays`, any letter case): the rule is worked out for
the library's holiday country and region when it is made and stores the days that holiday falls on from 29 years
back to 30 years ahead (a holiday that moves, like Good Friday, has several), so it hides those days of every
year in every view. With no holiday country set, or a name the place has no holiday of, the rule is refused
(422 `validation_failed`); a country the holiday data does not know is 422 `holiday_place_unsupported`. Changing
the library's holiday country later does not change a rule already made: delete it and make it again. A text rule needs a word it can match: a text with no word
(punctuation only) or made of `-word` terms alone answers 422 `text_rule_invalid`. A photo's detail
lists the rules that cover it (`excluded_by`); a photo, its preview, its faces and the things it was
recognized as still open by id at every level.

A second undo of the same delete answers 409 `already_undone`. An undo brings back the rule and refolds
every photo with a live decision under it, including a decision made while the delete ran; the rule's
review candidates are not brought back (they went with the rule), so a photo only a candidate covered shows
again until the nightly check, which finds a rule with no search on record, runs the search again.

**Finding the person in more photos.** A person rule also covers the photos where the person is small, turned
away or uncertain. `POST .../library/exclusions` of a person rule starts a search for them (its job is
`sweep_job_id`), `POST .../library/exclusions/{rule_id}/sweep` starts it again (409 `job_busy` while one runs,
422 for a rule that names no person), and a nightly check starts it for a rule whose person you have since
confirmed, rejected or merged a face of. The search takes the person's own faces, finds the faces nearest to
them and keeps a face as a candidate when its likeness reaches the threshold fitted for the library's face
model, or falls just below it while the person is in a photo taken within ten minutes; a face you rejected for
the person is never proposed. A new photo's faces are checked the same way as it is stored, so its photo is
covered before it can be listed. A face model with no fitted threshold fails the search with the code
`exclusion_thresholds_missing` and the coverage shows the search as failed; the photos stay covered by the
faces already placed. With the library setting `body_link` on (off by default), the same search also looks
for the person without a visible face: inside one event, a person box with no face in it whose crop is as close
as the fitted cut to a person box that holds a face of the person becomes a candidate with evidence `body`,
never a decision. A crop model with no fitted cut fails the search with the code `body_cut_missing`; a photo you
already decided for the rule is not proposed again. `GET .../library/exclusions/{rule_id}/candidates` lists the photos waiting for a decision,
best match first (a photo once, with its evidence: `face`, `context` or `body`), and `POST
.../candidates/decide` with `forced` keeps the photos under the rule and confirms their candidate faces as the
person's, or with `released` frees the photos and rejects the faces for the person. A decision is one
operation in `GET .../library/operations` that its undo takes back. Each search and each nightly check leaves a
counts-only audit row that the coverage answer lists.

Counts are measured inside a 2 second budget. When one runs over, `n_excluded`, `n_waiting`,
`n_waiting_faces` and the numbers of a preview are `null` (unknown), never 0, and the screen says "Too many
to count quickly". A person rule's coverage carries `waiting_note` while face detection is off in the
deployment: the photos wait for faces that will not come until it is turned on. A person rule whose person has
faces that are hard to recognize (masked, blurred) carries a served sentence, `identity_note`, in the answer of
`POST .../library/exclusions` and in its coverage: the rule may bring up more photos than usual to review.

A place rule needs the location policy to store places. Switching the policy to `drop` is refused (409
`place_rules_enabled`) while an enabled place rule exists, and a place rule cannot be made or turned on
under `drop` (422 `location_policy_drop`). A video track or GPX track whose time overlaps a hidden date
range, or whose area meets a hidden place, leaves the track lists whole.

The inference API's `DELETE /persons/{person_id}` is refused (409 `person_has_exclusion_rules`), with or
without `delete_faces`, while an enabled rule names the person: forgetting the person is the one act that
removes a person and its rules together. A full regrouping keeps the key of a person a rule names.

A `hide` rule also reaches the counts and names that would tell a hidden photo exists: a person with
no photo in view leaves the people list, and a place, an album or a person whose photos are all hidden
is not suggested. A person a hide rule names answers 404 on its page (`GET .../library/people/{person_id}`),
as on the list; the merge, edit and split of people still answer with the page. A person's counts and
faces count only the photos in view. The album list leaves out an album a hide rule names and an album
whose photos are all hidden (it stays ordered by its stored photo count, which includes hidden photos).
The search suggestions leave out the class, keyword and text a hide rule names. Send to project checks
the rules again when it copies each page, so a rule turned on after the request still applies and the
photos it takes are counted in `n_left_out_by_rules`. A send that names videos sends their kept stills
(the stills an analysis with `keep_stills` kept, with their boxes) as photos with one item per box, in the same job
after the photos; the dry run counts them in `n_video_stills` and `n_still_boxes`, never in `n_photos`. Date rules keep a video out of the video lists, a class rule does so when the
video holds an object of the class (see Video analysis), and a person rule when a face track of the video is that person's
(see "People in a video"); a video has no text, place or album rows, so the other kinds do not cover it. The inference API's searches, clusters and
duplicates over the built-in `core` library honor its rules the same way.

## Stacks and assisted culling

A group of exact copies and near-copies of a photo library is a **stack**: a dedup group of the current
image-level duplicate run, named on the wire by its stable group id (the `lineage_id`, which a run carries
over when more than half of the group stays together). The timeline, and only the timeline, shows a stack as
one tile (the `collapse_stacks` filter term is on there by default and `false` shows every photo; albums, the
trash, search results and the photos an action selects are never collapsed); the tile carries `stack_size`
and the badge `stack`, and a count and its list agree. A stack whose top is trashed, hidden or archived is
shown as its photos that are in the list, so a photo is never lost by collapsing. A RAW and its JPEG are one
photo already and are not stacked. There is no burst stack. A library gets its first stacks when its first
photo run ends: that run starts the first near-duplicate build by itself, and the stacks show as soon as
the build finishes, not at the weekly build. New photos join stacks
through the rescore that follows ingest.

An edit made in another app is stacked with its original (`reason` `edited_copy`; a near-copy stack has
`near_copy`, and both answers serve `reason_label`). A photo is the edit of another when the two were taken
within two seconds with the same camera, the edit carries an editing program's software tag (EXIF
`Software` or XMP `CreatorTool`; a camera's own firmware or OS version does not count) and the other none or
the camera's own, and their image vectors have a cosine at or above the edited-copy cut of the library's
encoder (0.85 on PE-Core, 0.93 on MobileCLIP, measured in `docs/benchmarks/edited_copy_cut.json`).
Only the edit looks for an original and it joins the one taken closest to its own capture time (an editing
program keeps the subsecond), then the one it matches best, so the edit of burst frame k never stacks with
frame k + 1, and frames of one burst (one software tag) are never an edited copy. The
original is the top of such a stack until a person picks another. A photo already in a near-copy stack joins
it and the stack stays a near-copy stack. The pass runs after every image-level run; an encoder whose cut has
not been measured is skipped (the stacks of the run stand without edited copies).
The near-duplicate cut is seeded per image encoder: 0.98 on PE-Core and 0.96 on MobileCLIP2-S2, whose cosines sit lower for the same re-save (measured on three samples: at 0.96 MobileCLIP stacks 0.97-0.99 of JPEG q60 re-saves, against 0.61 at 0.98, with no mixed stack in 447 groups; see `docs/research/near_duplicate_detection.md` sections 10 and 11).

The photo that stands for a stack (the top) is the one a person picked, else the best by the **tiers**, which
are compared in a fixed order and the first difference decides: a screenshot or document ranks last, sharper
faces, fewer clipped pixels, a larger face, a sharper picture, more pixels, an earlier capture time, then the
lower photo key. Each step is served as a reason (`GET {L}/stacks/{group_id}`: `rank`, `score`, the share
each tier gave, `reasons`). The ranking is stored after each image-level duplicate run (an untouched group
keeps its stored top) and when the culling profile is saved. `GET {L}/stacks` lists the stacks that hold two
photos in view, largest first. `POST {L}/stacks/{group_id}/top` is a person's pick (kept by every re-run; the
earlier pick is ended in the same operation and stands again when the operation is undone; 409 `revision_conflict` against the stack's `revision`, an
operation of kind `stack_edit`); `POST .../keep_top` moves the other photos to the trash as one operation
the library's undo takes back (no source file is touched; `dry_run` counts them). `POST {L}/stacks` makes a
stack by hand from the named photos (the same `same` verdicts the Duplicates page writes) and answers it at
once, and `DELETE {L}/stacks/{group_id}` breaks one with `different` verdicts; a stack of more than 30
photos is refused (422 `stack_too_large`). Both are operations of kind `stack_edit` (the break answers its
`op_id`; a make is found in the operations list) that the library's undo takes back: the verdicts are
withdrawn, the verdicts they replaced are written again with their ids, and the stacks come back with their
lineage ids and picks while the duplicate run is still the one the edit was made in (after a later run only
the verdicts are undone and the next run groups without them). The next duplicate run keeps both decisions. These routes read
through the exclusion view: a hidden photo is in no stack and in no count.

**Assisted culling** suggests picks and rejects and never applies them. `GET {L}/culling/suggestions` lists
the photos of the filter that carry no pick mark: a reject for a screenshot or document (a stored match of a
utility thing), for a photo blurrier than `blur_max`, and for a near-copy that is not its stack's top (while
`duplicate_of_top` is on); a pick for the top of a stack that is not a reject. Each suggestion serves its
reasons with the value measured and the limit it was compared with; a photo clipped beyond `exposure_max`
gets that reason added to a reject. The list is made in three passes (screenshots and documents, blurry
photos, stacks), a photo is listed once, the list is not counted (`total_unknown`) and `counts` are those of
the page (`pick_capped` and `reject_capped` mark a count that is the least there are because more follow; a
count of zero is never marked). `POST {L}/culling/apply` marks the suggested picks and rejects among the selected photos
(`accept` is `pick`, `reject` or `both`) as one operation the library's undo takes back; a photo that already
has a mark is left as it is, `dry_run` counts, and at most 200 photos are written at a time (422 otherwise).
`GET` and `PUT {L}/culling/profile` serve and save the profile (the config kind `culling_profile`, document
`default`): `thresholds` (`blur_max`, `exposure_max`, `duplicate_of_top`) and one `weight` per tier, where 0
turns the tier off and any other value keeps it (the values never reorder the tiers); the answer carries the
JSON Schema that describes each key, `expected_revision` 0 creates the document and a stale one is 409. A save
ranks the stored tops of all stacks again in the background (job `library_stack_rank`); until it ends the
stack routes serve the tops stored before. Nothing is refitted: the numbers are the ones a person saved.

## Accepted file types

One table, `examples/formats/accepted.tsv`, lists every extension the product takes, with its media
type, kind (`photo`, `video`, `track`, `member`, `raw`) and the library that decodes it (`libraw` for the camera RAW rows). Python and the
Rust engine both read it, so the folder walk, the upload dialog (`upload.accepted_extensions` of the
ingest configuration) and the engine accept the same photo types, and an upload also takes the video types of the
table (`.mov`, `.mp4`, `.m4v`, `.3gp`; a video is kept and registered as a library item, never decoded as a
picture; the per-file size cap stays `MAX_FILE_SIZE_MB`, 50 by default, so raise it to upload videos of a few
hundred megabytes): JPEG (also `.jfif`, `.jpe`, `.mpo`
and Insta360 `.insp`, read as the JPEG they are), PNG, HEIC and HEIF, AVIF, JPEG XL, JPEG 2000
(`.jp2`, `.j2k`), GIF, BMP, WebP, TIFF, Photoshop (`.psd`) and SVG. A file is decoded by its content, never
by its name. Limits, each refused by name as an undecodable picture: a Photoshop file is read as its
merged image only, 8-bit RGB or gray (CMYK, 16-bit and PSB files are refused, and so is a file saved
without the merged image); an SVG is drawn once at 1600 pixels on white with no script, no external
reference and no text; an animated JPEG XL, GIF or AVIF shows its first frame.
Camera RAW types (kind `raw`) are uploadable too, but most RAW files are larger than the 50 MB default of
`MAX_FILE_SIZE_MB`, so raise it to upload them.
`OP_UPLOAD_ACCEPTED_EXTENSIONS` may only narrow the table of photo, RAW and video types: naming an extension it lacks stops the start.

## Folders

A library can be browsed as the folders its originals sit in. `GET {L}/folders` lists one level: the top
level (empty `path`) has one node for each folder source, named as the source is, and one node `Uploads`
for the photos uploaded into the library; a node's `path` opens the next level, and the same `path` passed
as the filter field `folder` is the timeline of that folder and everything below it. There is no folder
table: a folder is the start of the stored key, compared in byte order (`COLLATE "C"` over the index
`ix_photos_storage_key_c`), because the database's own language-aware order would put `a-b/` between the
files of `a/`. A `folder` filter is a plain start of the key, so the paths the route serves end in `/`;
`Trips/2019` without it also holds `Trips/2019-b/`.

Each node says how many stored photos it holds, in it and below, stopped at 10,000 (`count_capped`), and
whether it has folders of its own. Photos lying directly in a folder are counted in it and are not listed;
videos are not counted (the answer's `sentence` says they are on the videos page). A folder you open also
serves `count_in_timeline`, the number the timeline shows for it with the view rules (trashed, archived and
hidden photos, the repeats of a stack and what your views hide are left out), and a `timeline_note` that
says why the two numbers differ. A page holds at most 500 folders and is paged by name; a path under no
folder source and not the uploads is a 404. Uploads have no folders of their own (they are stored under
their content).

## Erasing a photo a trained model saw

A trained model is never deleted when a photo of its training set is erased, and the photos it was trained
on are not either. Emptying the trash (or forgetting a person) first reads what it would erase and asks once:
when a copy of a photo in another project was seen by a trained model of that project, the dialog says so in
a served sentence ("5 photos stay as training data of the models of cars and vans."). That copy stays whole,
with its files and labels, and only loses the link that names the erased library photo, so the model's
training set is not missing an image and no count of missing images is needed. The same answer is in the
`kept_for_models` field of the dry run and of the finished job.

## An erasure that stops

The rows of an erased photo are deleted first; its copies in other projects and its files follow. A job that
stops in between is shown as failed, and the daily trash tick finishes what it left, with at most one such job
a day for each project. It reaches no further than the erasure did and acts as the person who asked. A photo
you added again in the meantime keeps its files and copies, and a file that any library still holds is not
moved into quarantine. When the person who asked is no longer an active account, the erased photos' files still
go, no copy in another project is removed, their ids stay on the erasure's row and the job says why.

- **Paused and archived projects are not swept.** What an erasure left there stays on disk until the project is
  resumed, or deleted.
- Files in a project's uploads folder wait while a combine or a dataset import of that project is queued,
  running, paused or interrupted.
- **After an upgrade from 0.7.0**, the first tick finishes what stopped erasures left, which includes deleting
  their photos' old copies in other projects. Where the record of the job itself is gone, no copy in another
  project is removed: the log says for how many photos, and their ids stay on the erasure's row.

## Quarantine

When you empty a library's trash, the photos you threw away leave the library, and the files they were read
from stay in your folders: the server never writes to a folder you mounted. Quarantine is the opt-in that
changes this for the folders you choose. Instead of leaving the file, emptying the trash **moves** it to a
hidden folder `.op-quarantine/<project slug>/<path>` at the top of the same source folder. Nothing is ever
deleted by the product; after `quarantine_days` (default 30) the page says the file is "ready for you to
delete", and deleting it is yours to do, from your own file manager.

Two things must both be on. The library setting `quarantine` (default off, `PATCH {L}/settings`) says what
emptying the trash does. And the front (`api`, the one service that moves files) must be able to write to the
source folder. The shipped compose mounts every source read-only in every service, so turning the setting on
is refused (`422 read_only`, with a plain sentence that asks whoever runs the server to turn it on) while any folder source of the library is
read-only for the front. To open the sources folder (`OP_SOURCE_ROOT_HOST`), switch the overlay
`deploy/compose/docker-compose.quarantine.yml` on in `.env` (an install ships the file); nothing else needs setting:

```bash
./openprocessor quarantine on       # writes OP_QUARANTINE_OVERLAY=true, recreates what changed
./openprocessor quarantine status   # on or off, and whether api mounts the folder writable or read-only
./openprocessor quarantine off      # writes OP_QUARANTINE_OVERLAY=false, recreates what changed
```

The command changes only that key in `.env` (no other value is printed), runs `up -d` so only the services whose
configuration changed are recreated (`api`), and reads the real mount of `api` from Docker. The CLI and the
installer add the overlay to the compose files, after the other overlays, only while that key is on.

For a folder added through `OP_SOURCE_PATH_ALIASES`, name it and its container path in `.env`:

```bash
OP_QUARANTINE_SOURCE_HOST=/srv/nas/archive     # the host folder to open
OP_QUARANTINE_SOURCE_TARGET=/data/keys/archive # where the front reads it
```

Never set `OP_QUARANTINE_SOURCE_HOST` to another folder while the target is the default
`/data/keys/source_root`: the front would then read a different folder than every worker under the same keys.

The overlay removes `:ro` from that one mount in `api` and nothing else: every other service and every other
folder stays read-only, and `api` keeps its read-only root file system. Read the header of the file for the
trade-off (a bug in the front could then change files in that folder) and for adding a second source. The front
runs as user 1000, so the folder must be writable by that user.

How a move works: one `rename` inside the source folder, never a copy and a delete, so it frees no space on that
disk (the clean-up page says so) and a folder on another mount is refused. The front reads the file's SHA-256
before and after, and a changed file, an existing target or a read-only mount refuses that file alone: it stays
where it was and the quarantine page lists it under `refusals`. The walkers, the source scans and the health
report skip `.op-quarantine/`. Only files read in place from a folder are quarantined; an uploaded original is
erased as before. The preview of emptying the trash (`n_quarantine`) says how many files will be moved.

`GET {L}/quarantine` lists the files newest first, each with its source, path, size, date and a state, and the
page's `enabled`, `days` and `refusals`. `POST {L}/quarantine/restore` (up to 500 `item_ids`, each the file's
SHA-256) moves the bytes back to the same path (the same SHA-256 is proved before and after), clears the
tombstone as a re-add does, queues each file in its source's ingest queue and starts the source's run, so the
photo returns without a walk of the folder. A file that cannot move back stays in quarantine and is counted in
`changes.refused`. A restore is recorded as the operation `quarantine_restore`; to take the photos out again,
trash them.

## Videos on the map

Every video the folder scan finds or a person uploads is a library item: one photo of kind `video` (its `image_id`
is its id in every route) with its stream facts. The clip of a Live Photo is never an item: it is a member of its
still whichever of the two the scan meets first, and a clip registered before its still arrived is removed as an
item (its derived files go, no tombstone, the file stays). A clip and a still of one name are one Live Photo when they
carry the same Apple `ContentIdentifier` (the still's maker note, the clip's `com.apple.quicktime.content.identifier`);
two different identifiers are two files, and a pair with no identifier is matched by name and capture time as before. A video whose facts give no size is refused
`video_unreadable` and counted in the scan's summary, with the sentence; a second file with the same bytes is
counted as a duplicate. A library video opens on its own page: the video plays from its original with HTTP byte ranges (seeking
never downloads the whole file) beside the map of its GPS route, and the marker on the route moves with the
video. The route is on the video's own timeline (seconds from its start): the positions the camera wrote
into the file, else the GPX track that covers the video's time the most. A GPX track is looked for among
those that started at most 7 days before the video, and the videos listed along a track are those that
started at most one day before the track did (a single video file longer than a day is not listed). A
route is split where the recording has holes and thinned to at most 7,200 points. A library that keeps no
GPS tracks (its location setting) shows the video without a map, and the page says why in words the server
sends.

A video the browser cannot play as it is gets a version it can. The browser says what it can play (HEVC on a
browser with a hardware decoder plays the file itself); when it cannot, the server either copies the streams
into an MP4 a browser opens (a remux, no re-encoding) or, when the picture itself needs converting, makes an
HLS version on its graphics card: H.264, stereo AAC, HDR tone-mapped to SDR, at most 1080 on the shorter
side, six-second segments. The version is made once for everyone and kept in the store until the cache bound
(`OP_MEDIA_CACHE_MAX_GB`) removes the least recently played. The video starts when its first part is ready and
the page says how much is ready; a seek beyond what is ready waits for the converter to get there. A video
longer than 4 hours is not converted, and a server with no working video encoder says so.

## Video analysis

Every registered video is analyzed once by the video engine, newest additions first and across both cards, with no
one watching. A one-minute tick queues as many analysis jobs as the engines have room for: the videos registered in
the last 24 hours first, then the backlog by capture time, newest first, one library at a time in turn. Each job
holds one stream to an engine, sends each still the engine keeps to the photo engine (the same models and the
library's encoder as a photo) and stores a window of stills at a time: the frames, their vectors, their faces
joined to the engine's tracks, the text on them and the objects the engine followed. A pause, a restart or the
end of a 30 minute slice resumes where the last window ended. A video whose choice runs the stage `open_vocab` also keeps every sampled still (up to 900) and queues
`library_video_open_vocab` after the last window: the job runs the active prompt set on each kept still through the
segmenter and stores the hits as `open_vocab` boxes of the stills (targets with no `class_name` are skipped and counted as
`skipped_discovery_targets`: discovery runs on photos only; no set active: it ends at once with the reason; a
segmenter outage is tried again, then fails `segmenter_unavailable` with nothing of that page written). When the last window is stored the poster (the
sharpest still of the first third) becomes the video's thumbnail, and the video is searched like a photo.

A video the engine refuses is final and says why in words: it cannot be read, it is too long (6 hours) or too
large (8,192 pixels a side), too much of it is damaged, or the engine stopped three times with it in flight.
A video in a codec the graphics card cannot decode is first copied to a form it can (an analysis copy kept
beside the prepared versions, never played; one made by an older recipe is made again once, a copy the engine refuses
is not made again until the recipe changes) and then analyzed. An engine that is down is waited for (1, 5 and 15
minutes). The video's page, its tile and the jobs page say where each video stands; the analysis of the chosen
videos can be started again with `POST /curation/projects/{project}/library/videos/analyse`: the body is
`{"selection": {...}}` or `{"missing_stage": "ocr"}` (the library's analyzed videos that lack that stage), and an optional
`choice` (a preset or a stage set, a detector, classes and an interval, or `{"library_default": true}`) is kept as each
video's own choice. Every run keeps the stages a video already has; what it would still replace or drop (another
detector, fewer classes, a stage this server cannot run now) is listed by `POST .../videos/analyse/preview`, and the
route answers `409 reanalysis_drops_outputs` until `confirm_losses` is true. Nothing stored is dropped when the route
answers: the new run drops the old results when its first window is stored, so a refused or failed start leaves the
video as it was (a frame with a face you confirmed is kept). A video the server cannot run the choice for (an invalid
choice, a model not installed, no engine that runs the tasks) is refused with its reason and opened again by the
nightly check once the cause is gone. `OP_VIDEO_ANALYSE=off` registers videos and never analyses them; `OP_VIDEO_ENGINE_URLS`
lists the engines. While no engine answers the tick's `Status` call, the video's page and tile say that analysis is
not running on this server and point to the video engine's install steps (INSTALLATION.md, "Video analysis"),
instead of "Waiting to be analyzed".

The objects the engine followed are part of the library. A video's page lists each class it holds by name, most
seen first, with the stretches of the video in which it is seen ("A dog, seen 3 times."). The Objects filter and a
typed class name ("dog") list the videos holding that class beside the photos that do, and a class merged into
another counts as the other. The class facet counts a video once per class. A class exclusion rule hides a video
that holds the class from every list and search (at `block`, from every output made from the library), a video in
the locked folder is listed nowhere, and a video that is not analyzed yet holds no objects.

### Searching inside videos

A typed search lists analyzed videos beside photos in one ranked list. A video is found four ways: by the objects
the tracker followed (when the words name a class of the library, each video as strong as its best track of it),
by its pictures (the sampled frames, ranked by the same text tower and the same floor as photos, in the library's
encoder), by words read in a frame (signs, titles) and by words in its captions (embedded subtitles, a sidecar file,
or speech from OpenTranscribe). Each video is one hit, and the tile carries `moment`: the second to open the player
at, the span around it (frames at most 3 seconds apart join one span) and why it matched (`picture`, `text`, `caption`
or `object`, with the sentence). A search for a class (the class chip, or the typed name of a class of the library) gives each video
its `object` moment, the second its best track of the class is seen best, before any other way of finding it; a class that only a
hide rule or a smart album names gives none. The class chip with no words is the class's own list: the photos and videos that
hold it, the strongest detection first (a photo's best item, a video's best track), at most 500. Every span served for a video, whatever found it, lasts at least one sample interval (2 seconds). The library filter, a hidden or trashed video and the locked folder apply to videos
as to photos. `GET /curation/projects/{project}/library/videos/{image_id}/moments?q=` lists every matching span
of one video, every stretch of the class the words name first, then pictures, then text, then captions; it answers 404 for a video the person may not see.

### People in a video

The video engine's tracker follows each face through a video; a track never spans a cut. When a video is analyzed,
the face tracks job (`library_video_tracks`, queued after the last window) makes one track per followed face, picks the
sharpest face of each track as its **exemplar** and places the exemplars in the people of the library as it places a
photo's faces. Only exemplars are people-visible: the other faces of a track are stored but are in no count, face
search or review queue. A person who leaves the picture and comes back is two tracks and one person; two faces
of one frame are never one person (a photo's two faces are never one person either). A yes or a no on a face of a
track applies to its exemplar, so to the whole track. A person in one track of a video makes the whole video theirs
for exclusion rules and for what a created output may use, and a video stays out of created outputs while a person
rule exists until its tracks are done. A video's people state is pending until its faces are grouped: a video has
its face rows from registration (`face_detector`) and its grouping row once its analysis finishes, so the library's
people count includes the videos still waiting for their faces, and analyzing a video again puts it back to that
start. A face's tile is cut from the kept still of the frame the face was found in, never from the video's poster.
Forgetting a person removes every face of their tracks and their vectors.
`GET /curation/projects/{project}/library/videos/{image_id}/people` lists the people of one video with the spans
of their tracks.
`GET /curation/projects/{project}/library/videos/{image_id}/face_tracks` lists every face track of the video, whether
a person holds it or not: its span, the face that stands for it, the person (once placed) and where the grouping
stands. It is paged with `cursor` and `limit`.

## Email from sharing

People hear about what is shared with them by email, through your own mail account. An administrator sets the mail server and the sender under Settings, Server settings, Email (an upgrade imports the values an older `.env` held), and puts the account's password in `secrets/smtp/password`. Until the account and an https `OP_PUBLIC_URL` are set, nothing is written or sent, and email stays off while the password file of an account with a user name cannot be read; the admin's Remote access page and the outbound page say so.

Four kinds are sent: an album shared with you, photos added to an album (one email for each album every 15 minutes, with the count taken when it is sent: photos that are hidden, kept out, not yet processed or videos are not counted, and none left means no email), a comment on your album, and a partner share. An email holds words, a count and a link to the share's page after you sign in: no picture, no file name, no place, no person's name but the sender's, and no comment text. Each kind can be turned off in the account settings (`GET` and `PUT /curation/account/notifications`) or from the email itself (one click, `POST /curation/notifications/unsubscribe/{token}`).

Sending runs in the periodic worker, never in a request. A failed send is tried again after 1, 5, 30 and 120 minutes; after six attempts it is dropped. An administrator can email a person's setup or reset link instead of copying it (`POST /curation/admin/users/{user_id}/setup_link?channel=email`); the answer says it was queued and does not hold the link.

## Uploads into a shared album

An album link made with uploads on (`allow_upload`, with `upload_max_files`, default 200 and at most 2,000, and `upload_max_bytes`, default 2 GiB and at most 20 GiB) takes photos from anyone who holds it, and a person with a contributor or editor grant uploads with their own account. Both use the one upload receiver of the front: `POST /curation/s/{link_id}/upload` and `POST /curation/shared/albums/{share_id}/upload` take the same multipart form as `POST /curation/projects/{project}/ingest/upload`. Before it reads a byte the front asks the server who is sending. A link that is unknown, revoked, expired, or has uploads off is the one 404 of every share; a link with no file or byte left, or a body that would pass them, is 413 `share_upload_limit`; a body that would pass the library owner's quota is 413 `quota_exceeded`. The front stops reading a body at the smaller of the link's bytes left and the owner's quota left.

The photos are stored in the album's library, count against the link (files and bytes, counted in one step so two uploads at once cannot pass the limit together), are added to the album with the name the guest typed (`PUT /curation/s/{link_id}/me`) or the contributor's account, and show in the album once they are processed. The sender is told for each file only whether it was accepted or refused: a photo the library already holds is accepted too, and is added to the album only when it is shown now (not hidden, archived, trashed or kept out by a rule), so the answer never tells a sender what is in the owner's library. A format the ingest does not take is refused as for any upload. The owner gets one `photos_added` email row for each photo added, sent as one email for each album.

A contributor or editor can also copy photos they already have in their own library into the album, without downloading and uploading them again: `POST /curation/shared/albums/{share_id}/copy` takes `from_project` (the person's own library) and up to 2,000 `image_ids`, and answers 202 with the job `share_copy`. The server reads each photo under the rules of the person's own library, so a photo that library's block or hide rules keep out, hides, archives or trashes is never read, and it is counted in `left_out_by_rules`. A photo whose bytes the album's library already holds is not copied again: it is only added to the album, and only when it is shown there now. The rest are copied byte for byte by the front, each checked against the hash its record holds, then kept and processed like any upload. The job's result is `added`, `not_added` and `left_out_by_rules`; `not_added` never says why, so nobody learns what the owner's library holds or hid. A library that is not the person's own is the one 404 of every share, a viewer gets 403 `share_role_missing`, a library whose location policy removes or blurs places is refused with 409 `location_forbidden` and a sentence (the copy is the original file, with its place), and a second copy into the same album while one runs is 409 `job_busy`. The job runs as the album's owner, so the job routes do not show it to the contributor: `GET /curation/shared/albums/{share_id}/copy/{job_id}` answers its `status`, `done` and `total`, and when it ends the `result` (`added`, `not_added`, `left_out_by_rules`, `cancelled`) with the sentence to show in `message`. Only the contributor who started the copy can read it; anyone else, another album's job and an unknown id are the one 404.

`GET {L}/shares/links/{link_id}/uploads` serves what a link's guests added: the counts against the limits, each guest name with its number of photos and when it last sent one, and a sentence. `DELETE` on the same address moves every photo those guests added to the trash as one operation the owner can undo (`op_id`; more than 200 photos run as a job, `job_id`); a photo the library already held before the guest sent it is not theirs and is not moved. The photos stay in the album until the trash is emptied.

## Comments and likes in a shared album

People an album is shared with talk about it: `POST /curation/shared/albums/{share_id}/activity` adds a comment (`body`, and `image_id` for one photo; 201) or a like (`image_id` only; 201, and 200 with the existing like when the person already liked that photo). Any role may do both, a viewer too. A comment is 1 to 2,000 characters in Unicode NFC. Control characters other than line breaks and the characters that turn the direction of text (embeddings, overrides, isolates) are refused with 422 `share_comment_refused` and a sentence; everything else, markup included, is kept as plain text and served as a plain string, so no markup is ever produced by the server. While the owner has comments off the same code answers 403 and the old comments stay. A comment or like on a photo that is not in the album or is not shared now (hidden, archived, trashed, kept out, not processed, a video) is the one 404 of every share. The album's owner gets one `comment_added` email row for each comment (never for their own); it holds ids, not the text.

`GET /curation/shared/albums/{share_id}/activity?cursor=` lists what happened, newest first, 50 lines a page (`next_cursor` is the cursor of the next page): comments, likes and "Sam added 12 photos" (one line for each person and day, from who added what). A line about a photo is left out while that photo is not shared now, and is back when the photo is. Each line carries its served sentence, the author (a person who left is served as "A person who left"), the photo's tile under the share's own address, and `can_delete`. The page also says whether comments are on, the sentence to show when they are off, and the longest comment.

`DELETE /curation/shared/albums/{share_id}/activity/{activity_id}` deletes a comment or a like: the author deletes their own and the library's owner any. Anyone else, and a line that does not exist, get the one 404. The owner moderates from their own side with `DELETE /curation/projects/{project}/library/albums/{album_id}/share/activity/{activity_id}` (204, 404 for a line that is not there). A photo that is erased takes its comments and likes with it.

## Settings and the config store

Per-project settings are one shared document. Prompt packs, region profiles and VLM
endpoints are immutable revisions, and activation is a separate step.
[Settings and config](../docs-site/docs/guides/settings-and-config.mdx).

## Class registry and class identity

Class identity is the name, never the index. Anything that crosses a boundary (import,
combine, export, train, promote) pairs classes by name.

A project's class registry lives in PostgreSQL (`class_registries` and `project_classes`). Writers
of one project serialize on its registry row, so concurrent class writes never lose a class or give
two classes one id, and ids are never reused. A class name compares by its normalized key (`Car`,
`car` and `car` are one class); a deprecated name can be reused by a new active class, and
restoring a deprecated class while an active one holds its name answers `409`. There is no class
cap. `class_registry.json` is only an export snapshot and a training pin. Manage classes in
[Projects](../docs-site/docs/guides/projects.mdx) and the
[Cropwright classes page](../docs-site/docs/cropwright/user-guide/classes.md). The
rule is in [`ARCHITECTURE.md`](ARCHITECTURE.md) and
[`VISION_AND_GOALS.md`](VISION_AND_GOALS.md).

## The lock rule

Automated writers never overwrite a class or box that a person or a validated import
decided, or an item in the frozen test holdout. Skipped items are reported as
`locked_skipped`. See "Concurrency and the lock rule" in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## Jobs

Work that outlives a request is a **job**: a row in PostgreSQL run by a Celery worker, with a
status (`queued`, `running`, `paused`, `cancelling`, `completed`, `completed_with_errors`,
`failed`, `cancelled`, `interrupted`), progress and a result. These routes answer **202** with
a job id instead of working inside the request: project create, delete and combine; batch
label (`PUT .../crops/batch_label`), `POST .../crops/move` and `POST .../label_ops/{op_id}/undo`;
`POST .../crops/region/undo_batch` and `POST .../review/new_class_proposals/resolve` once more
than `OP_BATCH_SYNC_MAX` items match (default 500; below it they answer 200 as before);
dataset upload and import; bulk ingest and ingest source runs; assist runs; the auto-label start;
scores, probe, projection rebuild and false-positive centroid builds; promote; VLM batches;
cluster runs and activation; embedding space create, build and retire; near-duplicate runs; and
the source backfill. Poll `GET /curation/projects/{project}/jobs/{job_id}` (or
`GET /curation/jobs/{job_id}` for a deployment job such as project create); the list is
`GET /curation/projects/{project}/jobs` (newest first, `kind` and `status` filters, keyset
pages). Another project's job answers `404 job_not_found`. Cropwright follows the job and
refreshes when the event stream says it finished.

- **One at a time.** A kind that may run once per project (or once per scope) is *exclusive*: a
  second start answers `409 job_busy` naming the active job. A repeat of the same start with the
  same `Idempotency-Key` header returns the first job.
  Every start route takes that header. The page you are on disables the start button while the
  served state says one is queued or running, so a reload still shows it.
- **Crash recovery.** A worker that dies leaves a job the reaper (every 30 seconds) marks
  `interrupted`; a resumable job is resumed, others can be resumed by hand. A queue whose worker
  profile never started has its jobs failed with that reason, so they do not wait forever.
- **Cancel and pause** are database writes the worker reads between slices of work. A project pause
  (`POST .../pause`) stops every worker for that project and `.../resume` lifts it.
- **A queued message needs its worker.** The `curation` profile starts the workers for the
  cluster, auto-label and assist-loop queues; without it those jobs stay `queued`.

## Region profiles

How regions are found inside an item. Data, stored per project, no built-in default.
[Region profiles](../docs-site/docs/guides/region-profiles.mdx).

## Multi-box regions

Every item holds its regions as one list, `region_boxes`. Edit routes, states, and
box-level browse and clustering:
[Multi-box regions](../docs-site/docs/guides/multi-box-regions.mdx).

## Motion photos and 360 photos

A Pixel or Samsung motion photo (an Android Motion Photo: a JPEG with a short video inside it) behaves like an iPhone Live
Photo: its tile plays the clip when the pointer rests on it. After each photo run the library takes the video out of the file, but
only once its place in the file has been checked (it must end the file, start after the picture, and begin like a video). A file
that fails the check is shown as a still, and its info panel says why in one sentence (`PhotoDetail.motion`: the refusal `code` and its `note`). `GET /curation/projects/{project}/library/photos/{image_id}/motion/playback` says how to play a photo's clip for what the browser can play: a clip the browser opens is played from the photo's `motion` file, and one that needs a remux or a transcode (an HEVC clip in a browser without HEVC) is answered with that mode. The clip's stream facts are stored when it becomes a member of the photo (the scan, an adopted clip, an Android motion photo or a phone upload), so the plan needs no read of the file. `POST` to the same path with the mode starts the copy, or joins the one that is running; a copy is also made ahead for today's Live photos. The copy counts against the same cache bound as a video's, is served by the video routes under the still's id, and goes with the photo when it is erased. Samsung's own motion
form and HEIC motion photos are not taken out yet.

A 360 photo is known by the projection written in the file (`XMP-GPano:ProjectionType`, equirectangular only). The photo viewer
opens it as a sphere: drag or use the arrow buttons to look around, scroll or the plus and minus to zoom, the full-screen button
to fill the screen. If the picture cannot be shown as a sphere it is shown flat. Photos already in a library get their 360 flag
the next time their metadata is read again (the capture reader is now `capture@6`).

A photo's HDR kind is read from its own tags when it is read: `gain_map` (an Ultra HDR JPEG, an Apple gain map JPEG or HEIC, an AVIF or HEIC with a tone map), `pq` or `hlg` (a HEIC or AVIF still with that transfer characteristic) or `none`. The photo's info says it ("HDR (gain map)", "HDR (PQ)", "HDR (HLG)", "Standard range") and says nothing until the photo has been read. A photo already stored is read once more after the update (`capture@6`). No pixel is read for it.

## Plate text

A region profile with `plate_text` set marks its regions as plate text (a registration
mark, a serial number). The text is ordinary data of the person's own photos and is read by default.
The project's mode decides what happens to a reading: `raw` stores it as text, and `off` reads,
stores, shows and searches no text. A project gets the lower of its own setting and the deployment
ceiling `OP_PLATE_TEXT_MAX_MODE` (default `raw`; `off` forces `off` everywhere; a value other than
`off` or `raw` refuses startup), and a project with no setting of its own gets `raw`. A profile that
does not set `plate_text` is not affected. In a library the text read on a photo's objects is part
of the photo's word-search document, so the library's word search finds a plate; no share, link, guest
answer or share zip carries it today (a per-share switch is planned), and an export carries it only
with its include option. Turning plate reading off removes the stored plate readings; copy text, the
text read from the whole photo (a line on a plate box included), stays stored and in word search in
every mode, and the image-meaning half of search (`q=`, the photo encoder) can still
match characters that are visible in a photo, the same way it matches any visible text.

`GET /curation/projects/{project}/privacy` answers the plate mode (`plate_mode`), the ceiling, the effective
mode, the modes this build offers, the retention, the display action of faces and of plates on each surface
(`in_app`, `shares`, `exports`: `show`, `blur` or `hide`), a library's own face switch (`faces_enabled`, read only
here; the library settings change it) and the revision (0, plate mode `raw` and every action `show` while the project
has no setting). `PUT` on the same path replaces the whole row and names all six actions: the first call sends
`expected_revision` 0 and creates the setting, later ones send the revision they read and a stale one answers 409
`revision_conflict`; a mode above the ceiling answers 422 `plate_text_mode_above_ceiling`, and
any other mode or action value is a 422 of the request model. When a library's effective mode turns to `off` the
same request queues the purge job (`plate_text_purge`) and answers its id in `purge_job_id` (the `PUT`
takes an `Idempotency-Key`; the field is null while a re-read or a vote runs, and a ten-minute check starts
the purge then); when it turns back to `raw` the plate pass is started, so photos that arrived while plates were off
are read. A deployment ceiling that is flipped to `off` is found by the same check. A workspace keeps
what is stored until the purge command. While the effective mode is `off`, a reading a worker finds is not stored (not in the
readings, the box state or the search copy), a typed reading is refused with `400 plate_text_off`,
and a box a person draws is kept without its text. Copy text, the photo's own text lines, is never
removed or hidden by the mode, in a library or in a workspace.

A reading is kept as long as its photo unless the setting `raw_retention_days` ("keep for N days", 1 or more; none by default)
is set in the privacy settings. Once a day (UTC) an hourly check starts the `plate_text_purge` job with that bound for each
project that has the setting and a reading run older than it. The job removes the readings of an item whose readings were
all made more than that many days ago (the age is the start of the reading's run), in any mode, without pausing the region
stage; an item with one newer reading stays whole. A workspace whose active region profile marks no plate text is skipped.
The purge above, which removes everything at once, is unchanged.

A library purges itself when it is set to `off`. To count what is stored, or to purge a workspace, set the project to `off` and run
`./openprocessor plate-text purge --project <slug> --dry-run` (counts every place that holds a
reading), then `--yes`. The purge is the job `plate_text_purge` of the library workers: for the
objects the active region profile marks as plate text (its `parent_classes`, every item when empty;
in a library every item, since a library's region text is always plate text) it removes the readings, the text of the claims that hold a typed reading or a drawn box's text (each
claim keeps its id, so the box keeps its place, state and lock and the undo history reads as before),
and the crop text lines (the photo's own text lines are copy text and stay), refolds the boxes, rebuilds the photos' word-search
documents (in a library they hold the text read on a photo's boxes; the count `photo_search` is the
photos whose document still does), and counts every place before and after. It refuses unless that project's own mode is `off` and, in a workspace, an active region
profile marks plate text (`plate_text_not_marked`); other projects and the deployment ceiling are not touched. It
pauses the project's region stage while it runs and resumes it after, and it excludes a re-read and a
vote; there is no route for it. An object is in the purge's scope by its current class or proposal or
by any class a claim ever gave it, so a relabel does not hide its reading, and the claims of a photo
that hold a reading are emptied whether their item still exists or not (an undone drawn box, an item a
re-detect dropped). The scope is read again in every chunk. See
[SECURITY.md](../SECURITY.md#privacy-plate-text) for what it does not reach.

Going back to `raw` after a purge: a box where a person typed a reading keeps the person's decision.
The purge removes the text and keeps the fact that a person typed it, so the box shows no text, no
machine reading fills it and a vote skips it until a person types again. A drawn box whose text the
purge removed has no typed reading and no stored reading either (a drawn box has no stored row to
keep a machine reading on), so a re-read counts it as `claim_only` and a person types its text. To
have the plate boxes of an import read, import them with `label_trust` `suggestion` and accept
them: the boxes then keep a stored row and a re-read reads them.

Each stored reading carries a tier: `confident` (only when the profile's `text_confident_char_min`
is above 0 and the weakest character reaches it), `partial`, or `none`. The shipped plate example
profile (`examples/region_profiles/license_plate.json`) finds plates with the shipped detector
`plate_detector` (the segmenter prompt stays as an optional second leg) and reads each plate cut with
both readers, PP-OCR and the plate reader `plate_reader` (`text_recognizer: pair`, with
`text_reader: ocr`, because a VLM has no place in the pair). Agreement of the two readers marks a
reading `confident`; the cut stays 0 and has no effect under `pair`. With the plate reader not installed
(`./openprocessor models install --only plate_text`) the profile still activates and PP-OCR reads
alone; the profile's status says `reader_missing`. A profile without `pair` and with the cut at 0 has
readings that are `partial` or `none`. The vote method is `off` in the example. `GET /curation/projects/{project}/plate_text/groups`
lists the folded texts of `partial` and `confident` readings in folded-text order; a group opens in
the crops list with its `same_text_as`. While the mode is `off` the groups answer holds no group of regions that are plate text (a library's always; a workspace whose
regions are ordinary text keeps its groups), a
box carries no `text*` field, and the crops list answers `400 plate_text_off` to `region_text` and
`same_text_as`. `GET /curation/projects/{project}/plate_text/words` serves the labels, help lines
and empty-screen sentences the screens show for the modes, match kinds and tiers.

Photos of one object taken in a burst can agree on one reading. The profile's `text_vote_method`
(`off`, `best_frame`, `aligned_vote`) says how; the default is `off`, because the run that measured
plate text did not measure a gain from the vote (`docs/research/plate_reading_eval.md`), and
every photo then keeps its own reading. `text_vote_basis` says which photos are frames of one object:
`near_dup` (a group of the current near-duplicate run of the items) or `capture_window` (that group
cut where two photos were taken more than `text_vote_window_s` seconds apart); a group needs
`text_vote_min_frames` photos with a reading. A vote stores one reading per member box, with the
number of photos and how many agree. A reading a person typed decides its group and is never
out-voted; typed readings that disagree leave the group without a vote.
`POST /curation/projects/{project}/region_text/vote` starts a vote by hand, and a minute tick starts
one when a project holds readings newer than its last vote, they have been still for 30 seconds
and no item waits for the region stage. No write sets a flag: the tick compares the highest key of
the stored readings with the one the last vote covered.
`POST /curation/projects/{project}/region_text/reread` reads the text of the accepted stored boxes of
a filter's items with the OCR reader of the active profile (a filter that names a text is refused
with 422). It includes the boxes of an item whose boxes a person or an import validated, and it
writes only readings: a box, its state, its class and a reading a person typed are never changed,
and nothing goes back to the region worker or the VLM. The job ends when the readings are stored,
is pausable and runs in slices, and an engine that is down fails it so it retries. Its run counts
`items`, `boxes_read` (`confident`, `partial`, `none`), `typed_skipped`, `claim_only` (a box with no
stored row), `changed_skipped` (the box moved or was typed while it was read) and `unreadable` (its
cut could not be made). A re-read replaces readings in place and so starts no vote by itself:
start one with `POST .../region_text/vote` afterwards. Both answer a job reference and
refuse with 409 `job_busy` while one of the two runs. `GET /curation/projects/{project}/region_text/runs`
lists the runs with their counts, newest first; a run holds codes and counts, never a reading.

## Prompt packs

The VLM prompts and vocabulary the labeler uses.
[Prompt packs](../docs-site/docs/guides/prompt-packs.mdx).

## Assist runs

Send a crop, a selection, a cluster or a filter to the VLM and get
suggestions back: a class and the attributes the prompt pack declares. A representative
sample keeps a large cluster cheap. The run never writes a label: a human- or
import-locked, validated or holdout item keeps its class, and the answers, including a
locked item's, are stored apart from the labels. Dry run by default.

A run over a cluster also returns a proposal: the class most of the sampled
answers agree on, shown with the distribution, once at least three answers agree past the
gate (`min_agreement`, default 0.6). Nothing is labeled until you apply it, with a dry-run
count first (`POST .../assist/runs/{run_id}/apply`). Apply labels the scope's current
members as you would by hand, skips every locked or validated one, and refuses
(`scope_changed`) when a new cluster partition has moved the members since the run.
[Assist runs](design/curation_api_contract.md#assist-runs).

Cropwright's **Assist…** button on a cluster page is the front end of this: pick the
selection, all members or a representative sample, the actions and the VLM, read the
server's dry run (members sent, estimated VLM calls), start, and read the proposal card
(agreement, votes, attribute suggestions, an explicit **Apply** with the dry-run count and
the `scope_changed` refusal). The guide, with the recipe and the segmenter verification
choice: [Selective VLM and segmenter assist](../docs-site/docs/guides/selective-assist.mdx).

To label a whole project this way, the **auto-label loop** samples every cluster, writes a
class to the rest of a cluster only when an exact bound shows it homogeneous (a machine
label, not validated, kept out of the training export until reviewed), splits what fails and
leaves the rest for review, within a hard VLM budget, with an optional second-model audit and a
rollback. Its whole record is in PostgreSQL. The budget counts crops, requests, tokens and wall
time (charged per time slice, so a long loop yields between slices), a loop can be paused and
resumed (`POST .../assist/loops/{loop_id}/pause` and `/resume`; a resume is refused while the project is
paused or the VLM is unavailable, and the response says which) and its budget edited while it runs
(`PATCH .../assist/loops/{loop_id}/budget`). Presets are `assist_loop_presets` documents: [Auto-label loop](../docs-site/docs/guides/auto-label-loop.mdx) and
[the routes](design/curation_api_contract.md#auto-label-loops).

## Test on a crop

Try a draft pack or profile on stored crops before activating it. Read-only.
[Test on a crop](../docs-site/docs/guides/test-on-crop.mdx).

## Choosing a VLM

Endpoints are registered once per deployment and activated per project. The page
covers the registry workflow, the URL policy, local models, `./openprocessor vlm`, the
per-project policy and its scopes.
[VLM selection](../docs-site/docs/guides/vlm-selection.mdx). In Cropwright:
[VLM models](../docs-site/docs/cropwright/user-guide/vlm-models.md).

When external use is enabled, external VLM endpoints and the hosted research judge may
receive any region kind and contact-sheet image.

## Keymaps

Per-project keyboard bindings for the labeling frontend.
[Keymaps](../docs-site/docs/guides/keymaps.mdx).

## Ingest

Ingest does duplicate detection, a quality gate, PE embedding
and bulk indexing. Routes for one image, a batch, an upload, and a folder or manifest
run are in the [API reference](../docs-site/docs/api-reference/curation.mdx).
Cropwright steps: [Ingest](../docs-site/docs/cropwright/user-guide/ingest.md).

A photo is stored whole or not at all: its row, its objects with their classes and boxes, its
capture data, its vectors and the `crop.created` events go in one database transaction per commit
group, and a group that fails is run again photo by photo. A `duplicate` answer means the project
already stores those bytes. A project made before the record store has no vector tables: ingest into
it refuses and says to create a new project and ingest again.

### Bulk ingest

A folder or manifest of thousands of images runs as a background job that goes through
`POST /curation/projects/{project}/ingest/batch`. Every new photo goes to the frame engine, which
decodes it; while the engine is not ready the route answers `503` with `Retry-After`, and the run
waits and resumes instead of failing files. Within a request each photo moves on its own from the
engine's answer to its write, and the database work runs in at most three commit groups. Use `scripts/curation/bulk_ingest.py`
inside the `api` container, which listens on port 8000 there:

```bash
docker compose -p <project> exec api-py python scripts/curation/bulk_ingest.py \
  --project <slug> --folder /data/source/<dir>
```

Defaults are batch size 16 and concurrency 16
(`GET /curation/projects/{project}/ingest/bulk/config` shows the bounds). The measured
rate is in [PERFORMANCE.md](PERFORMANCE.md#bulk-ingest-runner). The full procedure for a
large share (mount, trial run, resume, time and disk estimate) is
[Ingest a large folder](../docs-site/docs/guides/ingest-large-folder.mdx).

### Ingest policy

Each project has a policy with two independent parts: a `detect` filter on the
detector output and an `embedding.mode` (`all` or `selected`). It affects future ingests
only. Whether objects get vectors at all, whether the whole photo gets one and whether new
objects are placed in clusters are not policy settings: they are stages of the project's
processing choice (`GET`/`PUT /curation/projects/{project}/processing`).
[Ingest policy](../docs-site/docs/guides/ingest-policy.mdx).

### Ingest profiles

A project's ingest detector is its active **ingest profile**, a named, revisioned config
document (`/curation/projects/{project}/ingest_profiles`) holding a list of `detectors`
(1 to `OP_INGEST_MAX_DETECTORS`; every detector serves fused boxes), each with `model`,
`version`, `input_size`, `labels_path`, `confidence_floor` and `batch_limit`. An entry
that names the retired `output` field is refused, naming it. With none active, the
deployment's `OP_INGEST_PRIMARY_*` / `OP_INGEST_SECONDARY_*` settings apply. Activating
checks that the frame engine serves the models. The ingest policy no longer has a `detector` field:
a stored one is reset with a logged message and the project falls back to the deployment
detector until a profile is activated.
[Ingest profiles](../docs-site/docs/guides/ingest-profiles.mdx).

### Items without an embedding

An item stored without a vector has `embedding_state` `not_selected`, `deferred` or
`failed`. `not_selected` comes from the `selected` mode. `deferred` comes from a
combine that dropped a vector, and from an ingest of a project whose processing choice
has `embed_crops` off. Clustering, kNN search and the
VLM stage skip these items. Embed them with
`POST /curation/projects/{project}/reprocess`, scope `embed`, `only_missing: true`.
[Embedding state in Cropwright](../docs-site/docs/cropwright/user-guide/embedding-state.md).

### Embedding use cases

The ways an item gets a vector after ingest (moved box, failed embed, policy skip,
import, new embedding model) are covered by the same reprocess scope:
[Reprocess](../docs-site/docs/guides/reprocess.mdx).

### Ingest sources and S3

Bring images in from an S3 or S3-compatible bucket, and keep a project fed by a poll
watcher, a cron schedule or an S3 event webhook. Covers the allow-list
(`OP_S3_ALLOWED`), credentials, the source routes under
`/curation/projects/{project}/ingest/sources`, resume and troubleshooting:
[Ingest from S3 and watched sources](../docs-site/docs/guides/ingest-sources.mdx).

#### A file edited in place

A watched-folder file is known by its path. When you save over one (a crop, an exposure change) the library keeps
**one** photo for it: the photo keeps its `image_id`, albums, favorite, titles and the names of its people, and
everything derived from the pixels (thumbnails, previews, embeddings, faces, colors, text, place, near-copy
stacks) is computed again from the new bytes. Machine faces the engine finds in the same place (overlap of at least
0.5) are the same faces and keep their person; machine faces with no counterpart are replaced; faces you drew or
imported stay as they are and, when a crop or rotation moved the pixels under them, the run counts them in
`human_geometry_kept` and never moves them. The ingest answer for such a file has `refreshed: true`.

A change counts as an edit only with evidence: the file's version (`<mtime_ns>:<size>`) differs from the one the photo
was made from, or, for a photo that has no stored version, the file's time is later than the photo's first ingest.
The same bytes with a new time change nothing but the stored version. New bytes with the old time, which is how bit
rot looks, are refused as `content_changed_in_place` and stay a health finding; so is a video. Two present photos at one
path (made before this rule) are refused as `path_held_twice` until the repair has left one; bytes that another
photo already holds are a conflict: nothing is merged or deleted and the health finding names the other photo. A
file another run changed at the same moment fails as `changed_meanwhile` and is tried again.

The residual: **an edit that keeps both the modification time and the size is not detected**, because that is what
the library compares (Immich compares the time alone and has the same limit).

`python -m scripts.curation.repair_same_path_photos --project SLUG` lists the photos that share one watched file;
with `--apply` it keeps the oldest of each, removes the newer ones (rows and generated files, never your file) and
sends the file through ingest so the kept photo is refreshed. A group with a combine copy is left alone, and a group
whose newer photos hold your decisions is refused unless `--include-claimed` (their decisions are removed with them).
It is the job `library_path_repair`, one at a time and never beside a source run.

## Dataset import

Bring a labeled YOLO, COCO, Pascal VOC, Open Images, CVAT, Label Studio, KITTI,
CreateML or LabelMe dataset, or an OpenProcessor export, into a project.
Preview, decide each class by name (`map`, `create`, `skip`, `region`), import, undo.
[Dataset import](../docs-site/docs/guides/dataset-import.mdx).

The layouts the importer detects, how each maps to boxes and the issue codes are in [Dataset import](../docs-site/docs/guides/dataset-import.mdx). Class identity is always the name.

## Reprocess

Re-run `detect`, `open_vocab`, `region`, `vlm`, `embed`, `faces` or `ocr` over images, items or a
filter. Dry run by default, and it reports what the lock rule skips.
[Reprocess](../docs-site/docs/guides/reprocess.mdx).

## Open-vocabulary detection

Text prompts run through SAM 3 over the whole image: one segmenter call per image carries every prompt
of the set, so the image is encoded once. Needs the segmenter.
[Open-vocabulary detection](../docs-site/docs/guides/open-vocabulary.mdx).

## Combine projects

Build a new project from 1 to 8 existing ones, with class mapping by name.
[Combine projects](../docs-site/docs/guides/combine-projects.mdx).

## Review, search and clustering

Review queues, semantic search, item clustering, the auto-label job, the shared item
filter and bulk actions on a selection. "More like this" ranks items by similarity to a crop's
stored vector (`GET /search/similar`), no encoder needed; `POST /search/image` ranks them by an
uploaded picture or a region of a project image. `target=box` on the three search routes ranks the
per-box vectors and returns the item with the box that matched (`matched_box_id`).
[Cropwright review](../docs-site/docs/cropwright/user-guide/review.md),
[workspace](../docs-site/docs/cropwright/user-guide/workspace.md),
[item filter](../docs-site/docs/cropwright/user-guide/item-filter.md). What starts a
clustering run, and when:
[Workers](../docs-site/docs/operations/workers.mdx).

### Embedding spaces

Search and clustering read vectors from a **space**: one vector table written by one encoder
version for one target (`item`, `box`, `frame`, `item_text`). A project starts with one primary
space per target (the PE-Core vectors it already has). To try another encoder without touching
the primary: `POST /curation/projects/{project}/embedding/spaces` registers a candidate space,
`.../spaces/{space_key}/build` fills it in the background (a reindex run, cancellable; the primary
keeps serving), the search and cluster routes take that space as `space` so you can compare, and
`.../spaces/{space_key}/promote` swaps it in as the primary in one step (the previous primary
becomes optional; promote starts a new cluster run and a near-duplicate score on the new vectors).
`.../retire` removes a space and its field. A build refuses when the subject count it sizes
the space from cannot be read (`embedding_capacity_unknown`); a space that is not yet ready answers
`embedding_space_not_ready`. `GET .../embedding/spaces` lists them and
`GET /curation/embedding/models` lists the encoder versions the deployment can serve. Items report
`embedding_states` per space.

### Cluster runs and activation

A clustering run produces a **partition**, a versioned result that never overwrites the serving
one. `POST /curation/projects/{project}/clusters/runs` starts a run (202) for a target and level
with a `cluster_profile` (the method, the parameters, CPU or GPU); each cluster has a stable
`cluster_uid` that survives re-runs, and every member belongs to one cluster.
Read the result and compare it to the serving one with `GET .../clusters/partitions` and
`GET .../clusters/partitions/{partition_id}`, then `PUT .../clusters/activation` (202) to serve it;
a stale activation answers `409 partition_conflict`. New items are placed on the serving partition as they are ingested, and a
periodic refresh starts a full run when the project has grown enough (the profile's refresh
rule; a running auto-label loop holds it). `GET .../clusters` pages the served clusters with
server-side sort and filters, and `.../clusters/{cluster_uid}/facets` counts one cluster's members.

### Near-duplicates

Exact duplicates are caught at ingest by content. Near-duplicates are found by vector similarity
and kept as groups, at the image level and the item level: `GET /curation/projects/{project}/near_duplicates/status`
says whether the groups are current, `POST .../near_duplicates/runs` starts a full run (the
service also keeps them current in the background; an item-level run answers 409 `no_image_run`
until the image level has a current run), `GET .../near_duplicates/groups` lists them,
and `POST .../near_duplicates/decisions` records that a pair is `same` or `different` (a decision
survives re-runs and is removed with `DELETE .../near_duplicates/decisions/{decision_id}`). The
cuts are a `near_dup_profile`. **The holdout rule:** a frozen test set must not contain
look-alikes of training items. Freezing holds out every member of a leak group that has a selected
item, and the first freeze needs a current item-level run. Before any freeze nothing is refused;
once a holdout is frozen, a re-freeze or an export answers `409 near_dup_stale` while groups are
stale, so run `near_duplicates/runs` first. An export can keep one representative per group
(`collapse_near_duplicates`).

## Capture time and location

Ingest reads each new photo's capture metadata with [ExifTool](https://exiftool.org/) (the
release pinned in `docker/buildlib/exiftool.pin`, installed in the API image), through a pool of long-lived `exiftool -stay_open`
processes in the Rust front (Python's ingest and backfill ask it);
none is started per image, every read has a timeout, and a process is restarted after a failure.
Python applies the project's location policy to the document the front returns. What is kept:

- the capture time: `DateTimeOriginal` (else `CreateDate`) with `SubSecTimeOriginal`, as a wall-clock
  time without a zone (`capture.taken_local`), and as UTC (`capture.taken_utc`) when the offset is
  known, from `OffsetTimeOriginal` or from the GPS UTC time rounded to 15 minutes. The file's
  modification time (`ModifyDate`) is never capture time;
- camera make, model and lens, focal length, orientation;
- the GPS fix: signed decimal latitude and longitude, altitude, accuracy and heading. (0, 0), a
  coordinate out of range and a fix flagged void are no location.

A missing or damaged tag leaves that field empty and never fails an ingest. If ExifTool itself is
unavailable the image is ingested with `capture.exif_status` `unknown` and no coordinates, the failure
is logged, and the capture step of the source backfill reads it again later.

The photo holds the whole `capture` object (`photo_capture`); each item carries only the two times
(`capture_taken_local`, `capture_taken_utc`). **No coordinate is ever copied to an item, a label, a
manifest, a training file, a VLM request or a log.** The item wire has a `capture` object without
a position (`has_location` says a fix was in the file); `GET /crops/{crop_id}` adds the camera details.
`GET /crops` (and every route that takes the shared item filter) accepts `taken_from` and `taken_to`,
inclusive ISO days, matched on the UTC capture time and, where the offset is unknown, on the wall-clock
time read as UTC (floating time, so a photo near midnight may land on the neighboring day).

### XMP sidecars

A photo library can export what a person changed (capture time with its offset, position under the
location policy, title, caption, keywords) as standard `.xmp` sidecars: `POST
/curation/projects/{project}/library/sidecars/export`. The files are made by ExifTool and kept in the
project's derived store, never beside an original; source folders are never written. Each file names its
maker (`xmp:CreatorTool` is `OpenProcessor`) and the library it came from (`xmp:Identifier` is
`openprocessor:<library id>`).

An exported sidecar is imported only into a different library. To move edits to another library, put
the photo and its sidecar side by side (`photo.jpg` and `photo.jpg.xmp`) in a folder the other library
reads. When that library ingests the photo as a new one, the sidecar's values become **claims** of an
import (the operation "Imported the edits of N photos from XMP sidecars"), not values the file has: the
photo's own embedded values stay as read, a person's later edit beats the import, and undoing the
operation takes it back. A library never reads the sidecar of a photo it already holds and ignores a
sidecar that names itself, so an export does not come back as the library's own data. A sidecar another
tool wrote (Lightroom, darktable) keeps the XMP convention: its values beat the embedded ones as read
values.

### Location policy

`GET` / `PUT /curation/projects/{project}/location_policy` set what a project keeps of a photo's
position (default `store`; a project upgraded from 0.6.0 starts at `drop`):

| Policy | Stored | Served |
|---|---|---|
| `store` | the fix as read | the Map page |
| `store_coarse` | latitude and longitude rounded to 0.01 degree (about 1 km), no altitude or heading | the Map page, cells no finer than about 1 km |
| `drop` | no coordinate | nothing; the Map page is absent |

A change to a policy that keeps less (or the same again) starts the `source_backfill` job with its
`location_purge` step alone and answers its `purge_job_id`; the step removes or rounds every stored
coordinate, one page of photos at a time, and records counts only. That covers the file's position, one a
person, an import or a GPS track gave a photo, the places computed from them and the positions of objects seen
in videos. If a source backfill is already running the change is saved and the call answers `409 job_busy`;
the purge then starts by itself after that backfill ends. A library's photo page, tile alternative text, search
suggestions and typed-sentence chips follow the new policy before the purge has run. Loosening a policy restores
nothing read from a file: a cleared coordinate is read again only by re-ingesting it. A position a person or an
import set stays in the library's edit history, so after `store` is set again it can come back the next time the
photo is updated. Files made before the change (slideshow videos, saved print layouts, `.xmp` files and zips
that have not expired) keep the place they were made with. A `drop` project's exports
strip the GPS tags from the copied image files losslessly (ExifTool); the stored originals keep their
bytes. `store` and `store_coarse` projects export the files as they are, embedded GPS included. A
combine keeps a copied photo's position only as far as the target project's policy allows.

`POST /source_backfill/runs` takes an optional `{"steps": [...]}` from `capture` (reads the capture of
photos that have none, such as a photo whose ingest-time read met a reader outage) and `location_purge`.

### Map

The Cropwright Map view of the Workspace shows where the photos were taken when the project has stored positions and
its policy serves them (`GET /map` is `available`). The server aggregates positions in PostgreSQL
(one grouped read over the stored position, a marker at each cell's centroid, at most 5000 cells per response),
so a large project never ships its points: `GET /map/cells` answers a GeoJSON FeatureCollection
(`application/geo+json`) for a zoom and a bounding box; a cell's photos are listed with `GET /images?geo_bbox=` and
summarized with `POST /selection/summary`, using the cell's served bounds. Both map routes take the shared item filter and `taken_from` / `taken_to`; an item-level predicate is part of the same
statement, so it has no cap on the photos it matches.

The browser draws the basemap from `OP_MAP_TILE_URL` (default
`https://tile.openstreetmap.org/{z}/{x}/{y}.png`, attribution `OP_MAP_TILE_ATTRIBUTION`). **Each tile
request tells the tile server which area is on screen**: use a self-hosted tile server to keep
locations on your network. The OpenStreetMap server's
[tile usage policy](https://operations.osmfoundation.org/policies/tiles/) applies to the default.

### Videos a browser cannot open as they are

A clip whose wrapper or sound a browser refuses (an iPhone clip tagged `hev1`, a QuickTime file, uncompressed PCM
sound) is **remuxed**: the picture is copied untouched into an MP4 a browser opens and the sound is copied, or
encoded to AAC when a browser cannot decode it. It takes seconds, not a re-encode, and runs as a job on the
`media_remux` queue in the media worker, never in a request. A clip that is damaged or in a form the server will not
convert fails with a plain reason, and a failed preparation is asked again at once when the cause was transient
(a timeout, a cancel, no room, a lost worker) and after 10 minutes otherwise. A preparation whose job died is shown as
failed and replaced by the next ask.

Behind Cropwright the bytes of a video (the original, a remux, the HLS playlist and segments) are sent by nginx from
disk: the API checks the project and the request, then answers with an empty body and an `X-Accel-Redirect` header
naming the file, which nginx serves from read-only mounts of the store and the source folder, with its own byte
ranges. A request that does not come through Cropwright's nginx is answered by the API with the bytes, as before.

A video's scrubbing previews are a storyboard: JPEG sheets of 160 px tiles, ten by ten, one tile every 2 seconds (the
interval widens for a video that would need more than 200 tiles). `GET /curation/projects/{project}/library/videos/{image_id}/storyboard.vtt`
answers the WebVTT track the player reads, one cue per tile, each naming its rectangle on a sheet with `#xywh=`, and
`GET /curation/projects/{project}/library/videos/{image_id}/storyboard/{sheet}` the sheet (`0.jpg`, `1.jpg`, ...). Both
answer 404 for a video in the locked folder or the trash, and `playable_not_ready` until the previews were made.
The sheets are made when a video's analysis finishes (and again by the ten-minute catch-up below, for a video that has
none, and by the nightly health check for every analyzed video that has none or one made by an older method, at most 200 a night), and an HDR video's
tiles are tone-mapped to SDR so they look like the picture. A storyboard recorded for other facts than the video has
now (another duration, so another tile count) is made again rather than kept. Each stored storyboard records the
method's version (`STORYBOARD_VERSION`); when an upgrade changes how tiles are cut, the nightly check rebuilds every
older storyboard over its sheets, a few hundred a night, with no manual step. While a video is rebuilt it shows no
scrubbing previews rather than a mix of old and new tiles.

A video's grid tile can play a short silent preview on hover: 6 seconds from the start of the video's highlight (one
third into the video when it has none), 480 px on the long side, H.264 from the graphics card, HDR tone-mapped to SDR.
A tile carries `preview_url` (`GET /curation/projects/{project}/library/videos/{image_id}/preview`, an MP4 with byte
ranges) only once the preview is ready, and the preview counts in the cache bound like any prepared version.

A person can trim a video to the part they want without touching the file.
`PUT /curation/projects/{project}/library/videos/{image_id}/trim` keeps a span (`start_s`, `end_s`, and the
`expected_revision` of the trim the person saw: `0` while the video has none) and answers the video with its `trim`;
`DELETE` on the same route takes the trim off, so the video plays whole again. The span is a claim, so the original
is never changed and Undo in the activity list brings the earlier span back. A span outside the video or shorter than
one second answers 422 `video_trim_range`; a trim changed in another window answers 409 `revision_conflict`
(with `current_revision`). The video's page also carries its `highlight` once the app has chosen one.

Every analyzed video gets a highlight: one span of 3 to 15 seconds chosen from its pictures and its sound, by a job
(`library_video_highlight`) that runs after the analysis. Each sampled frame is scored on how sharp it is, the faces in
it (their size, and open eyes), how much it moves, a tracked object in view and the loudness of the sound (measured
once with ffmpeg's `ebur128` filter); the span with the best frames wins, never crosses a cut, and where the sound at
an end is speech the end moves to the quietest moment within two seconds, so the clip does not begin or stop in the
middle of a word. A highlight is a created output: a video a person rule leaves out of memories and renders gets no
highlight, and one it had is dropped the next time the job runs; the page shows it only while the rules keep the
video.

A saved copy is a new file, never a change to the original. `POST /curation/projects/{project}/library/videos/{image_id}/clip`
with `{"source": "trim"}` or `{"source": "highlight"}` starts a job (`library_video_clip`) that cuts the part the person
kept, or the highlight, frame-accurately into H.264 and AAC with the index first (HDR is tone-mapped to SDR), from the
graphics card's encoder when the worker proved one and with `libx264` on the CPU otherwise. The answer is the job; 409
`clip_no_trim` or `clip_no_highlight` when there is nothing to copy. `GET .../clip` says where the copy stands (`none`,
`waiting`, `running`, `done` with its `file_url`, or `failed`, in words) and `GET .../clip/file` downloads it. The copies
are kept in the store's exports area, one per source: a new copy of the trim replaces the earlier one, and a copy
counts as the video's only while the trim (or the highlight) is the span it was cut from.

Every 10 minutes a job makes ahead of any request what the app is about to show: for the videos of today's featured
pick and the best-scored highlights it makes the one version every browser plays (a remux, or an H.264 transcode with
HDR tone-mapped to SDR; none for a file that already plays everywhere), the hover preview and the storyboard, and it
leaves out a video in the locked folder or the trash and a version that already has a row. One pass starts at most 20
preparations and never takes the cache above 90 percent of its bound; with the server setting Videos, transcode set to `off` it makes no
encoded version.

A storyboard or a prepared version (remux, transcode, preview) that fails is made again by the same pass, not only when
someone asks: after 15 minutes, then 1 hour, then 4 hours, then daily, at most 10 attempts
(`src/domain/prepare_retry.py` holds the values). When the metadata scan stores other facts for the video (a corrected
duration, another size or codec) the count starts again and the next pass tries at once. A failure the same file
always repeats (`unsupported_input`) is not tried again until the facts change; for a storyboard it is also tried
again when an upgrade changes the storyboard method (`STORYBOARD_VERSION` in `src/domain/video_analysis.py`). A prepared version's row keeps its
attempt count and the digest of the facts it was started with (`video_playables.attempts`, `facts_digest`).

Prepared versions never fill the disk: they live in the store and together stay within `OP_MEDIA_CACHE_MAX_GB`
(default 50). A tick every 10 minutes removes the versions played least recently first until the cache is at most 90
percent of the bound; a version played in the last hour is kept, and a version that is still being prepared is never
removed. A version that alone would take more than half of the bound is not started. The gauge `op_media_cache_bytes`
reports the bytes in use.

### Captions of a video

A video's captions are the subtitle streams inside the file (`mov_text`, the kind a phone or an editor writes) and the
`.srt` or `.vtt` file with the video's name beside it (`clip.mp4` and `clip.srt`). Each becomes a caption track the
player offers, stored once as WebVTT and its words searchable. A job on the `media_remux` queue
(`library_video_captions`) makes them: one ffmpeg run per subtitle stream, parsed and written by webvtt-py, queued when
a video has been analyzed and again when a new subtitle file is found beside it. A video keeps at most 20 tracks; a
subtitle file over 2 MB or 20,000 lines, or one that is not SRT or WebVTT, is left out and the job's result says why
in a plain sentence. A track the file no longer has is removed with its WebVTT. The tracks are the `captions` of
`GET /curation/projects/{project}/library/videos/{image_id}`; each `url` is
`GET /curation/projects/{project}/library/videos/{image_id}/captions/{caption_id}.vtt` (`text/vtt`; 404 for a
video in the trash or the locked folder, and for a track with no cue yet). A subtitle file's language is not
guessed: a sidecar track has none, an embedded one has the language the stream names. Any subtitle stream of the
file is a caption track, a camera's text track (a dashcam's GPS readout, say) included, and the player can turn it
off; a camera's data stream that is not a subtitle stream (GoPro telemetry) is not one.

### Places of interest

A photo's place can name a landmark: "Near Louvre Museum, Paris, France". The names come from the Overture Maps places
theme, filtered to landmark classes (parks, beaches, museums, stations, places of worship, historic sites and the
like) with a confidence of at least 0.5: about 4.4 million places for the world in release 2026-11-18.0, about 730 MB
once loaded (the download is a CSV of up to about 375 MB). The data set is never part of an image: it is a download you
choose, and until you start it a photo names its town only. `GET /curation/projects/{project}/library/points` serves the
sentence for the state, the offer with its sizes, what is loaded, the last install with its phase and progress, and the
license and credit sentences. `POST /curation/projects/{project}/library/points/install` starts the download and load
as the job `library_points` (one at a time for the whole deployment, because the table is shared by every library: a second start answers 409 with a sentence; `countries` keeps only those two-letter country codes, omitted
keeps the world). The job downloads with a SHA-256 check, refuses a file whose licenses are not CDLA-Permissive-2.0,
Apache-2.0 or CC0-1.0, loads the rows in one transaction (a failed or canceled install leaves the set as it was) and
reopens every library's place work. The same two steps run by hand: `scripts/library/fetch_points.py --out DIR` (the command line of `src/services/points_fetch.py`) then
`python -m src.services.library.points_load DIR`.

Maintainers build the published files once per Overture release with `scripts/datasets/build_points.py --release R --out DIR
--licence-dir DIR` (DuckDB, installed for that run only, outside the app, the image and the venv). It queries the public
Overture bucket as the [Overture DuckDB guide](https://docs.overturemaps.org/getting-data/duckdb/) shows (about 12 GB over
the network), keeps the landmark classes and the confidence floor of `src/domain/points_of_interest.py`, and writes
`points-<release>.csv.gz`, its manifest with the SHA-256 of each file, and `NOTICE.txt` (Foursquare's notice with the
Apache-2.0 and CDLA-Permissive-2.0 texts, which the maintainer saves into `--licence-dir` first). It stops if a row
carries a license outside the three permissive ones. Publishing the three files as the assets of the GitHub release
`points-<release>` is done at the project's release, with the manifest's checksums and the Overture license texts; the install job downloads from that release (`src/services/points_fetch.py`, `BASE_URL`). Until it is published, an install job fails with the sentence that the file is not published (the same for a file that does not match its checksum) and the loaded set stays as it was.

The place job names the nearest landmark within 100 meters, only under the location policy `store` (`store_coarse` and
`drop` keep none), as `point` in the photo's place and as the level `point` of `GET .../library/places`; the `place`
filter takes `point:<id>`, where `<id>` is the landmark's stable Overture id (a GERS id, a UUID: [Overture GERS](https://docs.overturemaps.org/gers/)), never a row number, so a saved search or a smart album that names a landmark keeps meaning that landmark after the data set is installed again or replaced by a newer release. A filter that names a landmark the loaded data set lacks is refused with a sentence. Treat the key as opaque. The line is "near", never the subject of the photo: in a hand check of 50 seeded names the
landmark was right for 14, wrong for 8 and not verifiable from the picture for 28. House numbers are not part of this
data. Credit: Overture Maps Foundation, with Meta, Microsoft, Foursquare and other sources (see `ATTRIBUTION.md`).

### Test data for the map

COCO images carry no GPS, so a COCO project has an empty map. For a map worth judging, fetch real
geotagged street photos from Wikimedia Commons:

```bash
.venv/bin/python scripts/datasets/fetch_geotagged_commons.py \
  --out data/samples/commons_geotagged_60 \
  --manifest scripts/datasets/manifests/commons_geotagged_60.json
```

The committed manifest pins 52 photos at twelve sites (two of them in Berlin, about six kilometres
apart, so the map merges cells at city zoom). Each entry records the title, the author, the license
(`LicenseShortName` and its URL), the Commons description page, the file's SHA-256, the camera's own
GPS position and the capture time from its EXIF. A photo is kept only when it is a JPEG, its
license is CC0, public domain, CC BY or CC BY-SA, its EXIF carries `GPSLatitude` and `GPSLongitude`
within 0.02 degrees of the position Commons lists, and its title names a street scene, so the
detector finds objects in it. With a manifest present the script downloads exactly the pinned files
and checks every hash. The images go to the gitignored `data/samples/` directory with a
`CREDITS.csv`; never commit them. The photos keep their authors' licenses: show the credits where
you show the photos. The fetch needs the network; a recorded Commons answer drives its offline
tests. Ingest the folder like any other (`POST /ingest/upload` or a bulk ingest), and the Map view
(`GET /map/cells`, which also serves `n_located_matching` and `n_unlocated_matching` for the
current filter) shows the real positions.

## Calendars

A photo library can connect a Google calendar, so a trip or a birthday in your calendar can name the
event your photos make. The connection is read-only: it asks Google for the list of your calendars and
for their events, and never writes to either.

**Set up once (the owner, in your own Google Cloud project).**

1. Enable the Google Calendar API. On the OAuth consent screen choose user type External, give the app a
   name, add the two read-only scopes `https://www.googleapis.com/auth/calendar.calendarlist.readonly` and
   `https://www.googleapis.com/auth/calendar.events.readonly`, and **publish** the app so its status is
   "In production". A consent screen left in "Testing" makes Google expire the connection after 7 days.
   An app for personal use does not need Google's verification; you click through the "unverified app"
   screen once.
2. Create an OAuth client of type **Desktop app** and download its JSON.
3. Save it as `google_oauth_client.json` in `secrets/library/` (the folder `./openprocessor start` makes,
   mode 700; the stack mounts it read-only, `OP_LIBRARY_SECRETS_DIR`). Until the file is there
   `GET {L}/calendar/accounts` says `google_client_configured: false` and
   `POST {L}/calendar/accounts/google/start` answers `409 google_client_missing`.

**Connect.** `POST {L}/calendar/accounts/google/start` answers the Google consent address. Google sends the
browser back to `http://127.0.0.1:<Cropwright port>/` (`OP_CROPWRIGHT_PORT`, default 5184), where Cropwright
finishes the sign-in with `POST {L}/calendar/accounts/google/complete`. If your browser is on another
computer than the one that runs OpenProcessor, that address does not load there: the answer says
`browser_hint: "paste"`, and you paste the address from the browser's address bar into Cropwright. The sign-in
is good for ten minutes and for one use (`400 oauth_state_invalid` otherwise); leaving a box unticked is
`400 oauth_scope_missing` and canceling is `400 oauth_cancelled`. Your calendars are listed, all switched
off until you pick.

**Pick calendars and sync.** `GET {L}/calendar/accounts/{account_id}/sources` lists the calendars and
`PATCH {L}/calendar/accounts/{account_id}/sources` switches them on or off. The same rows carry two more
switches per calendar, both off (null) until you turn them on: `auto_album_min_photos` (1 or more) saves an album
suggestion that holds at least that many photos, and `auto_accept_min_score` (0.5 to 1) accepts a match that scores at
least that, recorded as decided automatically (`decided_by: auto`). A field left out of a row is unchanged, an explicit
null turns the switch off, and a value out of range is `422`. Each calendar also serves `default_auto_album_min_photos`
(20) and `default_auto_accept_min_score` (0.85): the limits a switch starts at when you turn it on, which the screen
puts in the field. The machine accepts only a match that is still
suggested: one you accepted or rejected is never touched. Both run whenever matching runs, after a sync of the calendar
and after the events job, so an entry added before the trip gets its album suggestion when the photos arrive.
Each calendar in the answer also carries `trust` once you have decided any of its matches: the matches you accepted and
rejected yourself (never the machine's, never ones decided before this was recorded), the rate, and an `offer` with its
sentence. With at least 10 decisions a rate of accepted of 0.2 or less offers `disable` ("You rejected 9 of 10 matches
from this calendar. Turn it off?") and 0.9 or more offers `auto_accept` (accept its matches of 85% or more without
asking). Nothing is done until you take it: turning the calendar off is `enabled: false`, and the automatic accept is
`auto_accept_min_score` in the same patch. A calendar already off is not offered to be turned off, nor one that already
accepts offered that. "Not now" is `trust_offer_dismissed` (`disable` or `auto_accept`) in the same patch: the offer is
not made again, the other one still can be, a field left out is unchanged and `null` forgets the answer. Every
15 minutes a job
(`library_calendar_sync`, one at a time per account) reads the switched-on calendars from Google: a full
read the first time, then only what changed (Google's sync token); `POST {L}/calendar/accounts/{account_id}/sync`
runs it now. A rate limit or a Google server error is retried with a growing wait; when Google drops the
sync token (`410`) the calendar's entries are read again from scratch. If Google ends the connection, or the
stored secret can no longer be opened, the account becomes `needs_reauth`, a `calendar.needs_reauth` event
reaches the project's event feed and the sync of that account stops until it is reconnected. Only a title,
place, start, end, kind, status and visibility of an entry are stored (never who is invited);
the description is stored only when the library setting `calendar_store_descriptions` is on; turning it off
deletes the descriptions already stored, in the same write as the setting.

**The list.** `GET {L}/calendar/events?from=&to=` lists the entries of the switched-on calendars that start
between two dates (inclusive, at most 800 days), in start order, a page at a time. A timed entry is shown
at its own local time, an all-day entry as a date. A recurring entry (a birthday that repeats every year) is
listed by its occurrences: when a calendar is synced, Google is asked for the occurrences of each recurring
entry from your oldest photo (a year back when the library has none) to a year ahead, and each is stored as an
entry of its own, so an occurrence you canceled or moved in Google is as Google lists it. At most 2,000
occurrences are kept per recurring entry; the sync reports a rule that lists more as `capped`. The title of a private entry is shown as "Private". The
accounts answer carries the words for the account kinds, account states and match states
(`labels`), so a screen shows no word of its own.

**Reconnect.** When Google ends the connection (you removed the app in your Google account, or it sat
unused for six months) the account is `needs_reauth`. Call `start` again with that `account_id`: the new
connection replaces the secret and keeps the calendars and entries. Signing in to a different Google
account than the one being reconnected is refused (`409 oauth_account_mismatch`).

**What is stored.** Only the refresh token, encrypted (Fernet, AES-128-CBC with an HMAC) under the key in
`secrets/library/token_key`; the short-lived access token is never stored. The database holds ciphertext,
so a backup of it is useless without the key file; back the key file up apart from the database. A restore
without the key file cannot read any account: they all ask to be reconnected. To rotate the key, put a new
Fernet key on the first line of `token_key` and keep the old lines below it.

**Who is connected.** The sign-in also asks for the basic `openid` scope. Google then sends a signed
identity token, which OpenProcessor checks against Google's published certificates, and an account is the
person's stable Google id in it (`sub`), not the calendar address: an address change at Google keeps the same
account, and the reconnect of one account by another person is refused (`409 oauth_account_mismatch`). A
sign-in whose identity token is missing or does not check out is refused (`502 oauth_exchange_failed`).

**Disconnect.** `DELETE {L}/calendar/accounts/{account_id}` revokes the grant at Google and deletes the
secret; the stored entries stay as a frozen snapshot. Google's revoke ends every connection of that person
for the app, so when the same Google person is also connected in another library (or another account), no
revoke is sent: only the local secret is deleted and the answer says `revoked: false`; the last connection
of the person sends it. With `purge=true` it also deletes the account's
calendars, entries and matches and answers how many it deleted. `dry_run=true` deletes nothing and
answers the counts a purge would delete, for the confirmation. `revoked: false` means Google could not be
reached: the local secret is gone either way, and you can remove the app in your Google account's
security page.

**Calendar files and links.** `POST {L}/calendar/accounts/ics` adds a calendar without Google, as a
multipart field `file` (an ICS file: a snapshot, read at once, at most 10 MiB) or as JSON `{url}` (a secret
link to an ICS calendar, for example a "secret address in iCal format"). A link must be https (`webcal://` is
read as https) and point at a public address: one that points at a service of this deployment, at this
machine or at a private network answers `422 calendar_url_denied`, and so does a redirect to one; a name
that does not resolve answers `422 ics_unreachable`. The link is encrypted like a Google token (it is a
secret: anyone holding it can read the calendar), never shown or logged, and the first fetch is a job. The
sync job (every 15 minutes, or `POST {L}/calendar/accounts/{account_id}/sync`) fetches it with `ETag` or
`If-Modified-Since`, so an unchanged calendar costs one request; a failure sets the account's `last_error`
(`calendar_url_denied`, `ics_unreachable`, `ics_too_large`, `ics_invalid`) and the next pass tries again.
A calendar link is fetched with a 10 s connect and 30 s read timeout, at most 10 MiB and 3 redirects. A
repeating entry is stored as its occurrences from your oldest photo to a year ahead (at most 2,000 per series
and 20,000 entries; a rule finer than daily is skipped; the sync reports what was cut as `capped` and
`skipped`), and a yearly repeating all-day entry is typed `birthday`. A library holds at most 20 calendar
files and links. The description of an entry is stored only when `calendar_store_descriptions` is on.
`DELETE {L}/calendar/accounts/{account_id}` works as for Google (nothing is revoked).

**CalDAV.** `POST {L}/calendar/accounts/caldav` with `{server_url, username, password}` connects an iCloud
(use an app-specific password), Nextcloud or Fastmail calendar. The address must be https and public, as for a
link: one that points at a service of this deployment, this machine or a private network answers
`422 calendar_url_denied`, and so does any address the server sends back later (a redirect, a calendar on a
private host). A refused user name or password answers `422 caldav_auth_failed`; a server that does not answer or
does not speak CalDAV answers `502 caldav_unreachable` or `502 caldav_refused`. The password is encrypted like a
Google token, never shown or logged; the answer is the account. The server's calendars (only those that hold
entries, not task lists) are listed switched off, like Google's: switch on the ones you want
(`PATCH {L}/calendar/accounts/{account_id}/sources`). Connecting again with the same server and user name
replaces the password of that account (after a password change) and keeps its calendars and entries. The sync
job (every 15 minutes, or `POST {L}/calendar/accounts/{account_id}/sync`) asks each calendar what changed since
its sync token (RFC 6578), which costs one request when nothing did, and reads the calendar again after a
change; a server that has no such report is read in full at most once an hour. Entries are stored as for an
ICS file (a repeating entry as its occurrences, descriptions only with `calendar_store_descriptions`). A refused
password stops the account (`needs_reauth`): connect again with the new one. Disconnect and purge work as for
Google, with nothing to revoke. A library holds at most 20 CalDAV accounts. The client is the `caldav` package
on `requests`; every request it makes goes through the same address check as a calendar link, with a 20 s
timeout and at most 3 redirects. The check looks the name up at the request and does not pin the connection to
that answer, so a name that changes between the check and the connection is not caught; the calendar-link fetch
pins.

**Matches.** After every calendar sync (for the entries it wrote) and after every build of events (for the events
it touched), an entry is suggested for an event when at least 60 percent of the event's visible photos were taken
inside the entry's window: an all-day entry's local days in its own time zone, a timed entry's start to end (an hour
when it has no end), read as the wall clock of its zone. When a place name of the event is also a word of the entry's
place text, the score is higher. So it is when a person named in the entry's title ("Visit Grandma Rosa" names Rosa
and Grandma Rosa) is on a photo of the event taken inside the window: every word of a person's name (each at least 3
characters) must be a whole word of the title, case and accents ignored, and only named, shown people no exclusion rule
names count. A private or confidential entry never gets this reason, and the reason holds counts, never a name. Reasons
are worked out when a pair is scored, so naming a person takes effect at the next sync of that calendar or the next
events run over those photos. `GET {L}/calendar/matches?state=suggested` lists them, each with the entry, the
event card and the reasons (`Photos inside the entry`, `Place agrees`, `Named in the title`) and who decided
(`decided_by`: `person` or `auto`, or null while suggested or decided before this was recorded; the words for the codes are
`labels.decided_by` of `GET {L}/calendar/accounts`); `POST {L}/calendar/matches/{match_id}/accept`
and `/reject` decide. Nothing is applied silently: an accepted or rejected match is never rewritten by a later pass,
a suggested one is replaced or deleted when the photos change, and an accepted one names the event on its card
(`calendar_match`, with the entry's `calendar_event_id`, which `POST {L}/calendar/albums` takes). Entries of the types `focusTime`, `outOfOffice` and `workingLocation`, recurring masters and
entries of a calendar that is switched off own no event, and an event or trip longer than 45 days is not a candidate.

**Birthdays.** A birthday entry (Google's own type `birthday`, or a yearly repeating all-day entry of an ICS
calendar) can be tied to a person once: `PUT {L}/calendar/events/{calendar_event_id}/person` with `{person_id}`
("Is this Anna's birthday?" answered yes) sets the link for every occurrence of the entry's series and answers
how many entries hold it; a null `person_id` clears it. Any other entry is refused (`422 validation_failed`), a
person the library does not hold is refused, and a merged-away person's id is read as the person it was merged
into. The link is the person's decision: a later calendar sync never changes it.

**Often with, and groups.** The page of a person (`GET {L}/people/{person_id}`) serves `often_with` (up to 6 people who are
most often in the photos with them: `person_id`, `name`, `n_days`, `last_date`) and `groups` (up to 10 groups they belong to:
`group_id`, every live member with `person_id` and `name`, `n_days`). Both come from the graph the nightly build keeps, so they
are empty until the first build. A person a `block` or `hide` rule keeps out never appears in either list, and a group with
such a person is not served at all; the rules are read as they stand when the page is asked for.

**Birth dates.** A named person can be given a birth date, with or without the year:
`PATCH {L}/people/{person_id}` with `birth_date` (`month`, `day`, `year`) sets it, an explicit `null` clears it, and
leaving the field out changes nothing. An unnamed person is refused (`422 validation_failed`, "Name this person
first"), as is a date in the future; 29 February is accepted for any year and is kept on 28 February in a common
year. The person's page then serves `birth_date` and `age_years`, and the viewer serves each person's `age_years` on
the day the photo was taken. Age is worked out when read and never stored; it is absent without a birth year, for a
photo with no date and for a photo taken before the birth. The date stays on the host: the operation list says "Set a
birth date" and never the date, nothing reads it for a title, a sidecar or a model request, and forgetting the person
erases it. A birth date also gives the birthday memory without a calendar entry; where a person has both, the birth
date wins.

**Grouped filters.** Every list of the library takes a `rule` term next to the flat filter terms: a saved-rule document
(`GET {L}/rules/schema` lists the fields) written as JSON, so the filter can say "all of", "any of" or "none of" these,
with groups inside groups up to three levels and 50 conditions. The list keeps the photos that match the flat terms and the
rule. A rule that breaks the limits or names a field the library does not serve is refused with the place of the fault.
A list can also be narrowed by file size, with a smallest and a largest size in bytes (both ends included).

**Saved searches.** `POST {L}/search/save` keeps a search: its filter terms and either its typed words or the example photo it
looked for. The album list shows it with its title and no count; opening it is `GET {L}/search?smart_album=<its id>`, which
searches the words (or finds photos like the example) again on the library's current encoder, so a change of encoder is
followed. If the example photo was erased the search says so and runs without it. A filter term the saved rule cannot say
(a map box, an album, stacks or low quality, a folder, a file size, a color, the trash and hidden lists) is refused by name
rather than dropped.

**Ready-made rules.** `GET {L}/rules/presets` lists rules a person can start an album from, each with a title, a help line
and the rule itself: photos with no place, photos in no album, photos taken on this day, screenshots, documents and
receipts, and favorites without a keyword. Saving one is the ordinary smart album save, and its list is the same as the
rule written by hand. A ready-made rule that needs a field the library does not serve is not offered. Three fields were
added to the rule grammar for them: `not_in_album` (the photo is in no album), `has_keyword` (the photo has, or lacks,
a keyword) and `utility` (the photo is a member of an active utility meaning, so it needs the meanings of chapter 5).
Videos are not a ready-made rule: a photo list holds no videos, they have their own list.

**Colors.** The engine reads the colors of every photo it ingests from the same picture it measures sharpness on, with no
extra decode and no model: each pixel is named by a fixed rule on its lightness, chroma and hue in CIELAB (the `lch3` model of
`docs/design/colour_naming_v2_plan.md`: an achromatic center, hue sectors split by lightness, and an unnamed class for muted,
skin-like or beige pixels that counts toward no color). The eleven colors are black, white, gray, red, orange, yellow,
green, blue, purple, pink and brown (the terms of Berlin and Kay). A color's strength in a photo is half its share of the
whole picture plus half its share of the picture's center (the middle 60% of each side); the photo keeps up to three colors of
strength at least 0.08 (black, white and gray need 0.35), strongest first. `GET {L}/colours` serves the colors with their
labels and swatches and how many photos have none read yet, with a sentence; every list takes `colour`, any of those names,
and an unknown name is refused with the list. `GET {L}/colours/{colour}/photos` is what a person sees when they pick one
color: the photos that clearly show it, strongest first (the newest added first among equals), paged by cursor, narrowed by
the other filter terms; a name no color has is `422` with the served list. No job reads colors of a photo already stored (the
engine's steps have no job to run again), so a photo ingested before colors were read has none until it is ingested again.

**Calendar rule fields.** A smart album or saved search can use two calendar fields (`GET {L}/rules/schema`
lists them). `holiday` (`in`) takes holiday names of the library's holiday country: when the rule is saved each name
is worked out to the days it falls on (29 years back to 30 ahead) and stored as `Name|days` (`Good Friday|403,418`),
so the rule keeps the photos taken on those days of any year; a name the place has no holiday of, or a library with no
holiday country, refuses the save, and changing the country later does not change a saved rule (save it again).
`calendar_event` takes `in` (calendar entry ids) or `summary_contains` (phrases found in the title of an entry): it
keeps the photos of the events a person accepted an entry for (`POST .../calendar/matches/{match_id}/accept`), read
from the stored matches by key; the title of a private or confidential entry is never searched.

**Holidays.** `GET {L}/holidays?year=` lists the public holidays of a year for the library settings
`holiday_country` and `holiday_subdivision` (country codes of ISO 3166-1, region codes of ISO 3166-2), in
date order, with English names. Moved days ("observed" holidays) are left out: a holiday is on its own date.
Two holidays on one date are two rows. With no country set the list is empty and `country` is null; a
country or region the holiday data does not know answers `422 holiday_place_unsupported`. The dates come from
the open-source `holidays` package; none is written in this repository.
`GET {L}/holiday-countries` lists the countries the setting can name (`code` and the `name` a person reads, in name
order) and `GET {L}/holiday-countries/{country}/regions` the regions of one that have holidays of their own (an empty
list for a country without any; `422 holiday_place_unsupported` for an unknown country). The names come from ISO 3166
through `pycountry`; a region the standard does not name (a few are coded by name) is listed by its code. The
settings page uses both lists to pick a country and region by name.

## Memories

A library offers memories on its own: the photos of this day in earlier years, a trip, an event, a person through
the years, and a full calendar month or year in review. Each memory has a title, a cover, chapters, a varied
selection of the best photos and a mood that picks its music. Titles come from a shipped table of filled
templates in the library's `language` (`examples/memory_titles/<language>.json`; no model writes one unless the library turns on the hosted option
below). Nothing
that is not ready or that you excluded is ever in a memory: a photo that is not processed yet, is in the trash,
archived or hidden, is a receipt or another utility photo, is below the culling profile's blur limit, is not the
top of its stack, or is covered by a `block` or `hide` exclusion rule is left out, and the rules are applied
again at every read, so a rule you add today removes the photo from memories you were already offered.

The keep-outs are measured, not absolute: on the evaluation the bar is a point rate of at most 0.5 % and a
one-sided 95 % upper bound of at most 1.0 % of the placed photos for an excluded person's photo or a utility photo
(a face turned away below the detection gate, or a screenshot just under its keep-out limit, can still slip into a
memory; remove it from the memory and it stays out). Receipts and documents are kept out of memories on MobileCLIP as well as on PE.

A build is the job `library_memories_build`. It runs every night at 03:00 in the library's time zone (the
setting `time_zone`; none means UTC) for each library whose setting `memories_enabled` is on, and
`POST {L}/memories/build` (optional `kinds`) starts it by hand (`409
memories_disabled` while the setting is off, `409 job_busy` while a build runs). The build goes one memory kind
at a time and writes whole memories, so a job that is stopped or killed starts again where it was. It rebuilds
the suggested memories it already made (their photos follow the rules and the library as they are now), only
counts the new photos that could join a saved one, leaves a dismissed one alone, and makes every memory the
library can make, from the first build: every trip, event, holiday, birthday and calendar entry that reaches its
minimum, best first, at most 1,000 new ones of a kind in one build (the job's result lists a kind that hit the
bound in `bounded`, and the next night makes the rest). The job reports `done` of the kinds asked while it runs, and
its result carries `outcome`: `made`, `up_to_date`, `too_few_photos` (no kind found enough eligible photos), `paused` or
`memories_off`, with `created`, `rebuilt` and `candidates` counted. Making is not showing: which memories are offered on a day
is chosen apart from the build. Period memories are the exception: every full month with at least 80 eligible
photos and every full year with at least 300 is made, newest first, with at most 12 waiting at once. These
numbers are the fields of the config kind `memories_profile` (document `default`).

There are no twin memories. The kinds are made in the order calendar, birthday, holiday, trip, event, then the
others; a memory of a later kind is not made when more than `surfacing.max_overlap` (half) of its photos are
already in a memory of an earlier kind whose days overlap it and that you did not dismiss. The calendar memory of
your holiday wins over the event memory of the same days; dismiss it and the event memory comes back at the next
build. Each memory stores the terms of its score (`size`, `people`, `novelty`, `occasion`, `quality`,
`anniversary`, `recently_shown` and the `show_less` penalty); a memory comes back on the anniversaries of
`lifecycle.anniversary_years` (1, 2, 5 and 10 years).

A memory is made of distinct moments, never filled up. Before the photos are chosen the pool loses its weakest
frames by the look score (the lowest 30 percent, 15 percent for a photo with a face), then two photos of one
moment are never both kept: a frame cosine of `selection.lookalike_cosine` or more, or a shot taken within
`selection.burst_seconds` (10 s) of a kept one, makes one moment. Unset, the cosine is the measured value of the library's
frame space: 0.72 for PE (on the owner library the judge's look-alike pairs lie at 0.72 to 0.80, so 0.80 kept them) and
0.765 for MobileCLIP2-S2 (the same pairs on a library both encoders hold; not yet judged); a frame space with no measured
value refuses until the field is set. A memory of any kind holds at most the standard
length (24, one more a day for a stay, at most 30) and never more than its distinct moments, and one with fewer
than `minimums.event_moments` (8) is not made. A photo with no frame vector yet (a library still being embedded)
is judged by the clock alone and does not switch the rules off for the others. A single ordinary day (no trip, no
first visit, reunion, group or occasion behind it) must show `minimums.day_moments` (24) moments, a full
memory's worth; days on consecutive calendar days that stand out are one memory, and a small event on the evening
of one of them does not split them. A chain longer than `standout.run_max_days` (3) calendar days is cut into even
pieces of at most that many days (eight days are three, three and two), each a memory of its own when it holds a
day that stands out; the events of one day stay in one piece, so a day is never split between two. Without
positions a library has no trips, and a week of busy days was one memory of 30 photos from 172 distinct moments
on the owner library; cut at three days the same three months make 9 event memories instead of 6 (3 a month),
with every other rule unchanged. The cover shows people, is a favorite or is a clear picture (look score at
least 0.5), never a hazy frame with nobody in it, and one photo covers one memory.

A person, a group, a last time together, a trip, the rediscovered photos and a month or year are made from photos
the event, calendar and theme memories do not already hold as picks (and from the aggregates before them in that
order), so a photo is shown once. Such a memory with fewer than eight other moments is not made, so a month in
which every highlight is already an event memory has no month memory. A trip holds the photos of the days it was
away from home only. A person or group title says "year by year" or "over the years" only when its picks come from
at least three years; with fewer it names the year or the two years. A person memory's period (`period_start`,
`period_end`) is the first and last day of its picks, not the day it was built.

A change of these rules reaches the memories already made. A suggested memory is rebuilt by every build, so its
picks, cover and title follow the rules in force; each memory stores the version of the rules it was made under
(`memory_details.generator_version`, `memories/<n>`; this release is `memories/9`). When a rebuild of a memory made under older rules is not
written, because it now has fewer than eight moments, its photos are mostly in a memory of an earlier kind, or no
eligible photo is left, the memory is removed at the end of the build instead of keeping the picks the old rules
made. The same holds for a suggested memory made under older rules that the rules in force do not make at all (an
ordinary day that is no standout event any more, say): no build would rebuild it, so it is removed at the end of
the build rather than waiting `stale_days` with its old picks. A memory you saved, edited or rendered is never
changed or removed by a change of the rules.

When the events are cut anew (a trip or an event gets a new identity), a build does not make every trip and event
again beside the memory it made before. A new trip or event whose photos are more than `surfacing.max_overlap`
of those of a suggested memory nobody touched takes that memory over: the memory is rebuilt under the new
identity and stays the same memory. Two memories of the same photos (two events merged into one, or a
duplicate an older build left) are twins: the one you saw stays (the older one when you saw both or neither) and the other is
removed at the end of the build without waiting for `stale_days`, so you never see two identical cards and a card you
saw does not vanish. A memory you saved, edited or rendered is
never taken over or removed: a new trip or event that holds more than `surfacing.max_overlap` of its photos is not
made, as with the memories of an earlier kind.

After a build that ran all its kinds to the end, a clean-up removes the memories nobody wants any more; the job's
result counts them per kind in `cleaned` and names each one in `removed` (`memory_id`, `kind` and `reason`, at most 500; `reason` is `too_few_moments`, `shares_photos` or `no_photos` for a memory made under older rules that the rules in force no longer make, `duplicate` for the twin of a memory that stays, or `not_made_any_more` when the library no longer makes it and it was made under older rules or last built more than `stale_days` ago). A memory is removed only when all of this holds: it is `suggested`,
nobody ever changed anything on it (no title, subtitle, note, state, cover, timeline, "Finish now" or photo
added or removed, even one you later undid), it has no slideshow render, it was not shown in the last `lifecycle.stale_days` (14),
tonight's build did not find it again, and it was last built more than `stale_days` ago (or it is the twin of a
memory that stays, see above, which is removed whether it was shown or not). A saved, edited or rendered memory is never removed, nor is a recently shown one unless an identical memory you also saw stays in its place. A stopped or canceled build removes nothing. Each batch
locks the memories it removes and decides again after the lock: an edit that lands first keeps the memory, and an
edit sent while a batch holds it waits and then answers `404`, so no edit is lost silently.

A month or year memory also shows a small block of facts in its `facts` list: the photos and the days they
cover, the busiest day, the three people and the three towns on the most photos (none under the location
policy `drop`), and the trips inside the period. Each is a grouped count taken when the memory is read over
the photos a memory may hold, so "Photos chosen for memories" is lower than the timeline's count: it leaves
out stack copies, blurred shots, receipts and screenshots, and everything of a blocked or hidden person.

"Today" in every memory rule is the library's day, not the server's: "this day in earlier years" turns over at
the person's midnight. A trip, an event or a calendar memory whose last photo was taken less than
`lifecycle.quiet_days` (7) before the library's day is still collecting: its `stage` is `draft`, and it is
listed only with `stage=draft` until the quiet days pass or the person presses "Finish now"
(`POST {L}/memories/{memory_id}/ready`, recorded as your decision in the operation `memory_edit`, so the
clean-up keeps the memory); then it is `ready` for good. The stage keys on when the photos were
taken, never on when they arrived, so an old trip imported today is ready at once. A memory you saved is yours:
the nightly build does not change it, it only sets `n_new_photos` (the eligible photos of its pool that arrived
since it was built), and `POST {L}/memories/{memory_id}/refresh` (the job `library_memory_refresh`; `404`
for an unknown memory, `409 job_busy` while a build runs, `409 invalid_transition` when the library no longer
makes the memory from its photos) rebuilds it once, keeping what you changed. A dismissed memory is not rebuilt.

`GET {L}/memories` lists the memories, newest period first, filtered by `state` (`suggested`, `saved`,
`dismissed`), `kind` and `stage` (left out means `ready`); each card carries the count and the cover of the photos it may show now, `kinds` counts the memories of each kind the list would show for the same `state` and `stage` (with the kind's label), and the list
marks the cards it serves as seen (`is_new` is what they were before) unless the query says `mark_seen=false`, which a screen that only fills a chooser sends. `GET {L}/memories/{memory_id}` adds the
chapters with their photos and the reasons each was chosen; `meanings` lists the things its first photos
match (`[]` while things are off). `PATCH {L}/memories/{memory_id}` renames a memory, changes its subtitle, saves it or dismisses it, as one
operation `memory_edit`; `POST {L}/memories/{memory_id}/photos/remove` takes photos out (`memory_photos_remove`).
Both are undoable and both stay when the memory is rebuilt: a rebuild never renames a memory you titled and
never puts a removed photo back. Send the `revision` you read as `expected_revision`; a stale one answers `409
revision_conflict`.

You can put photos into a memory: `POST {L}/memories/{memory_id}/photos` (at most 200 ids, one operation
`memory_photos_add` that undo takes back; a photo already in it writes nothing, one you took out comes back).
`GET {L}/memories/{memory_id}/candidates` lists, newest first and paged by cursor, the photos you could add: those
taken in the memory's own period, or on the days of its photos for a memory with no one period, that it does not
hold; a screenshot or a document is listed with a served mark, because you may choose it. A photo you add stays
in the memory though it looks like a screenshot or a document, is blurry, or lies under another photo of its stack,
because you chose it; it is never shown while it is in the trash, hidden or archived, has no capture time, is not
yet processed, or is left out by an exclusion rule. `n_added` on the memory counts the photos you added that are
shown. An added photo is in the slideshow and its render, and a rebuild or a refresh keeps it.

### Holidays, birthdays, calendar entries and themes

Four more kinds are built by the same job. A **holiday** memory holds the photos of a public holiday of the
country and region in the library settings (`holiday_country`, `holiday_subdivision`) and the day either side,
when there are at least eight; with no country set there are none. A **birthday** memory holds the same three
days around the birthday of a named person who has a birth date or whose calendar entry you linked to them, one per
year. A **calendar**
memory is made for each calendar entry you accepted as an event, from that event's photos. A **theme** memory
(snow, sunset, food, ...) is made for each thing of kind `theme` in the library's set that names `trend_scopes`:
one memory of all its photos (`generic`), one for each named person who is in at least 20 of them (`person`, the
20 with most) and one for each place with at least 20 of them (`place`, the 20 with most); it reads the photos the
thing already matched and searches nothing. A theme memory's mood and title are the thing's own `mood` and
`title_family`.

Two more kinds are built by the same job. A **rediscover** memory is made once a week (one per ISO week) from good
photos at least two years old that the product has not shown and you have not opened for a year (the profile's
`rediscover` block: `min_age_years`, `unseen_days`, `min_photos`, `per_year`); with fewer than `min_photos` there is
none that week. Once it exists, showing its photos does not change it within its week. A **tradition** memory is made
for a calendar entry that repeats ("Family reunion", every August): one memory through the years, a chapter per
year, read from the entry's album windows. A yearly entry needs at least 8 photos in its window in at least three
different years; one that repeats more often needs 6 such occurrences (the newest 12 are used). A calendar that is
switched off, an entry you linked to a person (that is the birthday memory) and a yearly one-day all-day entry typed
as a birthday that is not linked yet make none; a yearly all-day entry of several days is a tradition. A tradition is
titled by the entry's own words, or "Year after year" when the entry is private.

The graph (`library_graph_build`) is built every night at local hour 2, before the memories at hour 3, and straight after
any events build that changed the photos of an event or trip, whether its scope was `full` or `incremental`
(`POST {L}/events/rebuild`; the graph job is its child). An `incremental` events build that finds nothing new to
regroup changes nothing, so it starts no graph build: the nightly one picks up whatever changed in the graph's own
rules after an upgrade. A `full` events build over photos that did not change cuts the same events again and changes
no event's photos (`edges` 0 in its result), so it starts no graph build either. A change of persons starts the
graph build of scope `people` (the presence, co-presence and groups stages) instead: a grouping run
(`library_people_group`) that changed which person a face belongs to (`rows_changed` above 0), and a merge, a split
or a yes, no or move of faces. A name, a hide, a cover or a pin starts none: the graph reads names when it serves a
fact. A start while a graph build runs is refused as busy, and the nightly build reads the persons as they are.

Two kinds come from the graph of who is with whom (built nightly, see the memories knowledge graph). A **group**
memory ("..., over the years") is made for a group of people who gathered on at least five days (`minimums.group_days`)
spanning at least 180 days (`minimums.group_span_days`), from the photos of those gatherings that show at least two
of them, when there are at least 12 (`minimums.group`); no group with a member a person rule keeps out is made. A
**last seen** memory ("The last time with ...") is made for a named, important person whose latest event ended a
year or more ago, in the week around that event's anniversary, from the photos of that event that show the person,
when there are at least 4 (`minimums.last_seen`). Neither has a daily slot of its own: both compete in the daily
pick. A memory about a person a `block` or `hide` rule keeps out, or about a group that has such a person among its
members, is neither listed, counted nor picked.

An event also stands out (the profile's `standout` bar) for a first visit to a country other than home's or to a town far
from home (`weight_first`), for an important person or a group that is together again after a long gap
(`weight_reunion`, `reunion_gap_days`), for a group that is there (`weight_group`) and for a holiday or a present
person's birthday (`weight_occasion`). Such an event is titled "Together again" (with the names of the people who are,
when they are named) or "First time in <place>" (only for a place a photo or an estimate put it at); each claim stands on
a stored fact, and without one the title is the date.

Screenshots, documents and receipts never make a day stand out. A photo counts as one when a utility thing holds it,
when its score lies in a utility thing's keep-out band, or when its file says so (a screen capture or a scan); such
photos are kept out of every memory anyway, so they count toward neither an event's volume nor the library's usual
day. A single day at home whose photos are at least `standout.utility_day_share` (0.3) such photos does not stand
out at all, whatever else it has: a day of paperwork, receipts or screen captures makes no memory and no entry of
the Events list. Away from home or over a stay of several days the odd ticket or map belongs to the outing. A photo
of that kind you add to a memory yourself stays in it.

A memory's title comes from the first of these that has one: your own title (an edit is never replaced), the title
of an accepted calendar entry (or a repeating one, for a tradition) that is not private, the name of the holiday, the name of the birthday person, a
hosted text model (only when the library setting `vlm_titles` is `hosted_text_only`; the default is `off`), then
the shipped table. The hosted model is asked with text only, never a picture: the dates, the place, how many people
there are (never their names), the event words and up to three scene words; a private calendar entry's text is
never sent. Its answer is checked and asked for once more if it is not a title and a subtitle of the right length,
then the table answers. A memory that has a hosted title keeps it and the model is not asked about it again; one
the table titled (no usable answer) is asked about again on a later build. A chapter's caption is the table's line for what at least two of its photos are (a hike, a
picnic), when the library has things on.

## Albums from the calendar

An entry of a connected calendar can have an album: the photos taken inside the entry's window, read when the
album is opened, so a photo that arrives three days later is in it at once and a moved entry moves the album. The
window is the entry's own, widened (2 hours before and 4 hours after a timed entry; from midnight to 04:00 of the
day after an all-day entry), in the entry's time zone. Nothing is copied.

An album is something the library makes, so it follows the rules for what is made: a person under a `block` or
`hide` exclusion rule is never in it, not even when you add the photo by hand; a screenshot, a receipt or another
utility photo is in it only when you add it; a photo you took out stays out. It keeps every shot (no sharpness or
stack test).

`GET {L}/calendar/albums` lists the suggestions, newest entry first. An entry is suggested once it has started
(not when it ends, so an entry whose photos arrive during the trip is not missed), is not private, not canceled,
not a working-hours type and from a calendar that is switched on, and holds at least 8 photos. At most 50
suggestions exist at once; the rest wait. `POST {L}/calendar/albums/{smart_album_id}/save` keeps one and
`.../dismiss` drops it for good (the entry is never suggested again). `POST {L}/calendar/albums` makes the album of
an entry at once and brings back a dismissed one; a second call answers the album that exists. Nothing is saved
without you unless you set `auto_album_min_photos` on a calendar.

`POST {L}/smart_albums/{smart_album_id}/photos` adds photos by hand and `.../photos/remove` takes them out. A take-out
is one recorded operation (`smart_album_take_out`): the answer holds the album, the photos taken out and its `op_id`,
and `POST {L}/operations/{op_id}/undo` puts every override back as it was (a photo you put back by hand since stays).
`GET {L}/smart_albums/{smart_album_id}/candidates` lists, paged by cursor, the photos of the entry's window the album does
not hold: a utility photo or one you took out, each with a served `mark` that says which. `PATCH .../mode` sets `sync` (the rule alone) or `add_only` (every photo the album holds
when the mode is set, and every photo that arrives after, stays in it, unless the library finds it is a utility
photo such as a screenshot; only a photo you add by hand stays whatever it is). The four routes answer `409` for an
album that is not of a calendar entry. The list of smart albums leaves out suggested and dismissed ones.

An album outlives its entry. When an entry is deleted (its calendar's owner removed it, or you disconnected the
calendar and purged its entries), each saved album keeps its photos as a date range (the last window it had) with
your adds and removals, and still leaves out excluded people and utility photos; a suggested or dismissed album is
deleted with its entry.

## Featured photos

`GET {L}/featured` answers up to six photos from earlier years, with `years_ago` for each. The job
`library_featured_build` picks them once a day (the library's day): it is queued at the end of the nightly memories build (not after a
paused build, nor while `memories_enabled` is off) and picks from the newest 1,500 eligible photos taken before
this year, none that was featured on any of the last 90 days, preferring clear photos with their faces showing and
unlike each other (the same choice as inside a memory). A day is picked once, so a repeat or a resumed job changes
nothing a person already saw. The strip is empty until the first pick.

The rules are those of a memory: a photo that is not processed, in the trash, archived or hidden, is a receipt or
another utility photo, is below the culling profile's blur limit, is not the top of its stack, or is covered by a
`block` or `hide` exclusion rule is never picked, and the strip applies them again at every read, so a rule you add
today removes the photo from today's strip.

## Today

`GET {L}/today` is the card the library opens on: up to three memories, each with the reason it is shown ("New",
"5 years ago this week", "A birthday, 5 years ago", "Your year in review"), the photos of this day in earlier years
(the featured strip), whose birthday it is ("Ana turns 7"), at most two albums the calendar suggests, and the newest
memory that is still collecting photos. The read writes nothing: it does not mark a memory as seen.

The picks are made once a day, in the library's day (the setting `time_zone`), at the end of the nightly memories
build, after the clean-up and before the featured photos. Every stored memory that is ready (not a draft), not
dismissed and has a photo the rules allow now, and was not shown in the last `surfacing.shown_days` (30), is a
candidate when it has a reason today: a birthday or a holiday within a day of its date in an earlier year, today's
"on this day", a calendar memory that ended in the last 30 days, the anniversary of a memory (a year of
`lifecycle.anniversary_years`, 1, 2, 5 and 10 by default, within two weeks of the date), the year in review (the full
year just ended or ending, from `surfacing.year_in_review_from` to `surfacing.year_in_review_to`, 20 December to 6
January), a rediscovered or traditional memory not shown yet or near its date, or a new one never shown. Each is
scored with the terms the build stored plus the three the day changes (anniversary, occasion, the fade since it was
last shown); then `surfacing.max_new_per_day` (3) are kept, one per kind, none that shares more than
`surfacing.max_overlap` of its photos with a memory you saved or saw lately, one shown lately or one already picked.
No memory is shown twice inside `surfacing.shown_days`, whatever its reason. A day is picked once: a repeat of the
job, or two at once, changes nothing you already saw. The photos of the picks count as shown (see below), and the
clean-up deletes a memory that was shown in the last `lifecycle.stale_days` only when an identical one stays (see above).

Nothing on the card is trusted from when it was picked. Each memory is read again through the library's rules, so a
person you exclude after the pick, a photo you trash, or a memory you dismiss leaves the card at once; the
birthdays leave out people under a `block` or `hide` rule. Until the night's pick has run, the card shows the day
before's picks; older ones are never shown. `POST {L}/memories/{memory_id}/opened` (answer 204) records that you
opened a memory shown today; for a memory that was not picked today it writes nothing.

## What the library remembers about views

For each photo the library keeps two times and two counts: when the product last showed it (as a featured photo or
in a memory it surfaced) and how often, and when you last opened it and how often. A later pick of old photos uses
this to bring back good photos nobody has looked at for years. The viewer reports the photos it opened with
`POST {L}/photos/viewed` (1 to 200 image ids, answer 204 with no body): an id the library does not hold, and a
photo in the trash, hidden, archived or left out by a `hide` rule, is ignored. Reading a photo with `GET` records
nothing. The record stays on the host: it is in no log line, job, export or request to a model, and it is erased with
the photo.

## Checking memories and calendar albums

`scripts/bench/library_eval_memories_life.py` checks the chapter 8 rows on public photos only, through the
product's own routes, for one image encoder at a time. It builds on the memories test library of
`scripts/bench/library_eval_memories.py` (copies of public photos with capture times, utility photos, a
`calendar.ics`) and adds what late photos, named people, repeating entries and photos added by hand need.

```bash
.venv/bin/python -I scripts/bench/library_eval_memories_life.py --prepare --work <dir> \
  --commons <commons_faces> --utility <utility_photos> --fill <coco val2017> --fill-annotations <instances.json> \
  --references <identity_references.json>
.venv/bin/python -I scripts/bench/library_eval_memories_life.py --project <slug> --work <dir> \
  --ingest-root <path of the work folder as the API sees it> --row all
```

The kit maps each excluded Commons identity to its person by a reference face that a person or a judge has checked,
never by a guess: `--references` is the curated `identity_references.json`
(`scripts/bench/identity_references_review.py` makes review sheets of the proposed faces, validates the judged
sheets into the file and stamps an older work folder with `apply`). An identity with no verified reference is
refused by name (`identities_refused`), is not excluded and is not scored.

`--bars` prints every bar before anything is scored. The rows are `albums` (an album of an entry holds the entry's
eligible photos and nothing foreign; `--window plain` scores the same albums against the entry's own window),
`late` (photos that arrive after the albums and the memories were made), `named` (a person named in an entry's
title), `twins`, `rediscover` and `leaks`. Run one project per encoder; a row that needs a route the build does
not serve yet stops with exit 8 and names it, a sample below its minimum exits 3 and a missed bar exits 1.
`--ratings <sheet>` counts the owner's rating of 30 memories and `--compare <earlier sheet>` prints the earlier mean
beside it.

## Memories that learn

After you have saved or dismissed about fifty memories, the library can learn from them which memories to show
first. It adjusts six of the seven weights of its memory score (the size, the people, the novelty, the occasion, the
quality and the anniversary terms; the fade of a memory you saw lately is never changed) and nothing else. It only
changes the order in which memories are surfaced. It never decides what is left out: the people and photos you
excluded stay out, with the ranking on or off.

How it works, in plain words:

- The fit uses the terms the build stored with each memory. Your oldest 80 percent of choices teach it; your newest
  20 percent check it. The fit is offered only when it orders those newest choices better than the standard weights
  by at least 0.03 AUC (a score of how often a saved memory is ranked above a dismissed one).
- Each fitted weight stays between half and twice its standard value, so a few odd choices cannot turn the order upside
  down. With fewer than 50 choices, or fewer than 10 of either kind in the part it learns from, nothing is offered.
- It is off until you turn it on. `GET /curation/projects/{project}/library/memories_ranking` shows the state, both AUCs, the weights in
  force and a sentence for each kind you have decided five of ("You saved 12 of 14 trip memories").
  `PATCH` with `{"state": "on"}` turns it on, only while a fit is offered; `{"state": "off"}` turns it off and keeps the fit;
  `{"state": "off", "reset": true}` forgets the fit and gives back the standard weights at once.
- A fit runs after the nightly pick when you made ten more choices, and on demand with
  `POST .../memories_ranking/fit`. A new fit that no longer shows a gain turns the ranking off and says why.
- The stored document is the config kind `memories_ranking`. It has no generic document routes, so no write can turn it
  on or set weights past the check; a document that no longer fits its bounds is ignored and the profile's weights are
  used.

`scripts/bench/library_eval_ranking.py` checks it on the memories test library: four scripted tastes (trips and
people, occasions, quality, and a coin toss) decide 120 memories each through the product's routes; the first three must be
offered with a held-out gain of at least 0.05, the coin must not be offered.

## Memories from your words

`POST {L}/memories/from_prompt` (`prompt`, up to 500 characters, and `length`: `short`, `standard` or `long`) starts
the job `library_memory_from_prompt` and answers its reference; `409 memories_disabled` while the setting
`memories_enabled` is off. The job turns the words into a vector with the text model of the library's image model
and takes the photos nearest to it, above that model's search floor (a word with nothing to show finds nothing),
inside the same rules as every memory. Then it chooses, chapters and titles them as it does for any memory
(`standard` is the profile's `selection.photos`, `short` half of it and `long` twice, at most 200) and stores a
memory of kind `prompt`, in the state `suggested`, titled from the shipped table, with your words as its subtitle.

When the project has an active VLM endpoint, the model is also asked, with your words as text and never a picture,
for a filter (`library_rule/1`) over the photo's date, year, objects, keywords and text; a filter that follows the
rule schema narrows the photos to those it keeps, ranked by the same vector. No endpoint, no answer, an answer that
does not follow the schema, or a filter that keeps fewer than 6 photos leaves the meaning of the words alone. The
small title model is never asked for a filter. With fewer than 6 distinct photos (look-alikes and bursts count once) the job ends without a memory and
its result says `skipped: too_few_photos`; otherwise its result holds the new `memory_id`. A job that is started
again after it was killed finds the memory it made and makes no second one; two requests make two memories.

## Memory slideshow timeline

A memory has a timeline a browser can play: a title card, shots (a photo, when it starts, how long it is held,
a cut or a dissolve, a pan and zoom, an optional chapter title and caption), an end card for a track whose
license asks for a credit, and the music. The server builds it with pure code from the memory's photos and
their stored boxes; no picture is opened.

`GET {L}/memories/{memory_id}/timeline` answers the timeline, its `beats` (the beat times of its track; empty
when the timeline has no analyzed track: cuts are then placed by duration), a `preview_urls` entry per shot
and its `revision`. A memory nobody has edited answers a timeline built on read at `revision` 0: the
default track (the analyzed track of the memory's mood, closest in length) is decided first and its beat
grid places the cuts, so the timeline names the track and the end card carries its credit; a person's saved
timeline keeps its own cuts and track. A shot is held for 2, 4 or 8 beats of
the track, whichever is closest to 2.25 seconds at its tempo (the longer on a tie), so every cut is on a
beat; with no beats a shot is held 2.4 seconds. Each shot is framed so that no face is cut: a crop of the
preset's shape that keeps every face with a margin, a slow pan and zoom of at most 12 percent inside it,
and, when no crop can keep the faces, the whole photo on a blurred fill (`[0, 0, 1, 1]` for `from` and `to`).
Two neighboring shots of one chapter that are cut together and both hold a face are framed so the face
stays in place across the cut; a join that cannot line up is a dissolve.

`PUT {L}/memories/{memory_id}/timeline` saves the person's timeline, as one operation `memory_timeline_edit`
that the operations list shows and its undo takes back (the previous timeline returns). Send the `revision` you
read as `expected_revision`: another save in between answers `409 revision_conflict` (with
`current_revision`), whatever else changed on the memory. A photo that is not in the library or that a memory
may not hold (the rules of the memories section: a `block` or `hide` exclusion rule, a receipt or other utility
photo, the trash, hidden, archived, not processed, too blurry, or under the top of a stack) answers `422`.

The saved timeline is the person's edit and is checked again at every read, by those same rules: a shot whose
photo a rule now leaves out, that became a utility photo, was trashed, hidden or archived, or was erased is not served, the shots after it move up, and the shots that stay are framed
again, except those whose pan and zoom the person set, which keep it. The stored edit and its `revision` do
not change. Both routes answer `404` for a memory the library does not hold and `409 project_not_library`
for a project that is not a library.

A memory may hold clips of the library's videos beside its photos. A shot that plays a clip carries `clip`
(`image_id` of the video, `start_s` and `end_s` in the video, `with_sound`) and is held for the length of its
span, whole frame, with the timeline's own cuts and dissolves; a clip is not placed on a beat (the shot after it
is) and is never panned or zoomed. A video plays the span a person kept (its trim), else its highlight; a span
longer than 15 seconds is cut to the highlight inside it, else to its first 15 seconds, and a video with neither
is not a candidate of a memory. A memory holds at most one clip per chapter, its clips fill at most 40 percent
of the slideshow, and its cover and the only shot of a chapter stay. A video is eligible as a photo is, whole
video: one that is locked, trashed, hidden, not yet processed or of a person an exclusion rule covers never
enters a memory, and a read or a render leaves it out again when a rule later covers it. `PUT` answers `422`
for a clip whose `image_id` is not its shot's.

## Music and slideshow renders

A slideshow becomes a video file in its own optional image (compose profile `render`, FFmpeg from the
distribution with free codecs only: H.264 and AAC, never a non-free build). Python draws no photo: for each
shot the engine cuts the picture at 1.12 times the output's long side, FFmpeg's filter graph does the pan and
zoom (`zoompan`), the dissolves (`xfade`) and the captions (`overlay`), and Pillow draws only the title card,
the end card and the caption bands on an empty canvas.

A clip shot has no picture cut by the engine: FFmpeg reads the video itself (an accurate seek to the span,
the frames scaled to fit the preset and padded to it at the timeline's frame rate; a video in a bucket store
is fetched into the render's scratch folder first). Its own sound plays from the start of the shot, and the
music is ducked under it by a sidechain compressor (`sidechaincompress`: about 13 dB under a quiet voice, coming
back 0.6 seconds after the sound ends) and mixed with it. A clip whose video has no sound, or that the timeline
marks without sound, leaves the music as it is.

- **Music.** A track is a file with its license (`own`, `public_domain`, `cc0`, `cc_by`, `other`), an optional
  mood (`calm`, `warm`, `upbeat`) and, once analyzed, its beats. The beats come from Beat This! (MIT code,
  CPU, in the render image); the analysis runs once per track as job `library_music_analyse`. A starter set
  of six CC0 tracks (two per mood, from a public archive, each checked against its pinned SHA-1 and size
  before it is stored) is fetched on first use. A memory with no chosen track gets the track of its mood
  whose length is closest to the slideshow's, then the lowest track key; with no track of the mood it falls
  back to tracks with no mood, and with none at all the video is silent. A track whose license asks for a
  credit (anything but public domain and CC0) puts its attribution, or `Music: <title> by <artist>, <licence>`,
  on the end card.
- **The music routes.** `GET {L}/music` lists the library's tracks (at most 500, oldest first, the starter
  tracks included: their rows are added on first use). `POST {L}/music` (multipart: the audio file `file` of
  mp3, m4a, aac, wav, flac, ogg or opus, at most 64 MiB, and the fields `title`, `artist`, `licence`,
  `licence_url`, optional `attribution` and `mood`) adds a track and queues its analysis; `analysed` is false
  until the beats are found. A `cc_by` track needs its `attribution`. `DELETE {L}/music/{track_id}` removes a
  track and its files (a render already made keeps its file; a starter track answers `409 starter_track`).
  `GET {L}/memories/{memory_id}/music/suggested` answers the track a render of the memory uses when none is
  chosen, picked among the analyzed tracks as described above; it is null until the first starter track is
  analyzed. `GET {L}/memories/{memory_id}/timeline` serves the `beats` of the timeline's track.
- **The render routes.** `POST {L}/memories/{memory_id}/renders` (`preset`, optional `length`) freezes the
  timeline the timeline route serves now, framed for the preset, and queues `library_render`; it answers
  `202` with the `render_id` and the job. With no track chosen it uses the suggested track, and a track
  whose license asks for a credit puts it on the end card. `GET {L}/memories/{memory_id}/renders` lists the
  newest 20 renders of a memory, so a finished video is found from any device. `GET {L}/renders/{render_id}` serves the
  `status` (`queued`, `running`, `done`, `failed`, `stale`), the `encoder` that ran and, once done, the
  `file_url`; the rules are applied as they stand at the read, so a render that holds a photo that is no
  longer allowed reads `stale` with no `file_url`. `GET {L}/renders/{render_id}/file` sends the MP4 with
  byte ranges (`206`; `416` past the end); `409 render_not_ready` before it is done or after it failed, and
  `410 render_stale` when a photo of the render is no longer allowed or the file was swept (the sweep that
  deletes it is queued by that answer).
- **The render.** Job `library_render` starts from the timeline and preset saved on the render row. It drops
  every shot whose photo a rule now hides, trashes or erases, records the photos that stay as the render's
  members and their count, builds the filter graph and encodes: NVENC when the worker's own self-test proved
  it, libx264 otherwise (and once more on libx264 when NVENC cannot open a session); a video clip is decoded on
  NVDEC when the worker proved it and the card takes the stream. The encoder and decoder that ran (`hardware` or
  `cpu`) and the reason of each CPU fallback (`encoder_fallback`, `decoder_fallback`) are in the job's progress
  counters; the render serves the `encoder`. The file is written next to its
  final name and renamed, to `projects/<slug>/library/renders/<render id>.mp4`; a render that does not finish
  is marked `failed` and leaves no file. The job fails with a stable code: `no_photos`, `engine_busy`,
  `photo_unreadable`, `music_missing`, `filter_failed` (the filter graph of the render would not build or
  run; not the pictures' fault), `timeout`, `encoder_unavailable`, `out_of_space`, `cancelled`,
  `store_unavailable` (the bucket that holds the pictures could not be reached).
- **Stale renders.** A created output obeys the rules as they are when it is served. A render is stale when a
  photo it holds is no longer eligible (a rule added later, a trashed or hidden photo) or when it has fewer
  member rows than photos (an erased photo's row cascades away). Job `library_render_sweep` finds such renders
  (a keyset walk over the done renders that still have a file), deletes their files and sets `status` `stale`,
  `stale_at` and `file_deleted_at`; a tick starts it every ten minutes in each library that has a render with
  a file.

## Pausing work

The running page shows the queues of work on this server: library work, the two kinds of video preparation, and movies and
music. For each it counts this library's jobs that wait, run, are paused or failed. `GET .../library/queues` serves the
queues, the word for each count and the stages that can run again.

- A pause holds a queue for every library on the server, because the server is one machine. `POST .../library/queues/{queue}/pause`
  and `.../resume` change it and answer the same view; both are safe to repeat.
- Work that has started and can pause is asked to pause at its next step (the reaper puts it back in the queue when you resume; a job you paused yourself stays paused); other running work finishes. Work that has not started waits in the job table with its place kept and no attempt spent:
  a job sent to the broker before the pause is acknowledged without running, and the reaper neither sends it again nor fails it
  for waiting. Resuming starts the waiting time again and the reaper sends the jobs within one tick.
- Erasing photos is never held: the trash, an expiry and a person's erase request run while the queue is paused.
- The beat's own ticks and the work a person waits for are not queues you can hold.
- A failed job is tried again with `POST /curation/projects/{project}/jobs/{job_id}/retry`: it starts a new job with the
  same kind and parameters, and the failed row keeps its history. Only a failed job can be tried again.
- `POST .../library/queues/{queue}/clear_failed` removes this library's failed jobs of the queue. Send the count the page
  showed as `confirm_count`; if the count changed, nothing is removed and the answer names the new count.
- A stage that has a job (places, meanings, plates, people) can be run again for the photos that miss it with
  `POST .../library/stages/{stage}/run` (no body). The queues view says how many photos wait. These jobs
  work from the analysis ledger and take the photos whose row is open, nothing else. It is refused
  while the stage's queue is paused. The engine's own steps (signals, text, faces) have no job to run again.

## Library settings

A library project keeps its own settings: `GET` and `PATCH /curation/projects/{project}/library/settings`.
The answer gives every key with its default for a key never set: `language` (default `en`; the answer lists the
codes this build ships in `language_options`, and any other code is refused with `422`), `home_place`,
`home_inferred` and `home_inferred_since` (read only), `holiday_country`, `holiday_subdivision`, `memories_enabled` (default on),
`vlm_titles` (default `off`), `calendar_store_descriptions`, `hide_low_quality` and `body_link` (default off),
`time_zone` (an IANA name from `time_zone_options`, default none, which means UTC; it decides when the library's
day starts and the hours of the nightly jobs: meanings from 01:30, the exclusion check at 02:00, the memories
build from 03:00 local time) and the `revision`. A `PATCH` names the keys to change and the `expected_revision` it read; a stale revision
answers `409 revision_conflict`. `home_place` is set by the person only, as a `place` filter value
(`country:PT`, `admin1:PT.14` or `locality:<geonames_id>`), and is served with the place's name. The keys live in the
project's settings row, so its revision is the settings' revision; this route is separate from
`GET,PUT /curation/projects/{project}/settings` (the strategy defaults).

## People: pin the ones you care about

`PATCH .../library/people/{person_id}` takes `pinned` (with `expected_revision`, like the other fields of the
person). The people list starts with the pinned people the filter keeps (`named`, `include_hidden`, a hide rule),
in the order they were pinned, whatever the sort; the rest follow in the chosen sort and a pinned person is not
listed twice. A library pins at most 50 people (`422` past that, with the sentence). `PersonCard.pinned` and
`Person.pinned` say which. A pin is an operation of kind `person_edit` that Undo takes back; merging people keeps
the survivor's pin and a person merged away is not listed.

## People: what waits for you

`GET .../library/people/review_counts` gives the three numbers the people screen shows as "25 faces to
review": `unnamed_people` (the people list with `named=false`), `review_faces` (faces in the review band of
the listed people, the sum of their `suggested_count`) and `unassigned_faces` (the number the grouping status
serves), and `review_person_id`, the first person of the people list with faces in the review band (where the banner link opens; `null` when none). Each count equals the total of the list it opens and stops at the same cap (`*_capped`); a count that ran
over its time budget says `*_unknown` and is never zero.

## People: draw a face the detector missed

`POST .../library/photos/{image_id}/faces` takes `box` (normalized `x1, y1, x2, y2` of the displayed photo) and
either `person_id` (an existing person) or `name` (a new person). The engine looks for a face in the box with one
call of the face branch at a score floor of 0.05, over the whole photo and over the box itself (grown by 0.4 of its
side on each side and enlarged to the detector's input); the detection that overlaps the box most (intersection
over union of at least 0.3) is the face, stored with the detector's box, landmarks, score and its face vector.
When no detection overlaps it, the face still gets a vector from the box: five points placed in the box at the
detector's median proportions, aligned and embedded like any face (the box-based alignment face recognition
pipelines fall back to when landmark detection fails); such a face is stored with the drawn box, no landmarks and
no score (a face with no detection score is a person's own box), which marks its vector as made from the box.
`has_vector` says whether a vector was stored; only when the engine embedded nothing is it false, and `sentence`
then says the face is not used to find more of the person. (`sentence` is always served and shown as it is; for a found face it names the person.) A box that overlaps a
face the photo already holds (intersection over union of at least 0.5) is refused, `409 face_exists`, with a
sentence naming that face's person. The undo answer carries the sentence `Face removed.` Either way the face is the person's own (a `face_confirmed` claim): no regrouping run moves it. The act is
one operation of kind `face_draw` (`op_id`); its Undo withdraws the claims and deletes the face and its vector,
and a person made by that act goes with it. `409 faces_off` while face recognition is off, `404` for an unknown
photo or person, `409 in_use` for a person being forgotten, `422` for a box outside the photo.

## Face recognition per library

The library setting `faces_enabled` (default on) turns face detection and recognition off for one library;
it is effective only while the deployment's `OP_FACES_ENABLED` is on, and the deployment's switch off wins.
While it is off the library's ingest stores each photo with no face branch (the face ledger rows are
`skipped`), no grouping or assignment job starts for it, and the people routes answer `409 faces_off` with a
served sentence that says which switch is off (the grouping status, the forget of a person and a face crop
keep answering). `GET {L}/settings` serves `faces_available` (read only: whether the deployment runs face
recognition at all), so the people screens can say why faces are off before any call. Nothing already found is
removed by the switch alone. The purge (`POST {L}/people/purge`, only while the switch is off) stops cleanly
if the switch is turned back on while it runs, and the settings write refuses to turn it on (`409 in_use`) while
the library's purge is running.

`POST .../library/people/purge` removes what recognition found, for this library only (another library's faces
stay). It takes the body of the person forget (`dry_run`, `confirm_count`) and answers its shape
(`ForgetResponse`): a dry run serves `n_faces` and `n_photos`; with `confirm_count` equal to `n_faces` it starts
one `library_erasure` job of subject `faces_all` and answers its `job_id`; the runner writes the counts-only
audit row. It is refused with `409 faces_on` while recognition is on, and with `409 confirm_mismatch` when the
count is not the number of faces now.

## People: names from photo files

Lightroom, digiKam and Picasa write the name of a person and the area of the face into the photo, or into the
`.xmp` sidecar beside it, as a Metadata Working Group region list
([ExifTool MWG tags](https://exiftool.org/TagNames/MWG.html): `RegionInfo`, `AppliedToDimensions`, and per region
`Area` (center and size, normalized), `Name`, `Type`); Windows Photo Gallery writes Microsoft's
`RegionInfoMP`, which is read only from a file that has no MWG list. The library setting `face_regions_import`
(off by default) brings those names in:

- Only regions of `Type` `Face` with a name and a valid area are read. ExifTool is asked for the structure
  (`-struct`, [ExifTool structures](https://exiftool.org/struct.html)): printed flat, an unnamed region drops out
  of the list of names and every later name would sit on the wrong area.
- MWG states the area against the stored image, before the EXIF orientation. The library compares
  `AppliedToDimensions` with the photo's stored size: equal, the spec; transposed on a photo turned by
  orientation 5 to 8 (a writer that used the displayed size, as Lightroom does), the area is taken as displayed;
  any other size, or no size on a photo that needs an orientation, imports **no** region of that file and is
  counted ("region size does not match the photo"). A face in the wrong place is worse than a face not imported.
- A region goes to the detected face it overlaps best (at least 0.3 intersection over union); a region over no
  face becomes a face of its own (analyzer `face_region_import`, no landmarks and no score, so it is never
  grouped). The person is the live person with that name (compared by name key), else a new named person. The
  face is confirmed with a claim of the `import` actor, so grouping never moves it and a person's own decision
  (a rejection, a move, a rename) outranks it; a face the library already confirmed is left alone.
- The job `library_face_regions` (one at a time per library) starts after each photo run of a library that has the
  setting on and walks the photos above its mark, stopping before a photo the face detector has not answered for.
  `POST .../library/people/import_regions` reads every photo again (409 `validation_failed`, saying the
  setting is off, while it is off; 409 `job_busy` while a read runs) and answers the job. Each page is one
  operation of kind `face_confirm` that Undo takes back; a second run over the same files writes nothing.

The setting `face_regions_export` (off by default) writes the other way: the sidecar export (`POST
.../library/sidecars/export`) adds the photo's confirmed, named faces as one MWG region list (areas against the
stored image, `AppliedToDimensions` the original's stored size), and a photo with a named face is exported even when
nothing else about it was edited. Sidecars are made by ExifTool and kept under the library, for photos read from a
source folder; an original is never written.

## Events and trips

The library groups its photos into events (a birthday afternoon, a hike) and trips (several days away from
home) by time and place alone, and keeps an event's identity when new photos arrive.

- `GET /curation/projects/{project}/library/events` lists the events and trips that have a photo the filter keeps,
  newest first (`kind` narrows to one kind, the library filter narrows the photos); each card has the served
  `title`, the local `start_local` and `end_local`, `photo_count`, `cover_url` (the first visible photo by time)
  and `place_label`. A photo a person cannot see (hidden, archived, in the trash, or left out by a rule) is not
  counted, and an event of such photos only is not listed.
- `GET /curation/projects/{project}/library/events/{event_id}` adds one chapter for each local day of the visible
  photos. `GET /curation/projects/{project}/library/events/{event_id}/photos` lists the event's visible photos by the
  served cursor, for the grid on the event page. `POST /curation/projects/{project}/library/events/rebuild` queues the job `library_events_build` with the
  scope `incremental` (the photos not yet grouped) or `full` (the whole library again; an event whose photos overlap
  a new group by at least half keeps its id).
- Any library list can be narrowed with the filter terms `event` and `trip` (lists of ids).
- An event or trip a person touched (any claim on it, such as a note, even one cleared again, or a calendar match a person accepted or rejected) is never deleted by a rebuild and keeps its id, its
  note, its match and the memory made from it when photos arrive late: it keeps its id through any share of its own
  photos in a group, where the others need half. When late photos join two such events into one group, the one with
  the larger share of its own photos in the group keeps the late photos and the other keeps its own, so no photo is in
  two events; the job result counts these under `pinned_kept`. Clearing a note does not unpin the event: the claim
  that set it stays in the log.

The rules: a new event starts after a gap in time that is large against the local shooting rate (the PhotoTOC rule
with `K = log 17` and a window of 10 photos either side; a gap under 30 minutes never splits and one of 12 hours
always does), and where consecutive photos with a position are more than 50 km apart with a gap above 30 minutes.
An event of fewer than 3 photos joins its nearer neighbor when the gap is within 2 hours and no place boundary
lies between. Time zones and daylight saving never split an event: gaps are measured on the UTC time (a photo
with none takes the clock offset of the photo before it). A trip is a run of events away from home that touches at
least two local days. An event is away when its photos are more than 100 km from the home valid on its first day, or,
with none located, when located photos on both sides within 36 hours and 100 km of each other put it that far away (a
position used only to judge the event, never written to a photo), or when at least 60% of at least 3 of its photos were
taken on a camera clock 60 minutes or more off the library's `time_zone` at that moment. An event nothing says
anything about neither breaks nor joins a run. Home is where the memories graph found the person lived (the residences
of its build; a set `home_place` wins); until the first graph build only the camera clock can say an event is away. With
the location policy `drop` there are no places, centers or trips; with `store_coarse` an event's center is rounded like
the positions. After the policy is tightened, the events list, an event's page, search and calendar matches name no
town at once (under `store_coarse` no stored event label is shown until the events are cut again). Memory cards,
chapters, search hits, newly built slideshows and a print's title leave the place out of a stored title at once too,
and a title draft a phone wrote before is neither shown nor usable. Until the cut, the memories list's title search
(`q`) finds only titles a person typed or a calendar gave. A draft posted later from facts read under a finer
policy is refused with `title_facts_changed`: the `facts_revision` a phone echoes records how coarse the policy was.
A slideshow a person saved, the titles frozen with a render, finished videos and saved print layouts are left as they
are. Once the location purge has run, the events tick starts one
`full` build: saved memories are retitled (a title a person typed stays, and a title the vision-language model wrote is
replaced by a plain one), the title drafts are removed, and every calendar match, an accepted or rejected one too,
loses a place reason its event's label no longer names. The settings answer serves the residence the graph found as `home_inferred` (a place) with `home_inferred_since` (the first day a photo was taken there); both are null when the photos give none, and confirming it is a `PATCH` of `home_place`.

A tick (`op.periodic.library_events`, every 5 minutes) starts an incremental run where photos wait; it regroups the
affected window (the new photos plus or minus 7 days, widened to whole stored events). A photo whose time or
position is edited later, or an erased photo's event count, is picked up by the next `full` rebuild.

## Notes

A person can write a few lines on an event, a trip or a memory ("Grandma's 80th, the last time we were all
together"). The note is theirs: a rebuild or a refresh never touches it, the library's undo takes it back and the
erasure of the collection erases it.

- `PATCH /curation/projects/{project}/library/events/{event_id}` takes `note` (1 to 2,000 characters; `null` or
  blanks clear it) and `expected_revision` (the `revision` the event answer served; a stale one is `409`). A note
  over 2,000 characters is `422`. The change is one operation `entity_note`, listed as "Saved a note" or "Cleared a
  note" and undone with the library's undo. `PATCH .../memories/{memory_id}` takes the same `note` beside the title,
  subtitle and state, in its `memory_edit` operation.
- The event and memory answers carry `note`. The event answer also carries `note_suggestion`: the description of
  the event's accepted calendar entry, only while the library setting `calendar_store_descriptions` is on, the
  entry is not private and the event has no note yet. It is only offered; nothing is stored until the person saves it.
- Typing words in the search box finds collections by them: `GET .../library/search` answers `collections` beside the
  photos, for a typed query of at least 2 characters and on the first page only. A collection is an event, trip,
  album or memory whose title, album description or note matches the words (the same parser and unaccented, unstemmed
  text search configuration as the photo words: "sao paulo" finds "São Paulo"). At most ten are named, newest change
  first, each with the matching line of its note or description (`snippet`; none for a title match). One is served
  only while it holds a photo the person may see: a dismissed memory, a hidden album and a collection whose photos a
  rule hides are left out. A note is never copied into the search text of a photo.
- The note is kept in the record only. An operation row holds the collection's id and whether the note was set or
  cleared, never the text; the text is in no model request, log line, job row, event payload, sidecar or export.

## Search in a sentence

A person types what they remember ("pizza in Italy 2019", "Anna at the beach last summer") and the search
understands it by rules, without a model. `GET /curation/projects/{project}/library/search/understand` takes `q`
(1 to 500 characters), `drop`, `pick` and `apply` (each repeatable, at most 20) and answers `Understood`: the chips a
person can see and remove, the `words` no chip took, the search `query`, the merged `filter` of the applied chips and,
when nothing matched, `unsure` with a served `note`. The photos are the ordinary `GET .../library/search` with `query`
as `q` and that `filter`.

- **Applied and offered chips.** A person, place, date, camera or album chip is applied (`applied` true): its terms are in
  `filter` and its words are not in `query`. A keyword, an object class, an "or" rule made only of those, and a meaning are
  offered (`applied` false): they add nothing to `filter` and their words stay in `query`, so the ranking carries "cats"
  and a photo whose keyword or detection is missing is still found. Keywords come from file metadata and sit on few
  photos, and the detector misses objects; filtering by them lost the photo a caption describes (500 captions replayed:
  the sentence path found 309 and plain search 449). A negation ("without dogs", "not cats or dogs") is always applied: a
  text ranking cannot exclude (a query "without dogs" ranks dogs higher), so what the person excluded filters. Tapping an offered chip sends its id in `apply`: its terms then join
  `filter` and its words leave `query`. An `apply` id that is no offered chip of the sentence changes nothing, as for
  `pick` and `drop`; a meaning has no terms to apply. `query` is the sentence as typed without the typed words of the
  applied chips (the little words stay), or null when nothing is left; `words` is unchanged.

- **What a chip can be.** A person (a named, visible person with a photo), a place the library holds (a country,
  a first-level region or a town), a date, a camera (a make such as "Canon" or "my Fuji", or a model such as
  "iPhone 14"), an album, a keyword, an object class (offered, see below), a meaning of the library (it adds its words and no filter),
  or one advanced rule. A person a hide rule names, and a place, album or keyword no photo in view holds, is never a
  chip; a camera is a chip only while a photo of it is in view (not trashed, hidden or archived).
- **Dates.** A year (1900 to the year of the library's day), a month (with or without a year), a season
  (meteorological; in the southern hemisphere when the library's home place is south of the equator: a town by its latitude, a region or a country by its country's capital, from `src/domain/country_hemisphere.py`), "yesterday",
  "last week", "last weekend", "last month", "last year", "3 weeks ago". Days are the library's own day (its time
  zone), never the clock of the host. Other phrases ("dec 25", "last tuesday") are read by `dateparser` and taken only
  when it is confident (a digit, a month or a relative word, no time of day, a span that does not start after the
  library's day).
- **Claims and ties.** Every run of one to four words is tried, longest first, over the first 60 words. A word is
  taken once. When one run has several readings (a person and a town both called Paris) the first in the order date,
  person, place, camera, album, keyword, class, meaning is the chip and the others are its `alternatives`; `pick=<chip_id>`
  chooses one. A second date or album chip is an alternative of the first.
- **Or, not, without.** "Anna or Ben" is one chip with `person_any`. "Italy or France" is two place chips. Any other
  "or" ("cats or dogs"), and "not" or "without" before a chip, is one chip of kind `rule` whose filter is a
  `library_rule/1` in `filter.rule`; "market or garden" (a keyword and an album) is one `any` rule over the `keyword`
  and `album` fields. A part with no rule field (a meaning) is not joined: its words stay words. The rule field `album`
  (operator `in`, a list of album ids) is served beside `not_in_album`.
- **Removing a chip.** `drop=<chip_id>` takes it out; its words go back into `words` and nothing else takes its place.
- **Little words** ("in", "at", "photos of") stay with the chip they introduce and are never searched; the lists are
  the language file `examples/understand/<language>.json`.
- The parse is CPU work: it runs in a worker thread, and the API warms `dateparser` once at start.

## Questions in your own words

With the library setting `questions` on (`local` or `hosted_text_only`), the search box offers "Ask in your own
words". A question ("show me my favorite pictures of snow in Florence with the text "open" on them") is read by
rules against what the library already holds, never by a model: no request leaves the server, whichever of the two
values is set, and no model has to run.

- **The routes.** `POST /curation/projects/{project}/library/search/ask` (`question`, 1 to 300 characters) answers a
  job reference (`library_search_ask`, on the `interactive` queue, at most 60 s in the queue; the reading itself
  takes well under a second). `GET /curation/projects/{project}/library/search/ask/{job_id}` answers `AskAnswer`:
  `state` (`running`, `done`, `off` or `failed`), `understood` when done, a served `note` and `model_label`, which
  is always null. With `questions` set to `off` the state is `off` and nothing is read.
- **What is read first.** The question's own words, from `examples/understand/question_words/en.json`: a favorite
  word ("favorite" in either spelling, "starred", "loved") is one `favourite` chip; a phrase in quotes is a `text` chip
  whose filter is that exact phrase read in the photo (`filter.text`), with its cue words ("the text", "written on
  it"); "videos" is a `media` chip (`media_kind` `video`), but "only videos or only screenshots" is no chip (no filter
  holds an any-of of a kind of file and something else) and its words stay words; a color right before "photos",
  "pictures" or "tint" is a `colour` chip (the color of a thing, "a red umbrella", stays in the words for the meaning
  search); a street address ("on Hallowby Street") stays words, as the library holds towns, not streets.
- **Then the sentence.** The rest is read as in [Search in a sentence](#search-in-a-sentence): people, places,
  dates, cameras, albums, keywords, objects, meanings, "or", "not" and "without", with the same hide rules.
- **The answer.** `understood` is an `Understood` like a sentence's. The question's own chips are applied; the
  parser's chips are applied or offered as for a sentence. `query` is what the question is about: the words no
  applied chip took, without the words that only frame a question ("can you show me", "the ones I"). The photos are
  `GET .../library/search` with `query` as `q` and the `filter`. Every chip holds words of the question and a served
  filter term.
- **Kept briefly.** The answer holds names of the library: it is the job's `result`, cleared by the reaper within
  the hour. The question is in no log line.
- **Measured.** On the 100 held-out questions of the chapter 10 question set
  (`scripts/research/sentence_parser/sets/questions_heldout.jsonl`), read offline against the set's vocabulary, 95
  have exactly the expected chips (the sentence parser alone: 48). Three of the five misses are a `media` or `colour`
  chip that the set's expected parses do not have (the set's brief has no such chip kinds); the other two
  are "only screenshots" read as the screenshot meaning and "without fireworks" (a meaning cannot be excluded).
- **Limits.** Only English has a question words file, so favorites, quoted text, videos and colors are read in
  English questions only (the rest is still read in the question's language). Removing one chip of a question
  reads the sentence again by the sentence rules, so the question's own chips go with it. A text chip is the exact
  phrase. A number ("how many photos") is not answered as a count: the result list shows how many photos match.

## Search in other languages

A person can type a search in Spanish, French, German, Portuguese or Chinese and the chips, the words and the
meanings answer as they do in English. English search is unchanged and no photo is embedded again. The languages
are the library settings `search_languages` (default all five; `search_language_options` lists what this build
ships) and `search_translation` (`off`, `local`, `hosted_text_only`; default `local`).

- **What is understood.** The sentence's language is detected (a text of Chinese characters is Chinese; any other
  text by a language detector, Lingua, over English and the shipped languages). The parser then reads it with that
  language's words file (`examples/understand/<language>.json`): little words, months, seasons, "last", "this",
  "yesterday", "N weeks ago" and the rest, in the language. "Anna en la playa el verano pasado" is a person chip, a
  date chip and the word "playa". Meanings are named by their label in the language (`examples/meanings/labels.json`,
  read at match time, so a library made before this change has them too; a label you edited wins).
- **Chinese.** Each ideograph is a word of its own and adjacent ideographs join, so a name such as 安娜 or 北京 is
  matched against the library's names as a run of one to four ideographs. A name of five or more ideographs, and
  words after the sixtieth ideograph, are not matched.
- **What goes to a model.** The sentence, without what the search recognized as a name, is translated to English by
  the library's active vision model, asked text only, so the English can be encoded by the same text tower as before.
  A person, place, album, keyword, camera or date the search recognized is not sent; everything else is sent as you
  typed it, the small words and a recognized object or meaning included, so the model translates a sentence (an
  unknown nickname, a misspelt name, a person you hide, a place no photo in view holds go as typed too). With
  `local` they go only to a model on this computer; with `hosted_text_only` also to a model elsewhere, as text, never
  a picture. At most 200 characters are sent. Translations are not counted in the model usage table and nothing
  typed or translated is logged.
- **What the page says.** The `query_echo` of the answer carries one sentence when the words were not translated, and
  why: the language is not turned on, translation is off, no model is set up, the model cannot answer in JSON mode,
  the model is not on this computer under `local`, or the translation did not arrive in time (2 seconds for the
  gate and the call together; one attempt; at most 8 at once per API process). A translated search says what it was
  searched as. A saved search's own note comes first. The search still answers in every case, with the words as typed.
- **Limits.** A one- or two-word search in another language is recognized less often than a sentence ("mi perro"
  can read as English). The detector (Lingua 2.2.0) first uses a high minimum relative distance, which keeps every
  English word English but leaves most short foreign words unsure; those are read again from Lingua's confidence
  values and counted foreign when the best language is not English and English holds under 0.08 of the probability
  (picked on a tune half and confirmed on a held-out half, `docs/research/multilingual_search_eval.md`; Lingua README, "Minimum relative distance" and "Confidence values"). Measured 1 Dec 2026 on
  `tests/domain/data/query_language_cases.json`: 0 of 317 English words of one or two words are called foreign, and
  of the foreign words 37 of 57 Spanish, 38 of 55 French, 35 of 55 German, 38 of 56 Portuguese and 20 of 20 Chinese
  are sent on to the translator (before: 21, 30, 35, 21 and 20), 148 of the 223 Latin-script words, in the right
  language in 131 cases; a miss is searched untranslated. 78 of 80 three- to six-word phrases are found. The test
  floors are these rates rounded down to 0.05. A
  running labeling batch shares the model, so it can make a translation time out; the search then answers untranslated.
  Translation was measured on Gemma 4 E4B (`docs/research/multilingual_search_eval.md`); other catalog models were
  not measured for it. The language detector adds about 290 MB to the API image.

## What is this?

A person presses "What is this?" on a photo and, a few seconds later, reads what the vision model on their own
server says the main plant, animal or landmark is, with the model's name and a caveat. The answer is shown once and
never kept: it is in no claim, no search copy, no sidecar, no export and no log line, and the job's result is
cleared within the hour.

- **Only on this computer.** `POST /curation/projects/{project}/library/photos/{image_id}/lookup` sends one picture (the
  preview the viewer shows) and one fixed question, and only to an active vision model that runs on this host: a
  service of this stack, a model on the Docker host (`host.docker.internal`) or a loopback address. A model on
  another machine of the network (a LAN address, a Tailscale node) or a hosted one gets no picture: the route answers
  `409` with a served sentence (`vlm_external_not_acknowledged`; `vlm_not_configured` with no active model) and the settings
  answer's `lookup_available` is false, so the button is not shown. The locality is worked out again at each press.
- **The job.** The start answers a job reference (`library_lookup`, on the `interactive` queue so it never waits behind a
  memories build). A second press on the same photo answers `409 job_busy` with the running look-up's `active_job_id`.
  If both slots of the interactive worker stay busy for 60 seconds the job fails and the read says "Busy, try again".
  `GET .../library/photos/{image_id}/lookup/{job_id}` answers `LookUpAnswer`: a `state` (`running`, `done`, `failed`,
  `unavailable`), the `answer` (at most 400 characters: "name (scientific name)" or "not sure"), the served `caveat` and
  the `model_label` (the catalog name of the model the endpoint runs). A photo that is trashed or under a hide rule is
  `404`.
- **No model is recommended.** The look-up uses whatever model the active endpoint runs. On the 300 held-out photos of
  the evaluation (`docs/research/lookup_eval.md`) no catalog model was right on 7 of 10 photos or wrong and sure on at
  most 1 of 10 (the larger Qwen model was right on 45 of 100 and wrong and sure on 45 of 100), so the caveat says the
  answer is often wrong and not saved.
- **Kept an hour.** The answer lives in the job's `result` and the reaper clears it after an hour
  (`retention.SHORT_RESULT_MAX_AGE`); the job row itself follows the 90-day job retention.
- **Compose.** `interactive-worker` has the `host.docker.internal:host-gateway` line `api-py` has, so a model on the Docker
  host is reachable. The `vlm` service never runs with `--enable-log-requests`, so a picture is not written to its log.

## Things in a photo library

A library can show what its photos are of: a beach, snow, pets, a city, a hike, a receipt. The
screens call them things. A thing is a few plain phrases ("a beach", "sand and sea") that the
library's image model compares with each photo's vector; a photo matches when its best phrase scores
at least the thing's measured threshold for that model, scores above its contrast phrases, and passes
its guards (detector class names, no camera make, enough text, no faces). Nothing is stored for
whether things are on: `GET {L}/meanings/status` answers it from the document and the library's image
model, with a sentence that says why when it is off.

The things are one document, `default`, of the config kind `meaning_set`
(`GET`, `PUT` and `DELETE /curation/projects/{project}/meaning_sets/{name}`, the body's schema at
`.../meaning_sets/schema`). Each entry has a name that never changes, a kind (`theme`, `event_kind`,
`utility`, `setting`), labels per language (English is required), 2 to 5 phrases, up to 3 contrast
phrases and thresholds per image model (`<model_key>@<version>`); a document holds at most 300
things. A thing with no threshold of its own for the model uses the encoder's general limit and is
served with `threshold: phrase_floor` (the screen can say it is not measured); with neither it is
not scored. The labels and headings are served in the library's `language`, else English.

`GET {L}/meanings` lists the things that hold photos (themes, settings and utilities unless
`kind` says otherwise) with their counts, `GET {L}/meanings/{meaning_id}` is one of them,
`GET {L}/meanings/{meaning_id}/photos` lists its photos through the library's filter and views (a
hidden photo never comes back through a thing), `GET {L}/photos/{photo_id}/meanings` lists what one
photo was recognized as, and `DELETE {L}/meanings/{meaning_id}/photos/{photo_id}` takes a wrong
match away as one operation that undo brings back; the removal stays after every re-run. A typed search
that equals a thing's name, label or phrase also lists that thing's best photos (up to 200). While
things are on, a photo that is a utility photo (a screenshot, a document, a receipt), or that the
build has not looked at yet, is kept out of created outputs (memories, featured photos, slideshows).

### The shipped set and the build

A library with no document starts from the shipped set, `examples/meanings/default.json`: 33 things
(18 events and activities, 6 themes, 5 documents and screenshots, 4 settings) with phrases of our own.
Where a thing is named like a word of the title research (mountains, hiking, camping, cycling,
concert, wedding, birthday) it carries that research's measured threshold for each image model that
has one. Snow, sunset, forest, water and pets carry a PE threshold measured on the thing's whole
phrase set as the product applies it (`scripts/bench/library_eval_meaning_threshold.py`, public COCO
truth, held-out half). Snow and pets also carry a MobileCLIP2-S2 threshold (`/embed` vectors of a MobileCLIP
install over the same photos). Snow is true when a caption names snow (a ski or snowboard word is no proof), pets
when a cat or dog fills at least 2 % of the frame (a COCO box). Snow's threshold is the lowest cosine whose hits keep a precision of 0.95 on both halves, five points over the 0.90 bar because a visual judge found the caption truth about four points kinder than the eye: 0.175 on PE and 0.22 on MobileCLIP. On the held-out half the PE snow threshold holds precision 61 of 64 (0.95, Wilson 0.87-0.98) and 0.66 of the snow photos (0.14 held 0.88 and 0.88).
A pet far from the camera or hidden in a dark room scores like a close one, so no cosine keeps it out; pets carry a guard instead: a detected cat, dog, bird or horse whose box covers at least `require_class_min_share` (0.05) of the frame, and two close-up phrases besides the first three. With the guard the threshold falls to the encoder's phrase floor (PE 0.121, MobileCLIP 0.1452), which the rule's 0.95 target reached below the floor, and the guard decides: the box share was chosen on the COCO ground-truth boxes (the detector's own boxes were not read), the fraction with the best PE Wilson lower bound at a recall of 0.9. On the held-out half PE holds precision 112 of 114 (0.98, Wilson 0.94-0.99) and 0.91 of the pets (before: 70 of 76 and 0.48 on the old truth); MobileCLIP 112 of 116 (0.97, 0.92-0.99), 0.91 (before, on the phrase floor, 0.47). Sunset, forest and water are set to 0.20: the
public photos hold too few true sunsets (30) and forests to measure them, and for water the judge
did not accept the caption truth, so they match few photos until a larger labeled set measures
them. The five documents and screenshots carry one PE threshold (0.1665), measured on held-out public photos (COCO val2017 plus screenshots, receipts, documents, whiteboards and slides) at precision 0.90 or better; every other thing is judged by the encoder's general limit and is listed as
not measured. Screenshots also carry a MobileCLIP2-S2 number: three contrast phrases (a desk with a computer, a room with a TV, a hand holding a phone) keep the photos where a screen is a small part of the frame out of the list, the monitor phrase became "a screenshot of a video game", and a photo is listed at 0.25, the lowest cosine whose hits kept a precision of 0.95 on both halves of the labeled photos (held out 25 of 26, Wilson 0.81-0.99, 0.53 of the screenshots; before, on the phrase floor 0.2447, 22 of 35 and 0.47). Of 50 served MobileCLIP screenshots a visual judge had marked 22 wrong; with the change 4 of the 30 still served are wrong and 18 wrong and 2 right ones drop out. They also carry a keep-out limit (`keep_out`; on PE one limit per meaning, screenshots 0.1205, slides 0.13 and receipts 0.165, and none for documents and whiteboards (their own listing number already holds them), each band only for a photo with at least 1 % of its frame in text (`keep_out_text_min` 0.01), so a photo with less text is let out of it, and a photo whose text was never read keeps today's single limit 0.1374; held out on PE the bands keep out 186 of 189 utility photos (0.984) and 1.15 % of the other photos, where one limit of 0.1374 kept out 2.8 %; on MobileCLIP screenshots 0.178, receipts 0.229 and documents 0.167; held out they keep out 45 of 47 screenshots (Wilson 0.86-0.99, 7.2 % of the other photos), 27 of 30 receipts (0.74-0.97, 1.1 %) and 59 of 60 documents (0.91-1.00, 5.1 %). Whiteboards and slides have none: a whiteboard limit at recall 0.98 is 0.0623, below the search floor, and keeps out 71 % of the other photos, and no labeled slide photo exists to measure one. MobileCLIP lists documents at 0.29 (precision 0.95 on both halves, 20 of 20 held out), whiteboards at 0.33 (13 of 13) and receipts at the phrase floor 0.2447, because no cosine reached 0.95 for them): a photo at or above it that is not
listed is still kept out of created outputs. Listing a photo under Receipts is fitted for precision; keeping a
screenshot out of a memory is fitted for recall, because a memory that loses an ordinary photo still works and one that
shows a screenshot does not. The limit is the highest cosine that keeps 98 % of the utility photos of the tuning half
out (`scripts/bench/utility_rule.py`, `library_eval_utility.py --recall 0.98`); on the held-out half it keeps out
186 of 189 utility photos (0.984, Wilson 95 % 0.954-0.995) and 3.6 % of the ordinary photos (91 of 2,521,
2.9-4.4 %). The truth is the public set above with the labeled photos below 0.1665 judged by eye (an Open Images
label such as Whiteboard often only means a board is somewhere in a classroom). The three it misses are
screenshots, two of them below the search floor. Only `pets` has a guard (a detected cat, dog, bird or horse in a box of at least 5 % of the frame).
On MobileCLIP2-S2 receipts are listed at 0.3144, documents at 0.2888 and whiteboards at 0.2991, the lowest cosine reaching precision 0.90 on the tuning half of the labeled photos on the library's stored vectors (held out 9 of 9, 23 of 23 and 19 of 21 listed photos right); screenshots stay at 0.25 because their refit reached 0.884. Event things stay at the encoder's general limit: the one cut the event-meaning research fitted (Fireworks) is withdrawn until it is refitted on the vectors the product stores, and four kinds (picnic, sightseeing, sports match, winter sport) could not be measured on public data. The set is copied into the
library's own document the first time the build runs, only when the library's image model can be scored
with it. An unedited copy is saved again from the shipped set when a release changes it; the library then
finds its things again once (a full pass over its photos). A copy a person edited is left alone.

`POST {L}/meanings/build` queues the job `library_meanings_build` (all photos the build has not seen under
the current document revision, or up to 1,000 `photo_ids` again) and answers the job; a build also starts by
itself when a photo run of the library ends and photos wait for it, so a photo that arrived by day reaches
the albums and memories without waiting for the night (one build at a time: a run that ends while a build
is queued or running starts none, and the running build reads its work list again while a pass closed photos, up
to five passes, so photos that arrived during it are taken by it). A photo added by a direct route
(`POST /ingest/image`, `/ingest/batch`, `/ingest/objects`) starts no photo run, so a beat tick every ten
minutes catches it: a library with meanings on and one of its 2,000 newest photos (with a vector) waiting
on the ledger gets one build for that ten-minute slot, never stacked on a running one, so such a photo
reaches the albums and memories within about ten minutes of its vector. The build also runs every night
from 01:30 in the library's time zone in each library with photos waiting, which covers photos older
than that window. The job encodes the phrases once, scores
each photo's stored frame vector against them and writes the matches as edges, 5,000 photos at a
time; it reads vectors, never recomputes them, and a run after a phrase edit or a model change writes only
the rows that differ. A person's removal ("not this") survives every run. With no threshold and no
general limit for the library's image model, or with a text model this deployment cannot encode, the job
writes nothing and the status says off. A thing of mode `group` (the activities and events) is also
judged on every event and trip of 5 photos or more: the event matches when the mean of its photos'
vectors reaches the group threshold and at least `min_share` of its photos match the thing alone; the
event detail answer lists these in `meanings`, best score first.

## Export and training

Freeze a holdout, export, run preflight, train, promote, compare in the bake-off.

A model upload is routed by its detection head, not by `model.end2end`: `one2one` (YOLO26,
YOLOv10, NMS-free, one `[batch, 300, 6]` output) goes to the NMS-free export, `nms` (the rest)
to the YOLO11 toolchain; an export or promote whose head is not `[batch, 300, 6]` is refused.
An original YOLOv5 checkpoint is refused with a message to retrain from YOLOv5u or export an
ONNX with the official `ultralytics/yolov5` `export.py` (usable by the probe and the ingest
secondary detector). An export job queued before the upgrade carries no head kind and fails
closed: upload the model again.
[Exports and retention](../docs-site/docs/operations/exports-and-retention.mdx),
[Training and promote](../docs-site/docs/operations/training-and-promote.mdx).

When a profile runs several detectors, `GET /curation/projects/{project}/training_set` lists them
(a detector is a name and a version, so two versions of one model are two switches) with how many
objects and how many labeled objects each holds, and `PUT .../training_set/detectors` saves which
detectors' objects are left out of the training set; the default is every detector in. The choice
is saved per project and survives a restart. It shares one revision with the project's other
settings: a save of any other setting makes a stale `expected_revision` answer `409
revision_conflict`, so reload and send again.

The choice applies to every export. An export (`POST /export/yolo`, its preview and
`POST /export/single_class`, in item and in region mode) leaves out an object whose box came from
a detector that is switched off, and its photo's accounting ignores that object as it ignores an
excluded one, so it never counts as an unlabeled object and `require_fully_labeled_images` never
drops a photo for it. A re-detected object follows its current box. Only human-verified objects
are exported, whatever the choice. A request may send `excluded_detectors` (served ids,
`name@version`) to replace the saved choice for that one export (`[]` is every detector in; an id
the project does not have is `422 invalid_request` with the valid ids); the export's
`manifest.json` records the ids it used. Nothing is deleted and the choice writes no claim: an
object of a switched-off detector that sits in the frozen test holdout only leaves that export's
test split. A person can also take objects out one by one, or by a filtered selection, with the
exclude act and the reason `left_out_of_training`, and put them back with the restore act; the
lists filter by `detector_id`, `in_training_set` and `excluded_reason`.

The readiness counts say what the export would write: `GET .../export/status` serves `can_export`,
`blocking_reasons` and `n_objects` / `n_objects_capped` (objects a new unfiltered export would
write with the saved choice, counted to the cap; not `object_count`, the label lines of the last
export), the dataset checklist counts the exportable and unlabeled objects with the choice, and
the training preflight's class balance counts the same objects the export writes. When the choice
leaves nothing to export but something would be exported without it, the reason says that every
labeled object belongs to a switched-off detector instead of asking for more labels. A saved
choice that cannot be read refuses the export, the status and the counts; it never falls back to
"every detector".

An export carries no plate text unless it is asked to. `POST /export/single_class` with
`box_source` `region` takes `include_plate_text` (default `false`): the export then also writes
`plate_text.jsonl` next to the labels, one JSON line per exported box with `box_id`, `label` (the
label file in the export) and `line` (its 0-based line), `class` (the dataset class by name, never an
index), `text`, `tier`, `reader` and `agreement` (`agree`, `disagree`, `single`, `single_line_reader`,
or `null` for a typed or voted text). Label files, `data.yaml` and `dataset_sha` are the same with or
without it; `manifest.json` records that the option was used (`include_plate_text`) and never the
text. With the option off no reading is in any exported file. The option is refused while the
project's effective mode of plate text is `off` (`400 plate_text_off`), and with `box_source`
`item` (`422`, an item's own box has no reading). The `/export/yolo` export has no such option and
never carries a reading.

## Models you must supply

Nothing here ships a pretrained region detector, VLM or trainer weights.

- **PE-Core encoders.** The image towers `pe_image_encoder` (whole frames, 336 input) and
  `pe_crop_encoder` (object crops, the same weights at a 224 input, each box letterboxed whole;
  its vectors are a space of their own) are required; the text tower `pe_text_encoder` is needed
  for semantic search and serves both. Build all three with
  `./openprocessor models install --only pe`. If it fails with `ModuleNotFoundError: No module named 'core'`,
  the `api` image predates the source tree: rebuild it first.
- **An item detector for ingest**, named by `OP_INGEST_PRIMARY_DETECTOR_MODEL` or by a
  project's active [ingest profile](#ingest-profiles). Ingest returns 503 until one is
  configured and loaded.
- **A segmenter and a region profile**, if you want regions (`OP_SEGMENTER_URL`).
- **An OCR model**, if your region has readable text.
- **A VLM**: see [Choosing a VLM](#choosing-a-vlm).
- **A dataset and base weights** for training.

Steps: [Model export](../docs-site/docs/getting-started/model-export.mdx) and
[`../export/README.md`](../export/README.md#pe-core-encoders).

## Workers and compose profiles

The HTTP API works with no workers. The asynchronous half is opt-in:

```bash
docker compose -p <project> --profile curation up -d
```

The `curation` profile starts five services: the detection and VLM stream workers and the
Celery workers for auto-label, the assist loop and clustering. The always-on `jobs-worker`,
`interactive-worker`, `periodic-worker`, `open-vocab-worker` and `jobs-beat` run the rest, and the bake-off evaluator
is started on demand.

Details, GPU needs and the segmenter, trainer and GPU arbiter profiles:
[Workers](../docs-site/docs/operations/workers.mdx) and
[Compose profiles](../docs-site/docs/getting-started/compose-profiles.mdx).

## Mounting your image source

Ingest resolves paths under `OP_SOURCE_ROOT` (container default `/data/source`). Four
services mount the same host directory read-only at that path: `api`,
`curation-detection-worker`, `curation-auto-label-worker` and
`curation-assist-loop-worker` (which reads the crops it asks about).

```yaml
volumes:
  - ${OP_SOURCE_ROOT_HOST:-./data/source}:/data/source:ro
```

Set `OP_SOURCE_ROOT_HOST` in `.env`, then recreate all four services
(`./openprocessor start`). If a worker lacks
the mount, ingest succeeds but later worker reads fail with
`reason=image_unavailable`. `GET /curation/projects/{project}/ingest/config` lists the
accepted source roots. Because the mount is read-only, run dataset fetch scripts on the
host. More: [Basic configuration](../docs-site/docs/configuration/basic.mdx).

### When the source images are not reachable

Thumbnail and image routes answer `404` with a typed body instead of a bare string:
`{"detail": {"error": "source_missing", "alias": "<root name>", "root_mounted": false,
"image_path": "...", "message": "..."}}`. `alias` is the `OP_SOURCE_PATH_ALIASES` key,
`source_root` or `upload_root` that owns the stored path. `root_mounted: false` means the
whole root is gone (volume not mounted, dataset moved); `true` means only that file is
missing. Cropwright shows the alias and message on the tile and in the review pane.

Source roots are deployment-wide settings (`OP_SOURCE_ROOT`, `OP_SOURCE_PATH_ALIASES`), not
per-project records, and items store the container path, so a moved dataset needs no
re-ingest. To relocate: change `OP_SOURCE_ROOT_HOST` (or the alias bind mount) to the new
host directory so it appears at the same container path, recreate the services that mount
it, and reload the page. Moving the dataset to a different layout under the root does
require re-ingesting, since the stored paths no longer resolve.

## Wiring up Cropwright

Cropwright, or any frontend that consumes `/curation`, needs `API_UPSTREAM`
(`http://op-api:8000`), and the
`<COMPOSE_PROJECT_NAME>_op_net` Docker network. See
[Cropwright deployment](../docs-site/docs/cropwright/operations/deployment.md) and
[Compose profiles](../docs-site/docs/getting-started/compose-profiles.mdx).

## Quick start for a fresh install

[Quick start](../docs-site/docs/getting-started/quick-start.mdx).

## Environment variables

All curation `OP_*` variables are optional. The authoritative list with defaults is the
[environment reference](../docs-site/docs/configuration/environment-reference.mdx); `env.template` is the short starter; the
[basic page](../docs-site/docs/configuration/basic.mdx) explains it. Names
come from the project, not from the environment. Profiles, packs, VLM endpoints and
settings live in the config store and change at runtime.

## Wire naming

The wire uses one generic vocabulary (`region_*`, `vlm_*` and `classifier_*` names) whatever the storage names are
([`design/curation_api_contract.md`](design/curation_api_contract.md)). Retired
environment-variable prefixes are rejected at startup by
`src/config/retired_env.py`.

## Known limits

- Sign-in is not hardening for the open internet. Do not expose the API; see [`../SECURITY.md`](../SECURITY.md).
- You supply the encoders, item detector, segmenter, VLM and base weights.
- A region profile is per project, but one detection worker serves every project.
- Text reading and the OCR text hint are not previewed by the profile test route.
- The trainer needs internet access on first use of a base checkpoint unless you point
  `hyperparameters.model` at a local file.
- On MobileCLIP2-S2 (the small-card encoder) some events are recognized less reliably than on
  PE-Core. At the 27 Nov 2026 gate, 7 of 10 made-up event groups got their event meaning, against
  10 of 10 on PE. The three misses were concert, graduation and picnic:
  - Stage-lit concert photos and graduation-ceremony photos score as screenshots, slides or
    documents, so they are kept out of memories.
  - Picnic photos rarely clear the phrase floor.

  Single-photo meanings pass on both encoders. Tuning these events for MobileCLIP is open work.

## Library statistics

`GET /curation/projects/{project}/library/statistics` serves the last snapshot of how big a library is: the shown photos,
videos, live photos (photos with a motion file) and raw pairs, the bytes of the originals the product kept and of those read
from watched folders (every stored photo, the trash included), the bytes of the videos, the photos per capture year (the
timeline's own tallies, the no-date bucket left out) and the photos added per day of the last 365 days (a day is the library's own, by its
`time_zone` setting; days with none are left out). A job computes it nightly after local 04:00 and `POST /curation/projects/{project}/library/statistics/refresh`
starts it now; a refresh while one runs answers the running job. A request never counts: before the first run every figure is
0 and `computed_at` is null.

### Storage bars

`GET /curation/projects/{project}/library/storage` serves how much room each kind of file takes, per place: the library's
own folder in the store and each watched folder. The bars are photos, videos, Live Photo clips, thumbnails, prepared
videos (with the kept stills of analyzed frames), saved copies and exports, largest first, with their share of the place's used
bytes; every label and size is served as words. The same statistics job measures them: the originals from the library's rows, the
derived files by a walk of the library's folder in the store (a bucket from its listing), one folder at a time within a time
budget, so a very large store is measured over several runs (a folder the walk could not finish keeps its last figure). The free space
of a local disk is host information and is served only to an administrator; anyone else gets a served sentence saying
it is not shown, and a bucket says its free space is not known to this server. A request never walks a store: before the first run
the answer has no bars and a note.

## Readable folder tree

An uploaded original is stored under a name made of its content hash, so no other tool can browse it. With the library setting
`storage_tree` on, the product also keeps a tree of hard links to the uploaded originals, in folders named by the setting
`storage_tree_template`, under `readable/<project slug>/` beside the store's `projects/` folder. The layout is a relative path
of literal text and the tokens `{yyyy}`, `{MM}`, `{dd}`, `{filename}`, `{camera}` and `{album}`; its last part holds `{filename}`,
and it has no `..` and no leading `/`. A photo with no capture date goes to `undated/`. Two photos that would share a path get
`(2)`, `(3)` by photo key. The tree is off by default, is never made for photos read from a watched folder, and never renames or
moves an original.

`GET /curation/projects/{project}/library/storage_tree` serves the setting, the layout, the links made, the photos still waiting,
the time of the last build and `refusal`: why the tree cannot be kept (a bucket store has no folders to link, or the layout is
refused). `POST /curation/projects/{project}/library/storage_tree/build` starts the job that makes or repairs the links, or
answers the job already running; it is refused (409 `invalid_request`) while the tree is off or refused. A build first removes the
links of an earlier layout, then links each uploaded photo; a second build with nothing new writes nothing. Emptying the trash
removes a photo's link before its original.

A link shares the original's inode, so the links are read-only (mode 0444): an editor that saves through the tree fails instead of
changing the original. Share the tree read-only. The tree is also on one file system with the originals, which is the store's own
volume; other tools can reach it only when the store is a folder on this host (`OP_DATA_DIR`), shared read-only.

## Library health report

`GET /curation/projects/{project}/library/health_report` serves what the nightly check found: files in a watched folder that
no photo holds (`unknown_file`; a file that repeats a stored photo, one the ingest failed on or skipped, and anything in the
hidden `.op-quarantine` folder are not unknown), originals the record names that are gone (`missing_original`), originals
whose bytes no longer match the SHA-256 they were stored with (`checksum_mismatch`), stored thumbnails or crops of a photo
the library does not have (`orphan_derived`) and a watched folder that is not connected (`root_unmounted`, one finding for the
folder, never one per file). Each finding carries its `kind_label` (the section title), a `sentence`, the photo's `image_id`
when there is one, and a `state`: `open`, `dismissed` (a person hid it) or `resolved` (a later run saw it fixed). Open
findings are the default; `closed=true` lists every finding, newest first by `cursor`. The report also carries the last run's
time, whether it stopped at its time limit and the share of the library checked in the last 30 days. A request reads stored
findings and never scans or hashes. A file still being copied in (modified within the folder scan's settle window, 5
seconds) is worded as waiting to be imported until the next pass queues it. A `checksum_mismatch` whose bytes another
photo holds names that photo; the nightly job writes a finding or a check stamp only for a photo whose content is still
the one it read, so a refresh that commits meanwhile is never undone by a stale finding.

**Photos edited in place on a source nobody runs.** The hourly source scan and the health run also compare the version
(`<mtime_ns>:<size>`) of each listed file with the version its photo stored. A file that shows an edit (a different stored
version, or no stored version and a file newer than the photo; bit rot that keeps the old time is no edit) is put in its
source's ingest queue and the source's run is started, so the photo is refreshed (same `image_id`, album and name state kept)
even when the source has no watch and no schedule. At most 1,000 files are queued per scan, a file changed in the last 5
seconds waits for the next one, and a file whose run refused it is not queued again. The job's result counts `edited`,
`edits_queued` and `edit_runs`.

The check only reports: it never repairs, moves or deletes a file. The unknown, missing-in-folder and unmounted findings come
from the source scan, which already holds the listing; the job `library_health` adds the kept originals the store lost, the
leftover derived files and the checksums of the next `health_check_share` of the photos (the ones checked longest ago first,
never-checked first), stopping at `health_check_minutes` and carrying on the next night. An hourly beat starts it once a day
from the library's local 02:00 (after the source scan has read the folders). A second run adds no duplicate.
`POST /curation/projects/{project}/library/health_report/run` starts the check now (one at a time per library; while one runs the
answer is that job), and `POST /curation/projects/{project}/library/health_report/{finding_id}/dismiss` with `{"dismissed":
true}` hides a finding, or with `false` shows it again; either answers the open list.

## Clean up

`GET /curation/projects/{project}/library/cleanup` shows what takes space and what you may not need, in five categories:
files on your folders that repeat a photo the library holds, near copies that are not the best of their stack, screenshots,
receipts and documents (by what the picture is or by what its file says), blurry photos, and videos over 500 MB. Each
category gives a count (stopped at 10,000, like a list), the bytes it holds, what emptying the trash frees (originals the
product kept) and what quarantine only moves (originals on your folders, when the library's `quarantine` setting is on;
they keep their space until you delete the quarantine folder), a sentence that says both, and the filter that opens its
list. A photo category's count is the count of the list its filter opens. A stack of an edit and its original is never a
near copy. `GET /curation/projects/{project}/library/cleanup/duplicate_files` lists the files that repeat a stored photo,
by source; the product never removes a file on your folders.

`POST /curation/projects/{project}/library/cleanup/merge` keeps the best photo of each stack of near copies: it takes the
others' albums, keywords (also those read from the files), favorite, captions and agreed place, and the others go to the
trash, as one operation one Undo takes back. A dry run says what it would do. A stack is left whole, with its reason, when
a trained model used one of its photos, when one is in the test holdout, when you marked another photo of it as a pick,
or when another change holds it.

## Bring in a library

Imports run as scripts, outside the product, because the formats they read change. A script puts each photo in through the
product's own upload route (`POST /curation/projects/{project}/ingest/upload`, the bytes in calls sized by the limits
`GET .../ingest/config` serves, so an import also runs from another machine; a file with equal bytes is read and sent once),
then sends what the other service knows about it in batches of at most 500 to `POST /curation/projects/{project}/library/imports/{kind}/batch` (`kind` is `takeout`, `immich` or `apple_photos`).
`GET /curation/projects/{project}/library/imports` lists what earlier imports brought in, newest first.

```bash
.venv/bin/python -m scripts.library.import_takeout --project holiday --folder /data/takeout --dry-run   # pair and report only
.venv/bin/python -m scripts.library.import_takeout --project holiday --folder /data/takeout --report takeout-report.json
.venv/bin/python -m scripts.library.import_takeout --project holiday --zips /data/zips --unpack-to /data/unpacked
```

Every script that calls the API (these importers, `bulk_ingest.py`, `ingest_upload.py`, `import_labeled_dataset.py`, the
validation loaders and the evaluation kits) sends your API key as `Authorization: Bearer`. Give it with `--api-key` or, better,
the `OP_API_KEY` variable (a flag shows in the process list); a script that finds neither stops and says so. The key is never
stored, printed or put in a URL, and a plain `http://` address that is not this machine is refused unless you pass
`--allow-insecure-http`.

A Takeout comes in several archives; `--zips` refuses to start when one is missing, when an archive holds a path that would
leave the folder or is no zip, and when the export would unpack to more than `--max-unpacked-gb` (default 2,000) or more than
the free disk; every archive is checked before the first is unpacked. The script reads only the capture time
(`photoTakenTime`, never the upload time), the position (`geoDataExif`, else `geoData`, marked as a guess), the description,
and the favorite and archived marks (when the file states them, true or false; a mark it does not state says nothing), and takes albums from the folders (a folder named like `Photos from 2019` is a year,
`Trash` is skipped). It prints what it could not pair with a metadata file; those photos are still ingested and keep their own
dates, they just get no details.

An Immich library comes in the same way, through its API (the release line 3.4; `--any-version` tries another):

```bash
.venv/bin/python -m scripts.library.import_immich --project holiday --url http://immich:2283 \
    --key-file ~/.immich-key --landing /data/immich-landing --dry-run
.venv/bin/python -m scripts.library.import_immich --project holiday --url http://immich:2283 \
    --key-file ~/.immich-key --landing /data/immich-landing --report immich-report.json
.venv/bin/python -m scripts.library.import_immich --project holiday --url http://immich:2283 \
    --key-file ~/.immich-key --external-path /mnt/photos=/data/photos      # an external library, read where this machine mounts it
```

Make an Immich API key with the permissions `server.about`, `asset.read`, `asset.download` and `album.read`, and put it alone
in a file; the script sends it only in the `x-api-key` header and never prints it. Nothing is written to Immich. Photos of an
external library that `--external-path IMMICH_PREFIX=LOCAL_PREFIX` maps are read where this machine sees them; every other original is downloaded
into `--landing` (a cache: a second run does not download again) and checked against Immich's checksum. Either way the file
is uploaded to the product. The script reads the local capture time, the position and description Immich holds, the favorite mark and the archive mark (both always stated, so taking one off in Immich takes it off here on the next run),
and the albums (with their descriptions). A time carries a zone only when Immich holds one for the photo;
otherwise it is a floating wall clock and the batch answer counts it. Videos, Live Photo motion halves, trashed, offline,
hidden and locked assets, ratings, tags, stacks and Immich's own place names and people are not imported.

An iCloud Photos data copy comes in the same way (the script never logs in to Apple; you request the copy yourself at
privacy.apple.com and download it). The format is not published by Apple, so the script reads only what the research note
[`docs/research/import_apple_photos.md`](research/import_apple_photos.md) lists and reports everything else:

```bash
.venv/bin/python -m scripts.library.import_apple --project holiday --icloud /data/icloud-parts --dry-run
.venv/bin/python -m scripts.library.import_apple --project holiday --icloud /data/icloud-zips --unpack-to /data/icloud-unpacked
.venv/bin/python -m scripts.library.import_apple --project holiday --icloud /data/icloud-parts --include-hidden --report apple-report.json
```

`--icloud` is a folder of ZIP parts (`iCloud Photos Part 1 of 12.zip`; they need `--unpack-to`, a new folder, and a
re-downloaded `(1)` copy with the same bytes counts once), a folder of unpacked parts, or one part. Each part is read alone:
a row of its `Photo Details` CSV pairs only with the file of the same part that has the same name, because the same name
repeats across parts for different photos. A row that matches two files, or two rows that disagree about one file, pair with
nothing and are listed; the photo is still brought in and keeps its own dates. The script reads the capture time (the one
form the note has seen, `Thursday August 29,2013 7:08 AM GMT`; any other zone or form is listed, never guessed), the favorite
mark (`yes` only; a `no` says nothing) and, from an `Albums` folder, albums named by a CSV with an `imgName` column.
Hidden photos are skipped and counted; `--include-hidden` brings them in as archived. Photos in Recently Deleted are always
skipped and counted. Memories, videos and the video half of a Live Photo are not imported. A copy made with Advanced Data
Protection on holds no photos at all.

A Mac library comes in from an export you make on your own Mac with
[osxphotos](https://rhettbull.github.io/osxphotos/) (the script never opens a Photos library and reads no database):

```bash
osxphotos export /data/photos-export --sidecar xmp --favorite-rating --directory "{folder_album}"
.venv/bin/python -m scripts.library.import_apple --project holiday --osxphotos /data/photos-export --dry-run
.venv/bin/python -m scripts.library.import_apple --project holiday --osxphotos /data/photos-export --report apple-report.json
```

It reads each photo's XMP sidecar (`<name>.jpg.xmp`, or `<name>.xmp`): the description, the capture time (ISO 8601; with a
zone it is an instant, without one a floating wall clock the answer counts), the position, and the favorite mark (a rating
of 5, which `--favorite-rating` writes; any other rating says nothing). Each album folder is an album (the last folder name is
its title; `_`, what osxphotos writes for a photo in no album, is none), and a photo exported into two albums is uploaded
once. Keywords and named people are counted but not imported: the import has no field for keywords, and a named person comes
in through face regions only. A sidecar that is not valid XML, has a DOCTYPE, or is over 1 MB is listed and its photo still
comes in. `--icloud` and `--osxphotos` may be given together: the sources add up where they agree, and a field on which
they disagree is left out and listed, never chosen. The note lists what each export does not carry (edited versions, shared
albums, memories).

Running an import again changes nothing: each item remembers a hash of every value the last run sent. A field is written
again only when the source's value changed since and nobody else decided that field in the meantime. A caption, a date, a
place or a favorite you set in the product stays; the batch answer counts it as "kept your change". A Takeout gives times in
UTC and no time zone: the library turns them into the photo's own clock by the offset its file holds, and a photo with none
shows the UTC clock as a floating time (the answer counts those). A position follows the project's location policy, and an
estimated one never replaces a position the library has. People are not imported by name; a named person comes in through face
regions. One batch is one operation (`library_import`) you can undo from the operations list; undoing it also forgets what it
remembered, so a new run brings the details in again.

## Transcripts from OpenTranscribe

If you run OpenTranscribe on your own server, OpenProcessor can ask it for the
transcript of each of your videos that has sound. The transcript becomes a caption track the video player offers (the speakers are
named in it), and its words are searched by the video search. It is stored as the video's `speech` caption track like any
subtitle file, with the speaker of each cue; its file moves to a new name when OpenTranscribe reports another language. OpenProcessor runs no speech model of its own.

**Privacy.** OpenProcessor sends only the sound of a video (never a picture) and only to the OpenTranscribe address in `.env`, which
must be on this server or the person's own network; it follows no redirect and sends media to no other host. What OpenTranscribe
then does with the sound follows its own settings (its "Processing pipeline" page says whether it uses a cloud speech provider; on
local models nothing leaves the network).

To connect it, with the installer's own commands (no editing of `.env`):

```bash
./setup-openprocessor.sh --transcribe-url http://opentranscribe.example:5174 --transcribe-token-file ./ot.token
# or on an installed system, which recreates the services that read it:
./openprocessor transcribe connect --url http://opentranscribe.example:5174 --token-file ./ot.token
./openprocessor transcribe status     # the address and whether a token file is present; never the token
```

The address is checked (the server's own address, no `/api`, no user name); the token file is copied to
`secrets/transcribe/token` with mode 600 and is never printed or logged; a re-run keeps both. The steps below say
what these commands do, and cover the user-and-password way, which still goes in `.env`.

1. In OpenTranscribe, give OpenProcessor a way in. With OpenTranscribe 0.8.0 or later, issue a service token with the scopes
   `media:submit`, `media:read` and `media:delete` and save it as `secrets/transcribe/token` (the installer makes the folder).
   Without `media:delete` the transcripts come, but the recordings of videos you erase here stay in OpenTranscribe. Its
   `max_concurrent_jobs` (1 to 50, 2 unless you say otherwise) is how many videos OpenTranscribe takes at a time. The rest wait their turn, oldest
   first: the two-minute sweep offers up to eight again, so choose a higher number for a large library. With an older
   OpenTranscribe, which has no service tokens, make a normal user for OpenProcessor without two-step sign-in; five wrong
   passwords lock a user for 15 minutes, so OpenProcessor tries a refused sign-in again only once an hour, or when the address
   or the user changes.
2. Set `OP_TRANSCRIBE_URL` in `.env` to the server's own address, such as `http://opentranscribe.example:5174` (no `/api`;
   OpenProcessor adds it), and restart. With a token also set `OP_TRANSCRIBE_TOKEN_FILE=/run/secrets/op_transcribe/token`: the
   token is read from that file, never from an environment value, and never logged. With a user instead, set
   `OP_TRANSCRIBE_USERNAME`, and put the user's password in the file `secrets/transcribe/password` (`OP_TRANSCRIBE_PASSWORD_FILE` names it inside the containers; read by the library worker only, never an environment value).
   If a token file and a user are both set, the token is used. A named token file that is missing, unreadable or empty stops the
   start. An address with neither a token nor a user stays not connected and says which setting is missing. An address that is
   not on this server or your own network is refused; a Docker host address (`host.docker.internal`, `172.17.0.1`) counts as this
   server, so an OpenTranscribe on the same machine works. With the address empty, OpenProcessor is simply not connected.
3. In the library's settings, turn on "Send speech to OpenTranscribe" (the library setting `video_transcript`, off by default).
4. Video analysis must run on this server: a video is sent only after it was analyzed. On an install without it (the `video` tier
   is not installed, or `OP_VIDEO_ANALYSE=off`) no transcript ever comes, and each video says that it waits for the analysis.

A two-minute sweep checks the connection, asks OpenTranscribe how the files it was sent are doing, and sends the sound of the videos
that are analyzed and not yet sent: the newest first, then the older ones until all of them are sent, so videos from before the switch
was turned on follow too. It keeps at most 20 transcript jobs of a library waiting, and while OpenTranscribe has no free place for eight
or more videos it queues no further ones; the waiting videos are sent newest first. Each video says in words where its transcript stands: off, not connected (with what to set or
what OpenTranscribe said), waiting, transcribing, done, failed (with the reason), or "no sound". A video in a locked folder is never
sent. A video whose transcript is done keeps it while OpenTranscribe is down, and when reading it again goes wrong. A finished file whose captions are not ready yet (its
redaction scan still runs) is asked for again every ten minutes. A file OpenTranscribe has not finished two days after it
was sent fails with a note. `GET /ready` lists the connection under `services.opentranscribe` (configured, state, when it was last
checked, how many files of erased videos are still there, and in `detail` whether OpenTranscribe refuses to delete them); it never
makes the server not ready, because OpenTranscribe is optional.

Speaker names you give in OpenTranscribe reach OpenProcessor when the transcript is read again: once a week for every transcript, or
at once with `POST /curation/projects/{project}/library/videos/{image_id}/transcript/refresh`, which also asks for a transcript
that was not ready and sends the sound of a failed video again. The track and its words stay in OpenProcessor if you turn the library setting off again; they go when the video is
erased. Erasing a video also deletes its file in OpenTranscribe (to its trash, then for good). OpenTranscribe queues that work, so
the erasure job says how many files it is still deleting, and the sweep asks again until each one is gone; only then does the file
leave the count in `GET /ready`. While OpenTranscribe cannot be reached, keeps a file under a legal hold or refuses the deletion, the
erasure job still erases the videos here, ends "completed with errors" and says how many files are left there and, for a refusal,
why; the sweep goes on asking.

## What leaves this host

`GET /curation/projects/{project}/library/outbound` lists every place the product can send data away from the host and its
state now (`on`, `off` or `not_configured`, with the words for the state and the scope): the picture-labeling model endpoint
of the library (on only when its address is outside this host and your network), memory titles from a hosted model (the
library setting `vlm_titles`; text only), Google, CalDAV and web-address calendars (on while an account is connected), the map
tile server (`OP_MAP_TILE_URL`, fetched by your browser), a bucket for photo storage (`OP_STORAGE_URL`), the starter music
download and model downloads (`HF_HUB_OFFLINE`). The sound of a video, to your own OpenTranscribe server when you connect one
(see [Transcripts from OpenTranscribe](#transcripts-from-opentranscribe)), is not on that page: the address must be on this server or
your own network, and the registry names its client as internal. The list comes from one registry in `src/domain/outbound.py`; a test parses
the source and fails for any module that builds an HTTP, S3, Google or CalDAV client and is not named there or in its short
list of calls that stay inside the compose network. A destination that cannot be resolved counts as outside the host.

## Resource links

`GET /curation/projects/{project}/settings` includes `resource_links`. See
[Monitoring](../docs-site/docs/operations/monitoring.mdx).

## Download a selection as a zip

`POST /curation/projects/{project}/library/exports/zip/estimate` takes the parts of a selection and serves the four
location choices (keep, blur or remove the place, or "Only the picture") with whether the library's location policy allows each, how many photos
and bytes the zip would hold (decimal sizes) and, when it is over the limits, a refusal that names the counts.
`POST /curation/projects/{project}/library/exports/zip` starts the job and answers its reference; the job's id is the export
id. One zip holds at most 20,000 photos or 100 GB, and one is made at a time per library. A choice the policy does not allow
(a library that stores blurred positions allows blurring or removing; one that stores none allows only removing) is refused.
The zip stores each original as it is (no recompression), in capture order, with its sidecar beside it when asked, and ends
with `manifest.json`, which lists what it holds and what was left out. For blur and remove the entry is a copy rewritten by
ExifTool: remove deletes the GPS tags and every place name (EXIF GPS, XMP-exif GPS, XMP-iptcCore, XMP-iptcExt, XMP-photoshop
and IPTC), blur rounds the position to two decimals and removes the sublocation and location names; the original in the
library is never changed, and a photo whose copy could not be made is left out and named in the manifest.
"Only the picture" (`strip`) is always allowed, because it removes more than any other choice: ExifTool deletes every tag
(`-all=`) and copies back only the color profile and the orientation, the copy is read back with every tag listed, and a
photo whose copy still holds anything else (a format whose details ExifTool cannot remove) is left out and named in the
manifest, never packed as it was.
`GET /curation/projects/{project}/library/exports/{export_id}` serves the state, size and expiry and
`GET /curation/projects/{project}/library/exports/{export_id}/file` the zip. The file is kept for 72 hours; after that the
state is `expired` and the file route answers 410.

## Printed books, calendars and prints

A person makes a photo book, a printed calendar, a set of prints, a collage or a contact sheet from a memory, an album, a
range of dates or a selection. `GET {L}/prints/profiles` serves what a print shop (or an office printer) asks of the file
(bleed, safe margin, gutter, page range, the standard, a `summary` sentence naming the standard and the bleed), every page
size and print size, the five kinds with their words, and this library's defaults: the office profile and the paper size of
its holiday country (Letter in the 14 countries whose CLDR paper size is Letter, A4 elsewhere). `GET {L}/prints/templates`
serves the page templates, of one `kind` when it is given: each photo place and text box as fractions of the live area;
a place that runs to the trim edge names its sides in `to_trim`; a caption names its place (`for_slot`) and where it goes
when its first place would cover a face (`alt_box`).

`POST {L}/prints` makes a document: a `kind`, one source (`memory_id`, `album_id`, a `range` of two days or a `selection`), a
`profile_id`, a `page_size_id`, an optional `title` (left out, the source's own title) and the kind's `options`. It answers 202 with
the `print_id` and the job; the document is `laying_out` until the job `library_print_layout` (on the `interactive` queue, one per
document, at most 60 s in the queue and 120 s to run) stores its pages, and then `draft`. A book of a memory keeps the memory's own
photos, chapters and captions; of an album, a range or a selection it picks the best photos the way a memory does, at the profile's
capacity; a calendar takes each month's best photo of the source, the holidays of the library's country and, if asked, the
birthdays of the people it shows; prints, a collage and a contact sheet print the photos the person chose, in their order. A
layout the profile cannot hold ends `failed` with the reason as a served warning (`print_too_few_photos`, `print_too_many_photos`,
`print_page_count_unreachable`, `print_source_empty`). The start refuses with 422 `print_choice_unknown` (a profile, page size or
print size the library does not have), `print_kind_not_in_profile`, `print_source_empty` and `print_source_too_large` (more than
5,000 photos), and with 404 for a memory or album the library does not hold.

`GET {L}/prints` lists the documents newest first, 50 a page, by a cursor (`cursor`, the `next_cursor` of the page before); a card
carries its page count, its state, the state of its newest export and a cover only while that photo may still be printed. `GET
{L}/prints/{print_id}` serves the document: its pages in millimetres from the top-left of the trim box, each photo's crop, resolution
level and the sentence for it, the texts, the warnings and the newest output. The created-output rule is applied at every read, by the
shorter rule of a photo a person chose (a blurry photo or a screenshot they put in stays; an excluded, hidden, trashed or undated one
goes): a photo that was erased or may no longer be printed is served `stale` (`image_id` and `thumb_url` null, no resolution) with a
warning `print_slot_stale`, and the texts that came from it (caption, file name, date, place) are served empty. `DELETE
{L}/prints/{print_id}` removes the document, its members, its outputs and the files of the outputs (404 for one the library does
not hold); a delete that stopped half way can be repeated.

`PUT {L}/prints/{print_id}` edits a draft against the `revision` on screen (`expected_revision`; a revision that is behind answers 409
`print_revision_conflict` and changes nothing, a document still being laid out 409 `print_laying_out`). It can swap the photo of a
slot (`image_id`: any photo of the library that the shorter rule lets be printed, a blurry photo or a screenshot included; the texts
that came from the old photo take the new one's words), set its `crop` (the shape of its place to 0.5 percent; no grown face may be
cut by the edge of the place, the margin or the trimmed part of the page, or by a text: 422 `print_cut_face`, `print_crop_aspect`),
lock it or hand it back to the layout (`reset`), change a text within its `max_chars` (422 `print_text_too_long`), and, in a book,
change a page's template (the same number of photos), add a page (it takes the next photos of the source that are not in the book),
remove a page (not a cover), move pages (`page_order`) and rename it. A page moved to the other side of a book with a binding
margin is laid out again; the page count must stay inside the profile's range (422 `print_page_range`). The answer is the document
at its new revision; the member rows are rewritten by set in the same transaction.

`POST {L}/prints/{print_id}/relayout` (`keep_edited`, default true) lays the document out again from its source: the document is
`laying_out` and the job answers 202 with its reference. With `keep_edited` a locked slot keeps its photo (put back in time order if
the choice left it out, dropped if it may no longer be printed) and its crop when its new place is the same box, and an edited text
keeps its words; the rest is the new layout. A `failed` document is retried the same way; 409 `print_laying_out` while a layout runs.
`GET {L}/prints/{print_id}/candidates?page_id=&slot_id=&cursor=&limit=` lists the photos that could fill a slot: those of the source that
the shorter rule lets be printed and that are not on that page, newest first, paged by a keyset on the time taken and the photo (never
an offset; a ranking by quality is not a keyset order and is not offered), each with the resolution it would print at in that place.

## Make the file of a print

`POST /curation/projects/{project}/library/prints/{print_id}/export` makes the file of a print document: one PDF for a book,
a printed calendar, a collage or a contact sheet, and for a set of prints a zip of one tagged JPEG per photo and size with a
`manifest.json`. It answers 202 with the output and its job, and one export runs at a time per library (a second start answers
409 `job_busy`). A document with a photo that can no longer be printed (erased, trashed, hidden, or a person you excluded) is
refused with 422 `print_stale_slots` and the pages that hold it, never printed without it; one with more than 1,000 pages or
4,000 photos is refused with 422 `print_too_large`. The engine cuts each picture once at the size its slot needs, the print
program embeds it as it is, and the file is stored under the exports folder of the library; the pictures the export cut are
forgotten again afterwards. `GET .../prints/{print_id}/output` serves the newest output with its progress, size, page count,
the warnings (each slot below 300 ppi, texts set smaller or cut, characters the fonts cannot print) and `layout_revision`, the
revision of the document it was made from. `GET .../prints/{print_id}/output/file` sends the file named from the print's title:
404 before it is done, 410 `print_output_swept` once the sweep removed it, and 410 `print_output_stale` (nothing is sent, the
sweep is queued) when a photo of the document was erased or may no longer be printed; the output then reads `stale` too. A sweep
runs every ten minutes and after each export: it removes the file of a stale output and of every output older than the print's
newest done one.

## Rules

A rule makes the library do something by itself when a photo reaches a state: "receipts go to my Receipts album",
"photos with Invoice in them get the keyword Paperwork". A rule is a revisioned document of the library
(`library_automation`): a trigger, a filter in the same rule builder as smart albums, and actions from a closed list.
There is no webhook and no code, and nothing happens that the rule does not say.

- Triggers: `ingested` (a photo was added), `text_read` (its text was read), `meanings_done` (the things in it were found)
  and `person_confirmed` (a person was confirmed in it).
- Actions: `add_to_album` (an album), `add_keyword` (a keyword path), `set_favourite` and `archive`. Each action gets an
  `action_id` when the rule is saved and keeps it across revisions; an action whose album or keyword changed is a new action.
- `GET /curation/projects/{project}/library/automations` lists the rules and, with every page, the triggers and actions with
  their words; `PUT .../automations/{rule_id}` saves a rule as its next revision (an id the library does not hold creates
  it); `DELETE` removes it; `POST .../automations/{rule_id}/preview` counts the photos the rule in the body would act on now
  and writes nothing; `GET .../automations/{rule_id}/runs` lists what it did; `POST .../automations/{rule_id}/run` runs
  the rule now (one run at a time per library: while one goes on the answer is 409 and says so).
- A library holds at most 200 rules. A filter may not hold a search by meaning, and an action may not name the Favorites album.

A job (`library_automation`, one at a time per library) starts every five minutes for a library with an enabled rule. For
each rule it reads at most 10,000 photos after the rule's cursor: the photos in the order they were stored, only those
whose storing has finished before every transaction still running (so a photo whose ingest commits late is not
passed), up to the first whose trigger stage is still open, so a settled prefix is never read again; for `person_confirmed`, the confirmed faces
after the cursor. A rule acts once on a photo, and never on a photo that is trashed, excluded from what the library
makes, in the frozen test holdout, or one a person already decided the same thing for (a mark a person set, an album or
keyword a person took the photo out of). The actions are written by the same code a person's own act uses, as one
operation per action per run (`automation_run`), so Undo in the library operations list takes the run back. A photo a
person takes back is not acted on again: the rule remembers what it did. A new revision of a rule reads from the start and
acts only on what it has not acted on.

## Maintenance mode

While a restore runs, the whole install asks everyone to wait. The truth is one file on the state volume
(`maintenance/state.json`), read by the front, the API, every worker and every scheduled tick, so it holds through the restart of
any service and through the database being swapped. A missing file means normal running.

- `read_only`: reads are served; every other request is answered 503 with `Retry-After: 5` and the body
  `{"detail": <sentence>, "error": "maintenance", "maintenance": <state>}`. Workers claim no job except the backup queue's own,
  and no scheduled tick runs except the one that nudges a stalled restore.
- `offline`: every request is answered the same 503 except the health routes (`/`, `/live`, `/ready`, `/metrics`),
  `GET /curation/maintenance` and a browser's CORS preflight (it changes nothing, and the browser must be able to read the 503).
- `GET /curation/maintenance` answers the state (level, why, the step and how many steps there are, a title, a sentence and
  since when) from the file, never from the database, so a screen can follow the restore while the database is swapped.
- A file that cannot be read, or whose folder is missing (a broken mount), counts as `offline` with the reason
  `maintenance_unreadable`: the install refuses requests rather than guess. `/ready` answers 503 naming `maintenance` while the
  level is not `off`; `/` stays 200 so no container is restarted.

Each process looks at the file at most once a second, so a change is seen within about a second on one host. Keep the state
volume on a local disk of the host that runs the restore: a network file system may show a stale directory entry for longer.

## Backup targets

A backup copies the library (the database, the files only this install holds and, when chosen, the settings) to a
target: a folder, a bucket or a restic REST server. Targets belong to the install, not to a project, so their routes sit
outside `/curation/projects/{project}`. A target is made, and its password and credentials set, only on the server
(`./openprocessor backup target add`): the API has no login and takes no secret.

- `GET /curation/backup` lists every target with its state (`ok`, `never_run`, `failing`, `target_missing`, `target_full`,
  `wrong_password`, `overdue`, `not_verified`), the sentence and color (`tone`: `ok`, `warn`, `bad`, `neutral`) the screen shows
  for it, what it copies and leaves out and why, its last run, last good backup and size, the library kept from before a
  restore, and the maintenance state. The words and colors are served; the screen decides none of them.
- `PATCH /curation/backup/targets/{target_id}` changes the fields sent: the schedule (`time_zone`, `schedule_hour`,
  `every_hours`), the retention (`keep_daily`, `keep_weekly`, `keep_monthly`), what is copied (`include_originals`,
  `include_state_files`, `include_promoted_models`, `include_install_files`, `include_sources`), `verify_every_days` and
  `enabled`. A time zone this build does not know or a source that does not exist is a 422; originals on a bucket store
  is a 409 with the reason (a bucket's own versioning and replication protect them); a retention that keeps nothing is a 422.
- `GET /curation/backup/targets/{target_id}/runs` lists what a target did (backups, checks, clean-ups and restore steps), newest
  first, by `cursor` and `limit`, each with its served sentence and color. `GET .../restore_points` lists the copies a restore
  can go back to: for each, the phrase a person types to confirm (its date and time in the target's time zone, in words), the
  minutes a restore is expected to take (from the last measured restore, scaled by size; empty before one), and what changed
  in the library since ("about 120 photos and 40 decisions more than then", from the copy's exact counts against the
  catalog's estimates now).
- `POST /curation/backup/targets/{target_id}/run` backs up now and answers the job (`backup_run`); while a backup job is
  already running anywhere in the install, it answers that job. A run copies the database and the files the target includes
  as one consistent copy: the files, then the database read under one snapshot, then the files again, so a photo
  uploaded while it ran is in the copy or named as left out. A run that cannot reach its place fails with a served reason
  (`target_missing`: the place is not mounted, and nothing is created in its stead; `wrong_password`; `target_full`) and a
  run that copied everything but photos erased while it ran is `partial`.
- `POST /curation/backup/targets/{target_id}/verify` (body `{"run_id": <backup id or null>, "mode": "restore" | "check"}`, `null` is the newest, `mode` defaults to `restore`; any other `mode`, the schedule's `auto` included, is a 422) checks a
  backup by restoring it, as a job (`backup_verify`), and answers the job; while another backup job runs it answers `409
  job_busy`. A copy that only exists is not a good copy: the check restores the backup's database dump on a separate scratch
  PostgreSQL server (never the live one), brings it to this version's schema, counts every table against the counts recorded
  when the backup was made, and, when the place copies photos, restores a sample of 200 of them from the backup's files and
  compares each with its recorded hash (for photos kept in a bucket, it asks the bucket whether every one is there). A pass
  sets the backup's `verified_at`, which is what "last good backup" means; a failure clears it and is served as
  `verify_mismatch` with the table or photo named, `schema_too_new` (the copy is from a newer version) or
  `not_enough_space`. The scratch database and files are removed afterwards, on a failure too. After every backup the
  install's schedule starts the same job for it: it reads one rotating share of the repository
  (`restic check --read-data-subset=n/t`, the target's `check_groups` shares in turn, so all of it is read in turn), and
  restores the copy only when no restore test has passed in the target's `verify_every_days`. Reading a share finds damaged
  data but does not make a backup good, and a damaged share stops the job before the restore. `"mode": "check"` starts
  only that read (the target's next share, no restore) when a person asks: a damaged share fails the job with its served
  reason, a pass leaves the backup's `verified_at` as it was.
- `POST /curation/backup/restore` (body: `target_id`, `run_id`, and `confirm`, the point's served `confirm_phrase`, one short word, typed
  exactly) starts the job `backup_restore` and answers it (422 when the phrase differs). The job refuses before anything
  is made while a restore is under way (`restore_running`), while a library is kept from the last restore
  (`kept_database_exists`), while the backup queue is paused (`backup_queue_paused`) or when a pooler sits in front of the
  database (`pooler_in_path`). Otherwise the app turns read-only, the point's database is restored beside the live one as
  `<name>_restore_<stamp>` (with the live database's collation, access list and role settings, migrated, its row counts
  checked against the point's manifest), the backup places of today are copied into it, and the switch of databases is
  handed to the restore executor. A dump made by a newer build is `schema_too_new`; too little room on the database
  disk is `not_enough_space`; any failure removes the copy and leaves the app as it was.
  After the switch the executor, still read-only, puts back the files the restored library names and this server
  lacks: every uploaded original it names is asked of the store, and the missing ones, the state folders and the
  folders of the live promoted models come back from the restore point's file copies, newest first, never overwriting
  a file that is there. An original in no copy (a bucket store, a place that does not copy photos) is counted and
  named in the restore's row. Then the app opens again and every library gets a health report.
- `POST /curation/backup/restore/undo` puts the library back as it was before the last restore, and
  `POST /curation/backup/restore/discard_previous` frees the library kept from before it; each starts the job
  `backup_restore_finish` and answers it (404 when no library is kept, `409 job_busy` while a backup job runs; a
  restore under way fails the job with `restore_running`). An undo is the same switch with the names the other way:
  the kept library comes back under the live name and the restored one is removed. A discard closes the kept library
  and drops it; the restore can no longer be undone. The app never removes the kept library on its own.

## Backup from the server's terminal (`./openprocessor backup`)

What the Backup page cannot do (it never takes a password) is done on the server: `backup init` makes the default
place and prints the recovery sheet; `backup target add NAME --repository URL [--create]` adds a folder below
`OP_BACKUP_DIR`, an `s3:` bucket or a `rest:` server, asking for its password and keys on the terminal;
`backup now`, `verify`, `list` and `restore <run id|latest>` work through the API (with an admin-scope API key, `--api-key` or `OP_API_KEY`), or with `--offline` on a stopped
stack (refused while the API answers); `backup restore --offline --fresh` rebuilds an empty new machine from a place
(install first, then `backup target password NAME --file PATH` gives each place its old password); `backup maintenance status|resume` shows or carries on a restore that
stopped. The copy holds your database (labels, claims, clusters, vectors, faces, text, configuration), state files
and promoted models; it does not hold `secrets/`, thumbnails and previews, exported zips, or your photo folders
(back those up too: three copies, two kinds of media, one off site). Details: [INSTALLATION.md](../INSTALLATION.md).

## The same person in a shared library

When a library is shared with you (an album, or the whole library as a partner), a person of your own library may be the same person as one in the
owner's library. `POST {L}/people/{person_id}/links/find` queues the job `share_people_match` for that person
(409 `job_busy` while it runs). It looks only at people with a face in a photo you already see through a share (the photos of a shared album, or of a whole library shared with you as a partner),
in libraries made with the same face model, and proposes the best match at the same cosine the people service
uses to place a face (0.45). `GET {L}/people/{person_id}/links` lists what was found: the state, the owner of the
other library and a picture of a photo that share shows. It never carries the other person's name, id or a score,
and the owner's library holds no row and shows the owner nothing about your people. `POST .../links/{link_id}/accept`
says it is the same person: in photos of that library shared with you the person carries *your* name for them.
`POST .../refuse` says it is not (the pair is not proposed again) and `DELETE .../links/{link_id}` undoes either
answer. `PUT {L}/people/{person_id}/share_optout` marks a person of your own library never-share: they are never
proposed and every link to them ends at once. Nothing is renamed and no face moves.

## Groups of people, for sharing

A group is a named list of people with an account on this server ("Family"), kept in your account settings. You make it,
rename it, put people in it and take them out, and delete it; nobody else sees it, and a person in a group sees it only
through the albums shared with it. Share an album with the group and everyone in it gets the role you chose, at their next
request: a person you add later sees the album, a person you remove loses it, and deleting the group ends every share made
through it. A group holds up to 200 people, you can have up to 100 groups, and two of your groups cannot have the same name
(capital letters do not count). Only people whose account is active can be added.

To find someone, type at least two letters of their display name: the search shows up to 20 active people whose name starts
with them, each with a masked address (`d***@example.org`) so two people with the same name can be told apart. It never shows
a full address and never lists everyone. It is limited to 60 searches a minute per person.

## Sharing a whole library with a partner

The owner of a library can give one person a read-only view of all of it. `POST {L}/partners` takes the person (their
public id from the people search), the details choice and whether downloads are allowed; only the library's owner can do it,
and a person who is not the owner is told the library does not exist. The person must have an active account and cannot be
yourself. A library has at most one share per person and at most 100 partners. The details choice is one of the four of an
album share (everything, blur the place, no place, only the picture) and the library's location policy narrows it: a choice
the policy does not allow is refused. `PATCH {L}/partners/{partner_id}` changes the choice or the download switch and
`DELETE {L}/partners/{partner_id}` ends the share; the person's next request is refused. A new partner gets one email
when the server can send mail.

What the partner sees is every photo of the library that is shown, newest first by the time it was taken (photos with no date
after the dated ones): never a photo that is archived, hidden, in the trash, not processed yet, kept out of the library by a rule, or a
video. There is no favorite, pick, note, text line or person in what they see, and every picture link is under the share's
own address, never the owner's. Counts and months are counted by the same rule as the photos. The partner's side is
`GET /curation/shared/partners` (the libraries shared with them), `GET /curation/shared/partners/{partner_id}` (title, owner,
photo count, months), `.../photos` (a page at a time), `.../photos/{image_id}` and its `thumbnail`, `preview`, `full` and
`download` (only when downloads are allowed).

## Public links

A link lets someone with no account open an album or a few chosen photos: a grandparent, a friend, a neighbor. Only the
library's owner makes one (`POST {L}/shares/links`). It needs the address this server is reached at (`OP_PUBLIC_URL`):
beyond this computer that address must be `https`, because a browser keeps the visitor's cookie only over a secure
connection; on the computer itself plain `http://localhost` is accepted and the answer says the link works there only.

The answer holds the address **once**: `<address>/s/#<key>`, where the key is 43 random characters. Only a one-way
hash of the key is stored, so a lost address cannot be shown again: make a new one, or **rotate** the link
(`POST {L}/shares/links/{link_id}/rotate`), which gives a new key and stops the old address at once. The key sits after
the `#`, so a browser never sends it in a request line and no log holds it. Instead of a key a link may have an address
of your own (`/s/<name>`, 8 to 64 letters, digits and hyphens); that address is not secret, so it must have a password.

You choose, per link: an expiry from 1 to 365 days (30 by default), an optional password, what a visitor learns about each
photo (`keep` everything, `coarse` blur the place, `drop` no place, `strip` only the picture; a choice the library's location
rule does not allow is refused), whether they may download, and for an album link whether they may add photos. A link of
chosen photos takes at most 2,000 photos that you pick when you make it; videos, photos in the trash, hidden, archived or
kept out by a rule, and photos not found are left out and counted in the answer. Changing a link's password, rotating it
or stopping it (`DELETE {L}/shares/links/{link_id}`) ends every open visit at once, and the visitor's next request is
"not available". `GET {L}/shares/links` lists the links, newest first, never a key.

A visitor opens the page, which posts the key once (`POST /curation/s/open`) and gets a cookie for that link. A link with
a password asks for it (`POST /curation/s/{link_id}/password`; a wrong one answers 403 `share_password_wrong`): after ten wrong passwords from one address in 15 minutes
that address is locked out for that link (even with the right password), and a hundred wrong ones in an hour from anyone
lock it for everybody; the lock ends by itself. An unknown address, a link you stopped and a link that was stopped and
also expired all answer the same "not available"; only a link that has simply expired says so.

A visitor downloads photos one by one or all at once (`POST /curation/s/{link_id}/zip`): one zip at a time per link, five a
day, at most 20,000 photos or 100 GB, kept 24 hours. The zip holds numbered pictures (`photo-1.jpg`), no sidecar file and
no file names, with the same details as the link shows, unless the choice is `keep`. A photo you hide, archive, trash or
erase afterwards withdraws every zip that holds it. An hourly tick deletes expired visit records and old zip files; an
erasure deletes the library's share zips at once.

## Share an album

The owner of a library shares one of its albums with people and groups from the album's share dialog
(`GET {L}/shares/choices` serves every choice with its words and the library's verdict on it). Each person or group
(`POST {L}/albums/{album_id}/share/grants`) gets a role: a **viewer** sees the album and its photos, comments and downloads
when the share allows it; a **contributor** also adds photos and takes out the photos they added; an **editor** also takes out
any photo, changes the order and edits the title, description and cover. The share has three settings for everyone
(`PUT {L}/albums/{album_id}/share`): what a photo tells (everything, the place blurred, no place, only the picture; a choice the
library's location policy does not allow is listed with the reason and refused with `share_details_refused`), whether
photos can be downloaded, and whether comments are on. `GET {L}/albums/{album_id}/share` also says what the share leaves out and
why (hidden, archived or in the trash; kept out by a rule; not processed yet; videos), counted within a time budget. A role
change (`PATCH .../grants/{grant_id}`) and the end of a grant (`DELETE .../grants/{grant_id}`) hold at the person's next
request, and `DELETE {L}/albums/{album_id}/share` stops the share and everything under it. A person who already has a grant
gets the new role, not a second grant or a second email; each new person gets one `album_shared` email.

A person you share with finds the album under "Shared with me" (`GET /curation/shared`) and opens it from there
(`GET /curation/shared/albums/{share_id}` and its `/photos`). What each person may do is served as flags on the album, and a
weaker role is refused with `403 share_role_missing`. An editor's edit and reorder are the library's own operations, written
under the editor's name, so the owner sees them in the operations log and can undo them. Taking photos out
(`DELETE .../photos`) removes them from the album and never trashes them; a contributor can name only photos they added, and
more than 200 at a time is refused. Anyone can leave (`DELETE .../membership`): a direct share ends, and a share held through a
group ends for that person while they stay in the group.
