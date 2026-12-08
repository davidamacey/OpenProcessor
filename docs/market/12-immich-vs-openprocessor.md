# 12 - Immich and OpenProcessor on the same public photos

**Summary.** File 11 compared photo apps from their documentation. This file compares two of them by
running them: Immich v3.4.2 (the current release) and the OpenProcessor photo library (install
`v0.7.0-w34f`, images built from commit `9a5b1d103`) on the same 188 public photos, with the same questions
asked of each. It is a comparison of features and results. It is not a speed benchmark, not a soak and
not a measurement campaign, and one person (the agent that ran it) judged every search hit by looking.
Run 2026-12-07.

Short version:

1. **Search by meaning is a tie on this set.** Over 15 typed queries the top 10 held 77 right photos for
   OpenProcessor and 73 for Immich. OpenProcessor stops listing when nothing else fits (138 slots filled
   of 150); Immich always fills 10 and the tail is often off topic.
2. **OpenProcessor has search Immich does not have:** by detected object class, by color, by browsing
   themes ("Things"), and text-in-photo search that found the right photo for 30 of 48 words against 24
   for Immich.
3. **Faces: Immich grouped better here.** Immich found 5 of the 6 people in 5 clean groups. OpenProcessor
   found 4 of 6 and split one person into two groups that share photos. OpenProcessor detected more faces
   overall (246 against 174).
4. **Near copies: both missed all five at their default cut.** Each finds them when the cut is loosened
   (Immich: 5 of 5 plus 1 wrong pair at 0.08; OpenProcessor: 5 of 5 plus 5 wrong pairs at 0.88).
5. **Places, the map and the place names are the same** on the 10 geotagged photos. Both name Times
   Square "Weehawken, New Jersey" (nearest city in GeoNames).
6. **Memories differ in kind.** Immich makes "on this day" cards by year (and birthdays). OpenProcessor
   made 4 event, month and "worth another look" memories from the set without being asked.
7. **Sharing links, albums and a second account work in both.** OpenProcessor needed its public
   HTTPS address set first; it has place-blurring choices per link that Immich does not.
8. **Immich is much lighter to install and run:** 4 containers, about 3.9 GiB of RAM at rest; OpenProcessor
   is 32 containers and about 39 GiB for the whole install, with more than 50 GB of images.
9. **Immich is ahead on maturity:** apps in the App Store, Google Play and F-Droid, a one-screen duplicate
   keeper, star ratings, a database-dump schedule with a restore screen, and years of use. OpenProcessor's
   phone apps are test builds.
10. **OpenProcessor is ahead on the label, train and promote loop** (not part of this run) and on
    several library features (events, stacks with a chosen top photo, exclusions, calendars, prints).

## Method

| Item | Immich | OpenProcessor |
|---|---|---|
| Version | v3.4.2 (`releases/latest` on 2026-12-07), server and machine learning images `v3.4.2` | `v0.7.0-w34f`, images `op-local/*:w34f-9a5b1d103` |
| Install | Official compose file and `example.env` from the release, per the [Docker Compose install page](https://docs.immich.app/install/docker-compose); project name `immich-cmp`, port `127.0.0.1:2293` | An existing install (project `op-combined`), reached only through its HTTP API and web app |
| Search model | Default CLIP `ViT-B-32__openai` | PE-Core L/14-336 (the install's serving encoder) |
| Machine learning hardware | CUDA image on GPU 0 only, set with `hwaccel.ml.yml` as the [hardware acceleration page](https://docs.immich.app/features/ml-hardware-acceleration) says (`cuda`, `-cuda` tag, `device_ids: ['0']`) | GPU 2, as the install is set up; GPU 1 was not used by either |
| Account | Throwaway admin | A new non-owner member created through the admin API (owner password and API key read from files by path); the member sees only its own library |
| Library | 188 files uploaded with the API | The same 188 files, folder source in a new library project `immich-cmp` |

The photo set (`img/12-immich-vs-openprocessor/photo-set.csv` lists every file, its truth, source and licence):

| Part | Files | Source |
|---|---|---|
| Scenes, animals, vehicles, food, street, people groups | 133 | COCO val2017, chosen by the dominant object (dog 10, car 10, pizza 8, cat 6, airplane 5, train 5 and so on). Capture time written into the file from the COCO `date_captured` field, so both apps read the same time |
| Text in photos | 10 | COCO-Text photos with at least 3 legible words each |
| Faces | 30 | 6 people, 5 photos each, from the Wikimedia Commons face set already on disk (shown here as persons A to F, no names) |
| GPS | 10 | Wikimedia Commons photos with GPS and capture time in EXIF (Berlin, Paris, Amsterdam, Prague, Zurich, Vienna, New York area) |
| Near copies | 5 | 5 of the COCO photos each saved again: 3 resized to 50 to 70 percent, 2 as JPEG quality 30 (one copy each, so 5 pairs) |

Files are named `img_000.jpg` to `img_187.jpg` so a file name gives no hint. Each hit was judged by
looking at it. For a typed query such as "red car" a hit counts only if it shows the main subject
(a red car); for compound queries both parts were looked at and the result is noted. The 15 side-by-side
sheets (OpenProcessor on top, Immich below, the first 10 hits each) are linked from the table below.

Limits, plainly: one judge; a small set; one run each; different models; no speed was measured; the set
has no video, no RAW and no private photos; the second-account sharing with partners and the phone apps
were not exercised. Immich was used at its defaults except where the text says the setting was changed
(duplicate cut only; put back to 0.01 afterwards).

## Results at a glance

| Feature | Immich v3.4.2 | OpenProcessor | Who is ahead on this set |
|---|---|---|---|
| Install | 5 commands, 33 s to healthy containers (images mostly on disk), one browser step | A heavier install (see below); an existing install was used | Immich |
| Search by meaning, 15 queries | 73 right in 150 slots | 77 right in 138 slots | Tie (OpenProcessor slightly cleaner) |
| Object or tag search | Smart search only; no class or color filter | Class filter (agrees with COCO labels: pizza 10 of 10, stop sign 4 of 4, dog 16 of 18), color filter, Things themes | OpenProcessor |
| Faces detected | 174 faces in 46 photos | 246 faces in 60 photos | Different; not judged face by face |
| Face groups | 5 groups, 5 of 6 people, pure, no split | 5 groups, 4 of 6 people, pure, one person in 2 groups | Immich |
| Near copies at default | 0 of 5 | 0 of 5 | Tie |
| Near copies, loosened | 5 of 5, 1 wrong pair (0.08) | 5 of 5, 5 wrong pairs (0.88) | Immich (fewer wrong pairs) |
| Text in photos | 24 of 48 words found the right photo | 30 of 48 | OpenProcessor |
| Places and names | Same 10 names | Same 10 names, plus a landmark level | Tie |
| Map | WebGL map, tiles from `tiles.immich.cloud` | MapLibre map, tiles from `tile.openstreetmap.org` | Tie |
| Memories | 2 "on this day" cards (after 8 photos were re-dated); none from the raw set | 4 event, month and rediscover memories from the raw set; an on-this-day filter | Different kinds |
| Albums and link sharing | Works | Works (needs a public HTTPS address) | Tie |
| Phone apps | In 4 stores or channels | Test builds | Immich |
| Backup and restore | Daily database dumps, restore screen | Backup page and command line; the page refuses a member | Immich (simpler); both leave originals to you |
| Footprint | 4 containers, about 3.9 GiB RAM, 1.4 GB model cache | 32 containers, about 39 GiB RAM for the install, more than 50 GB of images | Immich |

## Install and first run

Immich, as done: make a folder; download `docker-compose.yml`, `example.env` (saved as `.env`) and
`hwaccel.ml.yml` from the latest release; set `UPLOAD_LOCATION`, `DB_DATA_LOCATION`, `IMMICH_VERSION` and a
random `DB_PASSWORD`; switch the machine learning service to the CUDA image with the `extends` block; run
`docker compose -p immich-cmp up -d`. All four containers (server, machine learning, Postgres with
VectorChord, Valkey) were healthy 33 seconds later. The first sign-up creates the admin account; an
onboarding wizard follows (skipped with the API). The first smart search or face job downloads models
(about 1.4 GB into the cache), so the first minutes need internet. Two changes were made to the official
files so a second stack could not collide: container names and the published port (`127.0.0.1:2293`).
Resting memory after the run: server 2.27 GiB, machine learning 1.0 GiB, Postgres 0.63 GiB, Valkey
7 MiB. Photos 188, uploaded in 5 seconds through the API. Machine learning on GPU 0 held about 0.6 GB.

OpenProcessor, as found: the install already existed (the one-line installer, then
`./openprocessor` commands; the last upgrade log in `INSTANCE.md` records an installer run of 27 minutes
44 seconds when engines were rebuilt). It runs 32 containers; the whole install used about 39 GiB of
memory when measured (it also holds the owner's libraries, and the models are loaded in memory). The images
are 2 to 13 GB each (export 13.2 GB, trainer 8.4 GB, segmenter 8.4 GB, render 8.3 GB, ML 8.2 GB). A new
library took one call and was active when polled a few seconds later; the 188 photos were ingested in about 25
seconds, and the library's later stages (faces, people, places, meanings, near copies) were finished
about a minute after the run began. These times are noted for scale only.

## Search by meaning (15 queries, first 10 hits)

Right hits in the first 10, judged by looking. "OP list" is how many hits OpenProcessor listed
(it cuts the list when nothing else fits; the total it would return is in brackets).

| # | Query | OP right | OP list | Immich right | Notes | Sheet |
|---|---|---|---|---|---|---|
| 1 | dog on a beach | 3 | 10 (18) | 3 | The same three dogs on sand at ranks 1 to 3 in both; 9 and 8 of 10 are dogs. No photo in the set is a dog on a beach other than those | [1](img/12-immich-vs-openprocessor/smart-search-01.webp) |
| 2 | red car | 2 | 10 (25) | 1 | Two red cars in the set. OP ranks both at 1 and 2; Immich ranks one at 3 and shows red trains, a red bus and a red parking meter | [2](img/12-immich-vs-openprocessor/smart-search-02.webp) |
| 3 | pizza | 10 | 10 (22) | 10 | All pizza in both | [3](img/12-immich-vs-openprocessor/smart-search-03.webp) |
| 4 | airplane flying in the sky | 9 | 10 (11) | 7 | OP lists a kite as its one miss; Immich lists two kites and a skier and misses two aircraft photos | [4](img/12-immich-vs-openprocessor/smart-search-04.webp) |
| 5 | a cat on a bed | 8 | 10 (15) | 7 | Cats, not only cats on beds: 2 show a cat on bedding in both. Immich adds two empty beds | [5](img/12-immich-vs-openprocessor/smart-search-05.webp) |
| 6 | a dog | 9 | 10 (25) | 9 | A toy (OP) and a dark photo (Immich) are the misses | [6](img/12-immich-vs-openprocessor/smart-search-06.webp) |
| 7 | a surfer riding a wave | 6 | 6 (6) | 6 | The same 6 surf photos; OP stops there, Immich adds a skier, a dog, a train and a cake | [7](img/12-immich-vs-openprocessor/smart-search-07.webp) |
| 8 | elephant | 3 | 10 (15) | 3 | Three elephants in the set. OP ranks them 1, 2, 3; Immich 1, 2, 5. Both list a playground sculpture | [8](img/12-immich-vs-openprocessor/smart-search-08.webp) |
| 9 | a train at a station | 6 | 10 (18) | 6 | Immich also lists a tram at a station (not counted) | [9](img/12-immich-vs-openprocessor/smart-search-09.webp) |
| 10 | birthday cake | 4 | 10 (15) | 4 | The 4 cake photos in both; a child in a birthday hat is listed by both | [10](img/12-immich-vs-openprocessor/smart-search-10.webp) |
| 11 | stop sign on a street | 4 | 10 (20) | 4 | OP ranks the 4 signs 1 to 4; Immich 1, 2, 4 and 9 | [11](img/12-immich-vs-openprocessor/smart-search-11.webp) |
| 12 | tennis player | 3 | 4 (4) | 3 | Two player photos and one racket close-up in both; Immich then lists dogs and two singers | [12](img/12-immich-vs-openprocessor/smart-search-12.webp) |
| 13 | traffic lights in a city | 3 | 10 (17) | 3 | The 3 traffic light photos at ranks 1 to 3 in both | [13](img/12-immich-vs-openprocessor/smart-search-13.webp) |
| 14 | a plate of broccoli | 4 | 10 (10) | 3 | OP finds all 4 broccoli photos; Immich misses the mixed vegetable photo and lists a face photo | [14](img/12-immich-vs-openprocessor/smart-search-14.webp) |
| 15 | kitchen with an oven | 3 | 8 (8) | 4 | Immich also finds a room of old appliances that OP misses | [15](img/12-immich-vs-openprocessor/smart-search-15.webp) |
| | **Total** | **77** | **138 of 150** | **73** | OP 56 percent of listed hits right, Immich 49 percent of 150 | |

Both apps answer a sentence with a mix of the meaning and nothing else; OpenProcessor also turns words
into a chip ("car" in "red car") that you can drop, and offers a color filter beside it.

![OpenProcessor search for "red car"](img/12-immich-vs-openprocessor/op-search-red-car.webp)
![Immich search for "red car"](img/12-immich-vs-openprocessor/im-search-red-car.webp)

## Object or tag search

Immich has no detected-object or color search: its search fields are text by meaning, text in the photo,
people, place, camera, date, type, rating, tags and albums (the v3.4.2 OpenAPI file). Tags are things a
person adds.

OpenProcessor filters by detected object class. Against the COCO labels of the same photos: the class filter found these shares of the photos COCO labeled: pizza 10 of 10,
stop sign 4 of 4, airplane 8 of 8, train 6 of 7, dog 16 of 18, cat 9 of 12, car 14 of 19 (it also lists photos
COCO did not label: 10 more for car, 2 for airplane, 1 for dog). Color filter "red" found 9 photos. The "Things"
page groups photos by theme (Food 14, Pets 14, City 7, Snow 1) and a Vehicles page exists.

![OpenProcessor Things](img/12-immich-vs-openprocessor/op-things.webp)
![Immich Explore](img/12-immich-vs-openprocessor/im-explore.webp)

## Faces

The face set is 6 people with 5 photos each; the 133 other photos hold many small faces in crowds.

| | Immich | OpenProcessor |
|---|---|---|
| Face photos with at least one face found | 26 of 30 (same 4 missed in both) | 26 of 30 |
| Faces found in all 188 photos | 174 in 46 photos | 246 in 60 photos |
| Groups | 5, each one person | 5, each one person |
| People found | 5 of 6 (groups of 4, 4, 3, 3, 2) | 4 of 6 |
| One person in two groups | No | Yes: one person in a group of 5 and a group of 4 that share 4 photos |
| Left out | One person | Two people (one of them was grouped by Immich from 2 photos) |

OpenProcessor shows "3 faces to review" and "226 faces not in a group yet" with a review queue; the
Immich People page showed the 5 people and no pending counts. Whether the extra faces OpenProcessor found in crowd photos are real was not
checked. Immich's default needs 3 faces to make a person (`minFaces: 3`).

![OpenProcessor People](img/12-immich-vs-openprocessor/op-people.webp)
![Immich People](img/12-immich-vs-openprocessor/im-people.webp)

## Duplicates and near copies

Five planted pairs (a photo and a smaller or recompressed copy).

| Cut | Immich (`maxDistance`) | OpenProcessor (`dedup_cosine`) |
|---|---|---|
| Default | 0.01: 0 groups | 0.98: 0 groups |
| Loosened | 0.03: 0; 0.06: 4 pairs; 0.08 and 0.10: 5 pairs and 1 wrong pair (two similar elephant photos) | 0.88: 5 pairs and 5 wrong pairs (two stop signs, two elephants, two night street scenes, two other look-alike pairs) |

The planted copies score between 0.88 and 0.92 in OpenProcessor's own similarity, below its default 0.98,
which was chosen on JPEG quality 60 re-saves (`docs/CURATION.md`); a half-size copy or a quality 30 copy is
a harder case. Immich's settings page limits the cut to 0.10. In Immich a duplicate group opens as two
photos side by side with file size and resolution and a suggested keeper, with "Deduplicate all". In
OpenProcessor the Duplicates page is a grid of groups that you open to choose the keeper (that group
screen was not compared).

![Immich duplicates after loosening the cut](img/12-immich-vs-openprocessor/im-duplicates-tuned.webp)
![OpenProcessor duplicates after loosening the cut](img/12-immich-vs-openprocessor/op-duplicates.webp)

## Text in photos

48 words were taken from the COCO-Text labels of the 10 text photos (up to 6 per photo) and searched in each
app; a query counts when the right photo is among the results.

| | Immich (`ocr` search) | OpenProcessor (`text` search) |
|---|---|---|
| Words that found the right photo | 24 of 48 | 30 of 48 |
| Photos with at least one word found | 9 of 10 | 10 of 10 |

Many labeled words are tiny in the photo, so the ceiling is below 48. Each app found words the other
missed ("british airways" only in Immich, "journal" and "blanc" only in OpenProcessor). OpenProcessor
matches parts of words ("choco" found a photo of chocolate).

## Places and map

Ten photos with GPS in EXIF. Both apps resolved the same name for all 10 (Berlin twice, Paris, Amsterdam
twice, Prague twice, Zurich, Vienna and Weehawken, New Jersey for a point in Times Square: the nearest
GeoNames city). Both show the 10 photos as markers on a map whose tiles come from a host outside the
install (Immich: `tiles.immich.cloud`, `static.immich.cloud`; OpenProcessor: `tile.openstreetmap.org`). The
Immich map needs WebGL2: it stayed empty in headless Chromium and Firefox and rendered in WebKit.
OpenProcessor adds a country level, a landmarks level and GPS tracks.

![OpenProcessor map](img/12-immich-vs-openprocessor/op-map.webp)
![Immich map](img/12-immich-vs-openprocessor/im-map.webp)

## Memories

From the raw set (no photo on today's date) Immich made none and OpenProcessor made four: two events
(Nov 14 to 18 and Nov 19 to 23, 2013), "All of November 2013" and "Worth another look". Eight photos were
then re-dated to 8 December 2023 and 2025 in both apps (the same capture-time edit); Immich then
made two on-this-day memories, one per year, and OpenProcessor's on-this-day filter listed 6 of the 8
(the other two are hidden by collapsed stacks; not checked further). Immich's memory job keeps a state
and does not go back to dates it already passed; showing the cards needed a manual job and a reset of
that state in this throwaway database.

![OpenProcessor memories](img/12-immich-vs-openprocessor/op-memories.webp)
![Immich memories](img/12-immich-vs-openprocessor/im-memories.webp)

## Albums, sharing and accounts

Both: an album "Dogs" of 8 photos, a public link made and opened without signing in.

| | Immich | OpenProcessor |
|---|---|---|
| Link | `/share/<key>`; download on and metadata off here; the API also has password, expiry and uploads (not used) | Address with a secret in the fragment; password optional; expiry 1 to 365 days (default 30); a choice of what to reveal: everything, blur the place, no place, strip; guest uploads optional |
| Needs set up first | Nothing | A public HTTPS address (`share_public_url_missing`, `share_needs_https`); present on this install |
| Shared albums with other accounts | Yes (documented; not run here) | Roles viewer, contributor and editor (route and screen exist; not run with a second account) |
| Partner sharing | Yes | Screen and route exist; not run |
| Second account | Not run | Admin created a member through the API (a password step-up was needed), made a setup link, set a password, granted one source folder; the member signed in and saw only its own library |

![OpenProcessor links and partners](img/12-immich-vs-openprocessor/op-links-and-partners.webp)
![Immich shared album page](img/12-immich-vs-openprocessor/im-share-page.webp)
![OpenProcessor shared album page](img/12-immich-vs-openprocessor/op-share-page.webp)

One install note for OpenProcessor: sign-in at `https://127.0.0.1:5185` was refused with "The request came
from a page this server does not know" because the install knows only its LAN address
(a private LAN address with the same port); plain `http://127.0.0.1:5185` answers 301 to HTTPS. Immich answered on the loopback
address.

## Timeline

Immich: a day-by-day grid with a year scrubber. Photos without a capture time (36 here) take the file's
modified time, which was today, so they fill the top of the timeline under "Tue, Dec 8". OpenProcessor:
Years, Months and Days zoom, a scrubber, a Today panel with memory cards and "Featured photos from earlier
years", and the 36 photos without a time kept apart ("undated"). Folders view exists in both.

![OpenProcessor timeline](img/12-immich-vs-openprocessor/op-timeline.webp)
![Immich timeline](img/12-immich-vs-openprocessor/im-timeline.webp)

Both web apps work at 430 px width ([OpenProcessor](img/12-immich-vs-openprocessor/op-narrow-430px.webp),
[Immich](img/12-immich-vs-openprocessor/im-narrow-430px.webp)). That is a web page, not a phone app.

## Mobile apps

Immich: apps in the Apple App Store, Google Play, GitHub Releases and F-Droid channels, with background
backup, selective upload, "free up space" and album sync (see the
[mobile app page](https://docs.immich.app/features/mobile-app)). OpenProcessor: iPhone and Android apps
exist for backup and browsing (`docs/PHONE.md`) but are test builds; the TestFlight and Play internal
tracks wait for the owner's upload. Not run here.

## Backup and restore

Immich ([backup and restore page](https://docs.immich.app/administration/backup-and-restore)): database
dumps by default at 2:00 each day, the last 14 kept in `UPLOAD_LOCATION/backups`; restore from
Administration, Maintenance (a restore point is made first), or from the welcome screen on a fresh install,
or with `psql`. The dumps hold no photos: you back up the folders yourself, and the page recommends 3-2-1.

OpenProcessor (`INSTALLATION.md`, `./openprocessor backup`): a backup now, restore points before every
upgrade, `backup restore latest` (offline fresh restore too); the backup holds the library data and not your
original photo folders. The web Backup page is for administrators; the member in this run got a red panel
"The backup page did not load. Only an administrator can do that." rather than a hidden link.

![OpenProcessor backup page as a member](img/12-immich-vs-openprocessor/op-backup-member.webp)

## Admin and multi-user

Immich admin pages: Users, External Libraries, Job Queues (per queue: all, missing, create job,
concurrency), Settings (machine learning, duplicate cut, OCR, face and map settings), Maintenance, Server
Stats; OAuth and API keys. OpenProcessor: per-user roles (admin, member), quotas, setup links, source-folder
grants per person, scoped API keys, step-up password for sensitive actions, passkeys and single sign-on
(shown on the sign-in page; single sign-on is not set up on this install), plus jobs, health and
statistics pages. The Statistics page is empty ("Not computed yet") until "Compute now" is pressed.

![Immich job queues](img/12-immich-vs-openprocessor/im-admin-queues.webp)
![OpenProcessor statistics](img/12-immich-vs-openprocessor/op-statistics.webp)

## What Immich has and OpenProcessor lacks

- Phone apps that people can install today, in the stores.
- A 4-container install that runs on a small machine, and 5 commands to start.
- Better face grouping on this set (no split person, one more person found).
- A duplicate screen with the two photos side by side, a suggested keeper and "Deduplicate all".
- Star ratings, user tags in search, an admin "create job" per queue, and a first-class external-library mode
  with a storage template.
- Daily database dumps with a restore screen inside the app.
- Selectable and multilingual search models, with a `language` option on the search call.
- On-this-day memories as dated cards, birthday memories.
- Years of field use, a large community and a documentation site.

## What OpenProcessor has and Immich lacks

- Object class filter, color filter, Things themes and a Vehicles page.
- Events and trips found automatically; event, month and "worth another look" memories.
- Near-copy stacks with a chosen top photo and a profile per library.
- Text-in-photo search that matched more words and partial words.
- Link sharing with place-blurring choices and guest uploads.
- Exclusions, calendars, smart albums from rules, prints and books, plate text, GPS tracks.
- Import readers for Google Takeout and for Immich libraries (the Immich import passed its gate row 9.3
  against an Immich v3.4.2 stack; not re-run here).
- The detect, cluster, label, train and promote loop of the project (the workspace), which no photo app has.
  This run did not test it.

## Gaps for the OpenProcessor roadmap

These came from this run and are listed for the roadmap; none is scheduled.

1. **Near-copy default misses ordinary re-saves.** A half-size copy and a quality 30 JPEG sit at 0.88 to 0.92
   against a default of 0.98; at 0.88 five look-alike pairs join them. Consider a second, looser "likely
   copies" tier that is shown separately, or a score on each group so a person sees why it matched.
2. **Face grouping.** One person was put in two groups that share photos, and a second person was not
   grouped. Merge groups that share photos automatically, and suggest merges by face similarity. Check the extra faces found in crowds for false faces.
3. **A side-by-side duplicate keeper** with file size, resolution and a suggested keeper on one screen, and
   a "keep the best of all groups" action.
4. **A small install.** Offer a CPU or small-GPU tier with fewer containers and a smaller encoder, so a
   photo library can run beside other services. Today the install is 32 containers, more than 50 GB of
   images and about 39 GiB of memory.
5. **Phone apps in the stores** (rows M1 and M2 in file 11).
6. **Statistics and health pages that show something on first view.** The page is empty until a person
   presses "Compute now", and the health report shows no run.
7. **Backup page for members.** Hide the entry or say "ask your administrator" in plain words instead of an
   error panel that says the page did not load.
8. **Sign-in on any local address.** A person who opens the install by its loopback address gets "the request
   came from a page this server does not know". The message is right, but the install guide should say which
   addresses work and the setup should offer to add the one in use.
9. **OpenAPI `info.version` reads `0.6.0`** while the service reports `v0.7.0-w34f`.
10. **On-this-day as dated cards** per past year (a person who expects Immich's cards finds only a filter and
    the Today panel).
11. **Search languages and model choice.** Immich lets an owner pick a multilingual CLIP model and passes a
    language per query (file 11, row C10).
12. **Offline map tiles.** Both apps load map tiles from an outside host; a self-hosted tile option would
    keep a photo library fully local.
13. **Place name for dense cities.** Times Square is named "Weehawken, New Jersey" by both apps (nearest
    GeoNames city). The landmark level exists but gave no landmark for that photo.
14. **Compare more of the cases this run left out:** partner sharing with two accounts, a shared album with
    an editor, a video, a RAW file, a larger library, and a speed comparison on the same hardware (row P6
    asks for it; this file does not provide one).

## Corrections to file 11

Cells in file 11 that this run showed to be wrong or out of date were changed on 2026-12-07 and carry
"(checked in file 12)". The rest of the OpenProcessor column was written on 2026-11-26 and many "Missing"
and "Planned" cells there are now built; this run did not recheck them. Rows changed: B2, B12, C8, E4, F1,
G1, H7, I2, I3, I6, L1, L2, L3, L5, L6, L7, L10, L11, M1, M2, O8, P6, R1, R4; the Immich cell of H7.

## Where the files are

Screenshots and the photo list: `docs/market/img/12-immich-vs-openprocessor/` (screenshots were taken as a
member of a new library; no owner library is visible in any of them). The photos are public: COCO val2017
(Flickr photos under the licences listed per file in the CSV, several of them non-commercial), COCO-Text,
and Wikimedia Commons (public domain and Creative Commons). The scripts that built the set and ran the
queries were scratch and are not kept; the method above and the CSV are enough to repeat the run.

Sources read: [Immich Docker Compose install](https://docs.immich.app/install/docker-compose),
[Immich hardware-accelerated machine learning](https://docs.immich.app/features/ml-hardware-acceleration),
[Immich backup and restore](https://docs.immich.app/administration/backup-and-restore),
[Immich mobile app](https://docs.immich.app/features/mobile-app), the Immich v3.4.2 OpenAPI file, and in
this repository `docs/CURATION.md`, `docs/PHONE.md`, `INSTALLATION.md` and
`docs/research/import_takeout_immich.md`.
