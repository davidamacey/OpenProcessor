# 11 - Photo library apps: feature comparison

**Summary.** Files 01 to 10 compare OpenProcessor with annotation and curation tools. This file
compares the other half of the product, the photo library in the Cropwright gallery, with the
photo apps people use today: Apple Photos, Google Photos, Immich, Ente, PhotoPrism, LibrePhotos
and several others. Read 2026-11-26. It lists every feature we looked for, who has it, and what
OpenProcessor has, plans or lacks.

**Update 2026-12-07.** [File 12](12-immich-vs-openprocessor.md) ran Immich and OpenProcessor on the same 188 public photos. The cells it checked were corrected and carry "(checked in file 12)" or "file 12": rows B2, B12, C8, E4, F1, G1, H7, I2, I3, I6, L1, L2, L3, L5, L6, L7, L10, L11, M1, M2, O8, P6, R1 and R4. The counts and the rest of the OpenProcessor column below were written on 2026-11-26 and were not rechecked; many "Missing" and "Planned" cells there are now built.

## How to use this list

This is the one feature list for the OpenProcessor photo library. Every feature we know of is one row with a stable id: the ones we built, the ones in the current chapters, the ones other apps have that we lack, and the ones the research proposed. The last column, "When", says which chapter delivers the feature, or "Done", "Parked" or "Not planned". To add a feature, add a row at the end of its area with the next free id and a When value; never renumber or reuse an id. The design notes for each row (the how, the size, the test idea) are kept in the project's internal plan notes, keyed by the row id.

## Conclusion

1. **No open-source app is an Apple Photos clone.** Immich is the closest to Google Photos and
   the one most people mean. Against Apple Photos it lacks curated memories (it has two kinds,
   on this day and birthday), trips, themed and prompt-built memory movies, "show less" controls
   and scene meanings. Ente is nearest to Apple's memories idea and the only one with end-to-end
   encryption. See the rows in G and D below.
2. **Where the others are ahead of OpenProcessor, plainly:** native phone apps with background
   backup, sharing (albums, links, partners, family), user accounts and single sign-on, editing,
   print and photo-book ordering, end-to-end encryption (Ente), and years of production use.
   Today OpenProcessor has no login and is web only. These are the "Missing" rows.
3. **Where OpenProcessor is ahead or alone (planned unless marked built):** excluding a person,
   class, text, date, place or album from every list and every created output, inherited by new
   photos (rows D7, D8); a video played beside its GPS route (E5, E6; built); plate text search
   (J3); near-copy stacks with a best pick and a reason (I3); and the whole label, train and
   promote loop (Q1 to Q4; built), which no photo app has.
4. **Calendar-driven albums and memories: no app found does it** (F4, F5). Apple and Google
   build trips and holidays from time, place and a regional holiday list, not from the person's
   own calendar entries. The plan reads the person's calendar (Google, ICS, CalDAV) locally.
   "Not found" is a statement about the pages read, not proof of absence.
5. **Natural-language search exists, but not as one typed sentence.** A typed word is matched
   against photos by meaning (text to image through the core encoders) and by stored words, and
   the result is narrowed by place, person and date filters. A sentence such as "pizza in Italy
   2019" is not yet split into meaning plus filters. See "Questions the comparison raises".

## Counts

160 features in 18 areas. OpenProcessor column: **50 Have** (36 of them built for chapter 4 and
not yet through its gate), **50 Planned** (26 in chapters 5 and 6, and 24 "Planned later": on the
list and ordered after the current chapters, no chapter plan yet), **18 Part** (some of the row is
built or planned) and **42 Missing**. Of the 42, 26 are the plumbing the
other apps share (editing, sharing and accounts, phone apps, encryption, print, a lock, multilingual
search) and 15 are features where a self-hosted curation product could do better (a calendar album,
a clean-up hub, a memory that follows late photos, conversational search, a folder view and others)
and one is model hardware beyond NVIDIA, which is not planned. Twenty-seven rows for features the
latest Immich release (v3.4.2) has and the first 133 rows lacked were added on 2026-11-26.

### Unified list: totals and features per chapter

This is the unified list: **203 features** in 19 areas (A to S), counted after the 2026-11-26 additions below. The paragraph above counts the first 160 rows and is kept as it was written. Every row has a target in the last column, "When". By OpenProcessor status: **14 Have**, **36 Have ch4***, **25 Planned ch5**, **1 Planned ch6**, **59 Planned later**, **25 Part**, **43 Missing**.

| When | Features | What it holds |
|---|---|---|
| Done | 14 | Built and through its chapter gate (chapters 1 to 3) |
| Done, chapter 4 gate pending | 36 | Built for the gallery; the chapter 4 gate had not finished |
| 5 Advanced gallery | 28 | Exclusions, near-copy stacks, trips and events, memories and slideshow video, calendar sources, plate text, browse by things |
| 6 Deployable package | 4 | The installer package, bucket storage, the benchmark table, scale targets |
| 7 Label and train | 0 | The label-and-train acceptance walk (no new feature rows; the label, train and promote rows Q1 to Q4 are Done) |
| 8 Memories and calendar | 13 | Memories beyond Apple's, calendar-driven albums and memories, notes, year in review |
| 9 Library completeness | 34 | Small, high daily value: folder view, clean-up hub, copy text, import, formats, face tools, health and jobs pages |
| 10 Understanding add-ons | 6 | Ask in one sentence, conversational questions, look-up, named pets, multilingual search (research first) |
| 11 Backup | 6 | Whole-library backup, verified restore, maintenance mode |
| 12 Prints | 4 | Print-ready outputs, photo books, print provider orders |
| 13 Accounts (later) | 12 | Local accounts, passkeys, single sign-on, roles, locked folder |
| 14 Video | 6 | Video processing and video memories |
| 15 Sharing (later) | 13 | Shared albums, links, partners, family, remote access |
| 16 Phone app: backup (later) | 8 | iPhone app with background backup |
| 17 Phone app: on-device (later) | 4 | iPhone app on-device features |
| Every chapter gate | 1 | A check at every chapter gate |
| Parked | 12 | Editing, Android, desktop app, TV cast, end-to-end encryption: only on the owner's word |
| Not planned | 2 | Not planned |
| **All** | **203** | |

A row with two targets (for example "5 Advanced gallery (facts card: 8)") is counted once, in its first chapter. Chapters 8 and later are an ordered target list, not yet detailed plans: each gets its own plan and a review before any code. The order follows the owner's ruling: every photo feature first, memories first of all, accounts and sharing late, video just before sharing, the phone app last.

Rows added on 2026-11-26 for the unified list (43 rows; ids are new, no id was changed): A10, A11, B17, B18, B19, C11, D16, F10, F8, F9, G17, G18, G19, G20, I9, K7, L15, L16, L17, L18, L19, M12, M13, M14, M15, M16, M17, M18, M19, M20, N7, N8, O10, O11, O9, P5, P6, R7, S1, S2, S3, S4, S5.

## How to read the tables

| Mark | Meaning for the other apps |
|---|---|
| **Y** | Documented on an official page that was read (docs, help, release notes, repository) |
| **P** | Partly, paid tier only, one platform only, or limited (a few words say how) |
| **N** | Not found in the official pages and release notes read. Not proof of absence |
| **?** | Not verified in this survey. Often a page that could not be fetched. Not a claim of absence |

| OpenProcessor cell | Meaning |
|---|---|
| **Have** | Works in the product and passed its chapter gate (chapters 1 to 3: engine, storage, research) |
| **Have ch4\*** | Built and merged on the integration branch for chapter 4 (the gallery); the chapter 4 gate (live tests on real data, UX audit) had not finished on the date read. Treat as "built, not yet proven" |
| **Planned later** | On the list and ordered after the current chapters; not in a chapter plan yet. Phone, account and sharing items wait for those chapters |
| **Planned chN** | In the plan of chapter N, not built. Chapter 5 is advanced gallery features (exclusions, stacks, memories, calendar, plate text); chapter 6 is the deployable package; chapter 7 is the label-and-train acceptance |
| **Part** | Part of the row is built or planned; the cell says which part |
| **Missing** | Neither built nor in the plan. Each one is listed in the gap section |

Column "Others" abbreviations: Sy Synology Photos, QN QNAP QuMagie, Lr Lightroom (cloud, or
Classic where named), My Mylio Photos, Am Amazon Photos, NC Nextcloud Memories, dK digiKam,
Pw Piwigo, OD OneDrive Photos. Only the cells worth knowing are listed.

### Chapters and the When column

The chapters 1 to 4 are built (chapter 4 awaits its gate). Chapters 5 to 7 are in the current plan. Chapters 8 and later are the ordered list the next plans are made from.

| Chapter | Name | State |
|---|---|---|
| 1 to 3 | Image engine, storage, research | Done |
| 4 | Gallery | Built, gate pending |
| 5 | Advanced gallery | In the plan |
| 6 | Deployable package | In the plan |
| 7 | Label and train | In the plan (acceptance walk) |
| 8 | Memories and calendar | Target, no plan yet |
| 9 | Library completeness | Target, no plan yet |
| 10 | Understanding add-ons | Target, research first |
| 11 | Backup | Target, no plan yet |
| 12 | Prints | Target, no plan yet |
| 13 | Accounts (later) | Target, needs the product finished first |
| 14 | Video | Target, just before sharing |
| 15 | Sharing (later) | Target, needs accounts |
| 16 | Phone app: backup (later) | Target, needs accounts |
| 17 | Phone app: on-device (later) | Target, after backup works |
| Parked | Editing, Android, desktop app, TV cast, end-to-end encryption | Only on the owner's word |

## Apps covered and the release read

| App | Release or date | Licence | Main official sources |
|---|---|---|---|
| Apple Photos | Mac user guide (its table of contents now says macOS 27); iOS 26 era | Closed, device and iCloud | support.apple.com Photos guide |
| Google Photos | Help pages and blog, Nov 2026 | Closed, cloud | support.google.com/photos |
| Immich | v3.4.2, 18 Nov 2026 | AGPL-3.0 | docs.immich.app, GitHub |
| Ente Photos | photos v1.3.70, 13 Nov 2026 | AGPL-3.0 | ente.com/help, GitHub |
| PhotoPrism | build 261029, 29 Oct 2026 | AGPL-3.0, some features paid | docs.photoprism.app, GitHub |
| LibrePhotos | 1.6.0, 9 Nov 2026 | MIT | docs.librephotos.com, GitHub |
| Nextcloud Memories | v11.1.4, 13 Nov 2026 | AGPL-3.0 | GitHub, memories.gallery |
| digiKam | manual 9.2.0 | GPL | digikam.org, docs.digikam.org |
| Synology Photos | DSM 7.3 specification | Free with a Synology NAS | synology.com |
| QNAP QuMagie | current product pages | Free with a QNAP NAS | qnap.com |
| Lightroom, Lightroom Classic | Classic 16.0 (Nov 2026) | Closed, subscription | helpx.adobe.com (partly read) |
| Mylio Photos | manual 24.3 | Closed | mylio.com, manual.mylio.com |
| Amazon Photos | help pages (partly read) | Closed, Prime | amazon.com help |
| Piwigo, OneDrive Photos | features page; Microsoft support | GPL, closed | piwigo.org, support.microsoft.com |

Source quality differs. Pages that were fetched and read are listed first in the sources section;
pages known only from a search result snippet are marked there, and a cell that rests on one is
more likely to be wrong. Several vendor pages (Adobe, Amazon, parts of Apple) could not be
fetched, which is why Apple and Lightroom carry many "?" marks.

## Feature catalogue

### A. Ingest and formats

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | RAW files viewed and indexed | ? | Y | Y | P | Y | Y | Sy Y, NC Y, dK Y, Am Y | Have ch4\* (the embedded preview is decoded; no RAW development) | Done (chapter 4 gate pending) |
| A2 | HEIC/HEIF, AVIF, JPEG XL, MPO, TIFF, PSD, JPEG 2000, SVG | ? | Y (no JXL) | Y (also MPO, TIFF, PSD, JPEG 2000, SVG; JPEG XL as a conversion target since v3.4) | Y | Y | Y | Am Y, NC P | Part: HEIC and HEIF built (ch4\*); no AVIF, JPEG XL, MPO, TIFF, PSD, JPEG 2000 or SVG in the accepted list; one shared table of accepted formats is Planned later | 9 Library completeness |
| A3 | Live and motion photos kept as one item | ? | P | Y | Y | Y | Y | Sy Y, QN Y, NC Y | Have ch4\* | Done (chapter 4 gate pending) |
| A4 | Video playback of any codec (remux, transcode) | ? | P | Y | Y | Y | Y | NC Y | Have ch4\* (direct play, remux, GPU transcode to HLS, per video page) | Done (chapter 4 gate pending) |
| A5 | Index existing folders in place, originals never moved or changed | P | N | Y | N | Y | Y | My Y, QN Y, dK Y, NC Y | Have | Done |
| A6 | Network or NAS folders, watched or scheduled scans | ? | P | P | P | P | Y | QN Y, My Y | Have (poll, cron and S3 event sources) | Done |
| A7 | RAW + JPEG and sidecar files grouped as one photo | ? | ? | ? | ? | Y | Y | dK Y | Have ch4\* | Done (chapter 4 gate pending) |
| A8 | Moved, renamed or deleted files recognised | ? | ? | P | ? | P | Y | NC P | Have ch4\* (by content) | Done (chapter 4 gate pending) |
| A9 | Panorama and 360 photos in a 360 viewer | ? | ? | Y (web; Insta360 `.insp` accepted) | ? | ? | ? | not checked | Planned later: detect by the panorama projection tag, viewer in the gallery | 9 Library completeness |
| A10 | Motion-photo video range validated before extraction (a security check) | ? | ? | Y (v3.4) | ? | ? | ? | not checked | Planned later: the same validation in our motion-photo extractor | 9 Library completeness |
| A11 | A Live Photo clip plays on hover in the timeline | Y | Y | ? | ? | ? | ? | not checked | Part: the clip plays in the viewer where the browser can; no hover play in the timeline | 9 Library completeness |

### B. Library and timeline

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | Timeline with a fast scrubber over a very large library | ? | ? | Y | ? | N | Y | NC Y, Sy Y, QN Y | Have ch4\* (month counts, justified grid; budgets at 500,000 and 5 million photos pending) | Done (chapter 4 gate pending) |
| B2 | Year, month, day zoom or a Collections-style home | Y | P | ? | ? | P | ? | dK Y, My Y | Have: Years, Months and Days zoom and a scrubber (checked in file 12) | Done |
| B3 | Favourites | Y | P | Y | Y | Y | Y | Am Y | Have ch4\* | Done (chapter 4 gate pending) |
| B4 | Archive: out of the timeline, still searchable | Y | Y | Y | Y | Y | Y | Am Y, NC Y | Have ch4\* | Done (chapter 4 gate pending) |
| B5 | Locked folder behind a PIN, password or device lock | Y | Y | Y | Y | N | N | QN P | Missing (a Hidden view exists but has no lock; a lock needs accounts) | 13 Accounts (later) |
| B6 | Trash with a retention period | Y | Y | Y | Y | N | Y | Am Y | Have ch4\* (emptying the trash never deletes an original) | Done (chapter 4 gate pending) |
| B7 | Pick and reject flags, star ratings, colour labels | P | N | P | ? | N | P | dK Y, My Y, Sy Y | Part: pick and reject flags built (ch4\*); ratings and colour labels left out on purpose | Not planned (the remainder, ratings and colour labels, is left out on purpose) |
| B8 | Keywords and tags, hierarchical | P | N | Y | ? | P | P | dK Y, Lr Classic Y, My Y | Have ch4\* | Done (chapter 4 gate pending) |
| B9 | Edit capture date and time, batch time-zone shift | Y | Y | P | Y | P | Y | dK Y, NC Y, QN Y | Have ch4\* | Done (chapter 4 gate pending) |
| B10 | Edit location, geotag from a GPX track | P | P | P | P | P | P | dK Y, Lr Classic Y | Have ch4\* | Done (chapter 4 gate pending) |
| B11 | Edit title, caption, description | Y | Y | Y | Y | Y | Y | NC Y, Sy Y | Have ch4\* | Done (chapter 4 gate pending) |
| B12 | Folder view of the originals | N | P | Y | P | Y | Y | NC Y, dK Y, Sy Y, My Y | Have: a Folders page with the folder tree and counts (checked in file 12) | Done |
| B13 | Filters by media type (screenshots, panoramas, videos, Live Photos) | Y | P | P | P | Y | Y | QN Y, Sy Y | Part: kind and class filters built; screenshots as a meaning is Planned ch5 | 5 Advanced gallery (media-type chips: 9) |
| B14 | Camera, lens and EXIF facets and filters | ? | P | Y | P | Y | Y | dK Y, Sy Y, Lr Y | Have ch4\* | Done (chapter 4 gate pending) |
| B15 | Storage template: a readable folder tree for uploaded originals | N | N | Y (off by default; template such as year/date/file name) | ? | ? | ? | not checked | Planned later: an optional readable copy or link tree written by a job; content-addressed uploads are never renamed | 9 Library completeness |
| B16 | Command palette and keyboard shortcuts across the gallery | ? | ? | Y (command palette since v2.4) | ? | ? | ? | not checked | Planned later | 9 Library completeness |
| B17 | Preset smart albums in the rule builder (photos with no place, in no album, on this day, videos; screenshots and receipts after chapter 5) | ? | ? | P (workflow templates) | ? | ? | ? | not checked | Planned later: each preset equals the same rule written by hand | 9 Library completeness |
| B18 | Keyboard and screen-reader use of every screen (WCAG 2.2 AA) | ? | ? | ? | ? | ? | ? | not checked | Part: the UX standard names it and each chapter gate checks the screens it changed | Every chapter (gate row) |
| B19 | Tag rename in one transaction, with sidecars rewritten lazily | ? | ? | Y (v3.2) | ? | ? | ? | not checked | Planned later | 9 Library completeness |

### C. Search

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Search by what is in the photo, without tagging | Y | Y | Y | Y | P | Y | Am Y, OD Y | Have ch4\* | Done (chapter 4 gate pending) |
| C2 | Natural-language, semantic (image-text embedding) search | P | Y | Y | Y | N | Y | Lr cloud Y, dK P | Have ch4\* (words typed are matched to photos by meaning; see the questions below) | Done (chapter 4 gate pending) |
| C3 | Conversational questions over the library (an LLM) | N | Y | N | N | P | N | dK P, OD P | Missing | 10 Understanding add-ons |
| C4 | Search by person and combinations of people | Y | Y | Y | Y | Y | Y | all that have faces | Have ch4\* | Done (chapter 4 gate pending) |
| C5 | Place, date, camera and meaning combined in one query | Y | Y | Y | P | Y | Y | QN Y, Am Y | Part: filters and meaning combine; one typed sentence is not split into them | 10 Understanding add-ons |
| C6 | Search by an example photo | N | N | Y | ? | P | Y | dK Y | Have ch4\* | Done (chapter 4 gate pending) |
| C7 | Search the text inside photos (OCR) | Y | Y | Y | P | N | Y | My Y, Pw Y, dK P | Have ch4\* (plate-style fragments and fuzzy match Planned ch5) | Done (chapter 4 gate pending) (plate-style fragments: 5) |
| C8 | Search by colour | ? | P | N | Y | Y | N | dK N | Have: a color filter beside search; "red" found 9 of 188 photos (checked in file 12) | Done |
| C9 | Saved searches | N | N | N | ? | P | ? | Lr cloud Y, dK Y | Part: a smart album saves a rule, including a text term | 9 Library completeness |
| C10 | Multilingual search | P | P | Y (multilingual and SigLIP2 encoders selectable; changing the encoder re-embeds the library) | ? | ? | ? | Lr cloud Y, QN P | Missing (phrases and encoders are English; per-language title files are Planned ch5) | 10 Understanding add-ons |
| C11 | Search filters grouped with AND and OR, include and exclude sets, numeric ranges, file size | ? | ? | Y (search v2, v3.2) | ? | ? | ? | not checked | Part: smart-album rules nest all and any; the search box has flat filters. Saving a search as a smart album (row C9) closes it | 9 Library completeness |

### D. People and pets

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | Face recognition, grouped into people | Y | Y | Y | Y | Y | Y | Sy Y, QN Y, My Y, dK Y | Have ch4\* (on today's face models, whose weights are research-only; a permissive replacement was measured) | Done (chapter 4 gate pending) |
| D2 | Name, merge, split, confirm and reject faces | Y | Y | Y | Y | P | Y | dK Y | Have ch4\* | Done (chapter 4 gate pending) |
| D3 | A review queue of suggested matches | Y | Y | ? | ? | P | Y | dK Y, My Y | Have ch4\* | Done (chapter 4 gate pending) |
| D4 | Pets recognised, named individually | Y | Y | N | N | N | N | dK N | Part: cat and dog browse as things is Planned ch5; naming one pet is Missing | 10 Understanding add-ons (browse cats and dogs as things: 5) |
| D5 | Photos of people together | Y | P | Y | ? | Y | ? | dK Y | Have ch4\* | Done (chapter 4 gate pending) |
| D6 | Hide a person from the People list | Y | Y | Y | Y | Y | ? | Sy Y | Have ch4\* | Done (chapter 4 gate pending) |
| D7 | Feature a person less, or never, in memories | Y | Y | N | P | P | N | NC N, dK N | Planned ch5 | 5 Advanced gallery |
| D8 | Exclude a person, class, text, date, place or album from every view and every created output, inherited by new photos | P | P | N | P | P | N | none found | Planned ch5 | 5 Advanced gallery |
| D9 | Forget a person: delete the face data | ? | Y | ? | P | P | ? | none found | Have ch4\* | Done (chapter 4 gate pending) |
| D10 | A person's birthday, age or relationship | N | N | Y (birth date per person, birthday memories since v3.3) | Y | N | ? | none found | Part: a calendar birthday linked to a person is Planned ch5; a birth date on the person is Missing | 8 Memories and calendar (calendar birthday link: 5) |
| D11 | Face recognition runs locally | ? | ? | Y (your server) | Y (on the phone) | Y (your server) | Y (your server) | My Y, dK Y | Have | Done |
| D12 | Draw a box for a face the detector missed and make a person from it | Y | Y | Y (manual face tagging, v1.127) | ? | ? | ? | not checked | Planned later: a human-confirmed face that automated clustering never overwrites | 9 Library completeness |
| D13 | Import face regions and names from files; write them back | ? | ? | Y (import, v1.114; option off by default) | ? | ? | ? | dK Y | Planned later: read regions in the metadata pass; the sidecar writer exports them | 9 Library completeness |
| D14 | People shared between users, so a family sees one person across libraries | ? | Y | Y (shared people, v3.3; joining resets face recognition) | ? | ? | ? | not checked | Planned later (needs accounts): non-destructive and reversible by design | 15 Sharing (later) |
| D15 | Pin favourite people to the top of the People list | Y | ? | Y | ? | ? | ? | not checked | Planned later | 9 Library completeness |
| D16 | A count of pending decisions on the review screens ("25 faces to review") | ? | ? | ? | ? | ? | Y | not checked | Planned later: the count equals the review list total | 9 Library completeness |

### E. Places, maps and trips

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Map of photos | Y | P | Y | Y | P | Y | all | Have ch4\* | Done (chapter 4 gate pending) |
| E2 | Browse by country, region, city | ? | P | P | P | P | Y | Sy Y, QN Y, NC Y | Have ch4\* | Done (chapter 4 gate pending) |
| E3 | Reverse-geocoded place names, offline | Y | Y | Y | ? | P | Y | NC Y, dK Y | Have ch4\* (GeoNames data) | Done (chapter 4 gate pending) |
| E4 | Trips detected automatically | Y | Y | N | P | P | Y (events) | Am Y | Part: an Events and trips page found 3 events in the file 12 set; trips by place were not checked | 5 Advanced gallery |
| E5 | GPS tracks (video, GPX) drawn on the map | N | P | N | ? | N | N | dK P, Lr Classic P | Have ch4\* | Done (chapter 4 gate pending) |
| E6 | A video played beside a moving map marker | N | N | ? | ? | ? | ? | none found | Have ch4\* | Done (chapter 4 gate pending) |
| E7 | Home place detected | ? | ? | ? | ? | ? | ? | none found | Planned ch5 | 5 Advanced gallery |
| E8 | Place names to house number and point of interest, offline | Y | Y | P (planned on its roadmap; today GeoNames city level) | ? | ? | ? | not checked | Planned later: needs a licensed offline places dataset, researched first | 9 Library completeness |
| E9 | Map side list and timeline follow the visible map area, with a date range | ? | Y | Y (map viewport timeline, v3.2; date range) | ? | ? | ? | not checked | Part: map cells and a timeline exist; a map-area filter on the timeline is Planned later | 9 Library completeness |

### F. Events and calendar

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | Automatic events from time and place | P | Y | P | P | Y | Y | QN Y, My Y | Have: events from time and place; 3 found in the file 12 set (checked in file 12) | Done |
| F2 | Holiday events from the region | Y | ? | ? | ? | ? | ? | none found | Planned ch5 | 5 Advanced gallery |
| F3 | Birthday events and memories | ? | ? | Y | Y | ? | ? | dK P | Planned ch5 | 5 Advanced gallery |
| F4 | Uses the person's own calendar entries to name or build albums and memories | N | ? | N | N | N | N | none found | Planned ch5 (Google, ICS, CalDAV; read locally) | 5 Advanced gallery |
| F5 | An album made from a calendar entry | N | ? | N | N | N | N | none found | Missing | 8 Memories and calendar |
| F6 | Suggested event titles | ? | P | ? | ? | ? | ? | none found | Planned ch5 (templates, calendar entry text) | 5 Advanced gallery |
| F7 | Concert, sport, wedding style event kinds | P | ? | ? | ? | ? | ? | none found | Planned ch5 (as meanings) | 5 Advanced gallery |
| F8 | Per-calendar switches: an album for each entry with at least N photos; accept matches above a score automatically (off by default) | N | ? | N | N | N | N | none found | Planned later: a match is never applied silently unless the person turns the switch on | 8 Memories and calendar |
| F9 | People named in a calendar entry title ("Visit Grandma Rosa") count as a matching reason | N | ? | N | N | N | N | none found | Planned later: names come only from the title text, never from attendees | 8 Memories and calendar |
| F10 | Per-calendar trust: the share of matches the person accepted offers to disable or auto-accept a calendar | N | ? | N | N | N | N | none found | Planned later: needs real decisions first | 8 Memories and calendar |

### G. Memories, stories and video

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | On this day | ? | ? | Y | Y | N | Y | Am Y, OD P | Have: a Today panel and an on-this-day filter; 6 of 8 re-dated photos listed (checked in file 12) | Done |
| G2 | Themed memories (person, place, holiday, trip, month, year) | Y | Y | N | Y | P | P | Am Y, OD Y | Planned ch5 | 5 Advanced gallery |
| G3 | A memory movie with music | Y | Y | N | Y | N | N | dK P | Planned ch5 (slideshow video, music chosen by mood) | 5 Advanced gallery |
| G4 | A memory made from a typed prompt | Y | P | N | N | N | N | OD P | Planned ch5 | 5 Advanced gallery |
| G5 | Personalise a memory (title, music, mood, length, key photo) | Y | P | ? | P | ? | ? | none found | Planned ch5 | 5 Advanced gallery |
| G6 | Share a memory | P | Y | ? | Y | ? | ? | none found | Missing (the rendered file can be saved; no link or share) | 15 Sharing (later) |
| G7 | Feedback: show less, never, hide dates and holidays | Y | Y | N | P | ? | ? | none found | Planned ch5 | 5 Advanced gallery |
| G8 | Year in review | ? | Y | ? | ? | ? | Y | Am Y | Planned ch5 (a facts card: busiest day, top people and places, is not planned) | 5 Advanced gallery (facts card: 8) |
| G9 | A highlight video mixing photos and video clips | ? | Y | ? | ? | ? | ? | none found | Missing (video processing comes after the image path) | 14 Video |
| G10 | Slideshow with music | ? | ? | P | ? | P | P | dK Y, Sy P | Planned ch5 | 5 Advanced gallery |
| G11 | Collages, animations, cinematic 3D photos | ? | Y | ? | Y | ? | ? | dK P | Missing | Parked (only on the owner's word) |
| G12 | Generated memory titles | ? | P | ? | ? | ? | ? | none found | Planned ch5 (from a template table, no model) | 5 Advanced gallery |
| G13 | Widgets and notifications that surface memories | Y | P | ? | Y | ? | ? | Am Y, Sy P | Missing | 8 Memories and calendar (a today card on the home screen; push notifications: 17) |
| G14 | A memory that is rebuilt when late photos arrive | ? | ? | ? | ? | ? | ? | none found | Missing | 8 Memories and calendar |
| G15 | Resurface forgotten photos: a memory ranked by how long a photo has gone unseen | ? | ? | N (its blog says one developer is exploring it; not shipped) | ? | ? | ? | none found | Planned later | 8 Memories and calendar |
| G16 | Saved memories are never cleaned up | ? | ? | Y (memories page, v3.2) | ? | ? | ? | not checked | Planned later: with a test that clean-up keeps every saved memory | 8 Memories and calendar |
| G17 | Anniversary resurfacing: a memory returns after 1, 2, 5 and 10 years; a recurring entry becomes a yearly tradition | Y (holidays) | ? | ? | ? | ? | ? | not checked | Planned later | 8 Memories and calendar |
| G18 | A free-text note on an event, album or memory, searchable and never sent to a model | ? | ? | ? | ? | ? | ? | not checked | Planned later: the note is the person's own claim and survives every rebuild | 8 Memories and calendar |
| G19 | Memory ranking that learns from saved and dismissed memories (bounded, shown, one click to reset; never used for exclusion) | ? | ? | N | ? | ? | ? | not checked | Planned later: only after about 50 decisions and only if it beats the defaults on held-out decisions | 8 Memories and calendar |
| G20 | Year in review facts card: busiest day, top people and places | ? | ? | ? | ? | ? | Y (Rewind) | not checked | Planned later: numbers equal plain grouped counts | 8 Memories and calendar |

### H. Albums and smart albums

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | Manual albums | Y | Y | Y | Y | Y | Y | all | Have ch4\* | Done (chapter 4 gate pending) |
| H2 | Smart albums from rules | P (Mac) | P | P | P | P | P | NC Y, dK Y, Sy Y, QN Y, Lr Y | Have ch4\* (nested all/any rules) | Done (chapter 4 gate pending) |
| H3 | Live albums that add chosen people | N | Y | ? | Y | ? | ? | Sy P | Have ch4\* (person terms in a rule) | Done (chapter 4 gate pending) |
| H4 | Albums made automatically (trips, events) | P | Y | P | P | Y | Y | Sy Y, QN Y, Am P | Planned ch5 | 5 Advanced gallery |
| H5 | Albums nested in folders | Y | ? | ? | ? | ? | ? | dK Y, Pw Y, Sy Y | Missing | 15 Sharing (later) |
| H6 | Collaborative albums, several contributors | Y | Y | Y | Y | N | Y | Sy Y, Pw Y | Missing | 15 Sharing (later) |
| H7 | Browse by themes with counts (pets, food, nature, documents) | Y | P | N (Explore lists people, places and memories; checked in file 12) | ? | P | Y | QN Y, Sy Y, Am Y | Have: the Things page (Food 14, Pets 14, City 7, Snow 1 in the file 12 set; checked in file 12) | Done |

### I. Duplicates, stacks and clean-up

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| I1 | Exact-duplicate detection and resolution | Y | N | Y | Y | P | Y | dK Y, My Y, QN Y | Part: groups of the same picture and a same/different decision built (ch4\*); a "keep one, trash the rest" resolution is Planned ch5 only for stacks; the merge of albums, favourite and tags into the kept photo is row I7 | 5 Advanced gallery (the clean-up hub: 9) |
| I2 | Near-duplicate detection | ? | P | Y (default cut 0.01 found 0 of 5 re-saved copies; 0.08 found all 5 and 1 wrong pair; file 12) | ? | N | Y | dK Y, My Y, QN Y | Have: near-copy groups; the default cut 0.98 found 0 of 5 re-saved copies, 0.88 found 5 and 5 wrong pairs (checked in file 12) | Done |
| I3 | Stacks with a suggested best photo | ? | Y | P | ? | N | ? | Lr Classic Y, My Y, QN Y | Have: stacks with a chosen top photo (checked in file 12) | Done |
| I4 | Culling aids: blur, exposure, closed eyes | N | P | N | ? | P | N | Lr Classic Y, dK Y | Part: sharpness and exposure signals Planned ch5; closed eyes and smiles not built | 5 Advanced gallery |
| I5 | Screenshots, receipts and documents kept apart | Y | P | N | ? | P | Y | QN Y | Planned ch5 | 5 Advanced gallery |
| I6 | Clean-up suggestions to free storage | P | Y | P | Y | ? | P | QN Y, Am P | Part: a Cleanup page lists duplicate files and near copies; large videos and utility photos were not checked in file 12 | 9 Library completeness |
| I7 | Duplicate resolution that merges albums, favourite, description, location and tags into the kept photo, with a suggested keeper | ? | ? | Y (v2.7; keeper suggested by file size and amount of EXIF) | ? | ? | ? | not checked | Planned later: one undoable transaction; never trashes a photo a trained model used or a lock holds | 9 Library completeness |
| I8 | An edited copy of a photo stacked with its original | ? | ? | Y (phone edits at upload, v3.3; automatic stacking is on its roadmap) | ? | ? | ? | not checked | Planned later: a stack reason from capture time, camera, software tag and a near-copy vector | 9 Library completeness |
| I9 | Opt-in: move trashed originals to a quarantine folder (reversible), so clean-up can free disk space | ? | ? | ? | ? | ? | ? | not checked | Missing: the trash never deletes an original today; the policy needs the owner's decision | 9 Library completeness |

### J. Text and understanding

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| J1 | Copy text from a photo | Y | Y | Y (overlay on web v2.7, mobile v3.0) | Y (phone) | N | Y | dK P | Missing (OCR text is searched, not overlaid in the viewer) | 9 Library completeness |
| J2 | Visual look-up: plants, animals, landmarks | Y | Y | ? | ? | ? | ? | none found | Missing | 10 Understanding add-ons |
| J3 | Plate or vehicle text read and searched | N | N | ? | ? | ? | ? | none found | Planned ch5 | 5 Advanced gallery |
| J4 | Translate text in a photo | Y | Y | ? | ? | ? | ? | none found | Missing | 10 Understanding add-ons (only if asked for) |

### K. Editing

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 | Basic edits: crop, rotate, light, colour, filters | Y | Y | P | Y | P | Y | dK Y, Lr Y, My Y | Missing (metadata fixes only) | Parked (only on the owner's word) |
| K2 | Non-destructive edits | ? | Y | Y | Y | N | Y | dK Y, My Y | Missing | Parked (only on the owner's word) |
| K3 | AI object removal and generative edits | Y | Y | N | ? | N | N | OD P | Missing | Parked (only on the owner's word) |
| K4 | Video editing | ? | Y | N | Y | N | N | dK N | Missing | Parked (only on the owner's word) |
| K5 | RAW development | ? | N | ? | ? | P | ? | Lr Y, dK Y, My Y | Missing | Parked (only on the owner's word) |
| K6 | Batch edit presets | ? | N | ? | ? | ? | ? | dK Y | Missing | Parked (only on the owner's word) |
| K7 | Open a photo in an external editor and read the edits made there | ? | ? | ? | ? | ? | ? | not checked | Part: XMP and sidecar edits are read; "open in" is not built | Parked (only on the owner's word) |

### L. Sharing, family and multi-user

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | Shared albums | Y | Y | Y | Y | P | Y | Sy Y, QN Y, NC Y, Lr Y, My Y, Am Y | Part: album roles viewer, contributor and editor exist; not run with a second account (file 12) | 15 Sharing (later) |
| L2 | Public share links (password, expiry) | Y | Y | Y | Y | P (no password) | Y | Sy Y, QN Y, Lr Y | Have: links with expiry, optional password and place-blurring choices; opened without signing in (checked in file 12) | Done |
| L3 | Partner sharing | P | Y | Y | P | N | Y | Sy N | Part: a Partners screen and route exist; not run with a second account (file 12) | 15 Sharing (later) |
| L4 | A shared family library | Y | P | P | Y | N | Y | Am Y, My Y | Missing | 15 Sharing (later) |
| L5 | Several user accounts | N | P | Y | Y | P | Y | Sy Y, QN Y, NC Y, Pw Y | Have: accounts made by an administrator with a setup link; a member sees only its own library (checked in file 12) | Done |
| L6 | Roles and permissions | N | P | P | P | P | Y | Pw Y, Sy Y | Have: administrator and member roles, and viewer, contributor and editor roles on albums (checked in file 12) | Done |
| L7 | Single sign-on (OIDC) | N | ? | Y | ? | Y | Y | Pw Y | Part: a single sign-on button exists; single sign-on was not set up on the install used in file 12 | 13 Accounts (later) |
| L8 | Comments and likes on shared items | ? | Y | ? | Y | ? | ? | Lr Y, Pw Y | Missing | 15 Sharing (later) |
| L9 | Guest uploads to an album | ? | Y | Y | Y | N | N | Sy Y | Missing | 15 Sharing (later) |
| L10 | API keys with scoped permissions | N | ? | Y (fine-grained permissions, v1.135) | ? | ? | ? | not checked | Have: scoped API keys (checked in file 12) | Done |
| L11 | Per-user storage quota | ? | Y | Y (quota also synced from the sign-in provider, v3.3) | ? | ? | ? | not checked | Part: a quota field exists on a new account; enforcement was not checked in file 12 | 13 Accounts (later) |
| L12 | Passkeys and a list of signed-in sessions | Y | Y | Y (passkeys, v3.4) | ? | ? | ? | not checked | Planned later (accounts) | 13 Accounts (later) |
| L13 | Email notifications for album invites and new items | ? | Y | Y | ? | ? | ? | not checked | Planned later (sharing) | 15 Sharing (later) |
| L14 | User groups for sharing | ? | ? | P (planned on its roadmap) | ? | ? | ? | not checked | Planned later (sharing) | 15 Sharing (later) |
| L15 | Per-user views: favourites, hidden, trash and notes belong to each person; a family can keep a person's face private from another member | ? | P | P | ? | ? | ? | not checked | Planned later (accounts): every claim gets a user | 13 Accounts (later) |
| L16 | Audit log of sign-ins and sharing | ? | ? | ? | ? | ? | ? | not checked | Planned later (accounts) | 13 Accounts (later) |
| L17 | Refuse to start on a non-loopback address without authentication | N | N | ? | ? | ? | ? | not checked | Planned later (accounts): retires today's "no authentication, do not expose" rule | 13 Accounts (later) |
| L18 | A local HTTPS name with a trusted certificate (passkeys need HTTPS) | ? | ? | ? | ? | ? | ? | not checked | Planned later (accounts) | 13 Accounts (later) |
| L19 | Remote-access guide and a self-test page ("is this server reachable and safe") | ? | ? | P (a guide, no self-test) | ? | ? | ? | not checked | Planned later (sharing): VPN or private network first; a raw port forward is never the default | 15 Sharing (later) |

### M. Mobile, backup and devices

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | Native iOS app | Y | Y | Y | Y | N | P | Sy Y, QN Y, Lr Y, My Y, Am Y | Part: an iPhone app exists as a test build (`docs/PHONE.md`); not in the App Store yet | 16 Phone app: backup (later) |
| M2 | Native Android app | N | Y | Y | Y | N | P | Sy Y, QN Y, Lr Y, My Y, Am Y | Part: an Android app exists as a debug build (`docs/PHONE.md`); not in Google Play yet | Parked (only on the owner's word) |
| M3 | Background backup from the phone | Y | Y | Y | Y | P (third-party) | P | Sy Y, QN Y, My Y, Am Y | Missing | 16 Phone app: backup (later) |
| M4 | Offline or on-device cache on the phone | Y | ? | Y | ? | ? | P | Sy Y, My Y | Missing | 16 Phone app: backup (later) |
| M5 | Desktop app | Y | N | N | Y | N | N | dK Y, Lr Y, My Y, Am Y | Missing (an end goal, not now) | Parked (only on the owner's word) |
| M6 | Web app | Y | Y | Y | P | Y | Y | Sy Y | Have (Cropwright; checked at desktop width and 430 px) | Done |
| M7 | TV and cast apps | ? | Y | P | Y | P | N | Sy Y, Am Y | Missing | Parked (only on the owner's word) |
| M8 | Backup and restore of the library itself | ? | P | Y | P | Y | Y | My Y, dK P | Part: `openprocessor backup now` and `backup restore` for the database; no scheduled whole-library backup with a restore drill; maintenance mode is row R3 | 11 Backup (maintenance mode: row R3) |
| M9 | Free up space on the phone | Y | Y | ? | Y | ? | ? | Sy Y, QN Y, Am Y, My Y | Missing (needs a phone app) | 16 Phone app: backup (later) |
| M10 | Resumable or chunked uploads | ? | ? | P (planned on its roadmap) | ? | ? | ? | not checked | Planned later (with the phone app; follows the IETF resumable-upload draft) | 16 Phone app: backup (later) |
| M11 | A change feed for phone clients (streamed rows, acknowledgements, delete records) | ? | ? | Y (sync v2: JSON lines with acks, UUIDv7 cursors, audit tables for deletes) | ? | ? | ? | not checked | Planned later (with the phone app; an interrupted-stream test) | 16 Phone app: backup (later) |
| M12 | Whole-library backup in one action: database dump, uploaded originals and settings to a chosen drive, with a manifest | ? | ? | P (database dumps, restore screen) | ? | ? | ? | not checked | Planned later: files are copied first and the dump last, so every row has its file | 11 Backup |
| M13 | Verified backup: a restore into a scratch database, row counts and file hashes compared, "last good backup" shown | ? | ? | ? | ? | ? | ? | not checked | Planned later: a corrupted backup must fail the verify | 11 Backup |
| M14 | Backup schedule, retention and an alert when the target is missing or full | ? | ? | P (scheduled dumps) | ? | ? | ? | not checked | Part: the database dump has a schedule; the rest is Planned later | 11 Backup |
| M15 | Documented advice: a 3-2-1 backup of the original photo folders, and a phone-to-folder sync recipe that feeds a watched folder | ? | ? | ? | ? | ? | ? | not checked | Planned later (documentation only; the product never moves originals) | 11 Backup |
| M16 | Server page showing the last backup per phone | ? | ? | Y | ? | ? | ? | not checked | Planned later (with the phone app) | 16 Phone app: backup (later) |
| M17 | Delete sync: a photo removed on the phone is removed on the server after confirmation | ? | ? | Y (v2.3) | ? | ? | ? | not checked | Planned later (with the phone app) | 16 Phone app: backup (later) |
| M18 | The phone sends its own quality, text and label hints, never trusted over the server | N/A | N/A | N | ? | ? | ? | not checked | Planned later (phone app on-device features) | 17 Phone app: on-device (later) |
| M19 | On-device model drafts a memory title on supported phones, with the template table as the fallback | Y | ? | N | ? | ? | ? | not checked | Planned later (phone app on-device features) | 17 Phone app: on-device (later) |
| M20 | Live Text and a read-only look at the server's albums inside the phone app | Y | ? | Y | ? | ? | ? | not checked | Planned later (phone app on-device features) | 17 Phone app: on-device (later) |

### N. Privacy, local and encryption

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| N1 | Self-hostable, fully local | N | N | Y | P | Y | Y | Sy Y, QN Y, NC Y, dK Y, Pw Y | Have | Done |
| N2 | End-to-end encryption | P (Advanced Data Protection) | N | N | Y | N | N | My P | Missing | Parked (only on the owner's word) |
| N3 | Machine learning on the phone itself | ? | ? | N | Y | N | N | My Y, dK Y | Part: all models run on your own server; none on a phone | 17 Phone app: on-device (later) (hints sent from the phone; the server stays authoritative) |
| N4 | Open source | N | N | Y | Y | P | Y | NC Y, dK Y, Pw Y | Have (AGPL-3.0) | Done |
| N5 | Location stripped when sharing or exporting | ? | P | ? | N | ? | ? | My Y | Part: a project can store no coordinates and strips GPS from its exports; no per-share option | 9 Library completeness (per-share choice: 15) |
| N6 | Erase that removes originals' records and derived data | N | P | ? | ? | ? | ? | none found | Have ch4\* (the erasure runner; a photo a model was trained on is kept and the answer names the model) | Done (chapter 4 gate pending) |
| N7 | Face recognition switch per library, with a purge button | ? | ? | P (per user) | ? | ? | ? | not checked | Part: one deployment switch and a purge exist; the per-library setting is Planned later | 9 Library completeness |
| N8 | A "what leaves this host" page listing each opt-in (hosted language model, calendar sign-in, model downloads) and whether it is on | ? | ? | ? | ? | ? | ? | not checked | Planned later | 9 Library completeness |

### O. Export, portability, XMP

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| O1 | Reads XMP, IPTC, EXIF and sidecars | ? | P | Y | P | Y | Y | dK Y, Lr Y, My Y | Have ch4\* | Done (chapter 4 gate pending) |
| O2 | Writes XMP sidecars | ? | N | Y | N | N | Y | dK Y, Lr Y, My Y | Have ch4\* | Done (chapter 4 gate pending) |
| O3 | Bulk export of originals with their metadata | Y | Y | P | Y | P | P | dK Y, NC Y, QN Y | Part: each original downloads as stored; no zip of a selection | 9 Library completeness |
| O4 | Originals stay plain files on disk | N | N | P | N | Y | Y | NC Y, dK Y, My Y | Have | Done |
| O5 | A documented public API | N | ? | Y | P | Y | Y | Pw Y | Have (OpenAPI generated from the code) | Done |
| O6 | Workflows, rules or webhooks for automation | N | ? | Y (triggers: asset created, metadata read, text read, tagged; filters; actions; webhook; WASM plugins) | ? | N | N | dK P | Part: smart-album rules and S3 event sources; no user-defined workflows. Planned later: declarative rules with a closed action list, every action undoable and subject to exclusions, a webhook behind an allow-list | 9 Library completeness |
| O7 | Print orders or photo books | ? | P | ? | ? | ? | ? | Am Y, dK P, My P | Missing | 12 Prints |
| O8 | Import from other services | Y | P | P (iCloud import is on its roadmap) | Y | Y | Y | Sy Y, NC Y | Have: Google Takeout and Immich importers and an Imports page; the Immich import passed gate row 9.3 on Immich v3.4.2 (file 12) | Done |
| O9 | Print-ready outputs with no provider: image packs sized for common print sizes at 300 dpi, contact sheets | ? | ? | ? | ? | ? | ? | dK P, My P | Planned later | 12 Prints |
| O10 | Photo book layout from a memory or an album (pages, picture boxes, captions) as a print-ready PDF per provider profile | Y | P | ? | ? | ? | ? | Am Y | Planned later: no face box cut, excluded people never in a book | 12 Prints |
| O11 | Order prints and books through a print provider (Prodigi first, then Lulu), with consent per order | Y | P | ? | ? | ? | ? | Am Y | Planned later: the images leave the host, so each order asks first | 12 Prints |

### P. Performance and scale

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | Documented scale: 100,000 and 1 million photos or more | ? | N | P | ? | ? | P | NC Y | Planned ch6 (ingest at 2,000, 100,000 and 500,000; reads at 1 and 5 million rows) | 6 Deployable package |
| P2 | GPU acceleration for the models | N | ? | Y | ? | Y | Y | QN Y, dK Y | Have (CUDA and TensorRT through Triton, and the Rust engine) | Done |
| P3 | New photos processed incrementally | Y | ? | Y | ? | Y | Y | NC Y | Have | Done |
| P4 | Model hardware beyond NVIDIA: AMD, Intel, Arm, Rockchip, Apple | ? | ? | Y (CUDA, TensorRT-RTX, ROCm, OpenVINO, Arm NN, RKNN, CoreML) | ? | P | Y | not checked | Missing (not planned; NVIDIA first, a CPU fallback is a packaging question) | Not planned |
| P5 | Thumbnails resampled in linear light, proved by a golden-image test | ? | ? | Y (v3.3) | ? | ? | ? | not checked | Planned later | 9 Library completeness |
| P6 | A measured side-by-side speed and output comparison with another photo app on the same public photo sets and the same hardware | N/A | N/A | Y (the app compared) | ? | ? | ? | not checked | Part: file 12 compares features and results on 188 public photos; no speed comparison yet | 6 Deployable package |

### Q. AI model training and curation (what the photo apps do not do)

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | Cluster and label your own classes, a person confirms | N | N | N | N | N | N | all N | Have | Done |
| Q2 | Train a custom model from library photos | N | N | N | N | N | N | all N | Have | Done |
| Q3 | Export a dataset (YOLO, COCO) | N | N | N | N | N | N | all N | Have | Done |
| Q4 | Serve and promote the trained model | N | N | N | N | N | N | all N | Have | Done |

### R. Operations and administration

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | Library health report: files unknown to the app, records whose file is gone, checksum mismatches, nightly | N | N | Y (v3.0; checksum pass has a time limit so it finishes over days) | ? | ? | ? | not checked | Part: a Health page and route exist; a new library showed no report run (file 12) | 9 Library completeness |
| R2 | Jobs page: per-queue pause, resume, clear failed, run for all or only missing | N | N | Y (per-queue concurrency settings too) | ? | ? | ? | not checked | Planned later: status first, then pause and retry through the queue's own controls | 9 Library completeness |
| R3 | Maintenance mode that refuses writes while a restore runs, with a restore screen | N | N | Y (restore from the web, v2.5) | ? | ? | ? | not checked | Planned later: fail closed during restore | 11 Backup |
| R4 | Server statistics: photo counts, storage, upload heatmap | N | N | Y (v3.0) | ? | ? | ? | not checked | Part: a Statistics page exists; it is empty until "Compute now" is pressed (file 12) | 9 Library completeness |
| R5 | One-click installs: NAS platforms, Helm, a compose builder | N | N | Y | ? | ? | ? | not checked | Part: a one-line installer and compose files; no NAS app templates | 6 Deployable package |
| R6 | Content security policy and referrer policy shipped in the front proxy | N | N | Y (configurable since v2.7) | ? | ? | ? | not checked | Planned later | 6 Deployable package |
| R7 | Hardening checks for accounts and sharing: minimal link metadata, a webhook allow-list, symlinks not followed, escaped template variables, a plain note on faces and the law | ? | ? | Y (v3.4 list) | ? | ? | ? | not checked | Planned later: review checklists of the accounts and sharing chapters | 13 Accounts (later) |

### S. Video processing

| # | Feature | Apple | Google | Immich | Ente | PhotoPrism | LibrePhotos | Others | OpenProcessor | When |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | Faces and people recognised in video | Y | Y | N | ? | ? | ? | not checked | Planned later | 14 Video |
| S2 | Search video by meaning, with keyframes as the unit | ? | Y | ? | ? | ? | ? | not checked | Planned later | 14 Video |
| S3 | Video in memories and as items in the timeline | Y | Y | ? | ? | ? | ? | not checked | Planned later | 14 Video |
| S4 | Shorter-playback proxies for large videos | ? | ? | Y (HLS, v3.0) | ? | ? | ? | not checked | Part: GPU transcode to HLS per video page; no standing proxy library | 14 Video |
| S5 | Video text, objects and plates found and searched | ? | ? | ? | ? | ? | ? | not checked | Planned later | 14 Video |

## Questions the comparison raises

### Do we have natural-language search?

Yes for the core of it. The library search takes the typed words and runs two lists over the
photos the current filter keeps: the stored words (including recognised text, keywords and
places), and a meaning list that encodes the text with the image-text encoder (PE-Core by default,
MobileCLIP as a choice) and compares it with the stored photo vectors. The two lists are fused by
rank, and a meaning list drops hits below a per-model floor so a word with nothing to show gives a
short list, not the nearest photos. A person, place, date, camera, album or class filter narrows
both lists before the vector search. A photo can be the query. Phrases are English.

What is missing is one typed sentence such as "pizza in Italy 2019". Today the person types
"pizza" and sets the place and year as filters (the search box offers places, people, keywords and
albums as you type). Splitting a sentence into a meaning and filters is not in the plan. A first
version needs no language model: match the words of the sentence against the library's own
vocabulary of places, people, years, months and keywords. A conversational "ask your photos" (the
Ask Photos kind, rows C3) is a larger step.

### Do we have duplicates and near-duplicates?

Part of it. Ingest recognises a photo it already holds and counts it as a duplicate. The library
has a Duplicates page that lists groups of photos that are the same picture, with a "same" or
"different" decision on each member. Chapter 5 adds stacks of near-copies with a suggested best
pick and the reason, and a "keep the top" action that trashes the others in one step. What is
missing is the review hub Apple calls Utilities and Google calls Manage storage: one place that
lists duplicates, stacks, screenshots and large videos with the space they use and a bulk "keep
the best, trash the rest". Note that emptying the library's trash never deletes an original file,
so a clean-up frees database rows and derived files, not space in the photo folders, unless the
person chooses otherwise (a policy decision, not yet made).

### What do "privacy controls" mean here?

| Control | Plain example | What we have |
|---|---|---|
| Hidden or locked album | Birthday gifts or medical photos that must not show up in the timeline, with a lock | Hidden and Archived views exist (ch4\*); a lock needs accounts (Missing) |
| Strip location on export or share | A photo posted to a forum does not reveal the house | A project can drop or coarsen coordinates, and a project that drops them strips GPS from exports; a per-share choice is Missing |
| Face recognition on or off | A library of other people's photos where nobody should be identified | One deployment switch (`OP_FACES_ENABLED`) and a purge; faces are on by default in a library; a per-library switch is part of the library plan |
| Person exclusion | An estranged relative never appears in memories, slideshows, search or exports, including photos added later | Planned ch5 (three levels: show less, block, hide) |
| No outbound network calls | The server never contacts anyone about your photos | Models and the database run on your host; a hosted language model, a hosted calendar sign-in and model downloads at install are opt-in or one-time; no per-library "air gap" report exists |
| Erase and forget | Delete a person or a photo for good, including copies and vectors | Have ch4\* (a photo a trained model used is kept, and the answer names the model) |

### Backup and restore

The product stores the database (projects, photos, people, albums, claims, vectors and recognised
text) in PostgreSQL, and derived files (thumbnails, previews, crops, prepared videos) in its store.
The originals stay where they are in the photo folders, which the product reads and never writes,
except uploads, which are stored by content hash. `openprocessor backup now` writes a restore point (a
schedule is a setting); `backup restore` replaces the database and migrates it. Thumbnails, previews and
prepared videos can be rebuilt; the decisions a person made (names, albums, favourites, exclusions)
and uploaded originals cannot, and live only in the dump and the store. What is missing is a single
"back up the library" action: dump plus store plus settings to a chosen drive, scheduled, verified
by a restore into a scratch database, with a plain report.

### Wanted, not scheduled: what the research found

Family sharing, an iPhone app with background backup, and print and photo-book output are wanted
and are rows L, M and O above. None is scheduled; the plan for them starts only after the current
chapters are complete. The product has no authentication today, so any sharing implies accounts
first. What the official documents say:

**Sharing and remote access.** Immich shares albums between users of one server with editor or
viewer roles, public links protected by a random address, an optional password and expiry, and
one-way partner sharing; its remote-access page lists a VPN, Tailscale or a reverse proxy and warns
never to forward its port to the internet without more protection. Ente keeps links end-to-end
encrypted (the key sits after the `#` of the link). For reaching a home server, Tailscale
(free for personal use, up to 6 users), WireGuard, a reverse proxy with automatic certificates
(Caddy) and a relay on a rented server are documented options; Cloudflare's service terms limit
serving video and other large files through its CDN without paid services, so a free tunnel is a
poor default for media. A share link should be a separate, revocable, read-only token, not a
session (OWASP session management guidance; the W3C note on capability URLs). Passkeys need HTTPS,
so a local-first design needs a local name with a trusted certificate. Family use of one's own
server is likely within the household exemption of the GDPR (Recital 18); a hosted service or a
public link is not. This is not legal advice.

**An iPhone app.** Apple's PhotoKit gives a third-party app the library (originals, Live Photo and
RAW resources, edit data, user albums, shared-album and hidden assets) with full access, and
persistent change tokens (iOS 16 and later) to find what is new. The Photos app's People, Pets and
Memories data is not exposed through the album subtypes. Background upload has two routes: a
background `URLSession` that uploads from files (scheduled by the system, stopped when the user
force-quits the app, which is why Immich and Ente document that backup is not always prompt on iOS)
and, since iOS 26.1, a PhotoKit background-upload app extension that lets the system upload while
the app is closed; it needs full access and a server that implements the IETF resumable-upload
draft (an options preflight, a 104 response with a location, and offsets). Ente's maintainers
say adopting it means a different architecture. On-device intelligence available to any app: the
Vision framework (face rectangles, landmarks and capture quality but no face embedding, text
recognition, classification labels, aesthetics scores, a feature print for similarity), VisionKit
Live Text, and the Foundation Models framework (a text-only model on iOS 26 with a 4,096-token
window, Apple Intelligence devices only, which could draft a memory title from structured facts).
Clean Up, memory movies, natural-language search and People are not exposed as APIs in the pages
read. So face identity and search vectors would still be built on the server.

**Prints and photo books.** Prodigi has a public print API, a sandbox and self-serve sign-up, and
takes a photo book as one PDF (PDF/X-4, 300 dpi, no bleed, 10 mm margin). Lulu has a public API
with a sandbox and takes two PDFs (interior and cover spread, 0.125 in bleed, 300 ppi). Peecho and
WHCC need contact or approval; Blurb is partner-only; Shutterfly, Snapfish, Photobox and CEWE have
no public API found. Print-ready PDFs, image packs sized for common print sizes and contact sheets
need no provider at all and come first.

## Gap section: every "Missing" and why it matters

| # | Missing | Why it matters |
|---|---|---|
| B5 | Locked folder | Sensitive photos need more than a hidden view; needs accounts or a device lock |
| B12 | Folder view of the originals | People who organised folders for years expect to browse them; Immich, PhotoPrism and digiKam have it |
| C3 | Conversational questions over the library | The headline feature of Google's Ask Photos |
| C8 | Search by colour | Small but cheap for others (PhotoPrism, Ente) |
| C10 | Multilingual search | A family that does not write English cannot search by meaning |
| D4 (part) | A named individual pet | Apple and Google group pets by name |
| D10 (part) | Birth date on a person | Age and birthday memories need it |
| F5 | An album made from a calendar entry | The step that turns a calendar into albums |
| G6 | Share a memory | A memory is made to be sent |
| G9 | A highlight video mixing clips | Apple and Google build memory movies from video too |
| G11 | Collages, animations, cinematic photos | Google's Create tab; a marketing feature |
| G13 | Widgets and notifications | Memories only help if they reach the person |
| G14 | A memory that follows late photos | Phones back up days later |
| H5 | Album folders | A tidy album list for large libraries |
| H6 | Collaborative albums | A family trip album everyone adds to |
| I6 | A clean-up hub | Apple Utilities and Google Manage storage |
| J1 | Copy text from a photo in the viewer | Apple's Live Text |
| J2 | Visual look-up | Plants, landmarks and animals identified |
| J4 | Translate text in a photo | Travel photos |
| K1 to K6 | Editing of every kind | Crop, light, remove an object, RAW development, batch presets |
| L1 to L9 | Sharing, partners, family library, accounts, roles, single sign-on, comments, guest uploads | The family use case; needs accounts first |
| M1 to M4, M7, M9 | Phone apps, background backup, offline cache, TV and cast, free up space | Where most photos are taken |
| M5 | Desktop app | An end goal of the project, not scheduled |
| N2 | End-to-end encryption | Only Ente has it; it conflicts with server-side search |
| O7 | Print and photo books | A common output of a photo library |
| P4 | Model hardware beyond NVIDIA | Users of AMD, Intel, Arm or Apple hardware; not planned |

Partly covered rows (Part) are listed with what is missing in the table above: A2, B2, B7, B13, C5,
C9, D4, D10, E9, I1, I4, M8, N3, N5, O3, O6, O8, R5.

Totals: 50 Have, 50 Planned (26 in chapters 5 and 6, 24 Planned later), 18 Part, 42 Missing, 160 rows. The 26 plumbing rows are B5, C10,
K1 to K6, L1 to L9, M1 to M5, M7, M9, N2 and O7; the other 15 are B12, C3, C8, F5, G6, G9, G11,
G13, G14, H5, H6, I6, J1, J2 and J4; the 42nd is P4.

The 24 Planned later rows are A9, B15, B16, D12 to D15, E8, G15, G16, I7, I8, L10 to L14, M10, M11
and R1 to R4 and R6 (R5 is Part; E9 is Part). They are the Immich v3.4.2 features the first list
lacked. Those that need accounts or sharing (D14, L10 to L14) wait for those chapters; M10 and M11
wait for the phone app.

## Method and limits

- OpenProcessor cells come from the repository on the integration branch (routes, screens,
  services, the changelog and the plans), checked on 2026-11-26. Planned cells come from the
  chapter plans and name the chapter only. Nothing was benchmarked against the other apps.
- Competitor cells come from official pages, repository READMEs, release notes and, for a
  minority, search-result summaries (marked below). The fetch tool returned page summaries, not
  verbatim text. Some vendor pages returned errors (Adobe feature comparison, Amazon help pages).
  LibrePhotos publishes a cross-app comparison table with source-code references; cells that rest
  only on it are less certain.
- Versions and star counts move daily. A "?" is an open question, not an absence.
- No private data or private projects were used.

## Sources (read 2026-11-26 unless marked)

Pages marked (snippet) were known only from a search result and not fetched.

**Apple.** [Photos User Guide for Mac](https://support.apple.com/guide/photos/welcome/mac) |
[Search for photos and videos](https://support.apple.com/guide/photos/search-for-photos-and-videos-pht64de33e5a/mac) |
[Find and name people and pets](https://support.apple.com/guide/photos/find-and-name-people-and-pets-phtad9d981ab/mac) |
[Create Smart Albums](https://support.apple.com/guide/photos/create-smart-albums-pht6d60ca71/mac) |
[Personalize memories](https://support.apple.com/guide/photos/personalize-memories-pht69f4420d8/mac) |
[Find photos and videos by location](https://support.apple.com/guide/photos/find-photos-and-videos-by-location-pht4c00b8ddc/mac) |
[What is iCloud Shared Photo Library](https://support.apple.com/guide/photos/what-is-icloud-shared-photo-library-pht153ab3a01/mac) |
[Delete or recover deleted photos](https://support.apple.com/guide/photos/delete-photos-videos-recover-deleted-pht3bfab2f96/mac) |
[Remove duplicates](https://support.apple.com/guide/photos/remove-duplicates-pht5a3157c1d/mac) |
[Import from storage devices](https://support.apple.com/guide/photos/import-from-storage-devices-phtae4e05c67/mac) |
[Hide people, memories and holidays](https://support.apple.com/guide/iphone/hide-people-memories-and-holidays-iph10a9dd2a1/ios) (snippet) |
[Clean Up](https://support.apple.com/guide/iphone/clean-up-extend-and-reframe-photos-xy0grrlxue5w/ios) (snippet) |
[Live Text and Visual Look Up](https://support.apple.com/en-us/120004) (snippet) |
[Hidden album](https://support.apple.com/en-us/104987) (snippet) |
[iOS 26 newsroom](https://www.apple.com/newsroom/2025/06/apple-elevates-the-iphone-experience-with-ios-26/).

**Google Photos.** [Back up photos and videos (formats)](https://support.google.com/photos/answer/6193313) |
[Search by people, things and places](https://support.google.com/photos/answer/15235862) |
[Face groups](https://support.google.com/photos/answer/6128838) |
[Featured memories](https://support.google.com/photos/answer/9454489) |
[Delete, restore, archive](https://support.google.com/photos/answer/6128858) |
[Locked Folder](https://support.google.com/photos/answer/10694388) |
[Albums](https://support.google.com/photos/answer/6128849) |
[Organize your Photos view, stacks](https://support.google.com/photos/answer/14169846) |
[Edit your photos](https://support.google.com/photos/answer/6128850) |
[Edit your videos](https://support.google.com/photos/answer/10729480) |
[Free up space](https://support.google.com/photos/answer/6128843) |
[Locations](https://support.google.com/photos/answer/6153599) |
[Takeout](https://support.google.com/photos/answer/3024190) |
[Ask Photos](https://support.google.com/photos/answer/15318661) |
[Privacy](https://support.google.com/photos/answer/12840331) |
[Partner sharing](https://support.google.com/photos/answer/7378858) (snippet) |
[Creations](https://support.google.com/photos/answer/6128862) (snippet) |
[Recap](https://support.google.com/photos/answer/15706520) (snippet).

**Immich.** [Repository](https://github.com/immich-app/immich) |
[Supported formats](https://docs.immich.app/features/supported-formats) |
[Searching](https://docs.immich.app/features/searching) |
[Backup and restore](https://docs.immich.app/administration/backup-and-restore) |
[Folder view](https://docs.immich.app/features/folder-view) |
[External libraries](https://docs.immich.app/features/libraries) |
[Editing](https://docs.immich.app/features/editing) |
[Duplicates utility](https://docs.immich.app/features/duplicates-utility) |
[Tags](https://docs.immich.app/features/tags) |
[XMP sidecars](https://docs.immich.app/features/xmp-sidecars) |
[Locked folder](https://docs.immich.app/features/locked-folder) |
[Facial recognition](https://docs.immich.app/features/facial-recognition) |
[Sharing](https://docs.immich.app/features/sharing) |
[Partner sharing](https://docs.immich.app/features/partner-sharing) |
[OAuth](https://docs.immich.app/administration/oauth) |
[Hardware acceleration](https://docs.immich.app/features/ml-hardware-acceleration) |
[Roadmap](https://immich.app/roadmap) |
[Releases](https://github.com/immich-app/immich/releases) |
[Smart search](https://docs.immich.app/features/smart-search) |
[Reverse geocoding](https://docs.immich.app/features/reverse-geocoding) |
[Jobs and workers](https://docs.immich.app/administration/jobs-workers).

**Ente.** [Repository](https://github.com/ente-io/ente) |
[Photos changelog](https://ente.com/help/photos/changelog) |
[Search and discovery](https://ente.com/help/photos/features/search-and-discovery/) |
[Magic search](https://ente.com/help/photos/features/search-and-discovery/magic-search) |
[Detect text](https://ente.com/help/photos/features/utilities/detect-text) |
[Duplicate detection](https://ente.com/help/photos/features/backup-and-sync/duplicate-detection) |
[Export](https://ente.com/help/photos/features/backup-and-sync/export) |
[Watch folders](https://ente.com/help/photos/features/backup-and-sync/watch-folders) |
[Security and privacy FAQ](https://ente.com/help/photos/faq/security-and-privacy) |
[Metadata and editing FAQ](https://ente.com/help/photos/faq/metadata-and-editing) |
[Family plans](https://ente.com/help/photos/features/account/family-plans) (snippet).

**PhotoPrism.** [Repository](https://github.com/photoprism/photoprism) |
[Search filters](https://docs.photoprism.app/user-guide/search/filters/) |
[Duplicate detection](https://docs.photoprism.app/user-guide/library/duplicates/) |
[People](https://docs.photoprism.app/user-guide/organize/people/) |
[Backups](https://docs.photoprism.app/user-guide/backups/) |
[Metadata support](https://docs.photoprism.app/user-guide/library/metadata/) |
[Sharing](https://docs.photoprism.app/user-guide/share/) |
[Editions](https://www.photoprism.app/editions) |
[Release notes](https://docs.photoprism.app/release-notes/).

**LibrePhotos.** [Repository](https://github.com/LibrePhotos/librephotos) |
[Feature comparison](https://docs.librephotos.com/docs/user-guide/features) |
[Text recognition](https://docs.librephotos.com/docs/user-guide/text-recognition) |
[Search](https://docs.librephotos.com/docs/user-guide/search) |
[Face recognition](https://docs.librephotos.com/docs/user-guide/face-recognition) |
[Missing photos](https://docs.librephotos.com/docs/user-guide/missing-photos).

**Nextcloud Memories.** [Repository](https://github.com/pulsejet/memories) |
[File types](https://memories.gallery/file-types/) | [FAQ](https://memories.gallery/faq/) |
[Configuration](https://memories.gallery/config/).

**digiKam.** [Features](https://www.digikam.org/about/features/) |
[Manual](https://docs.digikam.org/en/index.html) | [News](https://www.digikam.org/news/) |
[Calendar tool](https://docs.digikam.org/en/post_processing/calendar_tool.html).

**Synology, QNAP, others.** [Synology Photos](https://www.synology.com/en-global/dsm/feature/photos) |
[Synology Photos specification](https://www.synology.com/en-global/dsm/7.3/software_spec/synology_photos) |
[QuMagie](https://www.qnap.com/en-us/software/qumagie) |
[QuMagie AI Assistant](https://www.qnap.com/en-us/solution/qumagie-ai-assistant) |
[QuMagie quick start](https://www.qnap.com/en-us/how-to/tutorial/article/qumagie-and-qumagie-mobile-quick-start-guide) |
[Piwigo features](https://piwigo.org/features) |
[Mylio details](https://mylio.com/details/) |
[Mylio manual](https://manual.mylio.com/24.3/en/topic/backup-and-protect) (snippet) |
[Amazon Photos file requirements](https://www.amazon.com/gp/help/customer/display.html?nodeId=GGU2SU8Y22DZYRMQ) (snippet) |
[Lightroom Classic Assisted Culling](https://helpx.adobe.com/lightroom-classic/help/assisted-culling.html) (snippet) |
[Lightroom semantic search](https://helpx.adobe.com/lightroom/web/create-albums-and-organize-photos/add-and-organize-photos/semantic-search.html) (snippet) |
[OneDrive photos](https://support.microsoft.com/en-us/onedrive/organize-and-find-photos-in-onedrive) (snippet).

**Sharing, remote access and accounts.** [Immich remote access](https://docs.immich.app/guides/remote-access) |
[Immich reverse proxy](https://docs.immich.app/administration/reverse-proxy) |
[Immich user management](https://docs.immich.app/administration/user-management) |
Tailscale knowledge base pages "Tailscale Serve", "Tailscale Funnel", "Node sharing" and the
pricing page |
[WireGuard quick start](https://www.wireguard.com/quickstart/) |
[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) |
[Cloudflare service-specific terms](https://www.cloudflare.com/service-specific-terms-application-services/) (paraphrase only) |
[Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https) |
[FastAPI security](https://fastapi.tiangolo.com/tutorial/security/) |
[OWASP session management](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html) |
[W3C capability URLs](https://www.w3.org/TR/capability-urls/) |
[GDPR Recital 18](https://gdpr-info.eu/recitals/no-18/) (unofficial copy) |
[Ente public links](https://ente.com/help/photos/features/sharing-and-collaboration/public-links) (snippet).

**iPhone app (Apple developer documentation, JSON endpoint of the docs site).**
[PhotoKit upload in the background](https://developer.apple.com/tutorials/data/documentation/photokit/uploading-asset-resources-in-the-background.json) |
[PHAssetResource](https://developer.apple.com/tutorials/data/documentation/photos/phassetresource.json) |
[PHAssetCollectionSubtype](https://developer.apple.com/tutorials/data/documentation/photos/phassetcollectionsubtype.json) |
[PHPhotoLibrary](https://developer.apple.com/tutorials/data/documentation/photos/phphotolibrary.json) |
[Downloading files in the background](https://developer.apple.com/tutorials/data/documentation/foundation/downloading-files-in-the-background.json) |
[BGContinuedProcessingTask session (WWDC25 227)](https://developer.apple.com/videos/play/wwdc2025/227/) |
[Vision](https://developer.apple.com/tutorials/data/documentation/vision.json) |
[Foundation Models](https://developer.apple.com/tutorials/data/documentation/foundationmodels.json) |
[VisionKit ImageAnalyzer](https://developer.apple.com/tutorials/data/documentation/visionkit/imageanalyzer.json) |
[Immich mobile backup](https://docs.immich.app/features/mobile-backup) |
[Ente backup FAQ](https://ente.com/help/photos/faq/backup-and-sync).

**Print providers.** [Prodigi Print API](https://www.prodigi.com/print-api/) |
[Prodigi photo book guide](https://www.prodigi.com/blog/photo-books-technical-guide/) |
[Lulu PDF creation settings](https://help.api.lulu.com/en/support/solutions/articles/64000254609-pdf-creation-settings) |
[Peecho Print API](https://www.peecho.com/print-api) | [WHCC developer docs](https://www.whcc.com/developer/docs/) (snippet) |
[Blurb Print API](https://www.blurb.com/print-api-software) (snippet).

**Calendar standards used by the plan.** [RFC 5545](https://www.rfc-editor.org/rfc/rfc5545) |
[RFC 4791](https://www.rfc-editor.org/rfc/rfc4791) |
[Google Calendar sync guide](https://developers.google.com/workspace/calendar/api/guides/sync).

See also [09-gap-analysis-and-positioning.md](09-gap-analysis-and-positioning.md),
[the photo library plan](../design/photo_library/00_photo_library_plan.md) and
[the project vision](../VISION_AND_GOALS.md).

Last updated 2026-11-26.
