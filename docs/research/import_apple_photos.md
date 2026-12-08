# What an iCloud Photos data copy and an osxphotos export give an import (RN11, 30 Nov 2026)

Question: which files and columns an Apple data copy holds, how an osxphotos export of a Mac library
describes each photo, which of our fields each feeds, and what neither carries. The note decides what
lane L-IA (chapter 11, row 53) builds against. It is research: no product code, no route, no run against
a real library. Only public pages and package metadata were read; no Apple account, no Mac and no
personal library were touched.

Date 30 Nov 2026. Base `8061fa097` (`int/ch10`). Hardware: none used.

## Source labels

Apple documents how to request a copy and what the iCloud Photos transfer carries. Apple does **not**
publish the layout of the copy's files or any CSV column. Every field below carries one label:

- **Apple**: stated on an Apple page read this session.
- **Tool docs**: stated in the osxphotos documentation (published by its author).
- **Observed**: reported by users or tool authors who opened a real data copy (issues, forum posts).
  Not published by Apple; it can change without notice.
- **Not stated**: no page read says it; the script must not rely on it.

## Setup

| Source | What for | Version or date read |
|---|---|---|
| [Apple, Get a copy of the data associated with your Apple Account](https://support.apple.com/en-us/102283) | overview only; links on, gives no steps | published 18 Dec 2025, read 30 Nov 2026 |
| [Apple, Transfer a copy of your iCloud Photos collection to another service](https://support.apple.com/en-us/118257) | requirements, Advanced Data Protection, what a transfer leaves out | published 9 Oct 2026, read 30 Nov 2026 |
| Apple's request steps (privacy.apple.com, "Request a copy of your data", file-size choice, 7-day fulfilment, 14-day download) | how a person gets the copy | read only as a search-result summary of Apple's pages, 30 Nov 2026; not re-read on the page itself, so **Observed**, re-check before the user text is written |
| [osxphotos on PyPI](https://pypi.org/project/osxphotos/) | version, licence | 0.78.2, 29 Nov 2026, licence MIT (`license_expression`), Python >= 3.10; read 30 Nov 2026 |
| [osxphotos README](https://raw.githubusercontent.com/RhetTbull/osxphotos/main/README.md) (main, 30 Nov 2026) | `--sidecar`, `--directory`, `{folder_album}`, `{favorite}` | read 30 Nov 2026 |
| [osxphotos CLI reference](https://rhettbull.github.io/osxphotos/cli.html) (`export` options) | the option list: `--favorite`, `--sidecar`, `--album`, `--hidden`, `--favorite-rating`... | read 30 Nov 2026 |
| [osxphotos API reference](https://rhettbull.github.io/osxphotos/API_README.html) | `PhotoInfo` properties (`favorite`, `hidden`, `date`, `albums`, `keywords`, `description`, `location`, `persons`...) | read 30 Nov 2026 |
| [immich-go issue 1506](https://github.com/simulot/immich-go/issues/1506) (opened 12 Nov 2026, comments to 27 Nov) | file layout, columns by position, date text, the repeated-name pitfall | read 30 Nov 2026 |
| [immich-go issue 1314](https://github.com/simulot/immich-go/issues/1314) (opened 23 Feb 2026, open) | `Photo Details-N.csv` names, same name in several parts, sample rows | read 30 Nov 2026 |
| [PhotoMigrator README](https://github.com/jaimetur/PhotoMigrator) (GPL-3.0; release badge v5.0.0) | published behaviour only: capture dates from `Photo Details.csv`, albums and memories rebuilt from CSV manifests | read 30 Nov 2026 |
| [immich-go technical.md](https://github.com/simulot/immich-go/blob/main/docs/technical.md) | checked for iCloud text: none (only the "Recently Deleted/" folder is banned) | read 30 Nov 2026 |
| [Apple Community thread 255513437](https://discussions.apple.com/thread/255513437) | the header line `imgName,fileChecksum,favorite,hidden,deleted,originalCreationDate,viewCount,importDate` | **seen only in a search-result summary** (the page redirected away on fetch); the same column positions are confirmed independently by issues 1506 and 1314 |

Licence rule: immich-go (AGPL) and PhotoMigrator (GPL) were read for their published behaviour, issues
and README only. No code of either was read or copied. osxphotos is MIT and is used as a tool, not
embedded.

Our side, read at `8061fa097`: `ImportItem` (`src/schemas/curation/library_tidy.py:387`: `source_ref`,
`image_id`, `taken_local` + `offset_minutes` or `taken_utc`, `albums`, `favourite`, `archived`,
`description`, `latitude`, `longitude`, `altitude_m`, `place_is_estimate`), `ImportSource = Literal['takeout',
'immich']` (`:40`; L-IA adds `apple_photos`), and the import pipeline of
`docs/research/import_takeout_immich.md`.

## Method

1. Read Apple's two pages; note what they promise and what they leave unsaid.
2. Take the CSV columns and file names from the tool authors' reports; accept a column only when two
   independent reports agree on its position or meaning.
3. Take every osxphotos option name from the CLI reference itself, never from a README summary.
4. Label each field with its source (above). Where the sources are silent, say so and make the script
   fail closed.

## Results

### Apple's iCloud Photos data copy

What Apple states:

- A person can request a copy of their data and, separately, a transfer of iCloud Photos to another
  service (**Apple**, pages above).
- The transfer page: "You can't export photo or video data from iCloud while Advanced Data Protection
  for iCloud is turned on for your account." A person with Advanced Data Protection on cannot get photos
  this way at all; the script must say so instead of failing on an empty folder. (That sentence is on the
  transfer page. Whether the same limit applies to the privacy.apple.com data copy is **Not stated**
  on a page read; user reports say the photos are absent.)
- The transfer carries originals or standard formats, only the **latest edit** of an edited photo, albums
  "when possible" (videos without albums), and does **not** carry shared albums, smart albums, Live
  Photos, some metadata or content in other folders (**Apple**, transfer page). These limits are of the
  transfer service; the data copy is a different product and Apple does not list its omissions
  (**Not stated**).

What the tool authors report (**Observed**, not published by Apple):

| Item | What is reported | Source |
|---|---|---|
| Delivery | several ZIP parts, named like `iCloud Photos Part 40 of 41.zip` or `9 of 12.zip`; a re-download can add `(1)` | issues 1506, 1314 |
| Inside a part | a `Photos/` folder with the media and one or more `Photo Details-N.csv` files (N differs per part; `Photo Details.csv` also appears) | issues 1506, 1314 |
| Originals | original-quality files (HEIC, MOV...) | issues 1314, 1506 |
| Albums, memories | rebuilt by tools from "Apple CSV manifests" in `Albums` and `Memories` folders; the file names and columns are **not published** by any page read | PhotoMigrator README |
| Recently Deleted | a `Recently Deleted/` path exists and immich-go bans it | immich-go technical.md |

### The Photo Details CSV: columns

Header (**Observed**; Apple Community thread via summary, positions confirmed by issues 1506 and 1314):
`imgName,fileChecksum,favorite,hidden,deleted,originalCreationDate,viewCount,importDate`

| Column | Meaning (Observed) | Format as reported | Our field | Rule |
|---|---|---|---|---|
| `imgName` (col 0) | file name of the media in this part's `Photos/` | text, e.g. `IMG_0403.MOV` | pairing key, with the part | repeats across parts (see pairing) |
| `fileChecksum` (col 1) | Apple's own checksum of the file | opaque text; one report says a Base64 value with a leading 0x01 byte and a salted SHA-1 for iCloud's web API; whether the CSV uses it is **Not stated** | none | not SHA-256, never compared to ours |
| `favorite` | favourite | `no` flags seen in sample rows; the `yes` spelling is **Not stated** | `favourite` | write `True` only for a value the script has seen documented in the sample; any other text is reported, not guessed. `no` is "not stated", never written as False |
| `hidden` | hidden in Photos | same `no` style | none (see below) | counted in the report |
| `deleted` | in Recently Deleted | same `no` style | none | an item marked deleted is skipped and counted |
| `originalCreationDate` (col 5) | capture time | text, no numeric form: `"Thursday August 29,2013 7:08 AM GMT"` (weekday, month name, day, `,year`, 12-hour time, zone word) | `taken_utc` | see time below |
| `viewCount` | views | integer, `0` in samples | none | not imported |
| `importDate` | when the photo entered the library | same text form as the creation date | none | not imported; not a capture time |

The reported sample rows read `IMG_0403.MOV,<checksum>,<flags>,"Thursday August 29,2013 7:08 AM GMT",0,"Wednesday September 4,2013 9:10 PM GMT"`
(issue 1314), which fits the header: creation date, view count 0, import date.

**Hidden: nothing.** Our `archived` means "kept but out of the main view"; Apple's hidden is a
deliberate privacy action (the Hidden album is locked by default). Writing `archived=True` would turn a
privacy decision into a tidy-up decision, and the CSV gives no way to tell the two. The script does not
set `archived`; it imports a hidden photo only if the person passes `--include-hidden` and then leaves it
unflagged, otherwise it skips and counts it. Decision for the coordinator (open item 3).

**Time.** The sample states a zone word (`GMT`), the only form seen; other words are **Not stated**.
Parse by the exact pattern `%A %B %d,%Y %I:%M %p %Z` for `GMT` only; any other zone word or pattern is
a reported unreadable row, never a heuristic guess. PhotoMigrator's release notes say it parses "strict
known formats before any heuristic fallback" and that a wrong fallback silently put photos in the
current year, which is the failure to avoid. The value is an instant, so it feeds `taken_utc`
(`ImportItem` turns it into the photo's own wall clock by the offset the product holds). The photo's own
EXIF stays the first authority: a CSV time that differs from the file's by more than the rule of the
Takeout note is a claim; an equal one writes nothing. A reported mismatch: embedded MOV dates use another
form (`2020-12-12 11:11:20+03:00`, issue 1506), so the CSV and the file can differ by a zone.

### The pairing rule

The same `imgName` repeats across parts, and in each part it can be a different photo: `IMG_0403.MOV`
sits in parts 9 and 11 with different dates (issue 1314); a tool keyed on the name alone gives both files
the last row's date (issue 1506). `fileChecksum` is Apple's, not SHA-256, so the script cannot match by
content before upload. Rule:

1. Read each part (ZIP or unpacked folder) as its own unit. A CSV row pairs only with a file of the
   **same part** under `Photos/` with the same `imgName`. A part is the ZIP's own name; a `(1)` copy of
   a part with identical bytes is one part.
2. Inside one part, two rows with one `imgName` (several `Photo Details-N.csv`) pair only when the
   `fileChecksum` differs and no file is ambiguous; if two rows share a name **and** a checksum with
   different dates, nothing is written and the pair is reported.
3. A row with no file in its part, and a file with no row, are listed; the file is still uploaded and its
   own EXIF applies.
4. After upload the product's own content hash identifies byte-equal copies; the script then merges the
   claims of the pairs that landed on one photo and reports any conflict instead of choosing.
5. `source_ref` is `<part name>/Photos/<imgName>` so a second run finds its ledger row.

### Albums, memories and the rest of the data copy

Album and memory manifests exist (PhotoMigrator, immich-go both read them), but **their file names and
columns are not published anywhere read**. The script therefore does not guess them: it lists the
`Albums/` and `Memories/` folders it finds, reads a CSV there only if its header contains a column named
`imgName` (the same column the photo CSV uses, per the same tools "albums that name photos by file
name"), takes the album title from the file name, and writes an album with its members through the
same part-and-name pairing. If the header does not match, it writes no album and reports the file name
and header. This is the weakest point of the note; the first real data copy of the owner is the test
(open item 1). Memories are **not imported** (we make our own).

### osxphotos export of a Mac library

osxphotos 0.78.2 (MIT, 29 Nov 2026) reads a Photos library on a Mac and exports files plus sidecars. The
person runs it on their own Mac against their library; the product never opens a Photos database.
Commands and flags below are from the CLI reference and README (**Tool docs**).

Recommended export (one pass; `osxphotos help export` on the person's own Mac is the final check, since
the pages above are for the main branch):

    osxphotos export <dir> --sidecar xmp --sidecar json --favorite-rating \
        --directory "{folder_album}" --update --exportdb <dir>/.osxphotos_export.db

- `--sidecar <FORMAT>`: "Create sidecar for each photo exported; valid FORMAT values: xmp, json, exiftool";
  sidecars are files with the photo's name and another extension.
- XMP sidecar content (CLI reference): "Description, Title, Keywords/Tags, Subject", PersonInImage,
  CreateDate, ModifyDate, GPS and face regions. Rating is written only with `--favorite-rating`.
- `--favorite-rating`: "set XMP:Rating=5 for photos marked as Favorite and XMP:Rating=0 for
  non-Favorites"; without it no rating is set.
- `--directory "{folder_album}"`: the `{folder_album}` template is "folder path + album photo is
  contained in"; a photo in several albums is exported once per album folder (copies), the same
  duplication the Takeout note handles by content hash. `--album <ALBUM>` only selects one album.
- Selection flags exist for the person's choice: `--favorite` ("Search for photos marked favorite"),
  `--not-favorite`, `--hidden`, `--not-hidden`, `--edited`, `--skip-edited`, `--skip-live`.

**The favourite flag question, answered.** `--favorite` exists in the CLI reference of the main branch as
a **query** flag ("Search for photos marked favorite"), next to `--not-favorite`. The README shows only the
`{favorite}` template field ("True/False value", form `{favorite?VALUE_IF_TRUE,VALUE_IF_FALSE}`), so the
review's doubt was right about the README and wrong about the tool. The two ways to carry favourites in
an export are `--favorite-rating` (XMP Rating 5 means favourite; documented) or `{favorite}` in the
`--directory` template. The script reads `XMP:Rating == 5` as `favourite=True` and any other value as
"not stated". We keep favourites, not ratings, so a rating other than the favourite 5 is never imported.

| Our field | osxphotos source | Label |
|---|---|---|
| capture time | XMP `CreateDate` (zone in the XMP value) | Tool docs (the exact XMP value format is **Not stated**; the script reads it with a strict ISO parser and reports other forms) |
| favourite | XMP `Rating` with `--favorite-rating`; `PhotoInfo.favorite` | Tool docs |
| hidden | `--hidden` query; `PhotoInfo.hidden`; same rule as above | Tool docs; mapping is our choice |
| albums | `{folder_album}` folders; `PhotoInfo.albums` | Tool docs |
| description | XMP Description (Title is also exported; ours has no title, not imported) | Tool docs |
| keywords | XMP Subject / Keywords | Tool docs |
| location | XMP GPS; `PhotoInfo.location` | Tool docs |
| people names | XMP `PersonInImage` and face regions | Tool docs; names only through face regions (chapter 9 L-FR) |
| in the trash | `PhotoInfo.intrash` | Tool docs; not exported by default, **Not stated** |

The JSON sidecar's key names (osxphotos's `--sidecar json` is "exiftool compatible JSON") are **Not
stated** in the pages read; the script reads XMP only and uses JSON only to confirm nothing. Dropping the
JSON sidecar from the recommended command is an open choice (item 4).

### What neither carries, and how the script reports it

| Not carried | Where | Report line |
|---|---|---|
| Edits: the original and the edited version | data copy: unknown (**Not stated**); osxphotos: `--skip-edited` / `--skip-original-if-edited` / `--edited-suffix` decide | counts of files whose name ends in the person's edited suffix; both are uploaded, the edited one is a second photo, not merged |
| Live Photo pairs | transfer service leaves them out (**Apple**); osxphotos exports the video part unless `--skip-live` | a `.MOV` and an image with one stem is listed as a probable pair, counted; the product's own pair rule applies after upload |
| Shared albums | transfer service leaves them out (**Apple**); osxphotos: not stated | counted as "not in the source" |
| Memories | own CSV in the data copy, not read | counted |
| Hidden, deleted | skipped as above | counted per flag |
| People | the data copy has no names; osxphotos has `PersonInImage` and face regions | names only through L-FR |
| Burst, RAW+JPEG | osxphotos flags `--skip-bursts`, `--skip-raw` | files uploaded as they arrive; counted by name stem |

The script always ends with: matched, unmatched rows, unmatched files, skipped by reason, columns or
keys it did not recognise, and parts it could not read.

### A public test sample for EK11

EK11 builds `apple` row data from public photos (COCO or Open Images, as the other kit rows) so that
the layout follows the sources above exactly:

1. Two or more ZIP parts, each named `iCloud Photos Part N of M.zip`, each holding `Photos/<files>` and
   `Photos/Photo Details-N.csv` with the header `imgName,fileChecksum,favorite,hidden,deleted,originalCreationDate,viewCount,importDate`,
   dates written as `"Thursday August 29,2013 7:08 AM GMT"`, flags `no`, view count `0`, a made-up checksum
   (random Base64, never a real Apple value).
2. At least one `imgName` repeated across two parts with **different** public photos and different dates:
   the pairing rule is the thing under test.
3. A part with a row that has no file and a file that has no row; a `hidden` row; a `deleted` row.
4. An osxphotos-style export tree: `<album folder>/<photo>.jpg` plus `<photo>.jpg.xmp` with
   `Description`, `Subject`, `Rating` (5 and 0), `CreateDate`, GPS and `PersonInImage`; one photo in two
   album folders.
5. An `Albums/` CSV with the `imgName` header. The sample labels it **invented**, since its real layout is
   not published; the 0.99 bar on it proves our reader, not Apple's real format.

The bar of `11_backup.md` (0.99 of items match the source) is therefore a bar against this sample, not
against a real Apple export. The owner's own export is the real test of both routes.

## Findings

1. Apple publishes how to request a copy, not its files. Every column here rests on tool authors; the
   eight-column Photo Details header and the date text are the best-agreed (two independent issues).
2. `originalCreationDate` is an instant in a human text form with a zone word; parse strictly, never
   by heuristic.
3. The repeated-name pitfall is real and open in the leading tool: pair by part first, name second.
4. `fileChecksum` is not usable for pairing across tools.
5. osxphotos carries description, keywords, location, albums, favourites (as Rating 5 with
   `--favorite-rating`) and person names with face regions; it is MIT and current (0.78.2, 29 Nov 2026).
6. `--favorite` exists as a query flag in the CLI reference; the README documents only `{favorite}`.
7. Advanced Data Protection blocks iCloud photo export (Apple transfer page).

## Open issues for the coordinator

1. The album and memory CSV file names and columns of the data copy are not published; the reader above
   is defensive and unproven. The owner's real copy settles it.
2. The privacy.apple.com request steps and the Advanced Data Protection effect on the data copy itself
   were not read on an Apple page (the one fetched gave no steps). Re-read before L-IA writes user text.
3. Hidden photos: skip by default, or import unflagged with `--include-hidden`? Recommended: skip.
4. The `yes` spelling of `favorite` and the zone words other than `GMT` are unseen; a first real file may
   need a rule. The JSON sidecar key names are unread; recommend dropping `--sidecar json`.
5. XMP `CreateDate` value format and whether `--favorite-rating` writes to the sidecar on all photos are
   read only from the CLI help; check on a public sample exported on a Mac before L-IA merges (needs a
   Mac, not the owner's library; a public photo set imported into a throwaway Photos library works).
6. `ImportSource` gains `apple_photos` (schema, `IMPORT_SOURCE_KINDS`); L-IA owns that change.

## Reproduce

Page reading only; the URLs and dates are in Setup. After L-IA merges:
`.venv/bin/python scripts/docs/check_docs_vs_code.py --only docs/research/import_apple_photos.md`.

## Decision for L-IA

Build the data copy first: read each part alone, pair rows to files inside the part, parse the creation
date strictly (GMT only), feed `taken_utc`, `favourite` (only a documented positive), and report
hidden, deleted, unmatched and unknown columns; albums only from a CSV whose header has `imgName`.
Then the osxphotos tree: XMP only, favourite from Rating 5, albums from folders, description, keywords,
location. Hidden is never mapped to `archived`. Nothing logs in to an Apple service.
