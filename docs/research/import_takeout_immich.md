# What Google Takeout and Immich give an import (RN9c, 28 Nov 2026)

Question: which fields of a Google Photos Takeout export and of an Immich library carry capture time,
time zone, albums, favourite, archived, description, location and people; how an import matches a
JSON file to its photo; how to read an Immich library through its documented API; and what we leave
out. The note decides what lane L-IM (chapter 9, row O8) builds against. It is research: no product
code, no route, no run against a real library.

Date 28 Nov 2026. Base `1a4dc4642` (`int/ch8`). Hardware: none used (pages and the Immich OpenAPI file
were read; nothing was measured). Immich release pinned by the study: v3.4.2.

## Setup

What was read this session, with the version or date of each page:

| Source | What for | Version or date read |
|---|---|---|
| [Google Takeout help](https://support.google.com/accounts/answer/3024190) | export formats, split archives, extra metadata in a second JSON file | 28 Nov 2026 |
| [Immich OpenAPI file at tag v3.4.2](https://raw.githubusercontent.com/immich-app/immich/v3.4.2/open-api/immich-openapi-specs.json) (`info.version` 3.4.2, 975 KB) | every Immich call, field, paging and permission named below | tag v3.4.2, 28 Nov 2026 |
| [Immich supported formats](https://docs.immich.app/features/supported-formats) | which extensions Immich accepts (`.insp` among them) | 28 Nov 2026 |
| [Immich roadmap](https://immich.app/roadmap) | context only | 28 Nov 2026 |
| [immich-go Go package page](https://pkg.go.dev/github.com/simulot/immich-go/adapters/googlePhotos) (v0.32.0, 25 Jun 2026, AGPL-3.0) | the published field list of a Takeout JSON file, as a Go struct | 28 Nov 2026 |
| [immich-go docs, technical.md](https://github.com/simulot/immich-go/blob/main/docs/technical.md) | an example Takeout JSON and its status flags | 28 Nov 2026 |
| [FolioSort, Takeout JSON explained](https://www.foliosort.app/google-photos/takeout-json-files) ("Updated November 2026") | sample JSON, album `metadata.json`, `-edited`, Live Photo pairs, duplicates across folders, the 51-character rule | 28 Nov 2026 |
| [Metadata Recover, Takeout JSON explained](https://www.metadatarecover.com/guides/google-takeout-json-files-explained) ("Updated November 17, 2026") | field meanings, name variants | 28 Nov 2026 |
| [gphotos-fixer README](https://github.com/nazimcanislam/gphotos-fixer) (MIT) | the list of sidecar name variants; Trash folder skipped | 28 Nov 2026 |
| [GoogleTakeoutPhotoFixer README](https://github.com/JeppeKlitgaard/GoogleTakeoutPhotoFixer) (MIT, pushed 2 Aug 2026) | matching order, album `metadata.json` handled apart, files split over archives | 28 Nov 2026 |
| [google-photos-exif README](https://github.com/mattwilson1024/google-photos-exif) (MIT) | `-edited` takes the original's JSON; `foo(1).jpg` takes `foo.jpg(1).json` | 28 Nov 2026 |
| [Immich issue 30319](https://github.com/immich-app/immich/issues/30319) (opened 28 Jul 2026, closed "not planned") | Immich itself reads no Takeout sidecars | 28 Nov 2026 |
| [Ente, exporting with Takeout](https://ente.com/articles/exporting-google-photos-with-takeout/) (9 Nov 2024) | folder layout: `Takeout/Google Photos/`, `Photos from YYYY`, one folder per album | 28 Nov 2026 |

Licence rule of the card: no GPL or AGPL code was read. The AGPL project immich-go was read only for
its published documentation and the Go package page that lists the JSON field names (a field list is a
fact about Google's format, not their code). The MIT projects were read through their README pages only.

Our side, read at `1a4dc4642`: the claim builders named in `INTERFACE.md` section 2 (`time_corrected`,
`place_corrected` in `src/domain/claim_builders_library_meta.py:28-50`; `text_set` :53; `favourite_set`,
`archived_set`, `trashed` in `src/domain/claim_builders_library_photo.py:27-50`; `member_added`,
`entity_created`, `entity_named`, `entity_described` in `src/domain/claim_builders_entity.py`) and the
existing import-actor pattern, `IMPORT_ACTOR = 'import:sidecar'`
(`src/domain/claim_builders_sidecar_import.py:24`), which makes a claim that ranks below a person's own
decision and above the file's values. The rule of the chapter ("Imports (O8)", `INTERFACE.md` section 6)
is: items are ingested by the product's routes first, then their metadata goes in batches that write
claims through the existing builders under one operation, with the sent values stored as `fields`.

## Method

1. Read Google's help page for what Google promises. It promises a second JSON file for metadata that
   is not in the photo (comments, for example) and says nothing about its field names or file names.
2. Take the field list from open documentation of three tools that read Takeout (above), and check each
   field against at least two of them.
3. Take the name rules and traps from the same tools and from user reports (Immich issue 30319), and say
   where they disagree.
4. Read the Immich OpenAPI file of the pinned tag with a short script (`.claude/tmp/c9-rn9/`, not
   committed) to get every call, schema field, enum, paging limit and permission, instead of trusting
   a page summary.
5. Look for a real Takeout sample published under an open licence. None was found (see Open issues), so
   the sample that EK9 builds follows the pages above and every field it uses is cited here.

## Results

### Google Photos Takeout: the layout

Google gives no schema for it. What the sources agree on:

- The export unpacks to `Takeout/Google Photos/` (the folder name is translated into the account's
  language: `Google Fotos` for a Danish account in the GoogleTakeoutPhotoFixer README).
- Photos in no album are in `Photos from YYYY` folders; each album the person made is its own folder, and
  a photo in several albums is copied into each of them (Ente; FolioSort).
- Each media file has a JSON file; each album folder has one album-level `metadata.json` (or a translated
  name) that holds the album's title (FolioSort). The other album fields are not documented by any page
  read.
- A `Trash` or `Bin` folder can be in the export; gphotos-fixer skips it on purpose.
- An export is split into archives of 2 GB to 50 GB (Ente; Google's help says the same: the archive "is
  split into multiple files"). Albums, year folders and the JSON of a photo can end up in different
  archives (Ente; gphotos-fixer; GoogleTakeoutPhotoFixer). A match is therefore only possible after
  every archive of the export is unpacked into one tree.

### Google Photos Takeout: one table of the JSON file

Type notes: `photoTakenTime.timestamp` and `creationTime.timestamp` are Unix seconds in UTC written as
text (FolioSort sample: `"1691345730"`). Flags `favorited`, `archived`, `trashed` are present only when
true (FolioSort; the Go struct marks them `omitempty`). An all-zero `geoData` means no location
(Metadata Recover).

| Field | Meaning | Our claim builder (`INTERFACE.md` section 2) | Trap |
|---|---|---|---|
| `photoTakenTime.timestamp` | the capture instant Google Photos shows, corrections included | `time_corrected(taken_local, offset_minutes)` | UTC only, no zone (see time zone below). `photoTakenTime.formatted` is localised text: never parse it |
| `creationTime.timestamp` | upload time to Google Photos | none (not imported) | Not the capture time; dating a photo by it is the usual Takeout mistake |
| `geoDataExif` | the GPS the camera wrote | `place_corrected(lat, lon, altitude_m, source)` | Preferred when it is not all zero |
| `geoData` | the location Google Photos shows; may be added or estimated by Google | `place_corrected(...)` only when `geoDataExif` is zero and the photo's own file has no GPS | An estimate is not a measurement: report it as imported, never as the camera's |
| `description` | the caption typed in Google Photos | `text_set(caption=...)` | Empty string must not clear a caption already set |
| `title` | the original upload file name | none (used to match, see below) | The only place the full file name survives when Takeout shortened it |
| `favorited` | favourite | `favourite_set(value=True)` | Absent means "not stated", not "false": never write a `False` |
| `archived` | archived in Google Photos | `archived_set(value=True)` | Same: absent is not false |
| `trashed` | in the trash | none | Trashed items are not imported (below) |
| `people[].name` | names the person gave to a face group | none directly | Names only, no face boxes: no face region can be made from them (`INTERFACE.md` section 6, Imports) |
| `googlePhotosOrigin` | where the item came from: `mobileUpload` with a `deviceType`, or `fromPartnerSharing` | none | `fromPartnerSharing` marks photos another person shared: counted in the report |
| `url`, `imageViews` | link on photos.google.com and view count | none | Private link: never stored |
| `category`, `enrichments` | the Go struct has them (`enrichments` is annotated "album enrichments") | none | Not described by any page read; ignore |

Sample (shortened; the FolioSort page, "Updated November 2026"):

```json
{ "title": "PXL_20230806_181530412.jpg", "description": "Sunset at the lighthouse",
  "creationTime":   { "timestamp": "1691691200" },
  "photoTakenTime": { "timestamp": "1691345730" },
  "geoData":     { "latitude": 38.6916, "longitude": -9.2160, "altitude": 12.0 },
  "geoDataExif": { "latitude": 38.6916, "longitude": -9.2160, "altitude": 12.0 },
  "people": [ { "name": "Ana" } ], "favorited": true,
  "googlePhotosOrigin": { "mobileUpload": { "deviceType": "ANDROID_PHONE" } } }
```

### Google Photos Takeout: time zone

Takeout gives an instant (UTC), never a zone or a local time, and Google's help page confirms the
original timestamp lives in the file's own embedded metadata ("Photos and videos keep their original
timestamp in embedded metadata"). `time_corrected` needs a local wall-clock time and an offset. The
ranked sources of the offset, in the order L-IM should try them:

1. The ingested file's own EXIF offset (`OffsetTimeOriginal`) or its capture block: then the file already
   knows the local time and the JSON adds a claim only when its instant differs from the file's by more
   than 1 second (a correction made inside Google Photos).
2. The time zone of the position in `geoDataExif`. Our `geo_places` table does not hold one today, but
   GeoNames' `cities500` rows have a time-zone column (column 18 of 19, listed in the loader's docstring,
   `src/services/library/places_load.py:5-10`), so a later change of the place loader can serve it. Not
   in this note's scope: a decision for L-IM and L-PL.
3. Nothing: `offset_minutes=None`, which the builder documents as "the fold then leaves `taken_utc` empty".
   With no zone the wall-clock time must not be shown as local, so the claim is written with the UTC
   wall-clock time and `None`, and the report counts these.

### Google Photos Takeout: rules for matching a JSON file to its photo

Sources agree on these name forms for one media file `IMG_0042.JPG` (gphotos-fixer features list;
GoogleTakeoutPhotoFixer; Metadata Recover; FolioSort):

| Form | Example | Seen in |
|---|---|---|
| name plus `.json` | `IMG_0042.JPG.json` | older exports |
| name plus `.supplemental-metadata.json` | `IMG_0042.JPG.supplemental-metadata.json` | exports since late 2024 (both styles can be in one archive) |
| truncated suffix | `IMG_0042.JPG.supplemental-metad.json`, `.suppl.json`, `.s.json` | long names |
| counter moved | media `IMG_3479(1).JPG` takes `IMG_3479.JPG(1).json` (older) or `IMG_3479.JPG.supplemental-metadata(1).json` (newer) | duplicates inside one folder |
| extension replaced or cut | `photo.json`, `photo.jp.json` | gphotos-fixer only |
| edited copy | `IMG_0042-edited.JPG` has no JSON of its own and uses the original's | google-photos-exif; FolioSort; Metadata Recover |

The length rule: FolioSort says the whole sidecar name, `.json` included, is capped at 51 characters
(46 characters of name plus `.json`), which agrees with the "46 characters" the card names. Metadata
Recover says "roughly 46 to 47" and gphotos-fixer gives no number; the 51-character statement is from one
page and is to be confirmed on the EK9 sample. The media file's own name can also be shortened, and then
only the `title` field holds the full name.

The `-edited` suffix is translated into the account's language (`-bearbeitet`, `-modifié`, FolioSort),
so the importer cannot hard-code one word: it learns the suffix from the data (a media file whose name
without a trailing `-<word>` equals another media file's name in the same folder, and which has no JSON
of its own).

Matching order for L-IM (every step inside one folder; a step that finds more than one candidate
matches nothing and the file is reported, never guessed):

1. `<media>.supplemental-metadata.json`, then `<media>.json`.
2. The name cut to the 51-character rule: `(<media>.supplemental-metadata)` cut to 46 characters, plus `.json`;
   then any `<media>.<prefix of "supplemental-metadata">.json` with a unique prefix match.
3. The counter move for `name(N).ext`.
4. A media file with no JSON and a name that is another file's name plus a `-<word>` before the
   extension (the edited copy): the original's JSON.
5. A JSON file whose `title` equals the media file's name (this catches a shortened media name).
6. No match: the file is still ingested (its own EXIF applies), no claim is made, and the report lists it.

A JSON file with no media (gphotos-fixer: "sometimes you get JSON files without a corresponding image")
is listed and ignored.

### Google Photos Takeout: the other traps

| Trap | What the sources say | Rule for L-IM |
|---|---|---|
| Edited copy | An edited photo appears twice, the original and `-edited`, both sharing one sidecar (FolioSort) | Both files are ingested as the product ingests any two files; both get the JSON's time, place, caption; both go in the same albums. The chapter's edited-copy rule (I8) then stacks them by time, camera and software tag |
| Live Photo | The still has the JSON, "the short video half usually has none" (FolioSort; Metadata Recover). The pair has the same name stem, `.MP4` or `.MOV` beside a `.HEIC` or `.JPG` (the stem rule is inferred; no page read states it, so it is to be confirmed on the EK9 sample) | A media file with a video extension whose stem equals a still's stem in the same folder and which has no JSON is the motion half: it becomes the still's `motion` file (`photo_files.role = 'motion'`, `INTERFACE.md` fact 3), not a video item |
| Copies across folders | A photo appears in its `Photos from YYYY` folder and in every album folder it is in (Ente; FolioSort) | Byte-equal copies are one photo: ingest already drops a second file with equal bytes as `duplicate` (`INTERFACE.md` fact 2). Album membership is the union over the folders where a copy occurs; `Photos from YYYY` is not an album. If the copies' JSON differ, take the one in the year folder and report the difference |
| Split archives | JSON and media may sit in different archives (Ente; gphotos-fixer) | Unpack all archives into one tree before matching; refuse to start when an archive named in the export is missing, and report files that stay unmatched |
| Trash | A `Trash` or `Bin` folder can be present | Skipped, with a count in the report. `trashed: true` in a JSON is also skipped |
| Wrong extension | google-photos-migrate fixes extensions with ExifTool | The engine decodes by content (`engine/crates/frame_engine/src/host/formats.rs`), so a `.jpg` that is a HEIC still decodes; no rename |
| File dates | Google: the download's file time may be new, the embedded time is the original | Never use the file's modification time as capture time |
| Maintainers' caveats | "No guarantees on the correctness of the tools output" (GoogleTakeoutPhotoFixer); "won't be actively maintained" (google-photos-exif) | Report counts (matched, unmatched, skipped) so a person can judge the import |

### Immich: what it gives, from the OpenAPI file at v3.4.2

Authentication: the spec lists three schemes, `bearer`, `cookie` and `api_key` (header `x-api-key`), and
every call below names a permission such as `asset.read` (the `Permission` enum of the file has
`asset.read`, `asset.download`, `album.read`, `person.read`, `face.read`, `server.about`, among others).
The import should ask for an API key with exactly those permissions, never an account password. The
Immich page on how a person creates such a key was not read (the page I tried was missing), so that
step is not cited.

| Information | Where | Field | Notes |
|---|---|---|---|
| capture instant | asset | `fileCreatedAt` ("the actual UTC timestamp when the file was created/captured, preserving timezone information") | the instant |
| local capture time | asset | `localDateTime` ("the photographer's local time, a timezone-agnostic timestamp") | the wall-clock time `time_corrected` wants |
| EXIF time and zone | `exifInfo` | `dateTimeOriginal`, `timeZone` | `timeZone` is a string: zone name or offset, not documented which; to be checked on the EK9 sample |
| description | `exifInfo` | `description` | maps to `text_set(caption=...)` |
| favourite | asset | `isFavorite` | `favourite_set` |
| archived | asset | `visibility` (`archive`, `timeline`, `hidden`, `locked`); `isArchived` also exists | `archived_set` when `archive` |
| trashed | asset | `isTrashed` (search skips them unless `withDeleted`) | not imported |
| location | `exifInfo` | `latitude`, `longitude`; also `city`, `state`, `country` | position maps to `place_corrected`; the three names are Immich's own GeoNames result and are not imported (we derive places ourselves) |
| people on a photo | asset | `people[]` (`PersonResponseDto`: `id`, `name`, `birthDate`, `isHidden`, `isFavorite`); requires `withPeople` on search | names only |
| face boxes | faces call | `AssetFaceResponseDto`: `boundingBoxX1/Y1/X2/Y2`, `imageWidth`, `imageHeight`, `person`, `sourceType` | the way to named face regions (L-FR); the call's one parameter is described as "Face ID" in the file, so whether it takes an asset id is to be checked |
| albums | albums list | `AlbumResponseDto`: `id`, `albumName`, `description`, `assetCount`, `startDate`, `endDate`, `albumUsers`, `shared`, `order` | the album record has **no asset list** in v3.4.2 |
| album membership | asset search | `albumIds` filter | the way to list an album's assets |
| rating | `exifInfo` | `rating` | not imported (we keep favourites, not ratings) |
| tags | asset | `tags[]` | not imported this chapter |
| Live Photo | asset | `livePhotoVideoId` | the video is its own asset |
| edited | asset | `isEdited`; original download takes an `edited` flag | the original file is the source of truth |
| stack, duplicate group | asset | `stack`, `duplicateId` | not imported |

### Immich: the calls, in order

The paths below are written without a leading slash because they are Immich's, not ours.

1. `server/about` (GET): the server's version. Refuse to run when it is not a release the importer was
   written against (v3.4.2 here), with the version in the message.
2. `assets/statistics` (GET, `asset.statistics` permission): total images and videos, for a progress
   figure. Optional.
3. `search/metadata` (POST, `asset.read`): the one call that lists assets. Body fields used: `withExif`
   true, `withPeople` true, `size` (maximum 1000, default 250), `cursor`, `orderBy` with `field`
   `fileCreatedAt` and `direction` `asc`, and `visibility`. The answer's `assets` block has `items`,
   `count`, `total` and `nextCursor`. Paging rule: send the previous answer's `nextCursor` as `cursor`
   until it is null. `page` and `nextPage` are marked deprecated since v3.2.0 in the file; `cursor` was
   added in v3.2.0. Whether a cursor stays valid when assets are added during the run, and whether the
   default `visibility` includes archived photos (the importer should run once with `timeline` and once
   with `archive`), are not stated by the file: to be checked against a live server before L-IM merges.
4. `albums` (GET, `album.read`): all albums of the user (query filters `isOwned`, `isShared`, `name`,
   `assetId`). Then, for each album, `search/metadata` with `albumIds` set to that album and the same
   paging, to get the member asset ids. One call per album, not per asset.
5. `people` (GET, `person.read`): `page` from 1 and `size` up to 1000 (default 500), answer
   `PeopleResponseDto` with `people`, `total`, `hidden` and `hasNextPage`. Pass `withHidden` only when a
   person asks for hidden people.
6. faces call, once per photo that has people: the boxes for named face regions (L-FR). To be checked
   (parameter meaning).
7. `assets/{id}/original` (GET, `asset.download`): the original file bytes, with `edited=false` set
   explicitly, because with an edit Immich can serve either; hand the bytes to the product's own ingest
   route. For a Live Photo also fetch the asset named in `livePhotoVideoId`.
8. For each ingested file: send its metadata to the import batch route of the chapter, with the album
   names and the values above, then store the Immich asset id with the import item so a re-run knows it.

Each call has a timeout, a retry limit and a pause between pages (the rules of `LANE_RULES.md` section 3);
the importer runs outside the product (`INTERFACE.md` section 6, Imports), so these are its own settings.

### What each source never gives us

| Not imported | Why |
|---|---|
| Google: upload time, view counts, `url`, `googlePhotosOrigin` details, comments, shared-album people | not about the photo; the link is private |
| Google: `trashed`, the Trash folder, the Locked folder (no page read says Takeout contains it) | a trashed or locked photo is not part of the library the person is moving |
| Google: `people[].name` | no face box; named people come only through face regions (`INTERFACE.md` section 6) |
| Immich: tags, ratings, stacks, duplicate groups, activity and comments, shared links, partners, memories | not in the O8 list of fields (times, albums, favourites, descriptions, locations; named people through face regions); ratings contradict the owner's "favourites, not ratings" rule |
| Immich: city, state, country, thumbnails, face and OCR results, search embeddings | derived data: we compute our own, from the same photo, with both encoders |
| Immich: `hidden` and `locked` assets | the person hid them on purpose; listing needs another login; the importer does not touch them |
| Immich: trashed assets | the person deleted them |

## Findings

1. Google's Takeout JSON has no official schema. Every field name here rests on the open tools' documentation
   (three independent pages agree on `photoTakenTime`, `geoData`, `geoDataExif`, `description`, `title`,
   `people`, and the booleans), and none of it on Google. Two fields (`favorited`, `archived`) are documented
   by one tool and one explainer; the importer must treat a missing or unknown field as "no information".
2. The date to use is `photoTakenTime`, never `creationTime`; the time zone is not in the file, so L-IM
   needs the zone from the photo's EXIF, then from the position, then writes an unknown offset.
3. Matching is the hard part of Takeout, not reading the fields: six name forms, a 51-character cap, a
   translated `-edited` suffix, copies of one photo in many folders and archives split apart. The rules above
   fail closed (an ambiguous match is a reported non-match).
4. Immich v3.4.2 can be read completely through its API with one list call (`search/metadata`) plus one
   call per album, one per page of people and one per original; the album record carries no assets, so a
   reader that expects them gets nothing.
5. An Immich API key with five read permissions is enough; nothing writes to Immich.

## Open issues

- No real Takeout sample under an open licence was found. The `.zip` that EK9 builds follows this note's
  pages; it cannot prove that Google's current exports look like them. The first run on a person's real
  export is the real test, with the report of matched, unmatched and skipped counts as its output.
- The place of Archive, Locked folder and Live Photo video files in the folder tree is not stated by any
  page read; the stem rule for Live Photos is inferred.
- Album `metadata.json` fields other than the title are unknown (FolioSort lists only the title).
- Immich: cursor stability during a run, the default `visibility` of the search, what `timeZone` holds and
  the faces call's parameter are not stated in the OpenAPI file. The page on creating an API key was not
  read. A short live check on a v3.4.2 server settles all four.
- `place_corrected` takes `source` of `user`, `gpx` or `track` only (`claim_builders_library_meta.py:39-47`);
  an import's place is none of these. The existing sidecar import writes under an `import:` actor so that a
  person's later edit beats it and the undo withdraws it. L-IM should follow that pattern (an actor per
  import kind), which needs the coordinator to confirm that "through the existing builders" in
  `INTERFACE.md` section 6 allows a builder with an import actor next to the existing ones.
- Whether the product's ingest route answers a byte-equal copy with the existing photo's id, which the
  album union rule needs, is not read here (it belongs to the L-IM card).

## Reproduce

```bash
# the field and call tables of the Immich section come from one file; no network after the download
mkdir -p .claude/tmp/c9-rn9 && cd .claude/tmp/c9-rn9
curl -sL -A "op-research-note/1.0" -o immich_spec_v342.json \
  https://raw.githubusercontent.com/immich-app/immich/v3.4.2/open-api/immich-openapi-specs.json
../../../.venv/bin/python -I - <<'PY'
import json
s = json.load(open('immich_spec_v342.json'))
print(s['info']['version'])
for p in ('search/metadata', 'albums', 'albums/{id}', 'people', 'assets/{id}/original', 'faces'):
    for m, o in s['paths']['/' + p].items():
        print(p, m, o['operationId'], o.get('x-immich-permission'))
print(sorted(s['components']['schemas']['AlbumResponseDto']['properties']))
print(s['components']['schemas']['SearchAssetResponseDto']['properties'].keys())
PY
```

The Takeout part is page reading; the URLs are in Setup. The note's own checks:
`.venv/bin/python scripts/docs/check_docs_vs_code.py --only docs/research/import_takeout_immich.md`.

## Decision for L-IM

Build the importer to the two tables above. Takeout first: unpack all archives, match with the six rules
in order, write claims through the import-actor pattern (time from the file's offset, then the position's
zone, then unknown; place from `geoDataExif` before `geoData`; caption, favourite, archived; albums from
folders other than `Photos from YYYY`), skip Trash and trashed, report every count. Immich second: API key,
`search/metadata` with `cursor`, one call per album, originals with `edited=false`. People only when
face boxes exist (L-FR). Everything in the "not imported" table stays out.
