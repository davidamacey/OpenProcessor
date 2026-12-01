# Offline points of interest: which data set names a photo's place down to a venue (RN9a, 28 Nov 2026)

Question (row E8): is there an offline data set of points of interest (cafes, parks, museums, stations) and
house numbers that (1) we may ship or offer under our AGPL licence, (2) fits a home server, and (3) names the
place of a photo on the 2,000 geotagged public photos? The note ends with **adopt** or **not adopted**; its
last section is what lane L-PL starts from.

Date 28 Nov 2026. Base `1a4dc4642` (`int/ch8`). No GPU, no Docker, no test suite, no product code. Host: 48
cores, 503 GB RAM, load average 11 to 31 during the runs (other sessions were running), so every time below is
indicative. Probes: DuckDB 2.0.1, pyarrow 26.0.1, pyosmium 4.3.2 and PostgreSQL 16.2 (an embedded build, not the
PostgreSQL 18 of the product: the `point` type, the GiST operator class and `<->` are the same documented
features, the numbers can differ), all in throw-away environments under `.claude/tmp/c9-rn9/`, none in the
repository environment. Downloaded data lives in the folder `$DATA` (a scratch folder on the data drive, named `c9-rn9`; sizes in Setup).

## Setup

What exists today: GeoNames `cities500` (towns above 500 inhabitants), admin names and country outlines, loaded
into `geo_places` (`src/db/models/library.py:328-347`) with a GiST index on `point(lon, lat)`; the place job
finds the nearest town by `<->` in one statement per batch of 1,000 and falls back to the country outline
beyond 100 km (`src/services/library/places.py`, `src/db/repos/library_places.py`). GeoNames is credited under
CC BY 4.0 (`ATTRIBUTION.md`). Immich reverse-geocodes city, state and country from GeoNames in its database
([docs.immich.app, reverse geocoding](https://docs.immich.app/features/reverse-geocoding), read 28 Nov 2026);
its [roadmap](https://immich.app/roadmap) lists "Reverse geocoding v2: house number accuracy and points of
interest" as "Soon", without saying which data it will use (the page carries no date; its latest dated entry is
7 Oct 2026). Owner answer of 28 Nov: a permissively licensed set by default; an OpenStreetMap-based file only as
a download the person chooses.

The 2,000 public photos: a folder of 2,000 geotagged public photos with their published positions
(`pin.tsv`, `MANIFEST.json`), 132 countries, about 39 per country for the largest. 1,488 distinct positions at
three decimals, so many photos share a pin (a city centre, a viewpoint). Positions are the uploaders' own, not
GPS tracks: the photo is often not at the pin. This bounds every hit rate below.

Data downloaded and left on disk, all under `$DATA/`:

| Folder | What | Size |
|---|---|---|
| `geonames/` | `allCountries.zip` and its unzipped `allCountries.txt` (13,484,574 rows), GeoNames dump of 28 Nov 2026 | 422.6 MB zip, 1.79 GB text |
| `overture/places/` | Overture places of release 2026-11-18.0 within about 1.5 km of each photo (HTTP range reads, 1,403 tiles of 0.05 degrees; 2,861,446 distinct rows) | 152 MB |
| `overture/addresses/` | the same for the addresses theme (4,962,489 distinct rows) | 128 MB |
| `overture/ch_places.parquet` | places of the Switzerland bounding box (one country) | 44 MB |
| `osm_ch/` | Geofabrik Switzerland extract of 28 Nov 2026 and the node index of the parse | 552 MB pbf plus index |
| `pg/` | the throw-away PostgreSQL data directory and the two CSV files loaded | about 430 MB |

## Method

Candidates, each from its own licence and download pages: Overture Maps places and addresses; OpenStreetMap
extracts; GeoNames' larger dumps; and what Immich plans.

Per candidate: licence and duty; download and loaded size for the world and for one country; load time into
PostgreSQL with the built-in `point` type and a GiST index on `point(lon, lat)` (no PostGIS); for the 2,000
photos, the share with a named point within 100 m and within 1 km (haversine distance, exact, by 0.02-degree cells
and a 7 by 7 neighbour join so no point inside 1 km is missed); and a hand check of 50 names. **The vision
judge is me, the model writing this note, looking at each photo next to the name and its class** on contact
sheets (`.claude/tmp/c9-rn9/sheet_*.jpg`, `lsheet_*.jpg`; copied to the scratch folder `probes/`). Each name
gets one of three words: *right* (the photo plainly shows that place or that kind of place), *wrong* (the
photo plainly shows something that cannot be at that name: an elephant at a barbershop), *unverifiable* (nothing
in the picture confirms or contradicts it). The judge is one model, one pass; treat the shares as a guide to
size, not a precision. The 50 are the first 50 of the candidate photos ordered by a hash of the photo id
(seeded, repeatable).

An Overture point counts when it has a name, is not `permanently_closed` and has `confidence` at or above 0.5.
"Landmark classes" is a list of `taxonomy.primary` values (see Findings 3 for the list) chosen after the first
hand check, from the 30 or so classes that name a place people photograph rather than a business.

## Results

### Licences

| Candidate | Licence | Duty | Source |
|---|---|---|---|
| Overture places | no theme-level licence; the sources are CDLA Permissive 2.0 (Meta, Microsoft, PinMeTo and others), Apache-2.0 (Foursquare, with a NOTICE file), CC0-1.0 (AllThePlaces). In the place-and-photo pairs within 1 km (a place near two photos counts twice), `sources[].license` was CDLA-Permissive-2.0 (5.89 million source entries), Apache-2.0 (146,098) and CC0-1.0 (30,746): no ODbL | CDLA: pass on the agreement text with shared data, no attribution, no share-alike, results (models) unrestricted ([CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/)); Apache-2.0: licence text and NOTICE; the Overture page asks for "Overture Maps Foundation, overturemaps.org" and the access date in publications | [Overture attribution page](https://docs.overturemaps.org/attribution/) (updated 15 May 2026, read 28 Nov 2026) |
| Overture addresses | varies by source; "all carry permissive open licenses" but with source-specific terms (for example CC BY 4.0 credits and "Distributed by OpenAddresses") | per source: a credit line per country source | same page |
| Overture base, buildings, divisions, transportation | ODbL (OpenStreetMap) | share-alike on the database | same page |
| OpenStreetMap extracts | ODbL 1.0 | credit "OpenStreetMap contributors"; share-alike when a derived database is made; the OSMF guideline treats a collection of names and coordinates that systematically gathers nearly all features of a type over a city-sized area as a substantial extract, so a loaded POI table is a derived database ([copyright page](https://www.openstreetmap.org/copyright), [geocoding guideline](https://osmfoundation.org/wiki/Licence/Community_Guidelines/Geocoding_-_Guideline)) | read 28 Nov 2026 |
| GeoNames `allCountries` | CC BY 4.0 (its readme); "credit to GeoNames with a link" | credit | [readme](https://download.geonames.org/export/dump/readme.txt), [export page](https://www.geonames.org/export/) |

### Size, load and speed

Overture, release 2026-11-18.0 (names, counts and sizes below were read on 28 Nov 2026): the places theme is 16
Parquet files, 12.05 GB (S3 listing of `theme=places`); 90,295,748 places (the release notes say the same
number), of which 71,683,917 have confidence 0.5 or more and are not closed (counted by a query over the
`confidence` and `operating_status` columns). The addresses theme is 64 files, 27.69 GB, 475,239,461 addresses
(release notes). A query with a bounding box reads only the row groups it needs (the files are spatially sorted: 512
row groups of about 10,000 rows in the one file I inspected); fetching the neighbourhood of all 2,000 photos took
1,553 s on the loaded host and wrote 152 MB. The whole of Switzerland's bounding box (1,107,859 rows, of which 1,053,499
are named and open) took 24 s and wrote 44 MB.

Landmark classes only: **4,417,512 places in the world** (4.9 per cent of all places; confidence 0.5 or more, open;
a query over `taxonomy.primary`, `confidence`, `operating_status`).

PostgreSQL 16.2, `point(lon, lat)` with a GiST index, one table `(id bigint, name text, cat text, lat, lon)`:

| Set (rows) | CSV | COPY | `CREATE INDEX ... USING gist` | heap | index | nearest point per photo |
|---|---|---|---|---|---|---|
| Overture, Switzerland bounding box, named and open (1,053,499) | 89.6 MB | 2.1 s | 3.6 s | 103.9 MB | 71.0 MB | 6.4 ms |
| GeoNames, Switzerland, classes S, L and P (66,356) | 3.1 MB | 0.1 s | 0.2 s | 5.3 MB | 4.5 MB | 6.6 ms |

The nearest-point time is the mean over the 39 Swiss photos of a `psql` call that spawns a process each time,
so it is an upper bound; the plan is an index scan (`Index Scan using ...pt ... Order By: point(lon, lat) <->
...`) for both. Extrapolation, not measured: at 98.7 bytes of heap and 67.3 bytes of index per row the whole
Overture places theme (90.3 million rows) would be about 8.9 GB of heap plus 6.1 GB of index, 15 GB loaded, with a
GiST build that no longer fits in memory; the landmark subset (4.42 million rows) about 0.44 GB plus 0.30 GB,
**about 0.73 GB loaded**, a COPY of the order of 10 s and an index build of the order of 20 s on this host (a linear
guess from the Swiss run; the gate measures it). GeoNames `allCountries` (13.48 million rows, 8.28 million of them
classes P, S and L): 422.6 MB download, 1.79 GB unzipped; loaded about 0.66 GB heap plus 0.56 GB index for those three
classes (the Swiss ratio times 125, extrapolated). OpenStreetMap: the planet file is 96.07 GB (26 Nov 2026), the
Switzerland extract 552.3 MB; named point-of-interest features in the Swiss extract (amenity, tourism, shop,
leisure, historic, office, craft, man_made, and railway and public-transport stops): 293,660, 180,691
distinct names; parsing took 292 s with pyosmium (all features of the file, on the loaded host).

### Hit rates on the 2,000 photos

Share of the 2,000 photos with at least one named point within the radius (counts in brackets):

| Source and filter | within 100 m | within 1 km |
|---|---|---|
| GeoNames, any feature of any class (the dump of 28 Nov) | 33.7 % (674) | 83.4 % (1,668) |
| GeoNames, class P (towns, already loaded as `cities500`) | 10.3 % (205) | 58.7 % (1,173) |
| GeoNames, class S (spots, buildings, venues, stations) | 22.7 % (453) | 57.1 % (1,141) |
| GeoNames, class S or L (parks, areas) | 23.6 % (472) | 59.2 % (1,183) |
| GeoNames, venue-like feature codes (REST, HTL, MUS, RSTN, CH, CSTL, THTR, LIBR, MALL, MKT, STDM, ZOO, AIRP, PRK, MNMT and others) | 21.2 % (423) | 51.3 % (1,025) |
| Overture places, any named open place | 67.9 % (1,358) | 88.5 % (1,769) |
| Overture places, confidence 0.5 or more | 66.4 % (1,328) | 88.0 % (1,759) |
| Overture places, confidence 0.8 or more | 57.6 % (1,151) | 82.8 % (1,656) |
| Overture places, confidence 0.9 or more | 43.3 % (866) | 71.0 % (1,420) |
| Overture places, venue-like classes (restaurants, hotels, parks, worship, museums, plazas, historic sites and similar), confidence 0.5 or more | 54.2 % (1,083) | 80.7 % (1,613) |
| **Overture places, landmark classes, confidence 0.5 or more** | **39.4 % (787)** | **75.9 % (1,518)** |

Landmark classes by radius (confidence 0.5 or more): 50 m 566 (28.3 %), 100 m 787 (39.4 %), 250 m 1,097 (54.9 %),
500 m 1,307 (65.4 %), 1 km 1,518 (75.9 %).

The 39 Swiss photos, one country with the three sources side by side:

| Source (Switzerland) | within 100 m | within 1 km |
|---|---|---|
| Overture places, any named open place, confidence 0.5 or more | 30 of 39 | 38 of 39 |
| OpenStreetMap, named point-of-interest features (my filter above) | 23 of 39 | 37 of 39 |
| GeoNames, classes S and L | 15 of 39 | 35 of 39 |

One country of 39 photos is a small sample; it says the three sources rank the same way on it (Overture above
OpenStreetMap above GeoNames), nothing more. Overture and OpenStreetMap also differ in what the filter lets in
(Overture carries every business; the OSM filter carries stops and shops too).

Which sources supplied the Overture places within 100 m of a photo (a photo can have several): Meta 1,229,
Microsoft 574, AllThePlaces 546, Foursquare 535, BrightQuery 253, Uberall 202, PinMeTo 112, DAC 50, Overture
signals 27, OpenTravel 13 (of 1,358 photos with a place).

### The hand check

Fifty photos whose **nearest venue-like class within 100 m** was found (the first set), and fifty whose **nearest
landmark class within 100 m** was found (the second set), each in hash order.

| Set (class filter) | right | wrong | unverifiable |
|---|---|---|---|
| 1: venue-like classes (restaurants, hotels, barbers by a loose substring match, parks and others) | 11 (22 %) | 20 (40 %) | 19 (38 %) |
| 2: landmark classes | 14 (28 %) | 8 (16 %) | 28 (56 %) |

Set 1's *wrong* are businesses beside a scenic picture: a barbershop for an elephant, a library for a bear cub,
a real-estate office for a duck, a bar for a cat, a gas station for a flower. Set 2's *right*: Yellowstone
National Park, Guincho Beach (Cascais), Hoher Kasten (a mountain station for an alpine view), Lake Vidraru, Blyde River
Canyon, a zoo for zebras, a botanical garden for a cactus house, Ilha Waiheke, Showa Kinen Park, Cataratas Ouzoud,
St Mary's Cathedral, Dead Vlei, Al Qudra Desert and Spelga Dam. Set 2's *wrong* (8): an equestrian statue for an
aerial of the sea, a temple for a rock on white, a theatre for a fox, a market for sea foam, a cave site for a ship's
rail, a Kingdom Hall for ferns, a gallery for the aurora, a museum for lilac flowers. In both sets about half the
photos are close-ups or landscapes with no sign of any place, so *unverifiable* is the honest majority. Some
names are not readable to me (a Chinese name rendered as boxes); those are in *unverifiable* unless the picture
settled them (the Taipei skyline counts as plausible only).

### House numbers: Overture addresses

The addresses theme (release 2026-11-18.0; 64 files, 27.69 GB; 475,239,461 addresses in the world). Rows within 1.5 km
of the photos: 4,962,489 distinct, of which 4,808,887 have a house number and 4,939,396 a street. Photos with an
address that has a number within a radius: 25 m, 292 (14.6 %); 50 m, 447 (22.4 %); 100 m, 582 (29.1 %); 1 km, 858
(42.9 %). Coverage is uneven: of the 39 photos per country in the largest groups, Great Britain and China had **no**
numbered address within 100 m, Germany 10, Austria 20, Switzerland 21, Brazil 30. The sources are national and
regional registers (names such as `pt/countrywide`, `BAG Light`, `mx/countrywide`, `ČÚZK`, the Czech register) with their own
credits. Hand check: none (a house number is a fact about a point, and the photo does not show it).

## Findings

1. **Overture places is the only candidate that clearly names venues**: 67.9 % of the 2,000 photos have a named,
   open place within 100 m, against 22.7 % for GeoNames spots and 10.3 % for the town already loaded. The 100 m
   figure is a ceiling set by the pins, not the data: positions are often a city centre or a viewpoint.
2. **Naming a business is wrong often, naming a landmark is not.** Of the nearest venue-like places 40 % were
   plainly wrong for the picture; restricted to landmark classes (parks, beaches, historic sites, museums, places of
   worship, stations, lakes, waterfalls and the like) the wrong share fell to 16 % and the right share rose to 28 %,
   while 39.4 % of the 2,000 photos still have one within 100 m. The product should show it as "near
   <name>", never as the photo's subject.
3. **Landmark classes** used: `historic_site`, `park`, `national_park`, `beach`, `monument`, `mountain`, `lake`,
   `waterfall`, `bridge`, `botanical_garden`, `zoo`, `aquarium`, `amusement_park`, `public_plaza`, `train_station`,
   `metro_station`, `airport`, `stadium_arena`, `soccer_stadium`, `island`, `pier`, `marina`, `nature_reserve`,
   `hiking_trail`, `art_gallery`, `theatre_venue`, `castle`, `lighthouse`, `observation_deck`,
   `landmark_and_historical_building`, every class ending in `museum` or `place_of_worship`. The list was written
   from the class names in the nearby rows plus a few obvious landmark classes; the classes with no hit in the
   sample are not validated by this note. World count 4,417,512.
4. **Licence fit.** All sources of the places theme in the nearby rows are CDLA-Permissive-2.0, Apache-2.0 or
   CC0-1.0: no share-alike, no attribution duty beyond passing on the agreement text and, for Foursquare's rows,
   Apache-2.0's notice. The `NOTICE.txt` of Foursquare's rows that the Overture page links was **not read**; L-PL reads
   it before shipping a file with those rows. OpenStreetMap data is ODbL; its loaded POI table is a derived
   database, so share-alike applies to that table, not to the photos or to our code: acceptable as a download the person
   chooses, not as a default.
5. **Fit.** The whole places theme (12.05 GB to download, about 15 GB loaded) is too much for a default home
   install; the landmark subset (4.42 million rows) loads to about 0.73 GB (extrapolated) and every nearest-point
   read is an index scan on the same GiST pattern the towns use, with no PostGIS.
6. **GeoNames `allCountries`** is smaller and simpler (422.6 MB, CC BY 4.0, same loader family) but names a venue
   within 100 m for only 22.7 % of the photos, and of the 472 photos with a class S or L hit within 100 m, 297 had a hotel (feature code HTL) there, the
   most frequent code; it is the fallback, not the answer.
7. **OpenStreetMap** is competitive on the Swiss sample (23 of 39 against Overture's 30) but is share-alike, 96 GB for
   the planet, and needs a parse of the full file (292 s for one country on this host). Keep it as the optional
   download the owner named; do not build it now.

## Open issues

- The hand check is one model's judgement of 100 photos on one seed; a second seed and a human pass at the gate
  would tighten it. Many names are not legible to me.
- Positions are published pins: the true hit rate on photos from a camera's GPS is unmeasured (set P would
  measure it, as numbers only).
- Loaded size and load time for the landmark subset and for the world are extrapolations from a Switzerland run on
  PostgreSQL 16.2; the gate measures them on 18.
- Foursquare's NOTICE file and the per-country credits of the addresses theme were not read.
- Overture ids are text (GERS) ids; `INTERFACE.md` gives `geo_points` an integer `point_id` and no column for the
  source id, so a re-load replaces the whole table by dataset version; a stable id would be needed only for a
  future delta update. The loader may keep the GERS id outside the table (not needed now).
- Overture refreshes monthly; a loaded set is a pinned release (`dataset_version` carries it).

## Reproduce

All probes are short scripts in `.claude/tmp/c9-rn9/` (not committed; copies in
`$DATA/probes/`), each run with `nice -n 10` and a `timeout`, in a throw-away environment
holding duckdb, pyarrow and pyosmium (not the repository's). The steps:

```bash
# 1. Overture sizes: the public bucket listing (no tool needed)
curl -s "https://overturemaps-us-west-2.s3.amazonaws.com/?list-type=2&prefix=release/2026-11-18.0/theme=places/"
# 2. Overture rows near the photos: duckdb httpfs, region us-west-2, one query per 0.05-degree cell,
#    bbox.xmin/bbox.ymin predicates so row groups are skipped (fetch_overture.py places|addresses)
# 3. GeoNames: https://download.geonames.org/export/dump/allCountries.zip, then gn_hits.py (cell join, haversine)
# 4. OSM: https://download.geofabrik.de/europe/switzerland-latest.osm.pbf, then osm_ch.py (pyosmium, named POI features)
# 5. Hit shares and classes: ov_hits.py, ov_cat2.py, ov_land.py; hand-check sheets: sheets.py <parquet> <prefix> 50
# 6. Load: pg_load.py (initdb, \copy, create index ... using gist (point(lon, lat)), nearest by <-> LIMIT 1)
# 7. World count: world_count.py
```

Raw outputs: `gn_hits.json`, `ov_hits.json`, `ov_cat2.json`, `ov_land.json`, `pg_load.json`, the near-pair parquet files and the
contact sheets, in `$DATA/probes/`. Checks of this note: `.venv/bin/python
scripts/docs/check_docs_vs_code.py --only docs/research/offline_points_of_interest.md`.

## Decision for L-PL: **adopt**

**The data set.** Overture Maps **places** theme, release `2026-11-18.0` (schema v2.0.0), restricted to the landmark classes
of Finding 3, names present, `operating_status` not `permanently_closed`, `confidence` 0.5 or more: **4,417,512 rows**
in that release. `dataset_version` carries `overture-<release>`; a new release is a new version and replaces the
table whole (INTERFACE: `geo_points`, GiST on `point(lon, lat)`, `photo_places.point_id`).

**Licence and duty.** Sources CDLA-Permissive-2.0, Apache-2.0 and CC0-1.0. The delivered file carries the CDLA text and
Apache-2.0's text and notice for Foursquare's rows; `ATTRIBUTION.md` gets one entry naming the Overture Maps
Foundation, the theme and release and the three licences. L-PL reads Foursquare's `NOTICE.txt` first (not read here).

**Loader's source.** A maintainer script, run once per release outside the app (it needs DuckDB, which does not enter the app
image), writes the filtered rows as `points-<release>.csv.zst` (columns: name, kind, lat, lon, country where the place
has one) with a checksum; `src/services/library/points_fetch.py` (standard library only, like the GeoNames fetch) downloads it and
`src/services/library/points_load.py` loads it with `COPY` into `geo_points`, then builds the GiST index. Source of
the file: the Overture bucket (`s3://overturemaps-us-west-2/release/<release>/theme=places/type=place/`, public, no
account). The compressed size of the file was **not measured** (the uncompressed CSV is about 85 bytes per row,
so about 375 MB for 4.42 million rows).

**Size.** About 0.73 GB loaded (heap 0.44 GB plus GiST 0.30 GB), extrapolated from 1,053,499 rows measured at
103.9 MB plus 71.0 MB. L-PL stops and reports when its loaded size is more than 20 per cent above 0.88 GB.

**Default.** A download the person chooses, **not shipped in the image** and off until chosen (the product works with
towns only, as today); the installer and the settings page offer it with its size. Reasons: the data changes monthly,
and the file is hundreds of megabytes. The owner's answer (permissive data by default, OpenStreetMap only as a
chosen download) is met: this is the permissive set, offered pre-selected in the installer and in settings. A country subset is part of the fetch (the
`country` column), because most people need one or two countries.

**Display rule.** The photo's place gains "near <name>" at the nearest landmark point within **100 m**, only under the
location policy `store` (never `store_coarse` or `drop`), never as the photo's subject. A point beyond 100 m is
not shown.

**Gate bar for L-PL (`<kit> --row places`), on the 2,000 public photos and the same release:**

| Measure | Bar | Measured here |
|---|---|---|
| Photos with a point within 100 m | at least 35 % (700 of 2,000) | 39.4 % (787) |
| Photos with a point within 1 km | at least 70 % (1,400 of 2,000) | 75.9 % (1,518) |
| Hand check, 50 seeded names, wrong | at most 10 of 50 | 8 of 50 |
| Hand check, 50 seeded names, right | at least 10 of 50 | 14 of 50 |
| Loaded size of the world file | at most 0.88 GB | about 0.73 GB (extrapolated) |
| Load of the world file (copy and index), PostgreSQL 18 | at most 5 minutes | not measured (about 30 s guessed) |
| Nearest point per photo, one statement per 1,000 photos | an index scan, at most 15 ms per photo | 6.4 ms per photo including a process start, one country |

**Not adopted, and why.** *House numbers* (the addresses theme): 27.69 GB to download for 475 million rows, per-source
credits by country, and no numbered address within 100 m for any of the 39 photos of Great Britain or of China; a later
round can offer it per country. The place line still ends at a venue or a town, so row E8's house-number half is not
delivered by this chapter and the chapter file must say so. *OpenStreetMap-based points*: ODbL, share-alike on the
loaded table, a 96 GB planet; only if the owner asks for it as a separate download. *GeoNames `allCountries`*:
weaker (22.7 % within 100 m, mostly hotels). *Overture places as a whole* (all classes): 15 GB loaded and 40 % wrong
names on the hand check.
