# Chapter 10 public sets (RQ0)

Measured 2026-11-29 on lane `lane/c10-rq0`, commit 08685ffaf, host load average about 10 (shared, fetch only; no GPU,
no model run). Every set is public data fetched by a script in `scripts/datasets/` and pinned by a manifest in
`scripts/datasets/manifests/`. Files live in a local scratch folder; each registered set also has a
verified second copy on network storage (the restore check printed OK for every one). Photos are never committed, only pins.

## Setup

| Set | Fetcher | Pin |
|---|---|---|
| utility_kinds_openimages | `fetch_utility_kinds.py openimages` | `manifests/utility_kinds_openimages.json` |
| utility_kinds_rico | `fetch_utility_kinds.py rico` | `manifests/utility_kinds_rico.json` |
| dogfacenet | `fetch_pet_reid.py` | `manifests/dogfacenet.json` |
| plantnet_subset | `fetch_lookup_sets.py plantnet` | `manifests/plantnet_subset.json` |
| gldv2_subset | `fetch_lookup_sets.py landmarks` | `manifests/gldv2_subset.json` |
| xm3600 | `fetch_xm3600.py` | `manifests/xm3600.json` |
| commons_events | `fetch_commons_events.py events` | `manifests/commons_events.json` |
| commons_leak | `fetch_commons_events.py leak` | `manifests/commons_leak.json` |

Terms of every source are recorded in `manifests/ch10_terms.json`. Fetcher tests:
`tests/research_scripts/test_fetch_ch10_sets.py`.

## Method

Each fetcher selects, downloads and hashes the files, then writes a pin (file hash, author, title, licence, source URL).
Event groups are the files of one uploader on one EXIF day inside one set of Commons categories. The leak set is the
same grouping per named public person or artist. A set is "fit" when its picture licence allows use for fitting
(training or calibrating a threshold); "numbers only" means measurements may be published but no weight or threshold
fitted on it is shipped. Counts below are read from the pins.

## Results

| Set | Files | Size | Licence | Fit |
|---|---:|---:|---|---|
| utility_kinds_openimages | 8,797 | 2,349 MB | CC BY (Open Images) | yes |
| utility_kinds_rico | 1,000 | 116 MB | see terms record | numbers only |
| dogfacenet | 8,364 | 151 MB | Zenodo says CC BY 4.0; picture terms unclear | numbers only |
| plantnet_subset | 200 | 21 MB | per-image CC BY-SA | no |
| gldv2_subset | 100 | 41 MB | per-image terms differ | no |
| xm3600 | 3,319 of 3,600 | n/a | captions CC BY 4.0, pictures CC BY 2.0 | yes |
| commons_events | 8,478 files (8,479 on disk with the pin) | 3,073 MB | per file, mixed | on CC0, PD, CC BY only |
| commons_leak | 653 pinned, 643 unique | n/a | per file CC0, PD, CC BY, CC BY-SA | on CC0, PD, CC BY only |

### utility_kinds_openimages, photos per label

Whiteboard 1,500; Television 1,500; Screenshot 1,500; Computer monitor 1,500; Poster 1,500; Document 520; Presentation 403;
Receipt 436; Arcade game 191 (all that exist). A photo can carry several labels, so the sum exceeds 8,797.

### commons_events, groups and files per kind

| Kind | Groups | Files |
|---|---:|---:|
| beach_day | 60 | 574 |
| birthday | 30 | 286 |
| camping | 21 | 201 |
| christmas | 60 | 527 |
| concert | 42 | 357 |
| dinner | 60 | 584 |
| festival | 60 | 607 |
| fireworks | 60 | 606 |
| graduation | 60 | 628 |
| hiking | 55 | 530 |
| parade | 60 | 629 |
| party | 60 | 598 |
| picnic | 27 | 227 |
| sightseeing | 35 | 328 |
| sports_match | 36 | 341 |
| swimming | 58 | 568 |
| wedding | 60 | 618 |
| winter_sport | 30 | 269 |
| Total | 874 | 8,478 |

Licence mix of the event files (top): CC BY-SA 4.0 3,522; CC BY 2.0 1,384; CC BY-SA 3.0 951; Public domain 710; CC BY-SA
2.0 555; CC0 541; CC BY 4.0 494; CC BY 3.0 229. The share on CC0, PD or CC BY is the fit pool.

### commons_leak, groups and files per identity

| Identity | Groups | Files | Unique photos |
|---|---:|---:|---:|
| Caroline Kennedy | 8 | 94 | 94 |
| Ewa Kopacz | 4 | 43 | 43 |
| Frei Otto | 8 | 93 | 91 |
| Fumio Kishida | 8 | 73 | 73 |
| Helle Thorning-Schmidt | 7 | 81 | 81 |
| Niki de Saint Phalle | 7 | 86 | 86 |
| Queen Mary of Denmark | 7 | 84 | 76 |
| Roberta Metsola | 8 | 99 | 99 |
| Total | 57 | 653 | 643 |

Licences: CC BY 2.0 166; Public domain 128; CC BY-SA 2.0 84; CC BY 4.0 72; CC BY-SA 4.0 64; CC0 51; CC BY-SA 3.0 50; CC BY 2.5 dk 38.

## Findings

- The events stop rule (fewer than 20 groups for more than half of the kinds) is not triggered: all 18 kinds have at
  least 21 groups (camping is the lowest). RQ7 keeps its scope. Six kinds are below 40 groups.
- XM3600 is short: 3,319 of 3,600 photos (92.2 percent). 281 photos failed with Flickr HTTP 429 (rate limit) and are
  flagged missing in the pin; they are not substituted. Results on it cover the 3,319 present photos only.
- commons_leak is thin: each identity has 4 to 8 groups, below the 40-group target; Ewa Kopacz has 4 groups and 43
  photos. Per-identity statements must carry that. 10 files repeat across groups (643 unique of 653).
- Pl@ntNet states CC BY 4.0 on its record but its per-image licence is CC BY-SA, so it is numbers only. GLDv2 comes
  from train because it has no labelled validation split.
- Two photo titles tripped the naming scan; narrow allowlist entries (title text only, with a reason) were added for
  them, three more for the events pin (a plate and a motorcycle photo title and file name).

## Open issues

Owner actions, none started:

- Kaggle login for the cat identities (`timost1234/cat-individuals`, 11.2 GB, CC BY 4.0).
- Licence request to the authors of PEC (numbers only until answered).
- Dogs-World: 73.8 GB, over the size cap, needs a Kaggle login.
- LPM refused: slide images are not distributed (metadata and YouTube links only).
- 281 XM3600 photos could be retried later when the Flickr limit resets.

Decision: RQ0 closes with eight registered public sets (XM3600 at 92.2 percent) and the events stop rule not triggered, so RQ7 keeps its scope; cats, PEC, Dogs-World and LPM wait on the owner actions above.

## Reproduce

```bash
.venv/bin/python scripts/datasets/fetch_utility_kinds.py openimages --out <dir> --work <dir> --manifest scripts/datasets/manifests/utility_kinds_openimages.json
.venv/bin/python scripts/datasets/fetch_xm3600.py --out <dir> --manifest scripts/datasets/manifests/xm3600.json
.venv/bin/python scripts/datasets/fetch_commons_events.py events download --out <dir> --manifest scripts/datasets/manifests/commons_events.json
.venv/bin/python scripts/datasets/fetch_commons_events.py leak download --out <dir> --manifest scripts/datasets/manifests/commons_leak.json
.venv/bin/python -m pytest tests/research_scripts/test_fetch_ch10_sets.py -q --no-cov
```

Raw logs are in a local scratch folder outside the repo; the other fetchers take the same arguments as shown by `--help`.
