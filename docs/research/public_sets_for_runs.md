# Public sets for the chapter 3 runs (run R0)

Decision: use `openalpr_endtoend` for R7, `genki4k` and `cew` for R5 (smile and eyes arms), `icc_displayp3` for R6, `utility_photos` for chapter 5 lane L-C5; `photo_series` is not available anywhere, so R4/R5 take their bursts from set P (`setp_bursts`) and `heic_sample` is the 400 HEIC files of the private library sample (owner ruling, 18 November).

Date: 18 November 2026. Seed: not used (every selection is by sorted ID or by a pinned list).

## Register (written before anything was scored)

Question: which public sets that runs R4 to R7 and chapter 5 need are missing from the register, can
each be fetched with terms that allow research use, and what does each hold? And how many bursts of
several photos taken one after another does set P hold?

Data: the register at `artifacts_local/datasets/REGISTRY.md` (not tracked). Sets already registered
and reused instead of fetched: `eval_faces` (LFW, CALFW, CPLFW), `datasets_cache` (the Open Images
image lists with `License` and `OriginalURL`), `set_p` (read only, counts only). Sets to add:
`photo_series`, `openalpr_endtoend`, `heic_sample`, `icc_displayp3`, `utility_photos`, `genki4k`,
`cew`.

Split and metric: none (this run counts and registers; it scores no method).

Bar: each set is registered only with a non-empty licence field and a pinned manifest; a set whose
terms forbid research use, or that needs a request form, is not fetched and is reported.

## Sets fetched and registered (all copied to the NAS and checked with `restore.sh`)

| Set | Source | Licence | Count and what it holds |
|---|---|---|---|
| `openalpr_endtoend` | github.com/openalpr/benchmarks, folder `endtoend`, pinned commit | AGPL-3.0 repository; image terms not stated; local only, numbers only | 444 photos each with a text file of plate text: br 114 (114 plates), eu 108 (108), us 222 (222); `usimages` (22 PNG, no text) unused; 121 MB |
| `icc_displayp3` | saucecontrol/Compact-ICC-Profiles, `DisplayP3-v4.icc`, pinned commit | CC0-1.0 | one 480-byte profile, ICC header checked |
| `utility_photos` | Open Images V7 validation and test, human-verified positives (Confidence 1), CC BY 2.0 images only | annotations CC BY 4.0; images CC BY 2.0 (each in `labels.csv`) | 457 label rows over 435 photos (22 photos carry two classes): Screenshot 150, Whiteboard 98, Document 150, Receipt 59. Screenshot plus Whiteboard is 248, so lane L-C5's 100 is met. 95 MB of images plus the 122 MB label files kept in `_cache` |
| `genki4k` | mplab.ucsd.edu/398, `genki4k.tar` (29,255,680 bytes) | none stated; acknowledgement "The MPLab GENKI Database" requested; local only, numbers only | 4,000 face photos, `labels.txt` line N = smile, yaw, pitch, roll (radians); 2,162 smiling; 3,416 with abs(yaw) at most 0.35 |
| `cew` | Closed Eyes in the Wild page of Xiaoyang Tan, second download (faces warped to 100 x 100) | research use only, not commercial (copyright 2014); local only, numbers only | 2,423 faces, all crops of 100 x 100 pixels: 1,192 closed (web), 1,231 open (LFW). The original-resolution download holds only the closed faces (32 to 1,800 px), so it was not used |

The CEW page timed out once and then answered; its three downloads are Google Drive links with no
form or email, so the Haiku fallback of the card was not needed.

## Photo Triage (`photo_series`): not available

Capture times: not known, the data could not be read. The paper page's download links lead to a
Princeton-only page (HTTP 401); the project host `phototriage.cs.princeton.edu` no longer resolves;
the only web-archive snapshot found is a hijacked page; the Kaggle mirror answers 404; no other mirror
was found. Owner ruling, 18 November: do not fetch it; bursts come from set P.

## HEIC sample (`heic_sample`): the private library sample

Public HEIC sets with a stated licence number fewer than 50 photographs (heic.fyi 29 procedural CC0
test charts; Nokia's conformance files, 63, state no licence; libheif's files are test data under
LGPL). Owner ruling: the HEIC sample is the 400 HEIC files of `private_lib_sample_v1` (841,619,851
bytes; sizes from 0.34 MB to 11.5 MB, median 1.86 MB). Counts and sizes only; not decoded or viewed.

## Burst counts: set P groups

Method: `scripts/research/count_setp_groups.py`, EXIF `DateTimeOriginal`, Make, Model and body serial
read from the headers only; a group is at least 3 photos of one camera whose neighbours in time
order are at most 10 seconds apart (the burst window of run R4).

- The registered 1,000-photo `set_p`: 1,000 with a capture time, 0 groups (same camera). Without the
  camera condition it held 2 groups of 3.
- The full set P source tree (265,588 JPEG photos in 23 folders, read only on the NAS): 265,295 with a
  capture time; **21,008 groups** holding 263,525 photos; group sizes 3 (1,908 groups), 4 (1,868),
  5 (1,735), 6 (1,792) and so on up to 203. The long chains are continuous shooting at sport events,
  so group size is not the number of near-identical frames; R4 and R5 must cut long chains.
- At least 300 groups exist, so the private list is registered as `setp_bursts` (21,008 groups, on
  the NVMe drive, mode 600). A vote for R7 (same plate over a burst) can be measured on these groups.

## Personal library: burst ids and Live Photo pairs

Method: `scripts/research/scan_privlib_bursts.py`, ExifTool tags only (Apple burst id and content
identifier from the maker notes, capture time, make, model); no picture was opened or viewed. Counts only;
the maps are private files on the NVMe drive (mode 600), registered as `privlib_bursts` and
`privlib_live_pairs`.

- 280,294 files scanned in 4,623 folders (none left, no unreadable line); 277,152 have a capture time.
- **Burst ids:** 7,198 files carry one; they form 645 groups, 622 of 3 or more, holding 7,178 photos in
  those groups. Most groups (522) hold 10 shots; the largest hold 177, 120 and 100.
- **No picked-photo tag exists in the files**, so the burst list cannot say which shot Apple marked as
  picked. R4 measures grouping against the burst ids; R5's best-shot judge stays on set P.
- **Live Photo pairs:** 50,979 still plus movie pairs by content identifier; 83 stills and 29 movies
  have no partner.
