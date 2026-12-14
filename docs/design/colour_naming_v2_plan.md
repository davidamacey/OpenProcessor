# Colour naming v2: plan (chapter 9, colour filter)

Status: **built; one check open** (checked 14 Dec 2026, `int/v080` at `b426208575`): rule `g_lch3` runs in the frame engine and `src/domain/colours.py`; the blind judge pass on fresh photos (section 2.4) is not recorded anywhere in the repository. Phase 2 plan, written by the research lane c9-colour2. Round 1 on 2026-12-03 (rule `e_lch2`);
round 2 on 2026-12-04 (rule `g_lch3`, the one to build; section 2). Built and merged: rule `g_lch3` is in
`src/domain/colours.py` (migration `0047_colour_strengths`). The text below is the plan as written. `g_lch3` still has to pass a blind judge pass on photos no judge
has seen (section 2.4). Section 9 says what to change if a colour fails.

## 0. The user's job and the gate

"Show me the red photos." The library's colour filter offers 11 basic colours. Asking for one must give
photos that clearly show that colour.

The gate is the ch9 Colour row (`artifacts_local/plan_hub/chapters/9_library_completeness.md` section 5,
lane card `chapters/9_lanes/L-COL_colour.md`): for at least 9 of the 11 colours, at least 0.80 of the first 50
photos served are judged to show that colour prominently.

The w10 run failed it. Over 12,000 COCO train2017 photos, with "unsure" counted as yes, only green (0.86),
orange (0.92) and white (0.92) passed. The rest scored: red 0.76, blue 0.66, black 0.64, pink 0.60,
purple 0.59, brown 0.58, grey 0.52, yellow 0.38.

## 1. Why the current rule fails

The research reproduced the engine's counts on the same 12,000 photos. Under today's rule it keeps 48 to 50
of the w10 first-50 for every colour except orange (43), so the reproduction is faithful. It found three
causes, in this order of weight.

1. **The list is served in library order, so the first 50 are a random draw from the members.** COCO files
   carry no capture time, so the timeline falls back to the photo key. The first 50 are then about as good
   as the rule's precision over all members, which is low:
   - on the 600-photo truth set, today's precision is black 0.54, grey 0.51, brown 0.52, blue 0.58,
     yellow 0.11;
   - a colour at 8% of the pixels qualifies, so a small accent counts.
2. **The naming table sends the wrong pixels to the wrong names.** It assigns every pixel to the nearest of
   the CSS prototypes in CIELAB. Among the photos the judges rejected:
   - pink was skin and peach: hue 20 to 35, chroma under 30, close to the `lightpink` and `pink`
     prototypes;
   - yellow was cream and beige: chroma about 42, against 56 for the accepted photos;
   - purple was dark navy: L about 24;
   - brown was warm beige and warm-lit rooms: L about 56, against 45 for the accepted photos;
   - grey was tinted, pale or snowy: chroma about 9.5 against 6.7. The `gainsboro` prototype (L 88) also
     takes off-white;
   - black was dim rather than black: L about 12.5 against 9.

   Every pixel gets one of the 11 names, so muted pixels are always counted toward some hue.
3. **Size is the whole picture's.** A colour in the subject counts the same as the same area at the edge of
   the frame.

The script `scripts/research/colour_names/judged_stats.py --model current` prints these statistics. It
reads the first-pass verdicts and the photo ids of the w10 folder, matched back to their files by
`scripts/research/colour_names/match_judge.py`; all 549 matched, with no doubtful match.

## 2. The chosen rule: `g_lch3` (round 2)

Round 1 proposed `e_lch2`. Two blind judges scored its ranked first 50 (unsure counted as yes):

- passed: black 0.98, white 0.92, grey 0.98, green 0.96, yellow 0.88, blue 0.96, red 0.80;
- failed: orange 0.72, purple 0.68 (all 31 members), pink 0.56, brown 0.56.

The control (today's rule, ranked by strength) was worse on yellow, purple, brown, orange and black, so the
naming change ships (owner decision, round 2). Round 2 moved `lch2`'s borders to where the judges drew them,
and the result is `lch3`. Sections 2.1 to 2.4 describe `g_lch3`. Section 2.5 keeps the round-1 numbers.

### 2.1 What it is

**Naming model `lch3`.** A parametric model in CIE LCh, set up like the model of Benavente, Vanrell and
Baldrich (2008): an achromatic centre, then hue sectors whose split depends on the lightness plane. The
parameters are our own; section 7 says why. It works per 64-level table cell, so the engine still reads a
pixel with one table lookup. Hue `h` is in degrees, and L and C are those of CIELAB D50 (the same Lab as
today's table). Cells are tested in the order below, and a later rule overwrites an earlier one.

| Class | Cells (`h` in degrees; L, C of CIELAB D50) |
|---|---|
| brown | `25 <= h < 72`, `L < 48`, `28 <= C < 60` |
| pink | `h >= 338 or h < 3`, `C >= 25`, `L >= 45` |
| red | (pink sector, `C >= 40`, `L < 45`) or (red sector `3 <= h < 41`, `C >= 40`, (`L <= 65` or `C >= 60`), and (`L >= 48` or `C >= 60` or `h < 25`)) |
| orange | `41 <= h < 62`, and (`C >= 50` and `L >= 55`) or (`C >= 60` and `L >= 38.4`) |
| yellow | `62 <= h < 100`, `C >= 45`, `L >= 65` |
| green | (`100 <= h < 195`, `C >= 15`) or olive (yellow sector, `h >= 90`, `L < 65`, `C >= 28`) |
| blue | `195 <= h < 300`, `C >= 15`; also dark violet: `300 <= h < 306`, `C >= 35`, `L < 32` (section 2.8) |
| purple | `300 <= h < 338`, `C >= 35`, and `L >= 32` or `h >= 306` |
| grey | `C < 8` (the achromatic centre) |
| black | (`C < 8` and `L < 18`) or (`L < 12` and `C < 25`) |
| white | `C < 8` and `L > 75` (snow is white: owner decision, round 2) |
| **unnamed** (new, index 11) | every other cell: muted, skin-like, beige, cream, salmon and peach, light non-vivid red. It counts toward no colour |

The executable reference is `scripts/research/colour_names/colour_models.py` (`Lch3Params` with its
defaults, `lch3_classes`). The table above is the order of its `put` calls. Phase 2 moves the parameters
into `src/domain/colours.py` (section 4).

**What changed from `lch2`, and why.** `judged_stats.py` on the round-1 folder gives the median hue and
chroma of a colour's pixels in the photos judged yes and no. Each change follows the side the "no" photos
lay on:

- pink to red at hue 3 (was 15): rejected pink had hue about 5, accepted 347 to 350. Pink's chroma floor is
  25 (was 20);
- red to orange at 41 (was 44): rejected red 38, accepted 35;
- orange to yellow at 62 (was 75): rejected orange 59 to 66, accepted 52 to 56;
- purple's chroma floor is 35 (was 25): rejected purple had chroma 36 to 40, accepted 42 to 47. Purple
  ends at 338 (was 335);
- brown is hue 25 to 72 with chroma 28 to 60 (was 15 to 96, chroma 20 and up). Rejected brown leaned yellow
  (hue 58 to 60, chroma 34) against accepted (hue 53, chroma 40);
- light red that is not vivid (`L > 65`, `C < 60`) is unnamed: salmon and peach;
- white starts at L 75 (was 82): snow is white.

**Weights tried, not kept.** `lch3_weights` can give each cell a weight below 1:

- by its distance from the colour's focal hue (the median hue of accepted photos), fuzzy like Benavente's
  sigmoids;
- by its chroma above the colour's floor.

On the judged pool the weights moved head precision by no more than noise: orange 0.91 with them against
0.97 without, brown 0.74 against 0.70 (`tune_borders.py` variants `focal_and_chroma` and `chosen`). The
rule counts plainly, so the engine needs no weight table.

**Strength.** For each colour, strength = 0.5 × (its share of the whole picture) + 0.5 × (its share of the
centre box). The centre box is the middle 60% of each side, `y0 = round(0.2 h)`, `y1 = round(0.8 h)`, and the
same for x. A share is that colour's pixels over all the pixels of its area, unnamed pixels included.

**Kept colours.** A hue needs strength of at least 0.08. Black, white and grey need at least 0.35. A photo
keeps at most 3 colours, strongest first.

**Order: rule (e).** A list asked for by one colour is served by that colour's strength, strongest first,
with the higher photo key first on a tie. See section 6 for the route.

`evaluate.py --tune` chose the thresholds by macro F0.5 on the tuning half of the truth set (001 to 300)
only. The grid also tried hue weighting by chroma, `min(C/30 or C/60, 1)`, and a cap on neutrals: a neutral
only when at most 15 to 50% of the photo's pixels are chromatic. Chroma weighting gave +0.03 F0.5 on the held-out half, but at the
strongest ranks it lowered brown's head precision (P@600 0.68 against 0.78), so it is left out. The engine
then needs plain counts only. The neutral cap was not chosen: once the model separates the neutrals, it
only loses recall.

### 2.2 Round-2 numbers

**Head against the judged pool.** The pool (`pool.py`) holds every photo a judge has scored for a colour:
the w10 first pass, round 1's control and round 1's candidate. That is 59 to 144 photos per colour. Each cell
is the yes share among the judged photos of the rule's first 50, then how many of those 50 were judged. The
pool is tuning data, so these numbers are optimistic: the decision is the blind fresh pass in 2.4.

| Colour | black | white | grey | red | orange | yellow | green | blue | purple | pink | brown |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e_lch2` (round 1, judged) | 0.98 | 0.92 | 0.98 | 0.80 | 0.72 | 0.88 | 0.96 | 0.96 | 0.68 | 0.56 | 0.56 |
| `g_lch3` | 0.98 / 50 | 0.97 / 35 | 0.97 / 39 | 0.87 / 39 | 0.97 / 33 | 0.89 / 38 | 0.96 / 49 | 0.96 / 50 | 0.76 / 17 | 0.85 / 20 | 0.70 / 30 |
| `lch2` borders, the rest `g_lch3` | 0.98 | 0.97 | 0.97 | 0.88 | 0.83 | 0.89 | 0.96 | 0.96 | 0.75 | 0.66 | 0.56 |

Only 17 photos have purple and 20 have pink in all 12,000, so their whole member list is the head.
Expected on fresh photos: 9 colours at or above 0.80, with purple and brown the risks.

**Truth set** (600 photos, precision / recall, then how many of the 12,000 get the colour). Macro F0.5 is
0.66 on the tuning half and 0.60 held out, against 0.66 / 0.61 for `e_lch2`:

| Colour | black | white | grey | red | orange | yellow * | green | blue | purple * | pink * | brown |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `g_lch3` | .76 / .49, 1,008 | .78 / .19, 719 | .79 / .44, 1,979 | .90 / .31, 327 | 1.00 / .21, 329 | .20 / .18, 443 | .77 / .90, 3,191 | .59 / .90, 2,680 | 1.00 / .20, 17 | – / 0, 20 | .63 / .32, 1,905 |

White's precision falls from 0.95 to 0.78 and its count grows from 440 to 719 because snow and bright
off-white now count as white. The truth annotators often called those grey, and the owner's decision is
white.

### 2.3 Fresh photos for the blind check

- 12,000 other COCO train2017 photos (same licence), drawn with
  `photo_stats.py <COCO train2017 folder> OUT --exclude <coco12k folder> --sample 12000 --seed 20261204`;
- none of them is in `coco12k`, checked: 0 shared names;
- members of `g_lch3` there: black 940, white 691, grey 2,092, red 332, orange 291, yellow 447, green
  3,018, blue 2,740, purple 28, pink 21, brown 1,939.

### 2.4 The decision folder

`artifacts_local/reports/gates/combined/judge/ch9_colour_candidate_g_lch3_fresh/` uses the w10 layout plus
`rule.json`, in the order the product would serve: strongest first, the higher photo key on a tie. It holds
499 photos: 50 per colour, all 28 purple and all 21 pink. No judge has seen any of them. I looked at the
pink and brown sheets of an earlier build (weighted order, the same pink and brown members) as a check
only, and changed nothing because of them:

- pink is clean: shirts, flowers, a pink bike;
- brown still holds clay courts, orange-lit rooms and pizza.

### 2.5 Round 1 (`e_lch2`): numbers on the truth set

The truth set has 600 random photos of the 12,000. Two vision annotators labelled the prominent colours,
and a third labelled 150 of them to measure agreement: kappa 0.73 to 0.78 on black, white, grey, red,
orange, green, blue and brown. See `scripts/research/colour_names/truth/README.md`.

The table shows precision / recall on the 600, and how many of the 12,000 photos get the colour (n).
A `*` marks a colour that cannot be measured on this set: yellow has 22 truth photos, pink 14, purple 5.

| Colour | (a) today | (b) chroma floor | (c) + neutral rule | (d) `lch` | (d) `lch2` + centre | **(e) `e_lch2`** |
|---|---|---|---|---|---|---|
| black | 0.54 / 0.62, n 2,189 | 0.54 / 0.62, 2,189 | 0.85 / 0.28, 582 | 0.89 / 0.15, 283 | 1.00 / 0.08, 149 | **0.76 / 0.49, 1,008** |
| white | 0.80 / 0.02, 115 | 0.80 / 0.02, 115 | 1.00 / 0.01, 45 | 1.00 / 0.04, 88 | 1.00 / 0.04, 137 | **0.95 / 0.11, 440** |
| grey | 0.51 / 0.80, 5,975 | 0.51 / 0.80, 5,975 | 0.71 / 0.54, 2,749 | 0.73 / 0.39, 1,891 | 0.91 / 0.23, 949 | **0.78 / 0.53, 2,474** |
| red | 0.84 / 0.28, 342 | 0.80 / 0.07, 119 | 0.80 / 0.07, 119 | 0.73 / 0.28, 343 | 0.91 / 0.36, 414 | **0.84 / 0.47, 541** |
| orange | 1.00 / 0.06, 75 | 0.00 / 0.00, 27 | 0.00 / 0.00, 27 | 0.45 / 0.36, 868 | 0.91 / 0.21, 289 | **0.92 / 0.26, 365** |
| yellow * | 0.11 / 0.09, 344 | 0.12 / 0.05, 123 | 0.12 / 0.05, 123 | 0.16 / 0.32, 866 | 0.29 / 0.09, 166 | **0.25 / 0.09, 225** |
| green | 0.90 / 0.61, 1,671 | 0.94 / 0.38, 1,052 | 0.94 / 0.38, 1,052 | 0.85 / 0.71, 2,298 | 0.76 / 0.87, 3,143 | **0.71 / 0.92, 3,531** |
| blue | 0.58 / 0.78, 2,408 | 0.75 / 0.50, 1,383 | 0.75 / 0.50, 1,383 | 0.74 / 0.60, 1,803 | 0.63 / 0.79, 2,313 | **0.59 / 0.90, 2,687** |
| purple * | 0.33 / 0.20, 50 | 1.00 / 0.20, 20 | 1.00 / 0.20, 20 | 0.14 / 0.20, 99 | 1.00 / 0.20, 27 | **1.00 / 0.20, 31** |
| pink * | 0.75 / 0.21, 96 | 1.00 / 0.14, 28 | 1.00 / 0.14, 28 | 0.75 / 0.21, 51 | 1.00 / 0.07, 41 | **0.50 / 0.07, 56** |
| brown | 0.52 / 0.81, 5,850 | 0.62 / 0.70, 3,957 | 0.62 / 0.70, 3,957 | 0.62 / 0.70, 4,090 | 0.61 / 0.59, 3,382 | **0.58 / 0.68, 3,961** |
| macro F0.5, tune / held-out | 0.54 / 0.46 | 0.47 / 0.40 | 0.47 / 0.41 | 0.53 / 0.56 | 0.55 / 0.53 | **0.66 / 0.61** |

**Precision near the head when ordered by strength.** The first 50 of 12,000 hold only about 2 truth
photos, so the head is read at wider ranks. This is the precision of the truth photos ranked within the
first 600 of all photos by `e_lch2` strength (number of truth photos in brackets):

- black 0.87 (39), white 0.95 (20), grey 0.85 (26), red 0.84 (32), orange 0.92 (13), green 1.00 (41),
  blue 0.90 (20), brown 0.78 (23);
- yellow, pink and purple: too few truth photos to read.

Over all members, blue's precision is only 0.59 and black's 0.76. Ordering is what lifts the head.

**On the w10 judged photos.** A rule's strength can also be scored on the 50 photos per colour the judges
already saw. This is the AUC of the strength separating yes from no, where 0.5 is chance:

| Colour | black | white | grey | red | orange | yellow | green | blue | purple | pink | brown |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today's share | 0.78 | 0.68 | 0.73 | 0.61 | 0.68 | 0.68 | 0.85 | 0.81 | 0.52 | 0.61 | 0.62 |
| `e_lch2` | 0.80 | 0.77 | 0.80 | 0.66 | 0.73 | 0.70 | 0.85 | 0.87 | 0.71 | 0.68 | 0.70 |

Of those 50, `e_lch2` keeps a colour on fewer photos, and the photos it keeps were more often judged
yes. Each cell is photos kept, then the share judged yes (kept / yes):

| Colour | black | grey | yellow | purple | pink | brown |
|---|---|---|---|---|---|---|
| today | 49 / 0.63 | 50 / 0.52 | 50 / 0.38 | 49 / 0.59 | 48 / 0.58 | 49 / 0.59 |
| `e_lch2` | 24 / 0.88 | 18 / 0.78 | 16 / 0.62 | 22 / 0.73 | 18 / 0.78 | 34 / 0.65 |

### 2.6 Round 1: what I saw in the candidate's first 30

I looked at contact sheets of the first 30 photos per colour; the vision judges are the measurement.

- **Strong:** red (stop signs, hydrants, red rooms), pink (parasols, peonies, pink walls), yellow (bananas,
  a yellow bus), purple (31 photos in all; a few pink-tinted ones), black (night and low-key scenes).
- **Mixed:** grey (grey skies, black-and-white photos; some snow scenes that a person would call white).
- **Weakest:** brown (wood rooms are fine, but clay tennis courts and warm-lit interiors are there too).

The risk to the 9-of-11 bar is brown and grey; section 9 has the knobs.

### 2.7 Round 1: judge folders (judged blind)

Both folders use the w10 layout: a subfolder per colour, files `NN_<COCO stem>.jpg`, `index.json`, plus
`rule.json` holding the rule and its member counts. Both are under
`artifacts_local/reports/gates/combined/judge/`:

- `ch9_colour_candidate_e_lch2_ranked/`: the chosen rule, strongest first. Purple has only 31 members in
  12,000, so its folder holds all 31; every other colour holds 50.
- `ch9_colour_candidate_a_current_ranked/`: today's table and rule, ordered by today's share. This is the
  control: it shows how much ordering alone buys without the naming change.

Remake a folder with
`.venv/bin/python scripts/research/colour_names/judge_folder.py STATS.npz SRC OUT --rule e_lch2 --order strength`,
run from `scripts/research/colour_names/`.

### 2.8 The blue/purple border (follow-up, 2026-12-04)

Why: a person who asks for "blue" expects saturated blue things (a car, a sign, a shirt). In CIELAB D50 the sRGB
blue axis sits at LCh hue 301.3, so pure blue (0,0,255), `mediumblue` and `darkblue` were cells of the purple
sector (starts at 300) that the dark-violet rule (L below 25) caught only for the very darkest steps: pure blue
(L 29.6) and `mediumblue` were named purple.

Evidence, by `scripts/research/colour_names/border_evidence.py` (run it with the survey file):

- the CSS Color 4 named colours, a blue family (14: blue, mediumblue, darkblue, navy, midnightblue, royalblue,
  dodgerblue, cornflowerblue, steelblue, deepskyblue, skyblue, lightskyblue, lightblue, powderblue) and a purple
  family (7: purple, rebeccapurple, indigo, blueviolet, darkviolet, mediumpurple, darkorchid);
- the xkcd colour survey (Randall Munroe, 2010, CC0, https://xkcd.com/color/rgb.txt, 949 colours named by about
  140,000 participants): the clear terms only, a name made of lightness or intensity modifiers and exactly one of
  "blue" or "purple" (55 blue terms, 32 purple terms; not "blue/purple", "greyish blue", "purple pink").

Each is named as the engine names a pixel (its cell of the 64-level table). Where they sit in LCh: every pure
blue term has hue 300.4 to 301.5 and L 10 to 30 (blue 29.6, strong blue 29, royal blue 18, deep blue 10); the
first purple terms have hue 305.1 (pastel purple, L 73), then 308.3 and up; `rebeccapurple` is 308.9 and `indigo`
310.5; `mediumpurple` (a light violet) shares hue 301.3 with pure blue but has L 54.8.

A hue border alone cannot separate them (blue 301.5 against mediumpurple 301.3). The data asks for a lightness
split in the first few degrees of the purple sector, which is what the dark-violet rule is:

Start of the purple sector, the dark-violet rule as judged (L below 25 and hue below 315):

| purple_from | xkcd blue named purple | xkcd purple named blue | CSS blue named purple | CSS purple named blue |
|---|---|---|---|---|
| 300 (judged) | 4 | 1 | 1 (blue) | 1 (indigo) |
| 302 | 0 | 1 | 0 | 2 (indigo, mediumpurple) |
| 305 | 0 | 1 | 0 | 2 (indigo, mediumpurple) |
| 308 | 0 | 2 | 0 | 2 (indigo, mediumpurple) |
| 310 | 0 | 5 | 0 | 4 (rebeccapurple, indigo, blueviolet, mediumpurple) |

Moving the start fixes blue and loses `mediumpurple` and, further up, the real violets. The dark-violet rule, sector
start kept at 300:

| purple_min_l / violet_split | xkcd blue named purple | xkcd purple named blue | CSS blue named purple | CSS purple named blue |
|---|---|---|---|---|
| 0 / 315 (no rule) | 9 | 0 | 4 (blue, mediumblue, darkblue, navy) | 0 |
| 25 / 315 (judged) | 4 | 1 | 1 (blue) | 1 (indigo) |
| 25 / 310 | 4 | 0 | 1 (blue) | 0 |
| 30 / 306 | 0 | 0 | 0 | 0 |
| **32 / 306 (shipped)** | **0** | **0** | **0** | **0** |
| 35 / 306 | 0 | 0 | 0 | 0 |
| 40 / 306 | 0 | 0 | 0 | 0 |
| 55 / 306 | 0 | 0 | 0 | 1 (mediumpurple) |

Choice: `purple_min_l` 32 and `violet_split` 306, the sector start stays 300. L 32 is 2.4 above the lightest blue
(29.6) and 23 below `mediumpurple`; hue 306 is 4.5 above the blue axis and below the first dark purple (308.9).
Larger L floors also pass the lists but turn light violets in photos blue (the sweep over the judge folders: at
L 40, hue 308, 4 of the 944 photos lose purple), so the lowest floor with a margin is taken. Tests:
`tests/domain/test_colours.py::test_the_border_keeps_saturated_blues_blue_and_violets_purple`, and solid patches in
the goldens and the engine's unit test.

Effect on the photos judged blind (the fresh set of section 2.3 and the first pass of w10, 944 distinct photos):
8 change the colours they keep, 3 of them only in order. No photo loses purple; two gain it (a deep violet clematis
that read "white, green, blue", a purple shirt in a purple-tinted portrait), and three lose blue they only had from
violet pixels. Of the photos of the fresh blind set, three change (two re-order blue and purple, one drops
blue), and none leaves or enters the list of its own folder. The shipped rule was not judged again: the
numbers of section 2.2 stand as they were for every colour but blue and purple, whose lists are unchanged in the
blind set. Ask for a new blind pass on blue and purple if the follow-up on yellow and brown also runs one.

## 3. Engine (Rust, one decode, the same signals picture)

Read first:

- `engine/crates/frame_engine/src/branches/colour_names.rs`, `signals.rs` and `kernels/signals.cu` (`colour_counts`);
- `engine/crates/frame_engine/src/kernels.rs` `quality_sums` (around line 810);
- `engine/crates/frame_engine/src/stub.rs` `colour_tensor`;
- `engine/crates/frame_engine/tests/golden_colours.rs`.

1. `colour_names.rs`:
   - Replace `PROTOTYPES` and the nearest-prototype `build_table` with the `lch3` rule, built from constants
     that mirror `src/domain/colours.py` (section 4): the same `lab()` (CSS Color 4 D65 matrix, Bradford to
     D50, the f32 decode table), then `C = hypot(a, b)` and `h = atan2(b, a)` in degrees, mod 360.
   - Apply the same ordered assignments as `colour_models.lch3_classes` (section 2.1).
   - Add `UNNAMED: u8 = 11` and `CLASSES = 12`.
   - `COUNT` stays 11, the served colours.
   - Keep `TABLE_BITS = 6`: the table stays one byte per cell, `2^18` cells.
2. `kernels/signals.cu` `colour_counts`:
   - Count `CLASSES = 12` classes, so unnamed has its own column.
   - Take the picture width and the centre box `x0, x1, y0, y1`, and count a second row for pixels inside the
     box. For pixel `i`, `y = i / w` and `x = i - y * w`.
   - `out` becomes 24 values: row 0 is the whole picture, row 1 the centre.
   - Integers only, as today. Cost: one integer division and a compare per pixel. The L-COL stop line
     (more than 2 ms per photo) is measured at the wave.
3. `kernels.rs` `quality_sums`:
   - Allocate `2 * CLASSES * 8` bytes, pass the width and the box, and read back `[[i64; 12]; 2]`.
   - The box comes from one function, `colour_names::centre_box(w, h)`, using
     `round(0.2 * side)` .. `round(0.8 * side)`. Round half to even, matching Python's `round` used by the
     goldens: write it in integers, as `(2 * side + 5) / 10`-style exact arithmetic, and test the halves.
4. `signals.rs`:
   - `Signals.colours` becomes `[[i64; colour_names::CLASSES]; 2]`.
   - `outputs()` writes `colour_counts` INT64 `[2, 12]`.
   - Update the doc comment.
5. `colour_names::host_counts(rgb, w, h) -> [[i64; 12]; 2]`, the CPU reference, and its unit tests
   (`colour_names_tests.rs`).
6. `stub.rs` `colour_tensor`: shape `[2, 12]`. Keep "half red, half blue" for both rows, unnamed 0.
7. Wire `engine/crates/frame_engine/src/wire/plan.rs`, if it states the shape.

The engine keeps one decode and one picture (L-COL fact 4, L-LL's unchanged signals picture). No new branch
and no new output name: `colour_counts` changes shape only, and no compatibility shape is kept (project rule).

## 4. Domain: `src/domain/colours.py`

1. `PALETTE` keeps names, labels, swatches, `neutral` and its index order (stored indexes never change).
   Delete `prototypes` and `_hex`.
2. Add the `lch3` parameters (the defaults of `Lch3Params`) as module constants or one frozen dataclass:
   - neutral chroma 8; black L 18; white L 75; dark L 12 with dark C 25;
   - sector starts: pink 338, red 3, orange 41, yellow 62, green 100, blue 195, purple 300;
   - minimum chroma: red 40, pink 25, orange 50, yellow 45, green 15, blue 15, purple 35;
   - minimum L: pink 45, orange 55, yellow 65, purple 32; red above L 65 only with chroma 60 (vivid);
   - brown: hue 25 to 72, L below 48, chroma 28 to 60; a vivid dark orange (chroma 60, L 38.4 and up) stays
     orange; a dark red below hue 25 stays red;
   - olive from hue 90; the dark-violet split at hue 306.

   The weight fields of `Lch3Params` (`margin`, `ramp`, `focal_*`) are research only and are not moved.

   Rewrite the module doc: sources in section 7, the model in section 2.1.
3. `UNNAMED = 11` and `CLASSES = 12`. `COUNT = 11` stays the served count.
4. Constants:
   - `CENTRE = 0.6` and `CENTRE_WEIGHT = 0.5`;
   - `SHARE_MIN = 0.08` and `NEUTRAL_SHARE_MIN = 0.35`;
   - `MAX_COLOURS = 3` and `TABLE_BITS = 6`.
5. `pick_colours(whole: Sequence[int], centre: Sequence[int]) -> list[ColourHit]`, where
   `ColourHit(index: int, strength: float)`:
   - Each row has 12 counts and its total is the row's sum, unnamed included.
   - Strength = `0.5 * whole[i] / sum(whole) + 0.5 * centre[i] / sum(centre)`. A centre row summing to 0 (a
     picture under 3 pixels on a side) uses the whole row for both halves.
   - Keep by the thresholds, strongest first, the lower index on a tie, at most 3.
   - The `ValueError` cases are as today, for both rows.
6. `identity()` returns the names, the model parameters, `table_bits`, `centre`, `centre_weight` and the
   thresholds. A changed rule is a new signals analyser row (`src/db/repos/analysers.py:146`).
7. `src/domain/quality_signals.py`:
   - `photo_quality` takes the `[2, 12]` row.
   - `QualityValues.colours` becomes `tuple[ColourHit, ...] | None`.
8. `src/domain/frame_engine_wire.py:125`: the shape comment `[2, 12]`, and the shape check if there is one.

The rule's numbers live only here. The codegen script and the research scripts import them. Phase 2 makes
`scripts/research/colour_names/colour_models.py` import the parameters from the domain (delete `Lch3Params`
there), so no second copy remains. No pixel work happens in `src/domain`: the table is built in codegen
(numpy) and in Rust.

## 5. Storage: `photo_colours`, one migration

The migration head is `0044_place_aliases` (`src/db/migrations/versions/`). Take the next free number at the
time of the lane (`0045_colour_strengths`); the coordinator assigns it if another lane is adding one.

A strength order needs the strength per photo per colour behind an index. An array column cannot serve
"order by the strength of colour k" without one expression index per colour. Add a child table:

```
photo_colours (
  project_id uuid NOT NULL,     -- forced row-level security, as schema_0010 project tables
  photo_key  bigint NOT NULL REFERENCES photos ON DELETE CASCADE,
  colour     smallint NOT NULL, -- PALETTE index
  strength   real NOT NULL,     -- 0..1, pick_colours' strength
  PRIMARY KEY (project_id, photo_key, colour)
)
CREATE INDEX ix_photo_colours_strength ON photo_colours (project_id, colour, strength DESC, photo_key DESC);
```

- Rows: up to 3 per photo, only the kept colours.
- Pattern: follow `0041_motion_clips.py` and `schema_0041/tables.py` for a project table with the forced
  row-level-security policy, the grants, the `project_id` foreign-key index (`fk_index`) and the model in
  `src/db/models/gallery.py` beside `PhotoSignal`.

**One truth for a photo's colours.** `photo_colours` replaces `photo_signals.colours`:

1. Drop `photo_signals.colours`, `ix_photo_signals_colours` (GIN) and the definer function
   `op_photos_with_colours` (`src/db/migrations/schema_0024/definer_reads.py:68`).
2. Add `photo_signals.colours_read boolean NOT NULL DEFAULT false`, true when the signals branch counted
   colours under the current rule. It is false for a failed branch, as the NULL row is today.
3. Replace `ix_photo_signals_no_colours` with the same partial index on `NOT colours_read`;
   `src/db/repos/library_colours.py` counts it.
4. Data: every existing row gets `colours_read = false` and no `photo_colours` rows. Old-rule colours are
   not kept and not mixed with new ones (section 8).

**Writers:**

- `src/services/curation/ingest_library.py:280-295`: the `photo_signals` row, plus `photo_colours` rows in
  the same transaction, one `INSERT ... VALUES` batch per photo batch, never one query per row;
- `src/db/repos/video_frames.py:340-395`: the poster's colours;
- `rg -n 'colours' src/db/repos` lists every reader of the old column: `library_photo_reads`, `results`,
  `library_cleanup`, `library_stacks`, `library_memory_reads`, `library_culling`. Check each.

**Erase and trash:** the `ON DELETE CASCADE` of `photo_key`. Add the table to the per-project purge or erase
lists if they name tables (`rg -n "photo_signals" src/services src/db` shows where).

## 6. Filter and order

1. `src/db/queries/library_filter/colour.py` `condition`:

   ```
   s.photo_key IN (SELECT pc.photo_key FROM photo_colours pc
                   WHERE pc.project_id = :project AND pc.colour = ANY(:wanted))
   ```

   - `int2eq` is leakproof, so under row security the primary key (or `ix_photo_colours_strength`) can
     serve it. The plan test proves it as `op_app` (`tests/db/_app_plan.py`).
   - If the plan shows the index is not used under row security, keep a definer function of the same shape
     as `op_photos_with_colours`, over the new table.
2. **The ranked list (rule e).**
   - The timeline (`/library/timeline/buckets` and `/library/timeline/photos`) is bucketed by month, so a
     strength order cannot be one of its orders.
   - Add a ranked list like search: `GET /library/colours/{colour}/photos`, `CountedPage` of `PhotoTile`,
     the other library filter terms as query parameters, keyset cursor. The handler stays thin over a
     service in `src/services/library/colours.py`.
   - The list comes from `src/services/library/query.py` `build` with a new `ORDERS['colour']` (in
     `src/db/queries/library_filter/__init__.py`):

     ```
     Order(
         sort_spec('colour', [SortKey('pc.strength', 'real', 'desc')],
                   tiebreak='s.photo_key', tiebreak_kind='bigint'),
         'ix_photo_colours_strength',
         "JOIN photo_colours pc ON pc.project_id = s.project_id "
         "AND pc.photo_key = s.photo_key AND pc.colour = {colour}",
     )
     ```

   - This is the pattern of `album_position`: the join is also the membership test.
   - Generalise `ListSpec.album_key` and `build`'s binding (`query.py:403-413`) to the key an order's join
     names (`{album}` or `{colour}`). An order that names `{colour}` needs the colour index, and one that
     names `{album}` the album key; refuse anything else with the same messages.
   - Keyset paging: `strength` is `real` and NOT NULL, so one segment; the tiebreak gives a total order;
     `ix_photo_colours_strength` serves `(project_id, colour) = (...) ORDER BY strength DESC, photo_key DESC`.
3. `src/routers/curation/library_search.py`:
   - `GET /library/colours` keeps serving the colour list.
   - Its sentence keeps counting the photos without colours (`colours_read = false`).
4. `make contracts` and commit `contracts/` in the same commit (contract-drift hook).
5. **Kit.** `scripts/bench/_eval_rows_tidy.py` `row_colour` reads the first 50 of
   `/library/colours/{name}/photos` with `wire.first_ids`, not the timeline's `first_filtered`, and
   `_eval_wire_ch9.py` gets the path. That is lane EK9's file; the coordinator gives the edit to this lane or
   to EK9.

   **Gate change note (coordinator decision, round 2).** The Colour row's "first 50 photos of the filter"
   means the colour's ranked list (`/library/colours/{name}/photos`), strongest first: what a person sees
   when they pick a colour. The judge folder of the row covers the rare colours too (pink, purple). A colour
   with fewer than 50 members is judged on all of them. Record this note beside the row in
   `chapters/9_library_completeness.md` when the lane lands.
6. **Frontend (F9a, not this lane):** a colour chip opens the ranked list. The timeline with a colour term
   stays date-ordered for "red photos from 2019".

## 7. Sources (read for this plan) and licences

- **van de Weijer, Schmid, Verbeek, Larlus**, "Learning Color Names for Real-World Applications", IEEE TIP
  18(7) 2009, DOI 10.1109/TIP.2009.2019809. Page: https://lear.inrialpes.fr/people/vandeweijer/color_names.html
  - Its learned 32×32×32 sRGB-to-11-names table (`w2c.mat` in `color_naming.tar`) states no licence, so it is
    not used, as `src/domain/colours.py` already notes.
  - On real-world images it names pixels better than the 2008 parametric model: Akbarinia and Parraga,
    arXiv:1709.06300, Table 2, Ebay true-positive ratio PLSA 0.60 to 0.82 against TSE 0.59 to 0.73.
- **Benavente, Vanrell, Baldrich**, "Parametric fuzzy sets for automatic color naming", JOSA A 25(10)
  2582-2593, 2008, DOI 10.1364/JOSAA.25.002582. Code page:
  http://www.cat.uab.cat/Research/color%20naming/
  - The model: fuzzy sets of sigmoids in CIELab on 6 lightness planes; achromatic categories by lightness
    sigmoids; chromatic categories by hue sectors with an elliptical achromatic centre.
  - Its parameter table (Table 1) and the authors' MATLAB code could not be fetched: the server refused the
    connection on 2026-12-03, and no licence is stated on the pages found. So `lch2` and `lch3` only borrow the model's
    structure (achromatic centre, hue sectors, lightness planes) as a crisp partition with our own
    parameters.
  - If the table becomes available, a phase-2 option is to try it as a third model in `colour_models.py` under the
    same evaluation.
- **CIE Lab and LCh**: W3C CSS Color 4, sections 9 (Lab and LCh) and 18 (sample conversion code),
  https://www.w3.org/TR/css-color-4/#lab-colors and https://www.w3.org/TR/css-color-4/#color-conversion-code.
  These are already the formulas of the current table, under the W3C document licence.
- **Berlin and Kay**, *Basic Color Terms* (1969): the eleven terms.
- **How products and practice do it:**
  - Immich (a local clone at commit a51a43856, 2026-11-26) has no colour filter.
    `server/src/dtos/search.dto.ts` has no colour field, and no dominant-colour or palette code exists
    under `server/src`. Colour words go to its CLIP smart search.
  - Google Photos and Apple Photos describe colour search only as part of their learned semantic search.
    Google Images' colour filter method is not documented.
  - Dominant-colour practice:
    - US patent 12020459, "Systems and methods for determining dominant colors in an image": pixels below a
      chroma threshold and very dark pixels are excluded, and centre pixels are weighted more;
    - CBIR practice (HSV analysis for image retrieval; Wan and Kuo 1998, hierarchical colour clustering):
      low-saturation pixels are represented by grey, not by hue; saliency- or centre-weighted descriptors
      (Weighted Dominant Color Descriptor).
  - `g_lch3` follows these: per-category chroma floors, an unnamed class, and centre weighting.
- **PostgreSQL 18:**
  - Row Security Policies, https://www.postgresql.org/docs/18/ddl-rowsecurity.html;
  - leakproof functions and operators, https://www.postgresql.org/docs/18/sql-createfunction.html;
  - multicolumn and descending indexes, https://www.postgresql.org/docs/18/indexes-ordering.html.

## 8. Existing photos (L-COL fact 13)

No job re-runs an engine branch on stored photos (`chapters/9_lanes/INTERFACE.md` fact 13; the `src/config/job_kinds/`
list has none for signals). Existing photos therefore get v2 colours only by a re-ingest.

- The migration sets `colours_read = false` everywhere and writes no `photo_colours` rows. The served
  sentence then tells the person how many photos to ingest again; no old-rule colour is served beside a
  new-rule one.
- The changed `identity()` makes a new signals analyser row, so a re-ingest is recorded against it.
- For the gate, the public colour library (`c9r2-colour`, 12,000 COCO photos) is ingested again after the
  merge. That is a GPU and stack step for the coordinator's wave, not the lane.

The owner's standing rule (2026-11-14: "wipe and re-ingest beats complicated migrations") fits this.

## 9. If the judges fail a colour

Change only `src/domain/colours.py` parameters, re-run `tune_borders.py` and `judge_folder.py` (minutes on
the cached statistics), and ask for a new blind judge pass. That pass is on photos no judge has seen: draw a
new set with `photo_stats.py --exclude ... --sample 12000 --seed <new>`. The judged pool (`pool.py`) is
tuning data now. The likely knobs:

- **brown** (clay courts, orange-lit rooms, pizza): the weakest colour in both rounds. Tried in round 2 with
  no gain on the pool:
  - `brown_l` 42 (head 0.67 against 0.70);
  - a cast guard. Brown ranked lower when the photo's bright pixels (L > 65) are warm, the white-patch
    assumption of retinex. Accepted brown had bright-area `b*` 14.7 against 24.4 for rejected, but the guard
    gave a head of 0.68 to 0.74, never above the 0.74 without it.

  If brown fails the fresh pass, the 9-of-11 bar can still be met without it.
- **purple and pink** have few members (28 and 21 of the fresh 12,000; 17 and 20 of the first). A share
  floor of 0.05 instead of 0.08 adds members but lowered the head on the pool (pink 0.85 to 0.70), so it
  is not taken.
- **yellow** (pizza, cheese): raise `yellow_c` from 45 to 55.

## 10. Tests (each group red first)

1. **Goldens.** `scripts/codegen/frame_engine_colour_goldens.py`:
   - Build the table from the domain's `lch3` parameters: replace `prototype_table` and the nearest search
     with the ordered LCh assignment.
   - Write the parameters, `table_sha256`, the `[2, 12]` counts of the seeded pictures and the solid patches
     (add solids on each new boundary: skin `e0ac8c`, beige `f5f5dc`, navy `000080`, olive `808000`, snow
     `f0f0f5`), and the centre box of each picture size.
   - `engine/crates/frame_engine/tests/golden_colours.rs` holds the engine's table, constants, `centre_box` and
     `host_counts` to the file exactly.
   - The `colour-goldens-drift` hook's file list already covers the generator, `colours.json` and
     `src/domain/colours.py`.
2. **Rust unit:** `colour_names_tests.rs`, for the unnamed class, the centre-box halves and both rows.
   Run `cargo test -p frame_engine --lib` and `--test golden_colours`; CPU only. The device kernel test
   `golden_signals` waits for the wave (GPU).
3. **Domain:** `tests/domain/test_colours.py`. The pick rule's edges:
   - the 0.08 and 0.35 thresholds;
   - the unnamed column counting toward the total;
   - centre weighting;
   - an empty centre row;
   - the cap of 3;
   - ties by index;
   - the `ValueError` cases;
   - `identity()` changing when a parameter changes.
4. **Stub mirror:** `tests/native/engines.py` `_colour_row` becomes the `[2, 12]` row. Any test reading
   the stub's colours expects `red` and `blue`.
5. **Filter and order:** `tests/library/test_colour_filter.py` (needs the database: pending wave run):
   - a photo with `red` is found and one without is not;
   - an unknown name gives 422 with the served list;
   - `/library/colours/red/photos` is ordered by strength with photo-key ties;
   - keyset paging over 3 pages equals one long read, with no duplicate and no gap;
   - another filter term narrows the ranked list;
   - a photo with `colours_read = false` is counted by `GET /library/colours` and is in no colour list.
6. **Plan tests (pending wave run, `-m db`, as `op_app`):** `tests/db/test_library9_plans.py`:
   - C1, the filter, uses the `photo_colours` index;
   - C1b, the ranked list, uses `ix_photo_colours_strength` with no sort node;
   - C2 uses the new partial index.
7. **Migration:** the repo's migration tests (upgrade from `0044` and downgrade) via
   `rg -l "0041_motion_clips" tests` for the pattern.
8. **Guards:** `tests/test_no_legacy_region_scalars.py` and the layering, size and dead-code ratchets
   through the hooks. `tests/domain/test_library_filter_registry.py` keeps `PENDING` empty.

## 11. Exact files

- Engine:
  - `engine/crates/frame_engine/src/branches/colour_names.rs`, `colour_names_tests.rs`, `signals.rs`,
    `signals_tests.rs`;
  - `engine/crates/frame_engine/kernels/signals.cu`, `engine/crates/frame_engine/src/kernels.rs`;
  - `engine/crates/frame_engine/src/stub.rs`, `engine/crates/frame_engine/src/wire/plan.rs` (if it states the shape);
  - `engine/crates/frame_engine/tests/golden_colours.rs`, `engine/crates/frame_engine/tests/golden/colours.json`
    (generated).
- Codegen: `scripts/codegen/frame_engine_colour_goldens.py`.
- Domain: `src/domain/colours.py`, `src/domain/quality_signals.py`, `src/domain/frame_engine_wire.py`.
- Storage:
  - `src/db/models/gallery.py`, `src/db/migrations/versions/0045_colour_strengths.py` (plus a
    `schema_0045/` folder if the pattern asks for one);
  - `src/db/migrations/schema_0024/definer_reads.py` (only if the function is dropped there; otherwise in
    the new migration);
  - `src/db/repos/library_colours.py`, `src/db/repos/video_frames.py`, a writer for `photo_colours`
    (`src/db/repos/photo_colours.py`, new), and the readers of the old column found by
    `rg -n "colours" src/db/repos`.
- Services and routes:
  - `src/services/curation/ingest_library.py`, `src/services/library/colours.py`,
    `src/services/library/query.py`;
  - `src/db/queries/library_filter/__init__.py`, `src/db/queries/library_filter/colour.py`;
  - `src/routers/curation/library_search.py` (the ranked route), `src/schemas/curation/library_search.py`.
- Generated and docs: `contracts/` (generated), `docs/CURATION.md` (the colour filter and the ranked list).
- Tests: as section 10.
- Research: `scripts/research/colour_names/colour_models.py` imports the domain parameters.
- Kit (EK9's): `scripts/bench/_eval_rows_tidy.py`, `scripts/bench/_eval_wire_ch9.py`.

## 12. Order of work (one commit each, hooks on)

1. Domain parameters, the codegen table and goldens, the Rust table, the kernel `[2, 12]`, the host
   reference, the stub mirror, the wire shape. Tests 1 to 4 green.
2. Migration, model and writers (`photo_colours`, `colours_read`), the filter condition, the readers.
   Tests 5 to 7 written; db runs pending the wave.
3. The ranked list: the order with its join, the route, the service, contracts, docs.
4. Kit row path (if given to this lane).

## 13. Verification

- **Lane (light checks):**
  - `cargo test -p frame_engine --lib --test golden_colours`;
  - `.venv/bin/python scripts/codegen/frame_engine_colour_goldens.py --check`;
  - `.venv/bin/python -m pytest tests/domain/test_colours.py tests/domain/test_library_filter_registry.py -q --no-cov`;
  - `make contracts-check`;
  - `.venv/bin/pre-commit run --files <touched files>`.
- **Wave (coordinator):**
  - `cargo test -p frame_engine --test golden_signals` on the GPU;
  - `.venv/bin/python -m pytest tests/library/test_colour_filter.py tests/db/test_library9_plans.py -m db`;
  - the signals branch cost per photo against the 2 ms stop line;
  - re-ingest `c9r2-colour`, then `<kit> --row colour` and the vision judges on the ranked first 50.
  - Expected: the blind verdicts of `ch9_colour_candidate_g_lch3_fresh/` (and, on the gate's own library,
    a head like the rule's research first 50), within decode noise. Check this with
    `scripts/research/colour_names/judge_folder.py` against the served list: the research decodes with
    PIL, the engine with nvJPEG.

## 14. Decisions (coordinator, round 2)

1. **Gate wording.** The gate reads the colour's ranked list, what a person sees when they pick a colour
   (change note in section 6, item 5).
2. **One truth.** A photo's colours are stored once, in `photo_colours`. `photo_signals.colours` goes
   (section 5).
3. **The naming change ships**, with the order by strength.
4. **No separate truth set for the rare colours.** The gate's judge folder covers them.
5. **Snow is white.** `white_l` is 75 (section 2.1).
