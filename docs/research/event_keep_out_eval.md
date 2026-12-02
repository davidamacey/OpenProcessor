# Event keep-out evaluation (run RQ11, chapter 10)

Decision: not adopted on either encoder. The registered bar adopts a variant only on a public leak set where today's code is
above the owner's tolerance (point at most 0.5 percent, one-sided 95 percent upper bound at most 1.0 percent of placed photos).
Today's code is inside it on both encoders (PE 8 of 1,832 = 0.437 percent, upper 0.787 percent; MobileCLIP 7 of 1,839 = 0.381
percent, upper 0.714 percent), so the outcome is "not measurable" and neither variant a nor variant b is adopted. Lane L-XK
steps 1 to 8 do not run; step 0 (the kit's rule-making) stays.

Registered 2026-11-29 on lane `lane/c10-rq11`, before any scoring. Run 2026-12-02 on the stack window (libraries
`c10-mem-pe` and `c10-mem-mc`, 4,603 kit photos plus 643 leak photos each, code under test at 911759420).

## Question

On a set where today's code leaks, does the proposed rule "in an event that holds a photo an excluded person's rule covers,
keep out the event's other photos that have an unassigned face" bring the leaks within the owner's tolerance, and what does it
cost on a realistic library? Does turning `body_link` on (the narrower half) close the same cases? The rule is for created
outputs (memories) only. Chapter 7 left one verified case, a photo of an excluded person turned away and under the detection
gate, after the harness errors were removed (`artifacts_local/research/memory_leaks_2026-11-27.md`, "Davies", fix A.3 and
item A.4).

- Variant `a`: keep out a photo with an unassigned face that fails the person gate (`person_identity.passes_gate`:
  detector score at least 0.7 and longest side at least 40 px).
- Variant `b`: keep out a photo with any unassigned face.

## Registered before any scoring

**Method (fixed).** Measured, not modelled. Each variant is a predicate over the stored faces, events and exclusion cover of a
stack-window library, applied on top of the product's eligibility (`src/services/library/memories/eligibility.py`) to the
memories the product built (`scripts/research/event_keep_out/measure.py`). The verified truth comes from chapter 7's flow
(`scripts/bench/exclusion_truth.py`, `scripts/bench/memories_placed_truth.py`) with the harness fixes of the leak note
applied first (truth-based identity mapping and a rule for every split person, `library_eval_exclusion.exclude_identities`).
Standard: fail securely, deny on uncertainty, for created outputs; false keep-outs are the accepted cost
([OWASP secure design principles](https://owasp.org/www-project-developer-guide/release/foundations/security_principles/)).

**Rule sets.** Both libraries (PE and MobileCLIP), each with three rule sets:

- `leak`: the 8 public identities of the RQ0 leak pin (`scripts/datasets/manifests/commons_leak.json`; 57 groups, 653 pinned
  files, 643 unique), added to both libraries as extra series with capture times of their own (one series per group, nine days
  apart), all 8 excluded. Truth per photo: two Haiku judges with the identity's reference face and the event's contact sheet
  ("is this person in this photo, even with no visible face?"); the coordinator settles disagreements.
- `stress`: one rule per identity of the kit, as chapter 7 did (36 rules); reported, not barred.
- `realistic`: 3 identities of the kit's excluded half, chosen by `random.Random(seed).sample`, for each of the seeds
  `11, 12, 13, 14, 15` (the cost is averaged over the 5 seeds).

`body_link` is measured off and on for each.

**Bar (the card, verbatim).** All three parts, on both libraries, for the variant to be adoptable (lane L-XK, with the owner's
yes):

1. **The set leaks today.** On the leak set, today's code (no variant) places verified excluded photos above the owner's
   tolerance on at least one library: point estimate over 0.5 percent of placed photos, or the one-sided 95 percent
   Clopper-Pearson upper bound over 1.0 percent. If it does not, the note records "not measurable: the leak set does not leak"
   and **no variant can be adopted** (a pass with no rule at all is not a pass).
2. **Effect at the owner's tolerance.** With the variant, on the leak set, on both libraries: point estimate at most 0.5
   percent and one-sided 95 percent Clopper-Pearson upper bound at most 1.0 percent of placed photos, on at least
   `MIN_MEMORY_PHOTOS` placed photos (the owner's ruling, `scripts/bench/library_eval_memories.py:86-93`).
3. **Cost.** On the realistic rule sets, the share of eligible photos the variant removes, averaged over the 5 seeds, at most 2
   percent on each library; and the realistic libraries' own leak rows stay within the same tolerance.

The stress numbers are reported, not barred. Beside each leak row the note reports `recall_no_visible_face` (the face model's
ceiling, leak note item A.4), so a low leak count is not read as a face-recognition claim.

**Readings fixed now, where the card is open** (they do not move the bar):

- "Placed photos" are placements, as `library_eval_memories` counts them: a photo in two memories counts twice. The memories are
  the ready, not dismissed ones whose member still passes the product's member rule at read time.
- "Placed excluded photos after the variant" are the stored placements whose photo the variant does not keep out. Nothing is
  rebuilt, so a photo that would replace a removed one is not modelled; the bound of bar part 2 uses the remaining placements.
- "The realistic libraries' own leak rows stay within the same tolerance" means every one of the 5 seeds' leak rows, with the
  variant, has point estimate at most 0.5 percent and one-sided upper bound at most 1.0 percent (the minimum of placed photos
  is not required there).
- A placement whose photo has no truth is counted as `unjudged` and never as a leak; the count is reported beside each row.
- "Unassigned face": a face whose `face_state.person_state` is `unassigned` (or has no state row). A face assigned to another
  person is not unassigned.
- `body_link` on is measured as the baseline (no variant) after the rules are swept again with it on; it is reported, it is
  not one of the variants and it has no bar of its own.

**Intervals.** Leak rows: one-sided 95 percent Clopper-Pearson (`scripts/bench/_eval_stats.clopper_pearson`, the kit's own).
Cost shares: two-sided Wilson 95 percent (`scripts/bench/_eval_stats.wilson`).

**Seeds.** Realistic rule sets `11, 12, 13, 14, 15`; contact-sheet sampling seed `11`.

## Results

Raw outputs (not committed): `artifacts_local/research/ch10_RQ11/` (`pe/RESULTS_PE.md`, `mc/RESULTS_MC.md`, `combined_bar.json`,
per-leg `rq11_result.json`, `bar.json`, `analysis.json`).

**Bar part 1 fails on both encoders, so the leak set is not measurable** (`combined_bar.json`: outcome `not_measurable`,
`part1_leaks_today` false for PE and MobileCLIP, `adoptable` false for a and b).

| Encoder | Leak-set leaks / placements | Rate | Upper 95 |
|---|---|---|---|
| PE | 8 / 1,832 | 0.437% | 0.787% |
| MobileCLIP | 7 / 1,839 | 0.381% | 0.714% |

Most of those rest on weak evidence: 5 of 8 (PE) and 4 of 7 (MobileCLIP) placements rest on low-confidence judge verdicts.
Three leaks per encoder have no unassigned face at all (the face is assigned to another person, or the verdict is wrong), so no
keep-out over unassigned faces can catch them. Only 33 (PE) and 27 (MobileCLIP) of the 643 leak photos are placed.

Variants, for the record (leaks / placements, upper 95; share of eligible photos kept out):

| Set | PE a | PE b | MC a | MC b |
|---|---|---|---|---|
| leak | 5/1,785, 0.588%; 2.84% | 4/1,748, 0.523%; 5.22% | 4/1,795, 0.509%; 2.96% | 3/1,759, 0.440%; 5.53% |
| stress (39-46 excluded people) | 11/1,720, 1.056% (fails); 6.79% | 5/1,625, 0.646%; 12.66% | 12/1,741, 1.114% (fails); 6.98% | 7/1,654, 0.793%; 12.98% |
| mean realistic cost (5 seeds) | 0.674% | 1.142% | 0.681% | 1.178% |

- The stress set is the one place today's code is above tolerance (PE 23/1,837 = 1.252 percent, upper 1.769; MobileCLIP
  26/1,855 = 1.40 percent, upper 1.940). Variant b brings it inside at about 12.7 to 13 percent of eligible photos kept out;
  variant a does not. The stress set is reported, not barred.
- Realistic costs pass the 2 percent bar for both variants; the worst seed is s14 (a 1.64 percent, b 2.40 percent on PE;
  b 2.42 percent on MobileCLIP). Every realistic seed's own leak row stays within tolerance with or without a variant.
- Parts 2 and 3 were met by both variants on both encoders, but part 2 was already met without a variant.
- `body_link` on was not measured: there is no fitted body cut for the crop model (the sweep fails with `body_cut_missing`).
  Another lane is fitting one.
- Featured photos held no excluded photo in any set; today's covers showed an excluded person in 1 of 3 (PE leak set) and 0
  elsewhere.

## Deviations

- Leak photos have no truth box, so identity-to-person votes also use leak photos judged "face" at high confidence that hold
  exactly one served face (52 votes in the leak set).
- Identities with fewer than 3 votes for any person get no rule and are scored as ordinary (chapter 7's convention); the
  stress set ruled 39 of 46.
- Identities with unusable references were dropped from the rule sets (six kit identities; two leak identities); realistic set
  s13 therefore has 1 identity, not 3, and was not redrawn.
- The variants are a replay on the stored state, not a rebuild: a photo that would replace a removed one is not modelled.
- Neither library had a memories profile; the first build set one profile (24 photos per memory) for all sets.

## Follow-ups

- Fit and measure `body_link` once a body cut exists for the crop model.
- Revisit the event keep-out if a real library (the owner's workload) shows leaks above tolerance.
