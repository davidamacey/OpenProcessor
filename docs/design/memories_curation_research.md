# Memories curation: research and recommended defaults

Status: research note of lane c-memresearch, 4 December 2026. It feeds two coding lanes: c-memcurate
(same-day merge, look-alike thinning, evidence-gated theme titles, a standout bar) and c-memmotion (the
served motion plan). Nothing here is built by this note. The values are starting defaults measured on
one real private library (aggregates only; no photo, name, place or date of it is in this file) and
must be re-measured on public sets before a gate uses them.

## 0. The user's job

"Show me the days worth reliving, and make each one a pleasure to watch." A day gets a memory only
when something about it stands out. A memory holds distinct moments, not six frames of one pose. Its
title says what it is, or says nothing wrong.

What a real library showed with today's defaults:

- 14 event memories a month, 17 of 42 on a day that already had one;
- 57% of a memory's photos had a look-alike in the same memory;
- one in two theme titles was not clearly right, and 4 of 18 were plainly wrong;
- playback was a zoom in and a zoom out.

## 1. Method

1. **A read-only harness.** The memory builder's inputs (eligible photos, events, people, meanings,
   frame vectors) are copied out of the database in a read-only session. The generator then runs as a
   pure function over that copy, using the product's own pure rules (`src/domain/memory_selection.py`,
   `src/domain/memory_scoring.py`, `src/domain/library_events.py`). It reproduced the stored memories
   photo for photo where their pool had not changed, and 211 of 212 stored events.
2. **Measures.** Memories a month; extra memories on a day that has one; memories on consecutive days;
   share of members with another member at or above a cosine (0.98 the stack cosine, 0.90, 0.80);
   share of members within 10 s of another; mean pairwise cosine distance; people covered; photos with
   a face.
3. **Blind vision judges.** Two models rate contact sheets with a fixed rubric; the sheets carry no
   date and no title and are shuffled across generator settings. Five passes: days ("is this day
   special", 1 to 5, and which event kind it shows), title claims (yes, partly, no), and whole
   memories twice (engaging, varied, repeated photos, weak photos, failure kinds).
   Agreement between the judges: day "special" 0.83 (Spearman), within one point 98%; weak photos 0.84;
   repeats 0.68; "engaging" 0.36 in the first memory pass and 0.71 in the second. "Engaging" is the
   least reliable column.
4. **Checks of the measures against the judges.** Judged repeat share against the look-alike share at
   cosine 0.80: 0.75. Judged "varied" against the mean pairwise distance: 0.82. The measures can stand
   in for the judges in a sweep.

## 2. Findings

Each line is measured on the private library unless it says otherwise.

1. **The stack cosine is not the look-alike cosine.** Photos taken up to 3 s apart have a median frame
   cosine of 0.94 (25th percentile 0.88, 95th percentile 0.977). Photos of one outing more than 30
   minutes apart have a median of 0.52 (95th percentile 0.75); photos of different days 0.39. The
   near-duplicate rule that builds stacks (0.98) removes copies, and no look-alike: the share of members
   with a twin at 0.98 was 0.00 while 57% had one at 0.90.
2. **The length eats the pool.** 24 photos were taken from a median pool of 29 to 47, so the diversity
   weight had nothing to choose from: `selection.diversity` 0.5, 0.7 and 1.0 gave the same measures. The
   median outing of 37 eligible photos held 9 distinct scenes.
3. **Diversity without a quality floor selects the odd frames.** After thinning, the judges counted more
   weak photos per memory (3.5 before, 5.9 after): signs, objects and accidental frames are "different
   from the others". With a floor the count fell to 3.3 and "engaging" rose from 3.2 to 3.6.
4. **The photo quality cannot rank photos.** The sharpness term is 1.0 for nine photos in ten (the stored
   measure is far above its scale), so `q` is face size and little else. Against the judges' best picks
   (AUC, 0.5 is chance): `q` 0.63, raw sharpness 0.43, a zero-shot look score 0.62, face size 0.69, face
   size with the look score 0.70. No aesthetic score is stored today.
5. **Size and variety say "special"; visual novelty did not.** Rank correlation with the judged day:
   photos taken 0.78 to 0.82, distinct scenes 0.77, people seen in two or more photos 0.63, people seen
   on at most two days of the library 0.62, hours spanned 0.38, distance from the other days' photos
   -0.05. The product's offer score reached 0.64, because its people term (a sum over every face
   cluster) outweighs everything else.
6. **A fixed photo count is no bar.** "30 photos" kept 25 of 41 judged days; 56% of them were judged
   3.5 or more. A bar relative to the library's usual day at six times that day kept 9, of which 89%
   were judged 3.5 or more and none 2.5 or less.
7. **Special days come in runs.** The best days sat in three runs of 2, 3 and 7 consecutive days. A
   library without positions cuts no trip, so each day became its own memory.
8. **Signals that need GPS or names are blind on a camera library.** Almost no photo had a position and
   no person was named, so "away from home", "rare place", "trip" and "named people" all read zero.
9. **Theme titles need a floor and agreement.** The wrong "camp" title came from a meaning whose
   fitted threshold lay under the encoder's own phrase floor: at that threshold 5.0% of all photos
   matched it, at the floor 0.5%. Two of four wrong claims came from the two meanings fitted under the
   floor, the other two from small events at a share just over one half.
10. **Month and theme memories are the weakest kinds.** Month memories: "engaging" 2.25, 7 to 8 weak
    photos of 24, called incoherent. Theme memories: content judged routine (2.0 to 2.3 of 5).
11. **No video reached a memory.** A video is never "seen by the meanings", which the eligibility
    requires while meanings are on.

## 3. What others do

Evidence is what the source states or its code does; inference is marked.

### 3.1 Event segmentation

- PhotoTOC splits where `log(gap)` exceeds the local mean of 21 log gaps by `log 17`
  ([Platt, Czerwinski, Field 2002](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/02/tr-2002-17.pdf)).
  The product's segmenter already uses it. The paper also splits clusters of more than 23 photos by
  content.
- Time-scale clustering reads an event at a coarse scale even when a finer scale splits it
  ([Cooper, Foote, Girgensohn, Wilcox 2005](https://dl.acm.org/doi/10.1145/1083314.1083317); read
  through the authors' patent, the paper itself was not retrievable). This is the same-day merge.
- Capture bursts and gap outliers as event starts
  ([Gargi 2003](https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/2003/HPL-2003-165.pdf)).
- Open source: LibrePhotos cuts events at a 36 hour gap; no project read here splits inside a day by
  rule, so the same-day merge gap is our own number (measured in section 4).

### 3.2 Which events are significant

- Apple's Months view selects **up to five significant events a month**, spread over the month, and
  fills with ordinary events only when fewer exist; Days removes similar photos and clutter
  (screenshots, documents, blurry and badly framed photos) and keeps the best shot of each similar
  group ([Apple, Photos tech brief 2019](https://www.apple.com/id/privacy/docs/Photos_Tech_Brief_Sept_2019.pdf)).
- Apple's patents describe significance as a break in habit (a first visit, people not seen for long)
  and treat an event of two photos or fewer as noise
  ([US10324973](https://patents.google.com/patent/US10324973)).
- Ente: a day is significant from a share of the library's mean daily count; trips need 10 photos
  overnight or 15 for a day trip, 50 km from home; themes need 10 matches; each kind has a slot and a
  cooldown (30 to 360 days)
  ([ente memories](https://github.com/ente-io/ente/tree/bfd518a84c1e42dcb10f958d0f167e04e571c791/rust/crates/photos/src/memories)).
- Immich makes only on-this-day and birthday memories, with no minimum and no ranking; its users ask
  for trips and report duplicate memories
  ([memory.service.ts](https://github.com/immich-app/immich/blob/a703878dd77033f004c065951ab13622e35190bf/server/src/services/memory.service.ts)).
- Read from Apple's system files on a Mac (private notes; no value copied here): a memory is elected in
  a small quota per run after a collision filter that folds memories sharing dates or moments; an event
  kind fires on combined conditions (duration, a minimum number of photos showing the key scenes, not a
  frequent place, sometimes a minimum number of people), never on one photo; a memory is dropped when it
  ends with too few curated photos or no title.

### 3.3 Which photos

- Maximal marginal relevance: relevance minus similarity to what is chosen
  ([Carbonell, Goldstein 1998](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf)).
  The product uses it.
- Determinantal point processes with a quality-weighted kernel, a greedy solver and a sliding window
  for sequences ([Chen, Zhang, Zhou 2018](https://arxiv.org/abs/1709.05135);
  [Kulesza, Taskar 2012](https://arxiv.org/pdf/1207.6083)). Inference: the window form fits play order
  (no look-alikes among neighbouring slides).
- Coverage and non-redundancy as submodular objectives
  ([Tschiatschek et al. 2014](https://proceedings.neurips.cc/paper_files/paper/2014/file/41321d693c015a6a92f55f29c8a76079-Paper.pdf)).
- Importance inside an event depends little on the event type: knowing it lifts the score from 0.352 to
  0.383, while having any learned importance model lifts it from 0.161
  ([Wang et al. 2017](https://arxiv.org/pdf/1707.05911)). Inference: spend on people and quality, not
  on per-kind weight tables.
- Ente refuses a photo within 10 minutes of a chosen one or above cosine 0.80 to it, and scores by
  faces first, then a text-against-image "nostalgia" score
  ([selector.rs](https://github.com/ente-io/ente/blob/bfd518a84c1e42dcb10f958d0f167e04e571c791/rust/crates/photos/src/memories/selector.rs)).
  Our own measurement on another encoder lands on the same cosine.
- PhotoPrism's quality score is a metadata heuristic
  ([photo_quality.go](https://github.com/photoprism/photoprism/blob/d23774d61e19e16864836b6c0ab52000fb64f76b/internal/entity/photo_quality.go)).

### 3.4 Quality, aesthetics, memorability

- NIMA predicts human aesthetic ratings at a rank correlation of 0.51 to 0.61
  ([Talebi, Milanfar 2018](https://arxiv.org/pdf/1709.05424)).
- CLIP-IQA scores quality with antonym prompt pairs on an image-text model, no training, rank
  correlation 0.70 on a public quality set ([Wang, Chan, Loy 2023](https://arxiv.org/pdf/2207.12396)).
  This is the look score tested here; it needs no new model.
- Memorability can be predicted near human consistency (0.64 to 0.71 against 0.68 to 0.75), is not
  aesthetics, and rates open landscapes as forgettable
  ([Isola et al. 2014](http://olivalab.mit.edu/Papers/Isola_memorabilityPhotos_PAMI2014.pdf);
  [Khosla et al. 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Khosla_Understanding_and_Predicting_ICCV_2015_paper.pdf)).
  Inference: a tie-break at most; the open weights' licences were not verified.
- The LAION aesthetic predictors are small heads on CLIP vectors
  ([LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor)). Inference: a head of
  that shape on our own frame vectors is the cheapest trained score, once ratings exist.

### 3.5 Theme labels

- Image-text scores are relative: a label wins against the other labels offered, and nothing says "none
  of these" ([Radford et al. 2021](https://arxiv.org/pdf/2103.00020)). Hence competitors, a floor and
  agreement of several photos.
- Event recognition in albums works on the album, not the photo
  ([Bossard et al. 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Bossard_Event_Recognition_in_2013_ICCV_paper.pdf)).
- Ente names a trip by a place only when the place holds a set share of its photos, else by the year.
- Our own earlier run withdrew the fitted event thresholds for failing a vector check
  ([event meanings thresholds](../research/event_meanings_thresholds.md)); the thresholds that stayed
  under the phrase floor are the ones that produced the wrong titles here.

### 3.6 The movie

- Apple describes memory movies that mix stills, Live Photos and videos with music matched to the
  content ([Apple, Photos tech brief 2019](https://www.apple.com/id/privacy/docs/Photos_Tech_Brief_Sept_2019.pdf)).
- Ente plays a slow zoom with a small random pan and a crossfade
  ([full_screen_memory.dart](https://github.com/ente-io/ente/blob/bfd518a84c1e42dcb10f958d0f167e04e571c791/mobile/apps/photos/lib/ui/home/memories/full_screen_memory.dart));
  Immich only fades.
- No paper with measured pacing was found. From Apple's shipped auto-edit defaults (private notes) the
  pattern is: short stills at a pace set by the mood, a longer first and last shot, an outro; more zooms
  than pans and no rotation, aimed by faces or the salient region; two-up and three-up cards for
  consecutive photos that compose, never many in a row; cuts inside a moment, a fade between moments.

## 4. Mechanisms to adopt, with starting values

"Measured" is on the private library; "today" is the default on the integration branch.

| # | Mechanism | Today | Start with | Measured effect |
|---|---|---|---|---|
| 1 | Same-day merge: events of one local day within a gap are one outing | none | 4 hours | days with two large events 15 to 0 (3 hours leaves 1) |
| 2 | Standout bar relative to the library's usual day (volume term) | 30 photos | full at 6 times the usual day | kept days judged 3.5 or more: 56% to 89% |
| 3 | People in the bar: every person seen in two or more photos, named or not | named only | full at 10 people | correlation with the judges 0.78 to 0.81 |
| 4 | Consecutive standout days are one memory (no GPS needed), at most 3 days a memory | separate | join days at half the bar when one reaches it; cut a longer chain into even pieces (`standout.run_max_days` 3) | 12 day memories to 4, no consecutive-day pair left; the cut (5 Dec, 108 events): 6 event memories to 9, one an 8-day chain made three |
| 5 | Look-alike cosine, a hard rule inside one memory, no time window | none (stacks 0.98) | 0.80 on the PE frame space | look-alike share 0.57 to 0.00; judged repeats 7.6 to 1.4 a memory |
| 6 | Length follows the distinct moments | fill to 24 | min(24, moments), none under 8 | 22.8 to 15.5 photos on day memories |
| 7 | Multi-day length | 24 | 24 plus 1 a day, at most 30 | "too many photos" verdicts 7 to 0 |
| 8 | Quality floor before diversity | none | drop the lowest 30% of the pool by look score (15% for a photo with a face) | weak photos a memory 5.0 to 3.3; engaging 3.2 to 3.6 |
| 9 | Photo quality: sharpness as a gate only; face size and a zero-shot look score rank | sharpness 0.45 | equal parts face size and look score | best-pick AUC 0.63 to 0.70 |
| 10 | Diversity weight once rule 5 is hard | 0.5 | 0.3 | part of row 8 (not separated) |
| 11 | No meaning threshold under the encoder's phrase floor | allowed | refuse at load | wrong title claims 4 to 2 of 18 |
| 12 | Event-kind share of matching photos | 0.5 | 0.6 | wrong claims 2 to 0; 1 right title of 9 lost |
| 13 | A merged day: kind by count (8 photos and 20% of the pool, each with this kind as its best kind) | none | chapter captions first | 5 right, 1 arguable, 0 wrong of 6 |
| 14 | Theme memory: 8 distinct moments from 3 or more days | 15 matches | as stated | repeats 7.5 to 1.8; engaging 2.7 to 3.2 |
| 15 | Month memory built from the month's standout events | all eligible photos | the standout events' photos plus the best 25% of the rest (`selection.period_rest_share`, a start value) | built; not yet measured: today 7 to 8 weak photos of 24 |
| 16 | Cap of event memories a month | none | 5 | not reached here (1.7 a month); a safety net |
| 17 | Videos pass the "seen by the meanings" test | never | fix | 0 of several hundred analysed videos eligible |

End to end on the private library, event memories: 14.0 a month to 1.7; extra same-day memories 17 to
0; look-alike share 0.57 to 0.00; judged "varied" 2.7 to 3.5; judged "engaging" 3.1 to 3.6 (the last
across two judge passes; read it as about half a point).

Motion (for c-memmotion, our own starting values): stills about 2 s at a medium pace and shorter for an
upbeat mood; the first shot half as long again, the last twice; two zooms for each pan and no rotation,
aimed at the faces; a burst that thinning removed can return as one split card; cuts inside a chapter,
a fade between chapters. With rule 6 a memory holds 8 to 24 photos, so the title card and the outro
carry more of the film.

## 5. What is still wrong after these values

| Failure kind (judges) | Fix to build next |
|---|---|
| Weak photos, 13 to 14% of members: objects, signs, reference shots, frames through a windshield; three in four have no face | a measured "reference photo" keep-out class for created outputs; a face-less photo needs a higher look score |
| Look-alikes under 0.80 (same place, other framing) | a sliding window in play order (no two neighbours above about 0.70), or one split card |
| Theme memories of routine content | themes from standout days only, or kept as albums |
| No themed title on a merged day | chapter captions by rule 13; place names where positions exist; people once named |
| Small special days missed (3 of the 9 best) | a count-gated kind at a lower bar; hearts and picks as a standout term |

## 6. Limits

- One library, three months, one photographer, almost no positions. Every number is a starting value.
- The cosines are for the PE frame space. MobileCLIP needs its own measurement; vectors of the two
  encoders are never mixed.
- The judges are models. Their agreement is good on "special", weak photos and repeats and poor on
  "engaging" in one pass. The owner's rating of the final set is the missing check.
- 41 days, 18 title claims and 5 to 12 memories a set: a difference of one item is noise.
- The look score and the weak-photo phrases are zero-shot and not yet measured on public sets.

## 7. How this is checked when built

- Database, API and Python rules apply as in the lanes' cards: SQL only in the repository layer with a
  plan test for each new statement, set reads, integer keys inside; pure rules in `src/domain` with unit
  tests that fail before the change.
- Each default of section 4 becomes a field of the `memories_profile` (or the meaning set) so a saved
  value is the one used; a tuning run sweeps them through the pure functions.
- Public measure before a gate: the event segmentation and the look-alike cosine on a public album set
  with event labels, the theme gate on the labelled public groups of the event meanings run, and the
  judge rubric of section 1 on public photos.
