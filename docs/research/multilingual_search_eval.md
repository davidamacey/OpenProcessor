# Multilingual search evaluation (chapter 10, run RQ4)

Decision: arm A (translate the query to English, then today's text tower) is adopted on both encoders; every one of the
five languages reaches at least 1.017 of English recall at 10 and English is unchanged, so lane L-ML runs on arm A.
Arm B (the distilled query tower) misses the bar on both encoders and is not built; arm C is reference only.

Registered 2026-11-29, before anything was scored. Base: `int/ch10`. Written in a code-only pass: no GPU, no
container, no model server and no large weight download were used; every result is pending the coordinator's GPU
run (section "Results").

## Question

For a library on PE-Core L14 336 (`pe_core_l14_336@1`) and one on MobileCLIP2-S2 (`mobileclip2_s2@2`), which way of
searching in another language keeps English search as good as today and reaches at least 0.80 of English recall in
each of five languages, without re-embedding the library's photos?

## Registered header

| Item | Value |
|---|---|
| The five languages | Spanish (`es`), French (`fr`), German (`de`), Portuguese (`pt`), Chinese (`zh`). Owner question 2 (which five) is unanswered; the owner has told the coordinator to decide open questions by the documented default, so the card's default five are used. The list is the `--languages` argument of every script: a later answer re-runs arms A and B for the named languages only (about 20 GPU minutes each); image vectors, English baselines and arm C are language-independent and are reused |
| Arm A, translate | the query is translated to English, then today's text tower of the encoder encodes it. Translate-test, the standard baseline of [XM3600 (Thapliyal et al., EMNLP 2022)](https://arxiv.org/abs/2205.12522). Translator 1: [MADLAD-400 3B MT](https://huggingface.co/google/madlad400-3b-mt) (Apache-2.0, [paper](https://arxiv.org/abs/2309.04662)), Hub revision `fa184c675da0b5c9e1c8694fccd4e12e2d422094`, prompt `<2en> <caption>` (the model card's `<2xx>` target token), 4 beams, `T5ForConditionalGeneration.generate`. Translator 2: the catalogue vision model used text only (the row of rank 100 of `examples/vlm/catalog.tsv`, Apache-2.0; its id is the `--vlm-id` argument, its Hub revision is read from the row), served by the coordinator in the `op-ch10-vlm` container and called through the `openai` client, temperature 0, thinking off, system message "translate to English, reply with the translation only". Both translators run as a job in the product, so the note records seconds per query |
| Arm B, distilled query tower | one multilingual student per encoder, trained to reproduce the frozen English tower's vector of each COCO caption from the caption and from its translation (multilingual knowledge distillation, [Reimers and Gurevych, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.365/), [the sentence-transformers multilingual training page](https://www.sbert.net/examples/sentence_transformer/training/multilingual/README.html) and its `make_multilingual.py` recipe, prior art [clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)). Student: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, 0.47 GB) with a linear projection (no activation) from 384 to the tower's width (1024 for PE, 512 for MobileCLIP). Library's own training API only: `SentenceTransformerTrainer`, `SentenceTransformerTrainingArguments`, `MSELoss` (columns `english`, `non_english`, `label` = the teacher vector of the English text), no hand-written loop. Student output is L2-normalised at use. The image space is not touched |
| Arm C, reference | a natively multilingual image encoder, re-embedding the photos (measured only, never adopted by this run): [SigLIP 2 So400m/16 at 384](https://huggingface.co/google/siglip2-so400m-patch16-384) (Apache-2.0, [paper](https://arxiv.org/abs/2502.14786)), revision `dd658faac399427308559e2c3ac1e99cbe43845d`, and [MetaCLIP 2 worldwide L/14](https://huggingface.co/facebook/metaclip-2-worldwide-l14) (CC BY-NC 4.0, numbers only), revision `f48c6b1784e33f2211894af4d9f1f08381f04f12`, both through `transformers` (`AutoModel`, `AutoProcessor`, `get_image_features`, `get_text_features`). Arm C scores English and all 35 non-English languages of XM3600 |
| Data: test | XM3600 (RQ0, `scripts/datasets/manifests/xm3600.json`): captions in 36 languages (CC BY 4.0), 3,600 photos (CC BY 2.0) of which 3,319 are on disk. The 281 photos RQ0 flagged missing (Flickr rate limit) are never substituted: they are neither queried nor in the gallery, so every recall is over the 3,319 present photos and is not comparable to the paper's 3,600-photo numbers. Text-to-image retrieval: each query is one caption, its photo the only right answer, the gallery the 3,319 photos. One caption per photo and language (the first in the file; `--captions-per-photo` raises it), so a language has up to 3,319 queries |
| Data: training (arm B) | 20,000 distinct COCO train2017 images, one caption each (CC BY 4.0), drawn with seed 4 from `captions_train2017.json`, plus 1,000 other images as a held-out slice for the training loss; each caption translated into the five languages by MADLAD-400 (greedy decoding), 100,000 pairs. XM3600 photos and captions are never in training (see Split) |
| Split | arm B trains on COCO text only; XM3600 is the test set of every arm. A COCO image is dropped from the training draw when its Flickr photo id is an XM3600 photo's (4 of 118,287 are), and a COCO caption is dropped when its normalised text (case-folded, punctuation removed) equals any XM3600 caption of any language; `check_held_out` in `distil.py` refuses to train if any is left (unit-tested). The student's settings are tuned only by the COCO held-out slice, never by XM3600 |
| Metric | recall at 1, 5 and 10 per language, per encoder and per arm, with the number of queries and a Wilson 95 percent interval; the difference to English and the ratio to English at recall at 10 with paired percentile bootstrap 95 percent intervals (10,000 resamples, seed 4, paired over the same photos); seconds per query for arm A (p50, p95 and the load average); for arm B the student's parameter count and its English recall. English recall is measured through today's tower; for arm B also through the student, and both are reported |
| Bar (per encoder, for the chosen arm) | English recall at 10 within 0.02 of today's English tower (for arm B: through the student, or today's tower kept for English, either route passes and the note says which); each of the five languages at least 0.80 of English recall at 10 (point estimate; the interval is reported). Arm B is preferred over arm A when both pass (no model call in a search); arm C is never adopted by this run |
| If the bar is missed | no lane L-ML for that encoder; meanings keep their per-language labels only; the note lists each language's ratio so the owner can see which are close |
| Stop and report | a student's English recall at 10 more than 0.05 below today's tower (the training is wrong, not the method); a run passing 180 minutes |
| Seed | 4 (bootstrap, COCO draw, training, data order) |
| Environment | a run-local venv `ch10-rq4` outside the repository (`python3.12 -m venv`), pins in `scripts/research/multilingual/requirements.txt`; GPU 0 or 2 only, under the shared host lock; never GPU 1. Data roots come from arguments or `MULTILINGUAL_*` environment variables; the tracked tree holds no machine path |

### Open question: licence of the MobileCLIP student

A student distilled to reproduce the MobileCLIP2-S2 text tower learns from a tower under Apple's research licence
(`examples/embedding/catalog.tsv`). Whether a student trained on that tower's outputs may ship under the same terms
as the tower it serves is an open question for the owner and the coordinator; lane L-ML does not ship a MobileCLIP
student until it is answered. The PE student has no such question (PE is Apache-2.0). Student weights stay in the
run's output folder and are not committed.

### Licences

MADLAD-400 3B MT, the student's base model, SigLIP 2 and the catalogue vision model: Apache-2.0. MetaCLIP 2
worldwide: CC BY-NC 4.0 (numbers only). COCO captions: CC BY 4.0. XM3600 captions CC BY 4.0, photos CC BY 2.0.

### Limits fixed before scoring

* One caption per photo and language (the first in the file). XM3600 has two to three; `--captions-per-photo` raises it
  and the bootstrap then pairs per photo (a photo's captions are averaged).
* The photos go through the product's own frame preprocessing (EXIF orientation only). 187 of the 3,319 photos carry a
  nonzero XM3600 rotation field that is not applied; it affects English and every language alike, so the ratios to
  English are not moved by it.
* English recall at 10 "within 0.02" is read as an absolute difference of at most 0.02.
* An arm counts as passing only when every one of the five languages has vectors (a language that did not run is
  listed as not run, never counted as passed).

## Dry run (CPU, code only, 2026-11-29)

Real files, no model, no GPU: `vectors.py dry-run` on the pin and the captions file.

| Item | Count |
|---|---:|
| Photos in the pin | 3,600 |
| Present on disk (the gallery) | 3,319 |
| Flagged missing by RQ0, not used | 281 |
| In the pin as fetched but absent on disk | 0 |
| Queries per language at one caption per photo (`en`, `es`, `fr`, `de`, `pt`, `zh`) | 3,319 each |
| Queries at two captions per photo | 6,638 (`zh`: 6,582) |
| Languages in the captions file besides English | 35 (all have 3,319 queries) |

Arm B text, drawn by `distil.py prepare` from `captions_train2017.json` (591,753 captions, 118,287 images): 20,000
train and 1,000 held-out captions. The XM3600 exclusion removes 4 COCO images (their Flickr photo is an XM3600 photo)
and 28 captions whose normalised text equals one of the 259,855 distinct XM3600 captions. The student trained for one
epoch on 80 rows with random stand-in teacher vectors on the CPU (sentence-transformers 6.3.0, the real
multilingual MiniLM, loss 0.024 train and 0.027 held-out) and encoded the 3 x 3,319 XM3600 queries: the training and
embed code runs end to end; the numbers mean nothing. The translators and the product towers were not run (MADLAD
is 11.8 GB; the product checkpoints are for the GPU pass). Only the MADLAD tokenizer was loaded: it has `<2en>`,
`<2es>`, `<2fr>`, `<2de>`, `<2pt>` and `<2zh>`.

## Results

Scored 2026-11-30 on the 3,319 present photos, one caption per photo and language, 3,319 queries per language.
Raw numbers: `tables.md` and `scores.json` in the RQ4 raw-output folder (`artifacts_local/research/ch10_RQ4/raw/`).
Intervals below are the paired bootstrap 95 percent intervals of the registered header.

**Verdict.** Arm A passes the bar on both encoders. The chosen arm is A for both, so lane L-ML goes ahead on arm A.
Arm B misses the bar by a wide margin on both encoders. Arm C was measured only and is never adopted.

### Today's English

| Encoder | R@10 in English through today's tower |
|---|---|
| `pe_core_l14_336@1` | 0.892 (0.881-0.903) |
| `mobileclip2_s2@2` | 0.891 (0.880-0.901) |

English stays on today's tower in arm A, so the English bar (within 0.02 of today's tower) holds by construction.

### Arm A, translate to English, then today's tower

R@10 per language and its ratio to English (the bar is 0.80).

| Encoder | Translator | es | fr | de | pt | zh |
|---|---|---|---|---|---|---|
| PE, R@10 | MADLAD-400 | 0.934 | 0.971 | 0.978 | 0.931 | 0.908 |
| PE, ratio | MADLAD-400 | 1.046 | 1.088 | 1.096 | 1.044 | 1.017 |
| PE, R@10 | Google small model E4B | 0.935 | 0.973 | 0.982 | 0.938 | 0.933 |
| PE, ratio | Google small model E4B | 1.048 | 1.090 | 1.101 | 1.051 | 1.046 |
| MobileCLIP, R@10 | MADLAD-400 | 0.936 | 0.969 | 0.975 | 0.928 | 0.907 |
| MobileCLIP, ratio | MADLAD-400 | 1.051 | 1.088 | 1.094 | 1.042 | 1.018 |
| MobileCLIP, R@10 | Google small model E4B | 0.937 | 0.969 | 0.977 | 0.932 | 0.931 |
| MobileCLIP, ratio | Google small model E4B | 1.052 | 1.088 | 1.097 | 1.047 | 1.045 |

Every ratio is at least 1.0. The lowest is zh with MADLAD: 1.017 (1.001-1.032) for PE and 1.018 (1.003-1.034) for
MobileCLIP. Every language clears 0.80 on both translators and both encoders.

Ratios above 1 are likely, not proven, due to how XM3600 was built. Native annotators wrote the captions in each
language separately. They did not translate the English ones. A translated query can then describe the photo better
than the English caption does. This run did not test that reason.

The "Google small model E4B" row is the catalogue vision model used for text only, in JSON mode (see the Deviation
below). It scores a little higher on zh (PE 0.933 against 0.908 with MADLAD; MobileCLIP 0.931 against 0.907). The
other languages differ by at most 0.007 at R@10.

#### Translator speed

Seconds per query, 200 queries, 3 repetitions, with the load average at the time.

| Translator | p50 (s) | p95 (s) | Load average (1 min) | Empty replies |
|---|---|---|---|---|
| MADLAD-400 3B MT | 1.41-1.55 | 2.60-3.11 | 14.6-21.3 | not applicable |
| Google small model E4B, JSON mode | 0.36-0.37 | 0.65-0.72 | 14.3-17.7 | 0 |

The host was busy in every repetition, so absolute times are upper bounds. The VLM translator is about four times
faster at p50 on the same load.

### Arm B, distilled query tower

| Encoder | Parameters | Train seconds | Held-out MSE | R@10 ratios, es-zh | Student English R@10 ratio |
|---|---|---|---|---|---|
| `pe_core_l14_336@1` | 118,048,000 | 995.4 | 0.00039 | 0.031-0.040 | 0.043 |
| `mobileclip2_s2@2` | 117,850,880 | 911.5 | 0.00051 | 0.326-0.364 | 0.359 |

Both students trained 5 epochs on 100,000 pairs (5,000 held-out rows), batch 128, learning rate 5e-5, seed 4. The
ratios are against today's English R@10. The student's own English R@10 is 0.039 for PE and 0.319 for MobileCLIP.
That is far more than 0.05 below today's tower, so the stop rule (the training is wrong, not the method) applies too.

Likely reason: undertraining. A zero vector scores 1/1024, about 0.00098, on PE's unit vectors and 1/512, about
0.00195, on MobileCLIP's. The held-out MSE is 0.00039 for PE and 0.00051 for MobileCLIP. So the students explain
about 60 percent (PE) and about 74 percent (MobileCLIP) of the teacher signal. That is not enough to rank 3,319
photos. This is a reading of the numbers, not a tested cause.

The header says the student is tuned only on the COCO held-out slice, never on XM3600. A retune of the student (more
epochs, more pairs, another learning rate) is not part of this run. It is a follow-up idea, not a result.

### Arm C, reference only

SigLIP 2 and MetaCLIP 2 were scored on English and all 35 non-English languages. The full 36-language tables are in
`tables.md`; they are not repeated here. Numbers only; neither is adopted. SigLIP 2 is weak in quz 0.109, mi 0.018,
te 0.061, sw 0.177, bn 0.388, fil 0.419, hi 0.482 and, oddly, de 0.457 (R@10 ratio to its own English), and
also th 0.687 and cs 0.712. MetaCLIP 2 has a weak tail too (quz 0.103, mi 0.021, sw 0.268,
fil 0.495, te 0.568, hi 0.622) but is better on de (1.119).

### What this means

The bar holds for arm A on both encoders, so arm B is not needed. The deciding factor is cost: arm A needs a model
call per query in a language other than English, and the VLM translator is the faster one at about 0.4 s p50.

### Deviation (2026-11-30): the VLM translator is asked for a JSON object

Measured on 30 Nov against the served E2B row of the catalogue (vLLM, its catalogue chat template): for a free-text
translation request the model plans out loud in the reply ("The user wants me to translate the German sentence ...
into English.\n\n1. **Analyze ...") and reaches `max_tokens` before it answers, whatever
`chat_template_kwargs.enable_thinking` says and with or without a system line. The script keeps the first line, so
the stored translation was the preamble; any E2B translation file written before this date is void and kept aside.
The request now adds ` Reply with a JSON object {"english": "..."}.` to the system line and sends `response_format`
`json_object`, the form RQ12 measured; the registered instruction is otherwise unchanged. The raw reply is kept in the
partial file; a reply that is not one JSON object with a non-empty string `english` counts as an empty reply
(`empty_replies`). The pass also writes each finished row at once and resumes after a timeout, and runs 32 requests at
a time. MADLAD is unchanged.

## Follow-up (2026-12-02): one- and two-word queries

Language detection at the shipped minimum relative distance leaves most one- and two-word foreign queries unsure,
and an unsure text is searched untranslated. A text of one or two words the detector is unsure of is now read
again from Lingua's confidence values (README 11.3, `compute_language_confidence_values`): it is foreign when the
best language is not English and English holds less than `FOREIGN_ENGLISH_BELOW` of the probability. A text the
detector already calls English or foreign keeps that answer.

**Method.** The words are the cases of `tests/domain/data/query_language_cases.json`: 317 English words of one or
two words (COCO names, shipped meanings, photo searches, false friends, common words) and the short words of es
(57), fr (55), de (55) and pt (56); Chinese is decided by the ideograph rule and is not part of the split. Each
stratum (English, and each language) is shuffled with `random.Random(20261201)` and cut in half by
`scripts/research/multilingual/short_language_split.py`. The tune half chooses the two numbers of the rule from a grid
(English share 0.02 to 0.15; a "best language leads English by" term of 0.40 to 0.90 or no term): no English word of
the tune half may be called foreign even with the cut-offs loosened by 0.03, then the most foreign words sent on,
then the lowest share and no lead term. The held-out half only reports. The first version of this lane chose
0.08 and a lead of 0.6 by hand on the whole set, so its gain was in sample; the split replaces that claim.

**Result.** Words sent to the translator, of the words in each half:

| Tune half | en | es | fr | de | pt |
|---|---|---|---|---|---|
| distance 0.5 only (before) | 0/158 | 10/28 | 15/27 | 14/27 | 10/28 |
| picked: English share under 0.08, no lead term | 0/158 | 19/28 | 19/27 | 14/27 | 20/28 |

| Held-out half | en | es | fr | de | pt |
|---|---|---|---|---|---|
| distance 0.5 only (before) | 0/159 | 11/29 | 15/28 | 21/28 | 11/28 |
| same rule | 0/159 | 18/29 | 19/28 | 21/28 | 18/28 |

English sent stays 0 on both halves; foreign words sent rise in es, fr and pt and do not fall in de. The tune half
picks no lead term: a lead of 0.6 (my first hand-picked value) sends the same words on both halves, so it is not in
the code. With margin 0 the tune half picks 0.11 and a lead of 0.9, which calls 2 of the 159 held-out English words
foreign: a bare maximum over-fits, hence the margin (0.05 picks 0.06 and a lead of 0.55 and sends fewer on the
held-out half: es 17, fr 16, de 21, pt 16 of 29, 28, 28, 28).

**The `die` margin.** The English word nearest to the cut-off is `die` (best language German 0.59, English 0.089),
0.009 above 0.08; the next, `tie`, is 0.14. The margin is thin, so a new English word below 0.08 would be sent to
the translator, whose reply for an English word is the word itself: a wasted call, not a wrong search.

Run: `.venv/bin/python -m scripts.research.multilingual.short_language_split` (CPU, a few seconds).

## Reproduce

Pins are in `scripts/research/multilingual/requirements.txt`; tests with
`.venv/bin/python -m pytest tests/research_scripts/test_multilingual.py -q --no-cov`. The GPU pass runs under the shared
host lock on GPU 0 or 2 with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, in this order (`$OUT` is the raw-output folder, the data
roots are the `MULTILINGUAL_*` variables the scripts name):

```bash
S=scripts/research/multilingual
python $S/vectors.py dry-run
python $S/vectors.py images --out-dir $OUT                       # both encoders, cached
python $S/vectors.py texts --texts $OUT/texts/today.jsonl        # English queries
python $S/vectors.py embed --texts $OUT/texts/today.jsonl --arm today --out-dir $OUT
python $S/translate.py queries --translator madlad --out-dir $OUT   # arm A, then `embed --arm A_madlad`
python $S/translate.py queries --translator vlm --vlm-id <catalogue id> --base-url <endpoint> --out-dir $OUT
python $S/distil.py prepare --out-dir $OUT
python $S/translate.py train --train-captions $OUT/train_captions.jsonl --out-dir $OUT
python $S/distil.py train --encoder pe_core_l14_336@1 --out-dir $OUT     # then mobileclip2_s2@2
python $S/distil.py embed --encoder pe_core_l14_336@1 --out-dir $OUT    # then mobileclip2_s2@2
python $S/vectors.py reference --name siglip2 --out-dir $OUT            # then metaclip2
python $S/score.py run --out-dir $OUT --references siglip2,metaclip2
```
