# Changes to the held-out sets after they were written

The sets were written before any parser code (see `brief.md`). Every later change is listed here, with its reason.
A change never uses the tune sets: they were seen while tuning, so they would leak into the held-out score.

## 2026-12-04: town keys are GeoNames ids

- **What changed.** 21 of the vocabulary's 24 `locality:<id>` keys became the GeoNames id the product serves (the other 3 below), in
  `vocabulary.json` and in every place chip of `sentences_heldout.jsonl`, `sentences_tune.jsonl`,
  `questions_expected_heldout.jsonl` and `questions_expected_tune.jsonl` (112 replacements). Only keys changed; no
  text, chip kind or word. `tests/research_scripts/test_question_model.py` held Rome's old key and follows.
- **Why.** The RQ1 snapshot took its town keys from an older place index. The product's keys are
  `locality:<GeoNames id>` (`src/domain/place_keys.py`; `library_place_reads.py` builds them from
  `photo_places.geonames_id`), so they are the same on every stack. Since the kit compares places by key (K-w12-1),
  the old keys matched nothing: the sentences row fell from 86/88 to 77/100 with a town chip on every new miss.
- **Source of the new ids.** `scripts/research/sentence_parser/rekey_places.py` (read-only GETs on the c10-und-w13
  library): the name must be listed once by `GET /library/places?level=locality`, and where
  `GET /library/search/understand` reads the name as a town (chip or alternative) it must give the same key. The ids
  are checked against `tests/research_scripts/fixtures/sentence_set_geonames.json`.
- **Three towns became regions.** Prague, Tokyo and New York changed key and kind (`locality` to `admin1`; name and
  photo count stay) in `vocabulary.json` and in every place chip of the set files. The rule: when the library holds no
  town of exactly that name, the expected chip is the place the product grounds the name to, as long as that is a
  correct reading that covers the photos. The w13 library's photos of these cities sit in neighbourhood towns (Nové
  Město and Královské Vinohrady, Asagaya-minami, "New York City" locality:5128581), and typed alone the product serves
  "Prague", "Tokyo" and "New York" as the regions below, with no town alternative. "New York" is read as the state, a
  superset of the city. `rekey_places.py --region-fallback` records the rule (without the flag an unresolved name
  still stops it); `SITE_OF_PLACE` gained the three keys, planting each region's photos at the same city as before.
- **Two region codes.** `admin1:JP.01` (Hokkaido) became `admin1:JP.12` and `admin1:AT.05` (Tyrol) became
  `admin1:AT.07`, in the vocabulary and the set chips (and in `SITE_OF_PLACE`, which plants the photos by key). The
  snapshot's codes were not GeoNames codes: JP.01 is the ISO 3166-2 number of Hokkaido, and AT.05 is Salzburg in
  GeoNames. The product's gazetteer is GeoNames (`admin1CodesASCII.txt`, `fetch_geonames.py`), where Hokkaido is
  JP.12 and Tirol is AT.07; the understand route serves those keys for the typed names. `rekey_places.py` now checks
  every admin1 and country of the vocabulary the same way: the key served for the exact name must be of the same
  level and country, and replaces the vocabulary's.
- **Provence stays.** `admin1:FR.93` is right (GeoNames' code of Provence-Alpes-Côte d'Azur), but the product does not
  read "Provence" as a place (an alias gap), so the resolver reports it unresolved and the guard test names it as the
  one exception.
- **Not changed.** The product also reads Berlin, Kyoto, Lisbon, Oslo, Salzburg, Vienna and Zurich as the region first,
  with the town as the alternative. Their expected chips stay the town key; those sentences are right only after one
  pick. That ranking is a product question, not a set change.

| old key | new key | name |
|---|---|---|
| locality:2958221 | locality:2950159 | Berlin |
| locality:2963855 | locality:2988507 | Paris |
| locality:2971373 | locality:2643743 | London |
| locality:2976764 | locality:2759794 | Amsterdam |
| locality:2985350 | locality:2761369 | Vienna |
| locality:2989799 | locality:3169070 | Rome |
| locality:2997657 | locality:3128760 | Barcelona |
| locality:2999574 | locality:2657896 | Zurich |
| locality:3012236 | locality:3176959 | Florence |
| locality:3013977 | locality:3164603 | Venice |
| locality:3016652 | locality:2867714 | Munich |
| locality:3018977 | locality:2267057 | Lisbon |
| locality:3025552 | locality:1857910 | Kyoto |
| locality:3031295 | locality:2766824 | Salzburg |
| locality:3032612 | locality:2996944 | Lyon |
| locality:3039614 | locality:3143244 | Oslo |
| locality:3041197 | locality:264371 | Athens |
| locality:3048806 | locality:2147714 | Sydney |
| locality:3055755 | locality:5391959 | San Francisco |
| locality:3059182 | locality:3413829 | Reykjavik |
| locality:3065162 | locality:2964574 | Dublin |
| admin1:JP.01 | admin1:JP.12 | Hokkaido |
| admin1:AT.05 | admin1:AT.07 | Tyrol |
| locality:2989249 | admin1:CZ.52 | Prague (Hlavní město Praha) |
| locality:3006717 | admin1:US.NY | New York (state) |
| locality:3011468 | admin1:JP.40 | Tokyo (Tokyo-to) |

## 2026-12-04: Algarve key, and H092's person

- **The Algarve key.** `admin1:PT.14` becomes `admin1:PT.09` in `vocabulary.json`, in H096's place chip and in the
  place chips of QH058, QH060 and QH080. The RQ1 snapshot took its admin1 keys from another place database. In
  GeoNames, the product's gazetteer, PT.14 is Lisbon and PT.09 is Faro, the district the Algarve covers. The kit's
  `SITE_OF_PLACE` plants the Faro photos for the key, so it moves with it. The name stays "Algarve".
  The product reads "Algarve" as PT.09 once it reads admin1 alternate names; until then H096 is not servable.
- **H092's person.** "Ilan Ramon" (P075) becomes "Abiy Ahmed" (P146). The curated identity references refuse Ilan
  Ramon: he is clear in only about 3 of his 17 photos. A held-out sentence naming him can never be served, and no
  held-out spare of the same shape exists (the held-out set has exactly 100). The sentence keeps its shape (place,
  class, person, date) and its other chips. The person was chosen by a fixed rule: the first, in name order, of
  the vocabulary's people that the gate library names and that no other held-out sentence uses.
  Gate evidence: `artifacts_local/reports/gates/combined/GATE.md`, the row "ch10 K-w2-3 traced".

## 2026-12-04: H061's person

- **H061's person.** "Victoria, Crown Princess of Sweden" becomes "Princess Margaret, Countess of Snowdon" (P044).
  The gate library cannot group Victoria: her 13 photos are the 2010 wedding category, with one strong face (she is a
  tiny figure in the carriage). The kit lists her under `too_few_faces`, so the sentence cannot be served.
- H061 tests a person's name that the chip rules leave as words: a name of five folded words is longer than the
  four-word chip limit. The fixed rule of the H092 swap (the first named, unused vocabulary person) would pick a
  name that becomes a chip, and that would change what the sentence tests. Only one other vocabulary person has a
  name of five or more words, Princess Margaret. The gate library names her, with 13 photos whose main face the
  references mapped (at least `MIN_GATED_FACES`, 6), and no held-out sentence uses her. The expected parse keeps
  its chips (bird, spring 2020, fujifilm), and its words become her name's.
