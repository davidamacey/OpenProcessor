# Changes to the held-out sets after they were written

The sets were written before any parser code (see `brief.md`). Every later change is listed here, with its reason.
A change never uses the tune sets: they were seen while tuning, so they would leak into the held-out score.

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
