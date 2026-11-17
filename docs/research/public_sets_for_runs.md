# Public sets for the chapter 3 runs (run R0)

Decision: pending (filled in when the run ends).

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
