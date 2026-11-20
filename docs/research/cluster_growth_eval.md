# Cluster growth: how clusters should be updated as photos are added (run R2, registered 2026-11-19)

| Field | Value |
|---|---|
| Date | registered 2026-11-19, before anything is scored; results are filled in after the replay |
| Status | REGISTERED. No number below this table has been measured yet |
| Decision | pending: filled in after the replay and the timing rows (one line, beginning `Decision:`, goes here) |
| Question | When a project keeps growing, which way of updating the clusters, with which fitting method, gives accurate groups for the least labelling work, never undoes work a person already did, and stays fast when a very large batch arrives? |
| Used by | lane W3 of chapter 7 (builds the way and the fit that win; not run if the bar is missed) |
| Code | `scripts/research/cluster_diag/growth_replay.py` (driver), `streaming.py` (the update rules), `loop_sim.py` (the person's labelling loop), `fit_timing.py` (timing rows); tests `tests/research_scripts/test_cluster_growth_replay.py`, `test_loop_sim.py` |
| Environment | venv `<scratch>/venvs/c3-r2` (pins in `scripts/research/cluster_diag/requirements_e_means.txt`): `faiss-cpu==1.16.0` (has `faiss.contrib.e_means`), numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1 |

## 1. Published sources

- e-means: arXiv 2611.09501 (Meta, November 2026), shipped as `faiss.contrib.e_means` in FAISS 1.16.0. Used here as `NumpyEmeans(d, k, spherical=True)` (cosine mode), default `nepochs=5`; the labels are taken from `assign()` on the fitted centroids.
- Incremental clustering as practised (assign to the nearest centre, refit rarely): scikit-learn clustering guide (mini-batch k-means, BIRCH).
- The person's labelling loop is the auto-label loop's gate and recursion as simulated by `loop_sim.py` and `gate_sim.py` (theta 0.9, alpha 0.05, at most one dissent, split into 4, depth 3).

## 2. Data (names from `artifacts_local/datasets/REGISTRY.md`)

| Set (registry name) | Objects | Classes | Vectors |
|---|---|---|---|
| Stanford Cars, test split (`cluster_eval/cars196`, `encoder_eval`) | 8,041 | 196 | crop vectors of the product's crop encoder (`pe_core_l14_crop224`, 1,024 dimensions), made for note `labelling_decisions_m16_0.md`; file `artifacts_local/speed_1113/cluster_rule/vectors/cars.vec.npy` |
| CUB-200-2011 (`crop_cub`) | 11,788 | 200 | `.../vectors/cub.vec.npy`, same encoder |
| FGVC-Aircraft (`crop_aircraft`) | 10,000 | 100 | `.../vectors/aircraft.vec.npy`, same encoder |

No vector is computed again. Every object of a set is replayed. The detector class is not used (today's
fit clusters all crops of a project together). Public data only; set P is not used.

## 3. The three ways and the two fits (fixed)

Fits (both cosine, unit vectors, K by today's rule `K = max(1, min(512, n // 6))`):
`kmeans` = today's `ivf` fit (`faiss.Kmeans`, spherical, 50 iterations, one redo, the run's seed; the
parameters of `src/services/clustering/run.py::_fit_ivf`); `emeans` = `NumpyEmeans(spherical=True)`.
The replay venv cannot import the product module (it imports the whole app), so the k-means call is
written once in `growth_replay.py`; a test in the product venv holds it equal to `fit_pool('ivf', ...)`.

| Way | What happens when a batch of photos arrives |
|---|---|
| A, today | the fit runs on every object so far; cluster identities are carried over by member overlap (`src.domain.group_lineage.match_groups`, the matcher `carry_over()` uses) and **the anchor pin is on**: every member of an identity that is anchored is put back into it (the logic of `carry_over._pin_anchors`, which needs a database session and so cannot be called here); the members the pin overrode are `anchored_moves` |
| B, grow only | the first batch is fitted; after that nothing is fitted again. A new object joins its nearest cluster (cosine to the cluster's unit mean) if its distance is within the cluster's own cut, else it opens a new cluster. Objects are placed in arrival order in chunks of 256: inside a chunk, joins are decided against the state at the chunk start and the objects that do not fit are placed one by one (so they can join a cluster opened a moment earlier in the same chunk) |
| C, grow and tidy | as B for new objects; then every object that sits in a cluster no person has looked at yet (so: this batch's objects that opened or joined a fresh cluster) is fitted again together, with today's K rule on that pool, replacing those clusters. Clusters a person has looked at keep their members |

**The cluster's own cut** (B and C): `cut_c = f * r_c`, with `r_c = (n_c * d_c + 5 * d_pool) / (n_c + 5)`;
`d_c = 1 - |S_c| / n_c` is the mean cosine distance of the cluster's members to its centroid (`S_c` is the
sum of the members' unit vectors; this identity is exact), `d_pool = 1 - sum|S_c| / sum n_c` is the same over
all clusters (so a cluster of one still has a cut), and `f` is the one tuning factor, from the grid
`1.0, 1.25, 1.5, 2.0, 3.0`.

**Fitting `f` (one set fits, the other two score).** For each set, way B with k-means, the random order, five
seeds, every `f` of the grid, and way A with k-means in the same conditions are replayed on that set. The
`f` chosen for the set is, among the grid values whose mean decisions per object are not above way A's on
that set, the one with the highest mean in-class share (ties: lower decisions); if none qualifies, the
lowest-decision value. Each target set is scored with the `f` chosen on each of the *other two* sets;
both scores are reported and the bar must hold for both.

## 4. The simulated person

After each batch, once the update has run, the person labels by cluster: the loop of `loop_sim.py` runs on
every cluster that has an object nobody has labelled yet. Labelled objects (asked, reviewed or propagated
earlier) are never decided again; answers the person already gave count as reused answers in the gate
(`prior`), propagated objects count as members but never as answers (`fixed`). The labeller is an oracle
(the true class). No object stays unlabelled after a batch.

- A cluster is **looked at** when the loop made at least one decision in it (any answer or review).
- A cluster is **anchored** (way A's pin) when the loop propagated a class to at least one of its members, that is, the
  person accepted it as a group. A cluster the person only went through object by object is looked at but not anchored.

## 5. Replays

Ten batches per set, a fixed seed for the batch order: `ORDER_SEED = 20261119`.

| Order | Batches |
|---|---|
| `random` | one random permutation of the set, cut into 10 equal batches |
| `by_class` | the objects sorted by class name (random inside a class), cut into 10 equal batches, so new kinds arrive late |
| `large_batch` | a random permutation; nine batches of `n // 19` objects and the 6th batch ten times that (the remainder goes to it) |

Five seeds per replay (`0` to `4`): they seed the fit and the loop's draws; the batch order is the same for all seeds of an order.

## 6. Measures (per way, per fit, per set, per order, per seed; averaged over seeds, paired by object or by seed)

1. **Accuracy at the end** (after the last batch): `purity` = share of objects whose true class is the plurality true
   class of their final cluster; `in_class` = share of objects whose true class equals the cluster's name, the plurality
   of the answers the person gave inside the cluster (a cluster without answers names nothing, so its objects count as wrong).
   Also recorded, not barred: `label_accuracy` (the labels the person's work left, propagated errors included, against the truth).
2. **Work**: decisions per object (answers plus reviews over all objects in the set) over the whole replay.
3. **Disruption**: objects present before a batch, in a cluster that was looked at, whose cluster identity differs after the
   update. For way A it is reported in two parts, `unheld` (moves the pin did not hold) and `anchored_moves` (members the pin had
   to override), and the table's disruption is their sum.
4. **Steadiness**: mean adjusted Rand index over the 10 seed pairs of the final partitions (same order).
5. **Cost**: fit and update seconds per batch inside the replay (indicative, shared host), and in `fit_timing.py` at 10,000,
   100,000 and 1,000,000 vectors (peak memory included): the refit of way A with each fit, the update of 100,000 new
   objects of way B and way C, on CPU and on a GPU, three repetitions with the load average beside each row. The 1,000,000
   vectors are the synthetic scale vectors of `openprocessor-research-cache/cluster_ladder` (a timing needs no labels; the
   note says so beside the rows).

## 7. Bar (from the card; written before the run, never moved)

A way is adopted only if all hold:

1. disruption is 0 on every set, order and seed (way A is the baseline and is not adopted);
2. end accuracy is not below way A's with the same fit, on every set and every order, the large batch included: for both
   `purity` and `in_class`, the paired bootstrap interval (10,000 resamples over objects, per-object indicator averaged over the
   five seeds, resampling seed `20261119`) of way minus A has its upper end at or above 0, for the `f` fitted on each other set;
3. work is not above way A's: the paired interval over seeds (same bootstrap) of way minus A has its lower end at or below 0;
4. an update of 100,000 new objects finishes within 60 seconds without running out of memory, at 10,000, 100,000 and
   1,000,000 stored vectors; hardware stated; met if the CPU row or the GPU row meets it.

If B and C both pass, the one with the higher pooled end `in_class` wins, C only if its paired interval over B lies wholly above 0;
a tie goes to B. The fit is e-means only if its accuracy is not below k-means (same way, same interval rule, both measures)
and its steadiness is higher on every set and every order; otherwise k-means stays. If no way passes, today's behaviour stays and
the note says by how much each missed. Rates carry the sample size and a Wilson 95% interval.

## 8. FAISS pin and how the product would use e-means

The product pins `faiss-gpu-cu12==1.14.1.post1` (`requirements.txt`), which has no `faiss.contrib.e_means`. The note closes with one of two lines
(to be chosen after the package index is read): "e-means adopted: a `faiss-gpu-cu12` release with it installs in the API image: <version>" or
"e-means: adopt at the next pin move; k-means ships". E-means would be a fit option inside the existing method: the run's `params`
get a key `fit` with values `kmeans` (today) and `e_means`; `cluster_partitions.method` keeps its values, so there is no migration.

## 9. Results

Not yet measured.
