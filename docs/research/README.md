# Research notes

Measured snapshots, literature reviews and evaluation plans behind OpenProcessor's design and
performance work. Design decisions live in [`docs/design/`](../design/README.md); this folder holds
the evidence. Conventions for adding or changing a note are in [`CLAUDE.md`](CLAUDE.md).

Notes are dated snapshots. Numbers drift as the code changes, so each note states where, when and
on what it was measured, and every result that matters has a reproduce command.

## Measurement logs (the source for any write-up)

| Note | What it holds |
|---|---|
| [v070_measurement_log.md](v070_measurement_log.md) | The running 0.7.0 log: cluster pass size ladder to 1M crops, ingest and decode-instance sweeps, NVMe versus HDD, contention, search latency, live checks of the embedding fixes. Each section has setup, method, results and reproduce commands. |
| [cluster_eval_baseline.md](cluster_eval_baseline.md) | First cluster-quality baseline from the evaluation harness on public COCO crops. |
| [video_sampling.md](video_sampling.md) | Run RV2: how often to sample video frames for moment search, with both core encoders (bars, arms, decision; in progress). |
| [photo_quality_eval.md](photo_quality_eval.md) | Run R5: does a tiered score, an aesthetic head, phrase pairs or a face landmarker (eyes, smile) pick the best shot of a burst; results against the registered bars and the decision. |
| [cluster_proxy_datasets.md](cluster_proxy_datasets.md) | Public face and vehicle make/model proxy sets for cluster evaluation (LFW, Open Images, Commons set C): licences, counts, sizes, what was skipped and why, reproduce commands. |
| [public_sets_ch10.md](public_sets_ch10.md) | Chapter 10 public sets (RQ0): utility kinds, pet faces, look-up sets, XM3600, Commons event groups and identity groups: counts, licences, fit or numbers only, the XM3600 shortfall, owner actions. |
| [labelled_benchmarks.md](labelled_benchmarks.md) | Established, author-labelled benchmarks to replace the weakly labelled Commons set C for judging embeddings and clustering: protocols, metrics, published numbers and their limits, licences and access (CARS196, VMMRdb, CUB-200, Stanford Online Products, LFW/CALFW/CPLFW), what was downloaded and what was skipped and why, and the benchmark to re-run first. |
| [sentence_parser_eval.md](sentence_parser_eval.md) | Run RQ1 (chapter 10): does a rule parser split a written search sentence into the right chips and leftover words; 100 held-out sentences against the registered bar, the dateparser settings for the parser lane, and the sentence and question sets the evaluation kit and RQ2 read. |
| [question_model_eval.md](question_model_eval.md) | Run RQ2 (chapter 10): does the served vision model turn a question into the right chips, better than the parser alone, with the frozen expected chips and the harness for RQ1 arm B; registered header and bar; four of five candidates scored and all four missed the bar (best 0.33 strict, 0.59 as shown, parser alone 0.49), quiet hold and Qwen3.5-4B pending. |
| [idle_captions_eval.md](idle_captions_eval.md) | Run RQ6 (chapter 10): does a caption written for each photo at idle time add search recall worth its GPU time, on XM3600 with both encoders; registered header and bar, results pending the GPU run. |
| [multilingual_search_eval.md](multilingual_search_eval.md) | Run RQ4 (chapter 10): which multilingual path keeps English search and adds five languages (default es, fr, de, pt, zh) on both encoders, without re-embedding photos; registered header and bar, results pending the GPU run. |
| [event_keep_out_eval.md](event_keep_out_eval.md) | Run RQ11 (chapter 10): what the "same event as an excluded person" keep-out catches and what it costs, two variants on a leak set and realistic rule sets; not adopted, the public leak set does not leak under today's code on either encoder (0.437 and 0.381 percent, inside tolerance). |
| [lookup_eval.md](lookup_eval.md) | Run RQ12 (chapter 10): which catalogue vision model answers "what is this?" for a plant, bird or landmark photo; registered header and bar, results pending the GPU run. |
| [screenshot_probe_eval.md](screenshot_probe_eval.md) | Run RQ10 (chapter 10): does a linear probe on the stored image vectors find the screenshots the phrases miss, on both encoders; registered header and bar, results pending the GPU run. |
| [whiteboard_slide_eval.md](whiteboard_slide_eval.md) | Run RQ8 (chapter 10): does a linear probe find whiteboards and slides better than their phrases, reusing the RQ10 probe; registered header and bar, slide stopped at 36 judged positives, whiteboard probe keeps 3.0 to 3.3 percent of ordinary photos out against the 1.0 percent bar on both encoders, so the phrases stay. |
| [text_area_eval.md](text_area_eval.md) | Run RQ9 (chapter 10): does the area of read text, beside the meanings, keep more utility photos out; registered header and bar; not adopted, today's keep-out already holds recall at 0.98. |
| [pet_reid_eval.md](pet_reid_eval.md) | Run RQ3 (chapter 10): is there a permissive model that tells individual cats and dogs apart, four arms on the same held-out identities; registered header and bar, partial run: only the DogFaceNet face set scored (numbers only), the dog and cat bars wait on the two Kaggle sets. |
| [event_meanings_thresholds.md](event_meanings_thresholds.md) | Run RQ7 (chapter 10): thresholds for the meanings that have none (12 event meanings per event, photo meanings), measured on public data on both encoders; registered header and bar, event meanings scored (fireworks passed on the research vectors and was withdrawn when the vector check failed, so every event meaning keeps the floor), receipt, document and whiteboard photo numbers on MobileCLIP replaced (Part P), the other photo meanings not adopted. |
| [event_meanings_thresholds.md](event_meanings_thresholds.md) | Run RQ7 (chapter 10): thresholds for the meanings that have none (12 event meanings per event, photo meanings), measured on public data on both encoders; registered header and bar, event meanings scored (fireworks adopted on both encoders, seven keep the floor, four parked), photo meanings and the vector check pending the stack window. |
| [sharing_note.md](sharing_note.md) | Chapter 15 note RN15: chapter 13's names against its plan and first merged sources, the link cookie, the content security policy and nginx headers of the share page, Caddy and Tailscale for remote access (spike owed), email headers and `smtplib`, the real client address behind none, one or two proxies, and the lessons of Immich's 2026 shared-link advisories. |
| [accounts_libraries.md](accounts_libraries.md) | Chapter 13 (accounts) note RN13: the pinned sign-in libraries called as their release documents (argon2-cffi, py_webauthn and SimpleWebAuthn, Authlib with joserfc, limits, a user-agent parser), FastAPI's dependency order, with the probes' numbers; what changes a lane card. |
| [accounts_asvs_l2.md](accounts_asvs_l2.md) | Chapter 13 (accounts) note RN13: OWASP ASVS 5.0.0 level 1 and 2 requirements of V3 (cookies, headers, origin checks), V4 to V14 and V16 that apply to sign-in, one row each with the lane, the test that will prove it or the written exception (192 rows: 128 yes, 3 partial, 17 exceptions, 44 not applicable), the session-lifetime justification and the open points for the coordinator. |
| [installer_drive_log.md](installer_drive_log.md) | Installer drives (fresh, re-run, interrupt, control-plane-only, branch mode, upgrade and rollback, edge cases): results and the fixes they led to. |
| [vector_index_vectorchord.md](vector_index_vectorchord.md) | VectorChord (`vchordrq`) as the vector index: sources, our first-round gate B numbers, what a switch changes, and the bars for the gate B arm at 1M, 10M and 100M. |
| [postgres_extensions_survey.md](postgres_extensions_survey.md) | Survey of Postgres extensions and plain-Postgres changes for text, geo, graph, time and operations: adopt-soon items and measure-first items. |
| [cropwright_health_2026-10-29.md](cropwright_health_2026-10-29.md) | Cropwright frontend health pass against a live stack: checks, defects fixed, screenshots index. |
| [ingest_concurrency_tuning.md](ingest_concurrency_tuning.md) | Batch and concurrency sweep for bulk ingest. |
| [pe_encoder_batching_benchmark.md](pe_encoder_batching_benchmark.md) | Batched TensorRT PE-Core-L14-336: parity and throughput. |
| [detector_quantization_results.md](detector_quantization_results.md) | Detector precision, runtime and hardware matrix. |
| [triton_perf_crossvalidation.md](triton_perf_crossvalidation.md) | Batch size versus output payload on a live Triton. |
| [curation_scores.md](curation_scores.md) | Validation of the uniqueness, mistakenness and diversity scores. |
| [retrieval_baseline.md](retrieval_baseline.md) | First search-quality baseline on a test stack with public COCO images, captions and instance annotations. |
| [near_duplicate_detection.md](near_duplicate_detection.md) | Near-duplicate prototypes nd:P0..P2: registration, product-engine encoder parity, copy-level cosine cuts per space and linkage on 26,000 constructed copies, Copydays, exact and perceptual hash tiers (SHA-256 and PDQ cost), the next-cut run R4 and the PE cuts 0.98 to 0.92 on a fresh sample (RW-4). |
| [hybrid_search_eval.md](hybrid_search_eval.md) | Run R3: PostgreSQL text search plus vector search fused by reciprocal rank vs vector alone, on 500 COCO caption queries and 50 unknown-word queries; bar met, no gain. |
| [ingest_write_path_investigation.md](ingest_write_path_investigation.md) | Why bulk ingest looked write- and queue-bound: OpenSearch write-path measurements on throwaway containers, the fixes that followed and the remaining follow-ups. |
| [storage_sizing_and_ingest_baselines.md](storage_sizing_and_ingest_baselines.md) | Index size per item, memory and ingest baselines (faiss figures for old projects, Lucene for new ones), re-measured on the public set. |
| [v060_vector_db_evaluation_plan.md](v060_vector_db_evaluation_plan.md) | Tuned OpenSearch against Milvus, Qdrant, pgvector and LanceDB at 2k, 10k and 100k real vectors; results in `docs/PERFORMANCE.md`. |
| [v060_serving_backend_trade_study.md](v060_serving_backend_trade_study.md) | Serving backend study and experiment plan: rooflines, decision rules and the alternative-runtime head-to-head (#231) and MPS (#403) that still read them. |
| [audits/phase_a1_audit.md](audits/phase_a1_audit.md) | Independent audit of PR #361 (release/0.7.0) and the #357 and #362 fix branches. |

## Clustering

| Note | What it holds |
|---|---|
| [cluster_types.md](cluster_types.md) | The three kinds of clustering (whole image, detection crops, faces), their embedding spaces and code paths. |
| [cluster_config_baseline.md](cluster_config_baseline.md) | Configuration baseline on stored COCO vectors: raw-vector arms (IVF now, 2b k-means, average and complete AHC, Leiden CPM, ECG) on a held-out half, the detector-class prior, the row-order fix, and the diagnostics scripts that reproduce the consolidated note. |
| [gpu_pipeline_prototypes.md](gpu_pipeline_prototypes.md) | Registration and results of the GPU pipeline prototypes PR-0 (harness and the honest GPU number), PR-1 (decoder matrix) and PR-2 (resize and crop on CV-CUDA), short tiered runs on one RTX A6000. |
| [cluster_config_decision.md](cluster_config_decision.md) | Decision after the 3,000-item baseline and the W0c and W0d experiments (acceptance failed on A4 and A6 on a fresh set; a use-case bar for the auto-label loop registered before its data): average linkage inside the detector class with a per-key cut and per-key refusal, no global cut, no novelty state or cross-class suggestions; arm-by-arm kill rules, corrected acceptance bars fixed before a fresh public set, the next experiments (set P size and judge checks) and what WC can build now. |
| [cluster_config_experiments.md](cluster_config_experiments.md) | Results of the CPU experiments the decision note asks for (X0 to X7, X9) on the 3,000-item set: product bars for within-class average linkage, representation arms, novelty, cut transfer, late arrivals, scale and split spread, each as pass or fail with its limits. |
| [cluster_config_fresh_set.md](cluster_config_fresh_set.md) | Results of the W0d experiments: the corrected bars A1 to A7 applied once to a fresh public set, the label-free per-key cut rule, chaining by size on set P and split by descent, each as pass or fail with its limits. |
| [labelling_decisions_m16_0.md](labelling_decisions_m16_0.md) | M16-0 (2026-11-16): decisions per object to label a library on Stanford Cars, CUB-200, FGVC-Aircraft and mixed pools with COCO, under the gate and the page-glance cost models side by side (oracle-tuned, held-out and truth-free settings, seed spread): clusters against a classifier on the person's labels, library size, per-detector-class scopes, the cluster-count rule, calibration, cost of finding the classes; corrections to the first write-up; what was not measured. Plan 16's evidence. |
| [cluster_config_loop_cost.md](cluster_config_loop_cost.md) | Results of wave W0e: the auto-label loop's gate simulated on IVF, one cluster per detector key and within-key average linkage (Z1 on the two sets already read, Z2 on a fresh 8,000-image Open Images vehicle-heavy set with the registered bars U-a to U-d beside A1 to A7, Z3 judge-gated merge), with the registration committed before scoring. |
| [cluster_config_z4.md](cluster_config_z4.md) | Results of Z4 (wave W0f): detector-key roots with and without a label-free hold-back guard, within-key roots and IVF, each run through the auto-label loop's recursion on a fresh 8,000-image Open Images test-split set with the registered bars B-a to B-c. Key roots cost 0.29 decisions per item against IVF's 0.83 at 0.98 precision and the guard removes the minority exposure (9.05 to 0.25 wrong open-set labels per run) for 0.08 more; the open-set bar is unreadable because the test split holds only 758 open-set crops, so the registered rule leaves IVF in place. Registration committed before scoring. |
| [fine_grained_benchmark_plan.md](fine_grained_benchmark_plan.md) | Plan for wave WB, registered before any data: vehicle make and model grouping inside the car key. Covers the data (Commons set C, set C-large, distractors, set P sizes), the embeddings and preprocessing, the within-key methods, metrics including review and loop cost, pre-registered bars, and judge use. |
| [fine_grained_benchmark_results.md](fine_grained_benchmark_results.md) | Results of wave WB against the registered bars FG-0 to FG-7: five encoders and four preprocessing variants on Commons set C plus 10,358 car-key distractors, average linkage, k-reciprocal, DBA, Leiden and ECG inside the key, novelty queue, judge agreement at make and model level, encode cost. |
| [wb2_standard_benchmarks.md](wb2_standard_benchmarks.md) | Embedding and clustering re-run on author-labelled benchmarks (CARS196 zero-shot, CUB-200-2011, Stanford Online Products) in place of Commons set C: registered protocol, sanity check and bars, then results: no challenger beats PE-Core-L, the set C ranking does not reproduce, the registered sanity check was not met (CARS196 near ceiling). |
| [clustering_methods.md](clustering_methods.md) | UMAP, AHC, HDBSCAN and IVF for the residual pool; the IVF-then-refine design. |
| [gpu_clustering.md](gpu_clustering.md) | cuML UMAP backend detection and VRAM budget. |
| [clustering_research_consolidated.md](clustering_research_consolidated.md) | Consolidated clustering reference for whole images, crops, faces and fine-grained groups: internal notes, apps (Immich, PhotoPrism), literature, real-data geometry and whitening diagnostics, recommended stack per kind, real-data experiment plan. |
| [cross_domain_clustering_lessons.md](cross_domain_clustering_lessons.md) | What a sibling speaker-linking system learned and which techniques transfer to multi-view object and face clustering, with an ordered experiment plan for #342 to #345, #354, #372 and #286. |
| [leiden_refinement_prototype.md](leiden_refinement_prototype.md) | Graph-based global refinement (kNN graph, Leiden, split/merge validation) against the current pipeline; CPU and GPU (added when the prototype lands, epic #346). |
| [cluster_research_9oct.md](cluster_research_9oct.md) | Early survey of continuous, recursive, self-refining clustering research. |
| [spatial_datasets.md](spatial_datasets.md) | Public multi-view datasets for the spatial-memory work (#348), research snapshot of 2026-10-29. |
| [cluster_program_outcome.md](cluster_program_outcome.md) | Closing summary of the 0.7.0 cluster research program: what was tried, the decision per arm with numbers, what stays in production, the class-root lead (Z5), parked issues #342 to #346, data licences, reproduce pointers. |

## Serving, decode and models

| Note | What it holds |
|---|---|
| [triton_deep_research_2026-09.md](triton_deep_research_2026-09.md) | External references, production lessons and a performance architecture review for Triton-based vision serving (basis for #40). |
| [dali_gpu_decode_lessons.md](dali_gpu_decode_lessons.md) | GPU decode inside Triton: traps and lessons. |
| [vlm_serving_sizing.md](vlm_serving_sizing.md) | vLLM sizing, flag recon, profile sweep and VLM-versus-VLM comparison. |
| [visual_judge_e0.md](visual_judge_e0.md) | Contact-sheet visual judge harness, the sheet-file backend for hosted judges and the first agreement run (Haiku subagents). |
| [embedding_model_eval_plan.md](embedding_model_eval_plan.md) | Evaluation design for an optional multimodal embedding model and reference arms (LLM-based arms served, encoders on TensorRT), scheduling protocol and metrics schema (#347). |

## Long-term

| Note | What it holds |
|---|---|
| [OpenProcessor_Spatial_Memory_Photogrammetry_Research_README.md](OpenProcessor_Spatial_Memory_Photogrammetry_Research_README.md) | Discovering same-place photo groups, photogrammetry and a dated spatial timeline (issue #348, no milestone; the plan is `docs/design/v070_rebuild/09f_research_spatial_attributes.md`). Not implemented. |
| [import_takeout_immich.md](import_takeout_immich.md) | Chapter 9 note RN9c: which fields a Google Photos Takeout export and an Immich v3.4.2 library carry (time, zone, albums, favourite, archived, description, location, people), the JSON-to-photo matching rules, the Immich API calls in order, and what an import leaves out. |
| [decoders_and_linear_light.md](decoders_and_linear_light.md) | Chapter 9 note RN9b: the decoder, version, licence and system library for AVIF, JPEG XL, MPO, TIFF, PSD, JPEG 2000, SVG and Insta360 `.insp` in the Rust engine; resampling stored renditions in linear light (method, CPU twin, measured error against a float64 reference). |
| [offline_points_of_interest.md](offline_points_of_interest.md) | Chapter 9 note RN9a: offline place names down to a venue; Overture places, OpenStreetMap and GeoNames compared on 2,000 public geotagged photos (hit rates at 100 m and 1 km, a 100-name hand check, load size and time in PostgreSQL), licences, and the adopt decision with the gate bar for lane L-PL. |
| [image_slim_note.md](image_slim_note.md) | Chapter S note RS: a keep, move or drop decision for every requirements line, the torch-free PE tokenizer, export on CPU torch, SAM 3 and Beat This! pins, one ffmpeg, FAISS wheels, tritonclient extras, trainer on Python 3.13, the PE engine build without trtexec, Lingua size, and the W0/W1 measurements still owed |
| [import_apple_photos.md](import_apple_photos.md) | Chapter 11 note RN11: what an iCloud Photos data copy and an osxphotos export of a Mac library carry (files, the `Photo Details` CSV, XMP sidecars), how rows pair with files inside one ZIP part, and what is not carried; each column marked Apple, tool docs, observed or not stated |
| [print_pdf_stack.md](print_pdf_stack.md) | Chapter 12 note RN12: the print PDF stack (krilla, lopdf, xmp-writer, img-parts, rustybuzz) proved on a 300-page spike against 8 PDF/X-4 rules; shop page rules (Prodigi, Lulu), output-intent profile, fonts, country paper defaults from CLDR, JPEG quality for print |
| [video_engine.md](video_engine.md) | Chapter 14 run RV5: the video engine on DeepStream 9.2 in C++ (decision); runtime slot add and remove, per-source seek, tracker ReID meta, grpc++ on the base image, the codec matrix of video set V with refusals, rotation and mixed sizes in one batch, arm B for stills, the licence clauses of the pinned image, and the timing rows owed to an exclusive window. |
| [video_trackers.md](video_trackers.md) | Chapter 14 run RV6: tracker, detection interval, face path and detector precision of the video engine on judged set V people and COCO val; bars, arms and deviations registered; decision pending (per-arm numbers are private by the DeepStream licence). |
| [phone_stack_note.md](phone_stack_note.md) | Chapter 16 note RN16: what the official pages say about tusd 2.10.4 (flags, hooks, IETF draft interop 3 to 6, image user and digest), URLSession resumable and background uploads, UniFFI 0.33, XcodeGen and fastlane; nothing measured yet (no Mac or Docker in the lane), the spike commands, the open points, and the changes owed to the interface. |

## Related material elsewhere

- A domain-specific bake-off paper (curated, cluster-stratified training data and a detector comparison) is maintained privately outside this repository; its data-engine section corresponds to the ingest, clustering and split work measured in these notes. The public write-up of the systems work is planned from the measurement logs (see "Writing up" in [CLAUDE.md](CLAUDE.md)).

- Raw benchmark JSON used by the docs: [`docs/benchmarks/`](../benchmarks/).
- Performance numbers and acceptance bars: [`docs/PERFORMANCE.md`](../PERFORMANCE.md).
- Market and competitor analysis: [`docs/market/`](../market/).
- Bench and evaluation tooling: `scripts/bench/` (`cluster_eval*.py`, `cluster_ladder.py`, `scale_run.py`).
