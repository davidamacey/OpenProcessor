"""Who writes and who reads each table that a research revision creates, and in which wave.

Pure data (docs/design/v070_rebuild/02d_research_seam_schema.md section 0.1). A table without a
0.7.0 writer or reader says so, and a schema test stands in for the reader.
"""

TABLE_USE: dict[str, tuple[str, str, str]] = {
    'assist_loop_budget_ledger': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_budgets': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_iterations': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_nodes': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_proposals': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_reviews': (
        'the loop review route (POST .../review: a person verifies or blind-audits a machine label)',
        'the loop review and metrics routes (the queues skip decided labels; the metrics sum the rows)',
        'W2.1',
    ),
    'assist_loop_runs': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'assist_loop_selections': (
        'the assist_loop job (lane 4D)',
        'the loop routes (status, metrics), the budget gate',
        'W2.3a',
    ),
    'backup_runs': (
        'the backup, verify, prune and restore jobs and the reconcile (lanes L-BK, L-VF, L-SC, L-RS)',
        'the backup routes, the schedule tick and the verify (lanes L-BK, L-SC, L-VF)',
        'chapter 11',
    ),
    'backup_targets': (
        'the backup target settings route and the CLI target commands (lanes L-BK, L-CLI)',
        'the backup routes, the schedule tick and every backup job (lanes L-BK, L-SC)',
        'chapter 11',
    ),
    'cluster_activation_events': (
        '4F activation transaction (one row per activation, rollback or edit)',
        'none: the audit record an operator reads in SQL to see which partition served when (kept, Q6)',
        'W2.3a',
    ),
    'cluster_activations': (
        '4F activation transaction',
        'the cluster serving routes, cluster_fill, the assist loop',
        'W2.3a',
    ),
    'cluster_identities': (
        'cluster_run (record_partition: a new identity per new cluster, the last partition of a kept one)',
        'the keys of partition_clusters.cluster_uid and entities.cluster_uid (the uid a cluster keeps across runs)',
        'W2.3a',
    ),
    'cluster_memberships': (
        'cluster_run (record_partition, 4F)',
        'the cluster routes, the activation transaction, cluster_fill, the assist loop (pinned.partition)',
        'W2.3a',
    ),
    'cluster_partitions': (
        'cluster_run (record_partition, 4F)',
        'the cluster routes, the activation transaction, cluster_fill, the assist loop (pinned.partition)',
        'W2.3a',
    ),
    'embedding_model_versions': (
        'the catalog sync in db-migrate; the W3 gate G7 writes engine_parity_min_cos once',
        'embedding_space() and the search builder (ES-A, ES-C)',
        'W2.2',
    ),
    'embedding_reindex_runs': (
        'the embedding_reindex job (ES-B)',
        'the job status route',
        'W2.3a',
    ),
    'embedding_spaces': (
        'project create (three default spaces) and the 0.6.0 upgrade',
        'the search builder (ES-C), embedding_reindex',
        'W2.2',
    ),
    'partition_clusters': (
        'cluster_run (record_partition, 4F)',
        'the cluster routes, the activation transaction, cluster_fill, the assist loop (pinned.partition)',
        'W2.3a',
    ),
    'serving_reports': (
        'op.periodic.serving_inventory',
        'the frame engine router of B4 4B (a server whose report lacks the model gets no call)',
        'W2.1',
    ),
    'vlm_usage_hourly': (
        'every VLM caller',
        "the assist loop's budget gate (4D) and the VLM usage figures",
        'W2.3a',
    ),
    'analysers': (
        'the analyser repository: ingest, region stage, VLM, auto-label, probe, scores (steps 2 to 4)',
        'every result reader (joined for kind, name, version); the analysis ledger work list',
        'storage steps 2-4',
    ),
    'analysis_ledger': (
        'ingest and every analyser writer, one row per photo and kind (steps 2 and 4)',
        're-run work lists (equality with the current analyser), the status routes',
        'storage steps 2-4',
    ),
    'assist_answers': (
        'the assist-loop answer writer (step 4)',
        'the item wire (assist answer attributes)',
        'storage steps 2-4',
    ),
    'box_state': (
        'the fold: apply() under the item lock (steps 3 and 4)',
        'box rows of the item wire, the region editor, text search (step 5)',
        'storage steps 2-4',
    ),
    'box_texts': (
        'the region stage and the text readers (step 4)',
        'the fold (text consensus per box); the region editor',
        'storage steps 2-4',
    ),
    'claim_kinds': (
        'revision 0010 (seeded from src/domain/claim_kinds.py)',
        'the claims foreign key; a test asserts it equals the domain catalogue',
        'storage steps 2-4',
    ),
    'claims': (
        'every human write path through the claim repository (step 3); imports and combine',
        'the fold (apply), the undo walk, the history routes (steps 3 and 5)',
        'storage steps 2-4',
    ),
    'class_opinions': (
        'the VLM, auto-label, classifier, propagation, adopt-detector and import writers (steps 3 and 4)',
        'the fold (machine class precedence), raw-label aggregations',
        'storage steps 2-4',
    ),
    'detections': (
        'ingest and re-detect (steps 2 and 4)',
        'the fold (machine geometry and detector class)',
        'storage steps 2-4',
    ),
    'entities': (
        'the people grouping, the graph build and the gallery fold (create_machine_entity)',
        'the people, places, memories and graph reads of the library',
        'phase 5',
    ),
    'entity_edges': (
        'the gallery fold (memberships), the events job, the memory and meaning writers, the keyword import',
        'the person faces, the exclusion sweep and the result readers',
        'phase 5',
    ),
    'entity_relations': (
        'the graph build, through graph_relations.write_diff (the stages of library_graph_build)',
        'the graph stages, the memories triggers and the person and memory facts served from the graph',
        'memories knowledge graph',
    ),
    'entity_state': (
        'gallery_state.store_entity_states from the fold (apply, human acts)',
        'the people listing, albums, timelines, memory views and person details',
        'phase 5',
    ),
    'erasure_jobs': (
        'the erasure job (storage step 3)',
        'the append-only triggers (op_erasure_allows); the erasure routes',
        'storage steps 2-4',
    ),
    'face_state': (
        'gallery_state.store_face_states from the fold; the face assignment and grouping jobs',
        'the people filter and listing, the exclusion predicate, the person faces',
        'phase 5',
    ),
    'faces': (
        'the face detector writer (step 4)',
        'the face routes and the people grouping',
        'storage steps 2-4',
    ),
    'item_notes': (
        're-detect and import reconcile (steps 3 and 4)',
        'the item wire (proposal_chain)',
        'storage steps 2-4',
    ),
    'item_projections': (
        'the projection job (step 4)',
        'the visualization routes',
        'storage steps 2-4',
    ),
    'item_region_results': (
        'the region stage (step 4)',
        'the fold (region status), the region worker poll',
        'storage steps 2-4',
    ),
    'item_scores': (
        'the uniqueness and mistakenness jobs (step 4)',
        'review sorts and the item wire',
        'storage steps 2-4',
    ),
    'item_state': (
        'the fold: apply() under the item lock (steps 3 and 4)',
        'every list, count and facet read (step 5)',
        'storage steps 2-4',
    ),
    'items': (
        'ingest and attach (steps 2 and 4)',
        'every item join; the item lock',
        'storage steps 2-4',
    ),
    'membership_state': (
        'gallery_state.store_memberships and delete_photo_memberships from the fold',
        'albums and their order, events, memories (themes, eligibility, titles), the metadata view',
        'phase 5',
    ),
    'photo_capture': (
        'the capture parser at ingest (step 2)',
        'the timeline and map reads (phase 5)',
        'storage steps 2-4',
    ),
    'photo_colours': (
        'ingest and the video poster, in the photo transaction: the colours a photo clearly shows',
        'the colour filter and the ranked list of one colour',
        'chapter 9',
    ),
    'photo_derivatives': (
        'ingest (the derived-file rows of a photo), combine and attach',
        'the tiles, the video frames and the combine reads',
        'phase 5',
    ),
    'photo_face_traits': (
        'the expressions stage of ingest and backfill (plan 17, lane CQ7), with the face scores in one transaction',
        'the eyes and smiling filters, the cull reasons and the memory smile share (lanes CQ8 and CQ9)',
        'plan 17, sections 3.4 and 3.5',
    ),
    'photo_files': (
        'ingest, the source scan and the phone upload (library_files)',
        'every read of an original or derived file: tiles, zips, the frame engine, reprocess',
        'phase 5',
    ),
    'place_details': (
        'the places stage of the graph build',
        'the events job (the home model), the first-visit term and the trip titles',
        'memories knowledge graph',
    ),
    'photo_focus_grids': (
        'the signals stage of ingest and backfill (plan 17, lane CQ7), beside photo_signals in one transaction',
        'the focus route and the blur cause (lane CQ13)',
        'plan 17, section 6',
    ),
    'photo_machine_captions': (
        'the library_captions job (src/services/library/captions.py), one row per photo it described',
        'the photo detail, the word-search document (src/db/repos/search_copy.py) and the page of photos still to caption',
        'plan 23, card F18a',
    ),
    'photo_places': (
        'the place job (lane L-A6, src/services/library/places.py)',
        'the place filter, lists and facet, the photo detail and the alt text (lane L-A6)',
        'chapter 4',
    ),
    'photo_provenance': (
        'dataset import and combine (step 3)',
        'the photo wire (import and origin fields)',
        'storage steps 2-4',
    ),
    'photo_signals': (
        'the signals stage of ingest and backfill (ingest_library)',
        'the quality filter, culling, stacks, compare, colours and the memory reads',
        'phase 5',
    ),
    'photo_state': (
        'photo_state.store_photo_states through store_states and the gallery acts (lane GF)',
        'the library lists, people and vocabulary reads, memories, prints and search paths',
        'phase 5',
    ),
    'photos': (
        'ingest, one transaction per commit group (step 2)',
        'every photo read; attach and erasure lock it',
        'storage steps 2-4',
    ),
    'probe_predictions': (
        'the probe scoring job (step 4)',
        'review sorts and the wire probe_actionable',
        'storage steps 2-4',
    ),
    'raw_label_clusters': (
        'the raw-label clustering job (step 4)',
        'raw-label aggregations',
        'storage steps 2-4',
    ),
    'region_boxes': (
        'the region stage and imports (step 4)',
        'the fold (machine boxes)',
        'storage steps 2-4',
    ),
    'text_lines': (
        'the OCR writers (step 4)',
        'text search and the photo wire',
        'storage steps 2-4',
    ),
    'vector_gaps': (
        'the embedding reindex job and the vector writers (step 6)',
        'the embedding-state reader',
        'storage steps 2-4',
    ),
    'geo_places': (
        'the place loader (lane L-A6)',
        'the nearest-place query of the place job (lane L-A6)',
        'chapter 4',
    ),
    'video_frames': (
        'the video analysis job (lane L-VI2)',
        'the moment reads, the face tracks job and the highlight job (lanes L-VSR, L-VFT, L-VTR)',
        'chapter 14',
    ),
    'video_object_tracks': (
        'the video analysis job (lane L-VI2)',
        'the objects of a video, the videos-with-a-class filter and the moment search (lanes L-VOB, L-VSR)',
        'chapter 14',
    ),
    'video_still_boxes': (
        'the video analysis job, which writes the boxes of the stills it keeps (lane VC7), and the prompt job, which writes the hits of the active prompt set on them (lane VC8)',
        'the send of a video to a labeling project (lane VC7) and the prompt job, which reads the classes a still holds (lane VC8)',
        'plan 13',
    ),
    'video_face_tracks': (
        'the face tracks job (lane L-VFT)',
        "a person's videos and the video's people (lanes L-VFT, L-VSR)",
        'chapter 14',
    ),
    'video_captions': (
        'the captions job (lane L-VCAP)',
        'the caption routes and the player (lane L-VCAP)',
        'chapter 14',
    ),
    'video_caption_text': (
        'the captions job (lane L-VCAP)',
        'the moment search over words said or shown in captions (lane L-VSR)',
        'chapter 14',
    ),
    'video_highlights': (
        'the highlight job (lane L-VTR)',
        'the video detail, the highlight clip and the memories (lanes L-VTR, L-MV)',
        'chapter 14',
    ),
    'motion_clips': (
        'the scan, the motion-photo adoption and the phone upload, whenever a photo gains a motion member (lane F2a)',
        'the motion playback plan and the prepare-ahead of Live photos (lane F2a)',
        'chapter 14',
    ),
    'library_videos': (
        'the source scan (lane L-M1b)',
        'GET {L}/videos and the track reader (lane L-M1b)',
        'chapter 4',
    ),
    'erased_originals': (
        'the erasure runner, for an original it erased from a source folder (lane L-V4)',
        'the ingest route and the source scans, which skip a tombstoned hash (lane L-V4)',
        'chapter 4',
    ),
    'media_track_points': (
        'the track importer (lane L-M1b)',
        'the geotag (lane L-M2) and the track routes (lane L-M1b)',
        'chapter 4',
    ),
    'media_tracks': (
        'the track importer (lane L-M1b)',
        'the track list and the geotag (lanes L-M1b, L-M2)',
        'chapter 4',
    ),
    'orphan_files': (
        'the source scan (lane L-N10)',
        'the metadata report (lane L-M1a)',
        'chapter 4',
    ),
    'photo_search': (
        'search_copy.refresh from the photo_state writer (lane GF), ingest text lines',
        'word search (lane L-A6)',
        'chapter 4',
    ),
    'smart_albums': (
        'the smart-album routes (lane L-A2)',
        'the smart-album routes and counts (lane L-A2)',
        'chapter 4',
    ),
    'sum_timeline': (
        'the summary compactor, folding sum_deltas kind 11',
        'the timeline scrubber through sum_timeline_now (lane L-A3)',
        'chapter 4',
    ),
    'video_playables': (
        'the remux and transcode jobs (lanes L-V3a-2, L-V3b)',
        'the playback plan routes and the cache eviction (lanes L-V3b, L-V3a-2)',
        'chapter 4',
    ),
    'calendar_accounts': (
        'the Google and calendar-file connectors (lanes L-C2a, L-C2b)',
        'the calendar routes and the sync (lanes L-C2a, L-C2b)',
        'chapter 5',
    ),
    'calendar_events': (
        'the calendar sync (lanes L-C2a, L-C2b)',
        'the window reads of the calendar routes and the event matching (lanes L-C2a, L-C2b)',
        'chapter 5',
    ),
    'calendar_matches': (
        'the event matching job (lane L-C2b)',
        'the calendar routes and the memory titles (lanes L-C2b, L-C3a)',
        'chapter 5',
    ),
    'calendar_sources': (
        'the calendar sync (lanes L-C2a, L-C2b)',
        'the calendar routes and the sync (lanes L-C2a, L-C2b)',
        'chapter 5',
    ),
    'camera_clocks': (
        'the camera clock route and its undo (plan 17, lane CQ12)',
        'the photo fold, the cameras list and the apply job (plan 17, lane CQ12)',
        'plan 17, section 8',
    ),
    'event_details': (
        'the event segmenter (lane L-C1)',
        'the events routes, the calendar matching and the memory candidates (lanes L-C1, L-C2b, L-C3a)',
        'chapter 5',
    ),
    'event_meanings': (
        'the meanings build (lane L-C7b)',
        'the event and memory detail answers (lanes L-C7a, L-C3a, L-C3b)',
        'chapter 5',
    ),
    'group_details': (
        'the groups stage of the graph build',
        'the groups list and the person and memory facts served from the graph',
        'memories knowledge graph',
    ),
    'holiday_details': (
        'the holidays stage of the graph build',
        'the occasion terms of the standout bar and the memory titles',
        'memories knowledge graph',
    ),
    'exclusion_audit': (
        'the exclusion sweep (lane L-B2)',
        'the coverage route of the rules (lane L-B1)',
        'chapter 5',
    ),
    'exclusion_candidates': (
        'the exclusion sweep and the body link (lanes L-B2, L-B5)',
        'the review list and the person predicate of the library filter (lanes L-B2, L-B1)',
        'chapter 5',
    ),
    'exclusion_rules': (
        'the rules routes (lane L-B1)',
        'the view and created-output clauses of the library filter (lane L-B1)',
        'chapter 5',
    ),
    'featured_log': (
        'the featured photos job (lane L-C3c)',
        'the featured photos selection (lane L-C3c)',
        'chapter 5',
    ),
    'privacy_policies': (
        'the privacy routes (lanes PT3a, PV1)',
        'the read-side gate of plate text (lane PT1) and the display readers of faces and plates (plan 15)',
        'chapter 5, plan 15',
    ),
    'still_box_texts': (
        'the plate reading of a video (plan 15, lane PV4b)',
        'the folded reading of a still box, the video plates panel and the plate-text purge (plan 15)',
        'plan 15',
    ),
    'following_alerts': (
        'the following sweep (plan 15, lane PV6)',
        'the following routes and the memberless-alert cleanup (plan 15)',
        'plan 15',
    ),
    'following_alert_sightings': (
        'the following sweep (plan 15, lane PV6)',
        'the following routes and the sweep merge by shared member (plan 15)',
        'plan 15',
    ),
    'following_known': (
        'the following routes (plan 15, lane PV6)',
        'the following sweep, which never alerts on a known vehicle (plan 15)',
        'plan 15',
    ),
    'outbound_copies': (
        'the burned-copy jobs of shares and exports (plan 15, lanes PV8, PV11)',
        'the share, download and zip routes, which serve a ready copy and never the original (plan 15)',
        'plan 15',
    ),
    'meaning_details': (
        'the meanings build (lane L-C7b)',
        'the meanings routes and the utility rule (lane L-C7a)',
        'chapter 5',
    ),
    'meaning_keep_out': (
        'the meanings build (lane L-C7b, keep-out limit of the utility meanings)',
        'the created-output utility clause of the library filter',
        'chapter 5',
    ),
    'memory_chapters': (
        'the memory generator (lane L-C3a)',
        'the memory detail route (lane L-C3a)',
        'chapter 5',
    ),
    'memory_details': (
        'the memory generator (lane L-C3a)',
        'the memories routes (lane L-C3a)',
        'chapter 5',
    ),
    'memory_member_details': (
        'the memory generator (lane L-C3a)',
        'the memory detail route and the entity fold (lanes L-C3a, B0b)',
        'chapter 5',
    ),
    'memory_timelines': (
        'the entity fold of memory_timeline_set claims (lane B0b)',
        'the timeline route (lane L-C4a)',
        'chapter 5',
    ),
    'music_tracks': (
        'the music routes and the starter set (lane L-C4b)',
        'the track picker and the renderer (lane L-C4b)',
        'chapter 5',
    ),
    'photo_exclusions': (
        'the photo fold of exclusion_forced and exclusion_released claims (lane B0b)',
        'the person and class predicates of the library filter (lane L-B1)',
        'chapter 5',
    ),
    'render_members': (
        'the render job (lane L-C4b)',
        'the render file route and the render sweep (lane L-C4b)',
        'chapter 5',
    ),
    'renders': (
        'the render job (lane L-C4b)',
        'the render routes and the render sweep (lane L-C4b)',
        'chapter 5',
    ),
    'memory_surfaced': (
        'the daily pick of memories (lane L-M2)',
        'the Today and memories routes and the next pick (lane L-M2)',
        'chapter 8',
    ),
    'person_details': (
        'the entity fold of person_birth_date_set claims (lane B8)',
        'the person edit, the photo age and the birthday memories (lanes L-P, L-M2)',
        'chapter 8',
    ),
    'photo_exposure': (
        'the featured picks, the surfacing of a memory and the view beacon (lanes L-X, L-M2)',
        'the rediscover candidates (lane L-M3)',
        'chapter 8',
    ),
    'automation_cursors': (
        'the automation run (lane L-RU)',
        'the next run of the same rule (lane L-RU)',
        'chapter 9',
    ),
    'automation_runs': (
        'the automation run (lane L-RU)',
        'the "acted once" insert and the rule\'s run list (lane L-RU)',
        'chapter 9',
    ),
    'geo_points': (
        'the points loader (lane L-PL)',
        "the nearest landmark of a photo's place (lane L-PL)",
        'chapter 9',
    ),
    'library_health_findings': (
        "the nightly health job and the source scan's findings step (lane L-HR)",
        'the health report routes (lane L-HR)',
        'chapter 9',
    ),
    'library_import_items': (
        'the import batch route (lane L-IM)',
        'the re-run comparison and the import list (lane L-IM)',
        'chapter 9',
    ),
    'library_statistics': (
        'the statistics job (lane L-OP)',
        'the statistics route (lane L-OP)',
        'chapter 9',
    ),
    'queue_controls': (
        'the queue pause and resume routes (lane L-JB)',
        'the worker claim, the reaper and the queues route (lane L-JB)',
        'chapter 9',
    ),
    'storage_tree_links': (
        'the readable tree build and the erasure file step (lane L-ST)',
        'the tree route and the rebuild (lane L-ST)',
        'chapter 9',
    ),
    'smart_album_overrides': (
        'the calendar album add and remove routes (lane L-K1)',
        'the calendar album list statement (lane L-K1)',
        'chapter 8',
    ),
    'print_documents': (
        'the document create, edit and layout routes and the layout job (lane L-PD)',
        'the document list, read and candidate routes and the export job (lanes L-PD, L-PX); a project delete cascades it',
        'chapter 12',
    ),
    'print_members': (
        "the layout job writes a document's photos (lane L-PD)",
        'the staleness check at every read and at export, and the erasure of a photo (lanes L-PD, L-PX); a project delete cascades it',
        'chapter 12',
    ),
    'print_outputs': (
        'the print export job (lane L-PX)',
        'the output routes and the file route; the sweep of superseded and stale files removes the stored file and sets file_deleted_at (lane L-PX); a project delete cascades the row',
        'chapter 12',
    ),
    'phone_devices': (
        'the device connect and the device report (lanes L-DC, L-DV)',
        'the Phones list, the phone config and the feed (lanes L-DV, L-SF)',
        'chapter 16',
    ),
    'phone_sync_checkpoints': (
        'the feed acks (lane L-SF)',
        'the feed, which resumes after them (lane L-SF)',
        'chapter 16',
    ),
    'phone_sync_marks': (
        'the marking triggers (lane B16), the rule-change job and the prune (lane L-SF)',
        'the feed (lane L-SF)',
        'chapter 16',
    ),
    'phone_connect_codes': (
        'the device connect route (lane L-DC); the pairing routes: start, claim, verdict, poll (lane c-pwsignin)',
        'the device token route, the pairing routes and the expiry sweep (lanes L-DC, L-SF, c-pwsignin)',
        'chapter 16',
    ),
    'phone_sync_floors': (
        'the prune and the restore settle (lane L-SF)',
        'the feed, which resets a checkpoint below the floor (lane L-SF)',
        'chapter 16',
    ),
    'phone_uploads': (
        'the phone upload hooks (keep and accept) and the phone_upload_process job (claim, close); the Phones tick deletes old failed rows; a forgotten phone takes its failed rows',
        'verify, the presence check, the Phones list and the erasure, which counts a live row as a reference to its original (plan phone_async_ingest)',
        'v0.8.0',
    ),
    'phone_hints': (
        'the hints route, one row per photo and kind (lane L-HN); the erasure of its photo removes it, the faces purge removes its face quality hints and the text purge its text hints',
        "the photo's detail, which serves hints after the server's own values (lane L-HN)",
        'chapter 17',
    ),
    'memory_title_drafts': (
        (
            'the title drafts route, and the use and dismiss routes (lane L-HN); the erasure of its memory removes it, as '
            'does the retitle after a tightened location policy'
        ),
        "the title requests of a phone and the memory's detail (lane L-HN)",
        'chapter 17',
    ),
    'album_shares': (
        'the album share routes (lane L-AL); the erasure of its album removes it',
        'the share dialog, the shared-with-me list and every share read (lanes L-AL, L-SV, L-SG)',
        'chapter 15',
    ),
    'share_grants': (
        'the share grant routes (lane L-AL); a person who leaves (the tombstone) loses theirs (trigger of 0038)',
        'the guard role lookup and the shared-with-me list (lanes L-SG, L-AL)',
        'chapter 15',
    ),
    'share_grant_exits': (
        'a member leaving a shared album (lane L-AL); a person who leaves (the tombstone) loses theirs',
        'the role rule op_share_role (lanes B15, L-SG)',
        'chapter 15',
    ),
    'share_links': (
        'the link routes (lane L-SL); the link sweep deletes the long expired (lane L-SL)',
        'the link gate and view, the link lists (lanes L-SG, L-SV, L-SL)',
        'chapter 15',
    ),
    'share_link_photos': (
        'the link routes (lane L-SL); the erasure of a photo removes its rows (lane L-SL)',
        'the photos of a link (lane L-SV)',
        'chapter 15',
    ),
    'share_link_sessions': (
        'the link gate (lane L-SG)',
        'the link guard at every request (lane L-SG); the sweep deletes the expired (lane L-SL)',
        'chapter 15',
    ),
    'share_upload_reservations': (
        'the upload commit of a share link, before the ingest; removed after it, by the link sweep when stale',
        'what a link may still take (the upload target and commit, the link page)',
        'chapter 15',
    ),
    'share_activity': (
        'the comment and like routes (lane L-AC); the erasure of a photo removes its rows',
        'the activity routes and the activity page (lane L-AC)',
        'chapter 15',
    ),
    'share_contributions': (
        'the guest upload and the contributor upload (lane L-GU); the erasure of a photo removes its rows',
        'the contributions of an album and the uploads of a link (lanes L-GU, L-SV)',
        'chapter 15',
    ),
    'partner_shares': (
        'the partner routes (lane L-PA); a person who leaves (the tombstone) loses theirs',
        'the partner library read and the shared-with-me list (lanes L-SV, L-PA)',
        'chapter 15',
    ),
    'person_links': (
        'the shared-people routes (lane L-SP); the erasure of the person removes its rows',
        'the shared-people routes (lane L-SP)',
        'chapter 15',
    ),
    'person_share_optouts': (
        'the shared-people routes (lane L-SP); the erasure of the person removes its row',
        'the shared-people proposals (lane L-SP)',
        'chapter 15',
    ),
    'user_groups': (
        'the group routes (lane L-UG); a person who leaves (the tombstone) loses theirs',
        'the group routes and the share dialog (lanes L-UG, L-AL)',
        'chapter 15',
    ),
    'user_group_members': (
        'the group routes (lane L-UG); a person who leaves (the tombstone) loses theirs',
        'the group routes and the role rule (lanes L-UG, L-SG)',
        'chapter 15',
    ),
    'notification_outbox': (
        'every event that mails a person (lanes L-AL, L-AC, L-PA, L-EM); a person who leaves (the tombstone) loses theirs',
        'the outbox tick (lane L-EM)',
        'chapter 15',
    ),
    'notification_prefs': (
        'the notification routes (lane L-EM); a person who leaves (the tombstone) loses theirs',
        'the outbox tick and the unsubscribe route (lane L-EM)',
        'chapter 15',
    ),
    'users': (
        'the setup, sign-in and admin routes (lanes L-AU, L-ADM); the upgrade makes the owner row',
        'every sign-in, the admin list and the binding of a transaction (lanes L-AU, L-ADM, B13)',
        'chapter 13',
    ),
    'user_sessions': (
        'sign-in, setup and step-up (lane L-AU)',
        'the authentication dependency and the account sessions list (lanes L-AU, L-ADM)',
        'chapter 13',
    ),
    'api_keys': (
        'the key routes, the job runtime and the service-key script (lane L-KEY)',
        'the authentication dependency and the key list (lanes L-AU, L-KEY)',
        'chapter 13',
    ),
    'passkeys': (
        'passkey registration and sign-in (lane L-PK)',
        'passkey sign-in and the account passkey list (lane L-PK)',
        'chapter 13',
    ),
    'auth_flows': (
        'setup links, passkey ceremonies and provider round trips (lanes L-AU, L-PK, L-OIDC)',
        'the same routes, then the periodic prune (lanes L-AU, L-PK, L-OIDC)',
        'chapter 13',
    ),
    'project_members': (
        'project create and the upgrade (lane L-MEM, B13)',
        'the binding of a transaction and the project list (lanes B13, L-MEM)',
        'chapter 13',
    ),
    'user_source_roots': (
        'the admin source-root routes (lane L-MEM)',
        'the source-folder checks of an import (lane L-MEM)',
        'chapter 13',
    ),
    'audit_events': (
        'every sign-in, credential, lock and admin act (lane L-AU and the lane of each act)',
        "the admin audit log and a person's own activity list (lane L-ADM)",
        'chapter 13',
    ),
    'project_class_former_names': (
        'a class rename, the project clone (src/db/repos/classes.py) and the upgrade repair',
        'every fold, the class list and the labels of a renamed class',
        'docs/design/class_rename_resolution_plan.md',
    ),
}
