"""Curation router package.

Aggregates endpoints split across many sub-modules onto a single
`router` object owned by `_common`. The submodule imports below are
side-effect imports — each registers `@router.<verb>(...)` handlers.
New routers add one import here in the same commit that adds them (see
docs/design/curation_design_rationale.md for the design approach).

Re-exports only the symbols tests actually patch by string
(`src.routers.curation.<symbol>`); everything else is imported from its
real module.
"""

from __future__ import annotations

import src.routers.curation._project_pause
import src.routers.curation.audit
import src.routers.curation.bakeoff


import src.routers.curation.crops_list  # isort: skip
import src.routers.curation.crops_write  # isort: skip
import src.routers.curation.crops_exclude  # isort: skip
import src.routers.curation.classes  # isort: skip
import src.routers.curation.classes_write  # isort: skip
import src.routers.curation.classes_merge  # isort: skip
import src.routers.curation.classes_crops  # isort: skip
import src.routers.curation.ingest  # isort: skip
import src.routers.curation.class_seed
import src.routers.curation.cluster_partitions
import src.routers.curation.clusters
import src.routers.curation.cohorts
import src.routers.curation.config_test
import src.routers.curation.config_vocabulary
import src.routers.curation.datasets
import src.routers.curation.detections
import src.routers.curation.direct_upload
import src.routers.curation.direct_upload_finish


import src.routers.curation.label_undo  # isort: skip
import src.routers.curation.edit_undo  # isort: skip
import src.routers.curation.embedding_spaces
import src.routers.curation.events
import src.routers.curation.export
import src.routers.curation.export_single_class


import src.routers.curation.vlm  # isort: skip
import src.routers.curation.admin_settings
import src.routers.curation.assist
import src.routers.curation.assist_loop
import src.routers.curation.health
import src.routers.curation.plate_text
import src.routers.curation.privacy


import src.routers.curation.image_items  # isort: skip
import src.routers.curation.crops_geometry  # isort: skip
import src.routers.curation.images_view
import src.routers.curation.ingest_bulk
import src.routers.curation.ingest_bulk_preview
import src.routers.curation.ingest_objects
import src.routers.curation.ingest_policy
import src.routers.curation.ingest_profiles
import src.routers.curation.ingest_sources
import src.routers.curation.jobs
import src.routers.curation.keymap
import src.routers.curation.label_ops
import src.routers.curation.library_albums
import src.routers.curation.library_automations
import src.routers.curation.library_calendar
import src.routers.curation.library_calendar_albums
import src.routers.curation.library_cameras
import src.routers.curation.library_cleanup
import src.routers.curation.library_compare
import src.routers.curation.library_create
import src.routers.curation.library_culling
import src.routers.curation.library_encoder
import src.routers.curation.library_events
import src.routers.curation.library_exclusions
import src.routers.curation.library_exports
import src.routers.curation.library_exposure
import src.routers.curation.library_folders
import src.routers.curation.library_imports
import src.routers.curation.library_locked
import src.routers.curation.library_meanings
import src.routers.curation.library_metadata
import src.routers.curation.library_organise
import src.routers.curation.library_people
import src.routers.curation.library_photos
import src.routers.curation.library_places
import src.routers.curation.library_plate_text
import src.routers.curation.library_points
import src.routers.curation.library_prints
import src.routers.curation.library_quarantine
import src.routers.curation.library_queues
import src.routers.curation.library_running
import src.routers.curation.library_search
import src.routers.curation.library_send
import src.routers.curation.library_settings
import src.routers.curation.library_stacks
import src.routers.curation.library_storage
import src.routers.curation.library_storage_tree
import src.routers.curation.library_timeline
import src.routers.curation.library_today
import src.routers.curation.library_tracks
import src.routers.curation.library_understand
import src.routers.curation.library_vehicles
import src.routers.curation.library_video_analysis
import src.routers.curation.library_video_playback
import src.routers.curation.library_videos
import src.routers.curation.location_policy
import src.routers.curation.map
import src.routers.curation.methods
import src.routers.curation.models
import src.routers.curation.near_duplicates
import src.routers.curation.open_vocab
import src.routers.curation.open_vocab_test
import src.routers.curation.phone


import src.routers.curation.pipeline_start  # isort: skip
import src.routers.curation.pipeline_public  # isort: skip
import src.routers.curation.pipeline_control
import src.routers.curation.pipeline_events
import src.routers.curation.probe
import src.routers.curation.processing
import src.routers.curation.project_features
import src.routers.curation.prompt_packs
import src.routers.curation.quality
import src.routers.curation.region_profiles
import src.routers.curation.region_stage
import src.routers.curation.regions
import src.routers.curation.regions_boxes_edit
import src.routers.curation.regions_edit
import src.routers.curation.regions_fp
import src.routers.curation.reprocess
import src.routers.curation.research_configs


import src.routers.curation.review_terms  # isort: skip
import src.routers.curation.review  # isort: skip
import src.routers.curation.holdout_freeze  # isort: skip
import src.routers.curation.review_proposals
import src.routers.curation.review_resolve
import src.routers.curation.scores
import src.routers.curation.search
import src.routers.curation.search_image
import src.routers.curation.select
import src.routers.curation.selection_summary
import src.routers.curation.settings
import src.routers.curation.source_backfill
import src.routers.curation.stats
import src.routers.curation.table_view
import src.routers.curation.training_set
import src.routers.curation.viz
import src.routers.curation.vlm_activation
import src.routers.curation.vlm_policy
import src.routers.curation.workflow_steps  # noqa: F401 - importing the module registers its routes on the shared curation router
from src.routers.curation._common import router
from src.routers.curation.images import crops_router as images_crops_router, router as images_router
from src.services.classes.registry import get_class_registry


# Side-effect imports: each module registers its endpoints on `router`.
# `images` (two routers: `router`, `crops_router`), the UMAP-rebuild operator
# router (`umap.py`) and the training router (`train/`) are separate router
# objects, mounted by `_mounting.py` rather than registered on `router`. `regions_fp`
# imports helpers from `regions` directly (not through this package's
# `__init__`), so there is no import-order requirement between those two
# side-effect imports. `classes_crops` imports `list_crops` from `crops_list`
# directly (not through this package's `__init__`); `pipeline_events` lazily
# imports `stats.stats_dataset` and `autolabel.service` inside its generator
# function body (not at module load time) to avoid a load-order
# dependency. `settings` registers `GET,PUT /curation/settings` on this
# same shared `router`. `label_undo` registers before `edit_undo` (it used to be
# pulled in by `edit_undo`'s import): the route table lists `vlm_dismiss` ahead of
# `vlm_dismiss/undo`, the order the isolation sweep needs to have something to undo.


__all__ = [
    'get_class_registry',
    'images_crops_router',
    'images_router',
    'router',
]
