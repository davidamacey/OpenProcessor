"""The frozen literals of revision 0090 (the revision file only calls :mod:`apply`).

The lists are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. ``config_documents.kind`` is a closed list (``ck_config_documents_kind``); the
export template of plan 17 section 9 is a new kind, so the check is made again with it in the list.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

CONFIG_KINDS_0089: Final = (
    'prompt_pack',
    'region_profile',
    'open_vocab_set',
    'ingest_profile',
    'vlm_endpoint',
    'serving_profile',
    'cluster_profile',
    'assist_loop_preset',
    'near_dup_profile',
    'culling_profile',
    'memories_profile',
    'meaning_set',
    'memories_ranking',
    'library_automation',
)
CONFIG_KINDS_0090: Final = (*CONFIG_KINDS_0089, 'export_template')
