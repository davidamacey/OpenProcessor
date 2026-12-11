"""Which project routes a library may use; every other workspace route refuses it.

A library hides trashed and hidden photos (and its exclusion rules) on its own ``/library/...``
routes. A workspace route (the image list, crops, search, map, table, clusters, export, ...) reads
the same photos through none of those filters, so a route is refused for a library unless it is
named in :data:`LIBRARY_OPEN_ROUTES`. The default is refuse: a route added later is closed to a
library until someone lists it here with a reason. ``tests/library/test_workspace_guard.py`` walks
the route table and fails on a route whose group is neither listed here nor named workspace-only.

Entries are path templates relative to ``/projects/{project}``; one matches itself and every path
below it (``/jobs`` is ``/jobs/{job_id}`` too). :data:`LIBRARY_REFUSED_WITHIN_OPEN` carves the routes
of an open group that read photos back out.
"""

from __future__ import annotations

from fastapi import Request

from src.services.library.scope import require_workspace


LIBRARY_PREFIX = '/library'

LIBRARY_OPEN_ROUTES: dict[str, str] = {
    '/health': 'the shell polls the project health',
    '/events': 'the project event stream and its stats carry progress, never photos',
    '/pipeline/events': 'the pipeline progress stream the shell subscribes to',
    '/pause': 'pauses the project workers',
    '/resume': 'resumes the project workers',
    '/settings': 'the project settings',
    '/keymap': 'the keyboard map of the project',
    '/methods': 'the capability list the settings page reads',
    '/config/vocabulary': 'served vocabulary of the config documents',
    '/jobs': 'the project jobs: a send to a project, sidecar export, people grouping',
    '/location_policy': 'the location policy of the project',
    '/identity_text/policy': 'the plate text mode of the library (Settings, Privacy); the groups stay workspace-only',
    '/identity_text/words': 'the served words of plate text the library screens show',
    '/near_duplicates': 'near-duplicate runs and decisions: the library Duplicates screen',
    '/near_dup_profiles': 'near-duplicate profiles',
    '/ingest': 'adding photos: ingest, sources, policy, bulk runs',
    '/processing': 'the stages ingest runs for the project, a library as much as a workspace (Settings, Processing)',
    '/uploads/direct': 'adding photos: signs a direct upload; its finish route feeds the ingest',
    '/ingest_profiles': 'the ingest detector profile',
    '/class_sources': 'the class sources of ingest',
    '/source_backfill': 'ingest source backfill',
    '/region_stage': 'the detection stage the ingest seeds, its state and pause',
    '/classes': 'the class registry (the shell loads it for every project)',
    '/regions/statuses': 'served vocabulary the shell loads',
    '/regions/vocabulary': 'served vocabulary the shell loads',
    '/review/tabs': 'served vocabulary the shell loads',
    '/region_profiles': 'region profile documents (settings)',
    '/open_vocab': 'open-vocabulary documents (settings)',
    '/prompt_packs': 'prompt pack documents (settings)',
    '/cluster_profiles': 'cluster profile documents (settings)',
    '/assist_loop_presets': 'assist loop preset documents (settings)',
    '/vlm/endpoints': 'the VLM activation of the project (settings)',
    '/vlm/policy': 'the VLM policy of the project (settings)',
    '/models': 'the model catalog and sharing (the Models page)',
    '/embedding': 'the embedding spaces of the project (settings)',
    '/meaning_sets': 'meaning set documents of the library things (settings)',
    '/culling_profiles': 'culling profile documents of the library (settings)',
    '/memories_profiles': 'memories profile documents of the library (settings)',
    '/images/{image_id}/thumbnail': 'the tile and cover URLs the library serves point here',
    '/images/{image_id}/file': 'the file URL of the library photo detail points here',
}

LIBRARY_REFUSED_WITHIN_OPEN: dict[str, str] = {
    '/classes/{class_id}/crops': 'lists the crops (photos) of a class',
    '/region_profiles/test': 'runs a profile on stored crops',
    '/region_profiles/active/impact': 'counts the effect of a profile over the project photos',
    '/open_vocab/test': 'runs a vocabulary on stored crops',
    '/prompt_packs/test': 'runs a pack on stored crops',
}


def _under(path: str, entries: dict[str, str]) -> bool:
    return any(path == entry or path.startswith(entry + '/') for entry in entries)


def library_may_use(path: str) -> bool:
    """Whether a library may call the route ``path`` (a template relative to the project)."""
    if path == LIBRARY_PREFIX or path.startswith(LIBRARY_PREFIX + '/'):
        return True
    return _under(path, LIBRARY_OPEN_ROUTES) and not _under(path, LIBRARY_REFUSED_WITHIN_OPEN)


async def refuse_library_on_workspace_route(request: Request) -> None:
    """Router-level guard: ``409 project_is_library`` on a route a library may not use.

    It runs after ``bind_path_project`` (the dependencies of a router run in order), so the bound
    project is the one of the path.
    """
    route = request.scope['route']
    if not library_may_use(route.path):
        require_workspace()
