"""Mount the curation routers (see
the project-isolation design §3.2 and its
"fresh build, no backwards compatibility" owner decision).

Every curation route lives under ``{api_prefix}/projects/{project}`` and
binds that project through :func:`bind_path_project`. The only routes
outside a project are the global ones on ``global_router``:
``{api_prefix}/projects``, ``{api_prefix}/health`` and
``{api_prefix}/events``. There is no unscoped alias: an unscoped curation
path is a 404.

The routers carry prefixes relative to the project root (``/crops``,
``/train``, ...), so they are mounted exactly once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Depends

from src.routers.curation._library_routes import refuse_library_on_workspace_route
from src.routers.curation._project_deps import bind_path_project, install_project_exception_handlers


if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI


def scoped_prefix(api_prefix: str) -> str:
    """``{api_prefix}/projects/{project}``: the path template every scoped
    curation route starts with."""
    return f'{api_prefix}/projects/{{project}}'


def mount_curation(
    app: FastAPI,
    *,
    api_prefix: str,
    global_router: APIRouter,
    scoped_routers: list[APIRouter],
) -> None:
    """Register ``global_router`` at ``api_prefix``, then every scoped
    router under ``{api_prefix}/projects/{project}`` with
    :func:`bind_path_project`, then the guard that refuses a library on every route it may not use
    (:mod:`src.routers.curation._library_routes`)."""
    app.include_router(global_router, prefix=api_prefix)
    for router in scoped_routers:
        app.include_router(
            router,
            prefix=scoped_prefix(api_prefix),
            dependencies=[
                Depends(bind_path_project),
                Depends(refuse_library_on_workspace_route),
            ],
        )


def curation_scoped_routers() -> list[APIRouter]:
    """Every project-scoped curation router, in mount order."""
    from src.routers.curation import router as curation_router
    from src.routers.curation.images import crops_router, router as images_router
    from src.routers.curation.sharing.owner import router as sharing_owner_router
    from src.routers.curation.train import router as train_router
    from src.routers.curation.umap import router as umap_router

    return [
        curation_router,
        images_router,
        crops_router,
        umap_router,
        train_router,
        sharing_owner_router,
    ]


def mount_sharing(app: FastAPI, api_prefix: str) -> None:
    """Mount the sharing routers that sit outside a project: a recipient's ``{api_prefix}/shared``, a
    link visitor's ``{api_prefix}/s``, the person's ``{api_prefix}/account``, the unsubscribe routes
    and the admin's remote-access check. The owner's side joins the scoped routers."""
    from src.routers.curation.sharing import account, link, recipient

    for router in (
        recipient.router,
        link.router,
        account.router,
        account.notifications_router,
        account.server_router,
    ):
        app.include_router(router, prefix=api_prefix)


def mount_all_curation_routers(app: FastAPI) -> None:
    """Mount the global router and every curation router on ``app``
    (see :func:`mount_curation`)."""
    import src.routers.curation.about
    import src.routers.curation.account
    import src.routers.curation.account_api_keys
    import src.routers.curation.account_devices
    import src.routers.curation.account_passkeys
    import src.routers.curation.admin_source_roots
    import src.routers.curation.admin_users
    import src.routers.curation.auth
    import src.routers.curation.auth_device
    import src.routers.curation.backup
    import src.routers.curation.global_status
    import src.routers.curation.maintenance
    import src.routers.curation.projects_combine
    import src.routers.curation.system_capabilities
    import src.routers.curation.vlm_catalog
    import src.routers.curation.vlm_endpoints  # noqa: F401 - registers /vlm/endpoints* on global_router
    from src.config.curation_accessors import base_curation_config
    from src.routers.curation.projects import global_router

    mount_curation(
        app,
        api_prefix=base_curation_config().api_prefix,
        global_router=global_router,
        scoped_routers=curation_scoped_routers(),
    )
    mount_sharing(app, base_curation_config().api_prefix)
    install_project_exception_handlers(app)
