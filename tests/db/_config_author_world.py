"""A person signed in through the real routes, for the tests that read who a config write names.

No ``from __future__ import annotations``: FastAPI reads ``request: Request`` from the real annotation (see
``tests/_signed_in.py``, which this replaces for one app with a person who is a database user).
"""

import dataclasses
import importlib
import uuid
from collections.abc import AsyncIterator
from typing import Any

import psycopg
from _accounts_rows import member, person
from _config_fixtures import make_project
from _curation_app import mount_curation_routers
from _signed_in import OWNER, as_owner
from fastapi import FastAPI, Request

from src.db.session import bind_user_actor
from src.routers.curation import router as curation_router
from src.routers.curation.projects import global_router


SLUG = 'default'
LIBRARY_SLUG = 'photos'


@dataclasses.dataclass(frozen=True)
class Person:
    user_key: int
    public_id: str


def make_world(pg: Any) -> Person:
    """The project ``default`` (what the unit-test routes bind) and the library ``photos`` (the library routes
    refuse a workspace), both owned by one active admin; the admin's key and public id."""
    project = make_project(pg, SLUG)
    library = make_project(pg, LIBRARY_SLUG)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        user = person(conn, role='admin')
        member(conn, project, user)
        member(conn, library, user)
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (library,))
        conn.execute(
            'INSERT INTO class_registries (project_id) VALUES (%s) ON CONFLICT DO NOTHING',
            (project,),
        )
        public = conn.execute('SELECT id FROM users WHERE user_key = %s', (user,)).fetchone()
    assert public is not None
    return Person(user, str(public[0]))


def app_as(who: Person | None) -> FastAPI:
    """The curation app (project routes and the deployment-wide ones). ``who`` signs every request in as that
    person; ``None`` keeps the test owner, who acts as the system (a machine write)."""
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    # the registry routes join global_router when their module is imported (as mount_all_curation_routers does);
    # include_router copies only the routes it holds at that moment
    importlib.import_module('src.routers.curation.vlm_endpoints')
    app.include_router(global_router, prefix='/curation')
    if who is not None:
        principal = dataclasses.replace(
            OWNER,
            user_key=who.user_key,
            user_id=uuid.UUID(who.public_id),
            role='admin',
            is_owner=False,
        )

        async def as_person(request: Request) -> AsyncIterator[None]:
            request.state.principal = principal
            request.state.session_record = None
            with bind_user_actor(who.user_key):
                yield

        app.dependency_overrides[as_owner] = as_person
    return app
