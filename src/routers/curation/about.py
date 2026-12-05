"""``GET {api_prefix}/about`` and its two text routes: what is running and under which terms.

Public on purpose: the sign-in page offers the source code to a person who is not signed in
(AGPL-3.0 section 13: https://www.gnu.org/licenses/agpl-3.0.html#section13), and the payload holds
no secret, host name or path.
"""

from __future__ import annotations

from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse

from src.config.curation_accessors import base_curation_config
from src.routers.curation.projects import global_router
from src.schemas.curation.about import AboutInfo
from src.services.about import about_info, text_file


_TEXT = 'text/plain; charset=utf-8'


def _text_response(kind: Literal['license', 'notices']) -> FileResponse:
    path = text_file(kind)
    if path is None:
        raise HTTPException(status_code=404, detail='not shipped with this build')
    return FileResponse(path, media_type=_TEXT)


@global_router.get('/about', response_model=AboutInfo, tags=['about'])
async def about() -> AboutInfo:
    """The running release, commit, API version, licence, copyright and the source offer."""
    return about_info(base_curation_config().api_prefix)


@global_router.get('/about/license', response_class=FileResponse, tags=['about'])
async def about_license() -> FileResponse:
    """The full licence text (plain text)."""
    return _text_response('license')


@global_router.get('/about/notices', response_class=FileResponse, tags=['about'])
async def about_notices() -> FileResponse:
    """The third-party notices (ATTRIBUTION.md as plain text)."""
    return _text_response('notices')
