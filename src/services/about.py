"""The facts of the About dialog: the running build, the licence and where the source is offered.

The build identity is baked into the image (``OP_BUILD_VERSION``, ``OP_BUILD_SHA``,
``OP_BUILD_DATE`` build args, see the root ``Dockerfile``); a checkout without them reports the
``VERSION`` file and no commit. The OCI image labels carry the same values for tools outside the
app (https://github.com/opencontainers/image-spec/blob/main/annotations.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.config import get_settings
from src.config.env import env_optional_str
from src.config.faces import faces_enabled
from src.schemas.curation.about import AboutFeature, AboutInfo


PRODUCT = 'OpenProcessor'
LICENSE_ID = 'AGPL-3.0-or-later'
LICENSE_NAME = 'GNU Affero General Public License v3.0 or later'
COPYRIGHT = 'Copyright (c) OpenProcessor Contributors'
SOURCE_URL = 'https://github.com/davidamacey/OpenProcessor'
DOCS_URL = 'https://davidamacey.github.io/OpenProcessor/'
_SHORT_COMMIT = 7
_ROOT = Path(__file__).resolve().parent.parent.parent
_TEXT_FILES = {'license': 'LICENSE', 'notices': 'ATTRIBUTION.md'}


def about_info(api_prefix: str) -> AboutInfo:
    """The facts, with the paths of the two text routes under ``api_prefix``."""
    sha = env_optional_str('OP_BUILD_SHA')
    return AboutInfo(
        product=PRODUCT,
        release_version=env_optional_str('OP_BUILD_VERSION') or get_settings().api_version,
        commit=sha[:_SHORT_COMMIT] if sha else None,
        build_date=env_optional_str('OP_BUILD_DATE'),
        api_version='v1',
        license_id=LICENSE_ID,
        license_name=LICENSE_NAME,
        copyright=COPYRIGHT,
        source_url=SOURCE_URL,
        docs_url=DOCS_URL,
        license_path=f'{api_prefix}/about/license',
        notices_path=f'{api_prefix}/about/notices',
        features=[AboutFeature(key='faces', label='Face recognition', on=faces_enabled())],
    )


def text_file(kind: Literal['license', 'notices']) -> Path | None:
    """The licence or the third-party notices file shipped with this build; ``None`` when absent."""
    path = _ROOT / _TEXT_FILES[kind]
    return path if path.is_file() else None
