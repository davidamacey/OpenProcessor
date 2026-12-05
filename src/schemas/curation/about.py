"""Wire model of ``GET {api_prefix}/about``: what the About dialog and the sign-in footer show."""

from __future__ import annotations

from pydantic import Field

from src.schemas.curation.library_organise import LibraryResponse, collect_wire_models, example


class AboutFeature(LibraryResponse):
    """One part of the deployment that can be on or off."""

    model_config = example(key='faces', label='Face recognition', on=True)

    key: str = Field(description='Stable name of the feature, for example `faces`.')
    label: str = Field(description='The name to show.')
    on: bool = Field(description='Whether the deployment has it on.')


class AboutInfo(LibraryResponse):
    """The facts a person needs to know what they are running and under which terms."""

    model_config = example(
        product='OpenProcessor',
        release_version='0.7.0',
        commit='0123456',
        build_date='2026-12-05T10:00:00Z',
        api_version='v1',
        license_id='AGPL-3.0-or-later',
        license_name='GNU Affero General Public License v3.0 or later',
        copyright='Copyright (c) OpenProcessor Contributors',
        source_url='https://github.com/davidamacey/OpenProcessor',
        docs_url='https://davidamacey.github.io/OpenProcessor/',
        license_path='/curation/about/license',
        notices_path='/curation/about/notices',
        features=[{'key': 'faces', 'label': 'Face recognition', 'on': True}],
    )

    product: str = Field(description='The product name.')
    release_version: str = Field(
        description='The release the running image was built as, for example `0.7.0`.'
    )
    commit: str | None = Field(
        description='The short commit the image was built from; null when the build did not '
        'record it.'
    )
    build_date: str | None = Field(
        description='When the image was built (RFC 3339); null when the build did not record it.'
    )
    api_version: str = Field(description='The wire version of the API, for example `v1`.')
    license_id: str = Field(description='The SPDX identifier of the licence.')
    license_name: str = Field(description='The licence in words.')
    copyright: str = Field(description='The copyright line.')
    source_url: str = Field(
        description='Where the source code of the running version is offered (AGPL section 13).'
    )
    docs_url: str = Field(description='The documentation site.')
    license_path: str = Field(
        description='Path of the full licence text on this server (plain text).'
    )
    notices_path: str = Field(
        description='Path of the third-party notices on this server (plain text).'
    )
    features: list[AboutFeature] = Field(description='Parts of the deployment that can be off.')


WIRE_MODELS = collect_wire_models(__name__, globals())

__all__ = ['WIRE_MODELS', 'AboutFeature', 'AboutInfo']
