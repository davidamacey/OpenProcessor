"""Wire model of ``GET {api_prefix}/system/status``: what the Settings, System status page lists."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SystemServiceRow(BaseModel):
    """One service the API depends on and whether it answers."""

    model_config = ConfigDict(
        json_schema_serialization_defaults_required=True,
        json_schema_extra={
            'examples': [
                {
                    'key': 'database',
                    'label': 'Database',
                    'ok': True,
                    'level': 'ok',
                    'level_label': 'OK',
                    'detail': 'ok',
                }
            ]
        },
    )

    key: str = Field(
        description='Stable name of the service: database, queue, inference, library, models, '
        'faces or disk.'
    )
    label: str = Field(description='The name to show.')
    ok: bool = Field(
        description='False when the service is down. A service that only informs (faces) is '
        'always true.'
    )
    level: Literal['ok', 'warning', 'error'] = Field(
        description='How the row reads: `warning` is a problem that still leaves the service '
        'usable (low disk space), `error` is down or critical.'
    )
    level_label: str = Field(description='The word for the level to show on the row.')
    detail: str = Field(description='What the probe said, in words.')


class SystemStatus(BaseModel):
    """The readiness of the deployment: the same probes as ``GET /ready``, always answered 200."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    status: Literal['ready', 'not_ready'] = Field(
        description='`not_ready` when a service that gates readiness is down.'
    )
    version: str
    services: list[SystemServiceRow] = Field(
        description='In the order to show: database, queue, inference server, library store, '
        'models, faces, disk. The library store and the models appear once the services they '
        'need answer.'
    )
