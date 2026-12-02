"""The JSON tusd posts to an HTTP hook and the JSON it accepts back (chapter 16, lane L-UP).

Not a client wire model: only tusd reads and writes these, the route is left out of the OpenAPI
contract and nothing here is in ``WIRE_MODELS``. Field names are tusd's own (``pkg/hooks``
``HookRequest`` and ``HookResponse``, tusd v2.10.4); the Python names are the snake_case form.

Docs: https://tus.github.io/tusd/advanced-topics/hooks/ (the JSON examples and the table of which
response field applies to which hook). ``Upload.ID`` is null in ``pre-create``; header values are
lists of strings with canonical names; ``ChangeFileInfo.MetaData`` replaces the whole map; the
response body is read only when it is ``application/json`` and is capped (5 KiB by default).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _TusdModel(BaseModel):
    model_config = ConfigDict(extra='ignore', populate_by_name=True)


class HookStorage(_TusdModel):
    type: str = Field(default='', alias='Type')
    path: str | None = Field(default=None, alias='Path')


class HookUpload(_TusdModel):
    id: str | None = Field(default=None, alias='ID')
    size: int | None = Field(default=None, alias='Size')
    size_is_deferred: bool = Field(default=False, alias='SizeIsDeferred')
    offset: int = Field(default=0, alias='Offset')
    metadata: dict[str, str] = Field(default_factory=dict, alias='MetaData')
    storage: HookStorage | None = Field(default=None, alias='Storage')


class HookHTTPRequest(_TusdModel):
    method: str = Field(default='', alias='Method')
    uri: str = Field(default='', alias='URI')
    header: dict[str, list[str]] = Field(default_factory=dict, alias='Header')


class HookEvent(_TusdModel):
    upload: HookUpload = Field(alias='Upload')
    http_request: HookHTTPRequest = Field(default_factory=HookHTTPRequest, alias='HTTPRequest')


class HookRequest(_TusdModel):
    type: str = Field(alias='Type')
    event: HookEvent = Field(alias='Event')


class HookHTTPResponse(_TusdModel):
    """What tusd sends the client: ``StatusCode`` 0 keeps its own, ``Header`` values are single strings."""

    status_code: int = Field(default=0, alias='StatusCode')
    body: str = Field(default='', alias='Body')
    header: dict[str, str] = Field(default_factory=dict, alias='Header')


class HookFileInfoChanges(_TusdModel):
    id: str | None = Field(default=None, alias='ID')
    metadata: dict[str, str] | None = Field(default=None, alias='MetaData')


class HookResponse(_TusdModel):
    http_response: HookHTTPResponse | None = Field(default=None, alias='HTTPResponse')
    reject_upload: bool = Field(default=False, alias='RejectUpload')
    change_file_info: HookFileInfoChanges | None = Field(default=None, alias='ChangeFileInfo')

    def to_wire(self) -> dict[str, Any]:
        """The JSON tusd parses: tusd's field names, only the parts that are set."""
        return self.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)
