"""What an upload says about itself, read from the creation request (INTERFACE section 7 item 2).

A phone sends ``OP-Library``, ``OP-Device``, ``OP-Role``, ``OP-Of`` (a member), ``OP-Sha256``,
``OP-Local-Ref`` and, optionally, ``OP-Name`` (the asset's own file name) as request headers (the IETF draft's creation) or as ``Upload-Metadata`` (tus 1.0);
tusd gives headers as ``Header`` (canonical names, lists) and metadata as ``MetaData`` (the names as the
client wrote them). Names are matched without regard to case. ``pre-create`` stores the facts in the
upload's metadata, so ``pre-finish`` reads them from there.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.client_names import read_client_name
from src.domain.wire_ids import parse_dashed, parse_wire, to_wire
from src.services.phone.upload_refusal import UploadRefusedError, invalid_request


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

LIBRARY: Final = 'OP-Library'
DEVICE: Final = 'OP-Device'
ROLE: Final = 'OP-Role'
OF: Final = 'OP-Of'
SHA256: Final = 'OP-Sha256'
LOCAL_REF: Final = 'OP-Local-Ref'
NAME: Final = 'OP-Name'
"""The asset's original file name, an optional fact (``src.domain.client_names``)."""
ROLES: Final = ('original', 'edited', 'recipe', 'motion')
"""The parts of a photo a phone sends: the file itself, its edited render, its edit recipe, its Live clip."""
MAX_LIBRARY_CHARS: Final = 128

_SHA256 = re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class UploadFacts:
    """A validated description of one upload."""

    library: str
    device_id: uuid.UUID
    role: str
    sha256: str
    local_ref: str
    of: str | None
    name: str | None = None

    @property
    def is_member(self) -> bool:
        return self.role != 'original'

    def as_metadata(self) -> dict[str, str]:
        """The facts under their canonical names, as the upload's stored metadata."""
        facts = {
            LIBRARY: self.library,
            DEVICE: str(self.device_id),
            ROLE: self.role,
            SHA256: self.sha256,
            LOCAL_REF: self.local_ref,
        }
        if self.of is not None:
            facts[OF] = self.of
        if self.name is not None:
            facts[NAME] = self.name
        return facts


def _lookup(name: str, headers: Mapping[str, Sequence[str]], metadata: Mapping[str, str]) -> str:
    """The value of ``name``: the request header first, else the metadata entry; ``''`` when neither."""
    wanted = name.lower()
    for key, values in headers.items():
        if key.lower() == wanted and values and values[0].strip():
            return values[0].strip()
    for key, value in metadata.items():
        if key.lower() == wanted:
            return value.strip()
    return ''


def _image_id(text: str) -> str:
    """``OP-Of`` as a wire id (32 lowercase hex digits; the hyphenated form is accepted)."""
    parsed = parse_wire(text) or parse_dashed(text)
    if parsed is None:
        raise UploadRefusedError('upload_original_unknown')
    return to_wire(parsed)


def read_facts(headers: Mapping[str, Sequence[str]], metadata: Mapping[str, str]) -> UploadFacts:
    """Validate the facts of a creation request.

    Raises :class:`UploadRefusedError`: ``upload_role_invalid`` for a role outside :data:`ROLES`,
    ``upload_original_unknown`` for a member that names no original, ``invalid_request`` for anything
    else missing or malformed.
    """
    library = _lookup(LIBRARY, headers, metadata)
    if not library or len(library) > MAX_LIBRARY_CHARS:
        raise invalid_request(LIBRARY)
    given = _lookup(DEVICE, headers, metadata)
    device_id = parse_wire(given) or parse_dashed(given)
    if device_id is None:
        raise invalid_request(DEVICE)
    role = _lookup(ROLE, headers, metadata)
    if role not in ROLES:
        raise UploadRefusedError('upload_role_invalid')
    sha256 = _lookup(SHA256, headers, metadata).lower()
    if _SHA256.fullmatch(sha256) is None:
        raise invalid_request(SHA256)
    local_ref = _lookup(LOCAL_REF, headers, metadata).lower()
    if _SHA256.fullmatch(local_ref) is None:
        raise invalid_request(LOCAL_REF)
    of: str | None = None
    if role != 'original':
        of = _image_id(_lookup(OF, headers, metadata))
    try:
        name = read_client_name(_lookup(NAME, headers, metadata))
    except ValueError:
        raise invalid_request(NAME) from None
    return UploadFacts(library, device_id, role, sha256, local_ref, of, name)
