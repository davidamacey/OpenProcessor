"""The request shape of each release for the same intended work, for the bench clients only.

The product has one request shape (0.8: ``plan`` on ``/analyze``, ``stages`` on core ingest). The paper
benchmark of v0.7 against v0.8 sends each version its own shape for the same work; that mapping lives
here and nowhere in the product. ``tests/bench/test_api_shape.py`` pins that both shapes ask for the
same branches of ``/analyze``; the Go ingest clients carry the same mapping for the upload routes and
``tests/bench/test_api_shape.py`` reads them to pin it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final


API_VERSIONS: Final[tuple[str, ...]] = ('0.7', '0.8')


@dataclass(frozen=True)
class Work:
    """What a bench row asks the server to do for one photo."""

    detect: bool = True
    faces: bool = True
    ocr: bool = False
    frame_vector: bool = True
    crop_vectors: bool = False
    face_vectors: bool = False


def analyze_branches(work: Work) -> list[str]:
    """The ``/analyze`` plan branches (names of ``ALLOWED['analyze']``) the work needs."""
    asked = (
        ('detect', work.detect),
        ('embed_frame', work.frame_vector),
        ('embed_crops', work.crop_vectors and work.detect),
        ('faces', work.faces),
        ('face_embed', work.face_vectors and work.faces),
        ('ocr', work.ocr),
    )
    return [name for name, on in asked if on]


def analyze_params(version: str, work: Work) -> dict[str, str]:
    """Query parameters of ``POST /analyze`` that ask for ``work`` (0.7 flags; 0.8 has none)."""
    if version == '0.7':
        return {
            'include_embedding': _flag(work.frame_vector or work.crop_vectors),
            'include_face_embeddings': _flag(work.face_vectors),
            'enable_ocr': _flag(work.ocr),
        }
    return {}


def analyze_form(version: str, work: Work) -> dict[str, str]:
    """Form fields of ``POST /analyze`` that ask for ``work``: 0.8's ``plan`` is one JSON field."""
    if version == '0.7':
        return {}
    return {'plan': json.dumps({'branches': analyze_branches(work)}, separators=(',', ':'))}


def near_duplicates_field(version: str, on: bool) -> dict[str, str]:
    """Only the near-duplicate switch, the rest left to the library's own choice."""
    if version == '0.7':
        return {'detect_near_duplicates': _flag(on)}
    return {'stages': json.dumps({'near_duplicates': on}, separators=(',', ':'))}


def _flag(on: bool) -> str:
    return 'true' if on else 'false'
