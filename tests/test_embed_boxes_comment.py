"""DF6 guard: the `/embed/boxes` router must not claim LANCZOS resampling.

The route once resized crops itself with `cv2.INTER_LINEAR` while a comment
claimed LANCZOS. The frame engine now cuts and resizes the crops (the plan
names the recipe), so the router carries no resampler comment; this only keeps
the wrong claim from coming back.
"""

from __future__ import annotations

from pathlib import Path


EMBED_ROUTER = Path(__file__).resolve().parent.parent / 'src' / 'routers' / 'embed.py'


def test_boxes_comment_does_not_claim_lanczos() -> None:
    text = EMBED_ROUTER.read_text()
    assert 'LANCZOS' not in text, (
        'src/routers/embed.py must not claim LANCZOS resampling for /embed/boxes '
        '(the engine plan names the crop recipe)'
    )
