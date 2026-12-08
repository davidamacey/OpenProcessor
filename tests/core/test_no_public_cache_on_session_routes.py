"""A route that needs a signed-in session never answers ``Cache-Control: public``.

RFC 9111 section 5.2.2.9: ``public`` lets a shared cache store a response to an authenticated request, so one
person's photo could be served to another. The session-gated bytes are ``private`` (MDN, Cache-Control).
"""

from pathlib import Path

from src.core import cache_headers
from src.routers.curation import images, library_people, library_photos


ROUTERS = Path(__file__).resolve().parents[2] / 'src' / 'routers'


def test_no_router_sets_a_public_cache_control() -> None:
    offenders = [
        str(path.relative_to(ROUTERS))
        for path in ROUTERS.rglob('*.py')
        if "'public," in path.read_text()
    ]
    assert offenders == [], f'a session-gated route answers public: {offenders}'


def test_every_session_gated_image_header_is_private() -> None:
    answers = [
        images._IMAGE_CACHE_HEADERS,
        images._KEYED_IMAGE_CACHE_HEADERS,
        library_photos._PREVIEW_HEADERS,
        library_people._THUMBNAIL_HEADERS,
    ]
    for headers in answers:
        assert headers['Cache-Control'].startswith('private,')
    assert cache_headers.KEYED_PRIVATE == 'private, max-age=31536000, immutable'
    assert cache_headers.UNKEYED_PRIVATE == 'private, max-age=3600'
