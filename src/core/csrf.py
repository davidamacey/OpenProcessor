"""The cross-site request rule (chapter 13 INTERFACE section 6; OWASP CSRF Prevention Cheat Sheet).

It applies to every request whose method is not GET, HEAD or OPTIONS and that either carries this app's
cookie or is a public sign-in POST (a cross-site form that signs a victim into the attacker's account is
login CSRF). In order:

1. ``Origin`` present: allowed only when it is one of the allowed origins, whatever ``Sec-Fetch-Site``
   says; ``Origin: null`` is never allowed.
2. ``Origin`` absent: allowed only when ``Sec-Fetch-Site`` is ``same-origin`` or ``none``; ``same-site``
   and ``cross-site`` are refused.
3. Neither header: refused.

A request with no cookie and a key in ``Authorization`` is exempt (a browser never attaches one by
itself), and so is every safe method. ``scripts/codegen/csrf_cases.py`` writes the case file the Rust
front's upload pair is held to, from :func:`csrf_allowed`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

SAFE_METHODS: Final = frozenset({'GET', 'HEAD', 'OPTIONS'})
SAME_ORIGIN_VALUES: Final = frozenset({'same-origin', 'none'})
PUBLIC_AUTH_POST_PREFIX: Final = '/curation/auth/'
PUBLIC_LINK_POSTS: Final = frozenset({'/curation/s/open', '/curation/s/{link_id}/password'})
"""The two public routes of a link's visitor: a cross-site form that opens a link or gives a password for the
victim is the same attack as a login form (the unsubscribe post is left out on purpose: RFC 8058 has a mail
client post it)."""


def csrf_applies(method: str, *, has_cookie: bool, public_auth_post: bool) -> bool:
    """Whether the rule judges this request at all."""
    return method.upper() not in SAFE_METHODS and (has_cookie or public_auth_post)


def csrf_allowed(
    origin: str | None, sec_fetch_site: str | None, allowed_origins: Collection[str]
) -> bool:
    """Whether a request that the rule judges may proceed."""
    if origin is not None:
        return origin in allowed_origins
    return sec_fetch_site is not None and sec_fetch_site.lower() in SAME_ORIGIN_VALUES


def request_allowed(
    method: str,
    headers: Mapping[str, str],
    allowed_origins: Collection[str],
    *,
    has_cookie: bool,
    public_auth_post: bool,
) -> bool:
    """The whole rule on a request's method and headers (what ``authenticate`` calls)."""
    if not csrf_applies(method, has_cookie=has_cookie, public_auth_post=public_auth_post):
        return True
    return csrf_allowed(headers.get('origin'), headers.get('sec-fetch-site'), allowed_origins)


def is_public_auth_post(klass: str, method: str, path_template: str) -> bool:
    """A public route of the sign-in family or a link visitor's open and password, called with a
    body-changing method."""
    return (
        klass == 'public'
        and method.upper() not in SAFE_METHODS
        and (
            path_template.startswith(PUBLIC_AUTH_POST_PREFIX) or path_template in PUBLIC_LINK_POSTS
        )
    )
