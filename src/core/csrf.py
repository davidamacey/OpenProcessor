"""The cross-site request rule (chapter 13 INTERFACE section 6; OWASP CSRF Prevention Cheat Sheet).

It applies to every request whose method is not GET, HEAD or OPTIONS and that either carries this app's
cookie or is a public sign-in POST (a cross-site form that signs a victim into the attacker's account is
login CSRF). In order:

1. ``Sec-Fetch-Site: cross-site``: refused whatever ``Origin`` says (OWASP "Fetch Metadata headers": a
   browser that says the request is cross-site is believed; only a non-browser client can forge an
   Origin beside it).
2. ``Origin`` present: allowed only when it is one of the allowed origins, whatever else ``Sec-Fetch-Site``
   says; ``Origin: null`` is never allowed.
3. ``Origin`` absent: allowed only when ``Sec-Fetch-Site`` is ``same-origin`` or ``none``; ``same-site``
   is refused.
4. Neither header: refused (an older client sends no ``Sec-Fetch-Site``, so the Origin rule alone judges it).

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
CROSS_SITE: Final = 'cross-site'
PUBLIC_AUTH_POST_PREFIX: Final = '/curation/auth/'
PUBLIC_LINK_POSTS: Final = frozenset({'/curation/s/open', '/curation/s/{link_id}/password'})
"""The two public routes of a link's visitor: a cross-site form that opens a link or gives a password for the
victim is the same attack as a login form (the unsubscribe post is left out on purpose: RFC 8058 has a mail
client post it)."""
NATIVE_CODE_EXCHANGES: Final = frozenset(
    {
        '/curation/auth/device/token',
        '/curation/auth/device/pairing/preview',
        '/curation/auth/device/pairing/claim',
        '/curation/auth/device/pairing/token',
    }
)
"""The phone app's code-for-key exchange (RFC 8252 section 8.1, PKCE per RFC 7636): a native client sends no
Origin and no Sec-Fetch-Site, the verifier proves the caller started the sign-in, and the key comes back in the
body to that caller, never as a cookie, so a cross-site form gains nothing. Called with this app's cookie it is
still judged (``has_cookie``). The pairing's preview, claim and poll are the same kind of call: none sets a cookie,
the claim and the poll are bound to the one-time pairing code and the PKCE verifier, and the computer that made the
code must approve the named phone before any key is made."""


def csrf_applies(method: str, *, has_cookie: bool, public_auth_post: bool) -> bool:
    """Whether the rule judges this request at all."""
    return method.upper() not in SAFE_METHODS and (has_cookie or public_auth_post)


def csrf_allowed(
    origin: str | None, sec_fetch_site: str | None, allowed_origins: Collection[str]
) -> bool:
    """Whether a request that the rule judges may proceed."""
    site = None if sec_fetch_site is None else sec_fetch_site.lower()
    if site == CROSS_SITE:
        return False
    if origin is not None:
        return origin in allowed_origins
    return site in SAME_ORIGIN_VALUES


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
        and path_template not in NATIVE_CODE_EXCHANGES
        and (
            path_template.startswith(PUBLIC_AUTH_POST_PREFIX) or path_template in PUBLIC_LINK_POSTS
        )
    )
