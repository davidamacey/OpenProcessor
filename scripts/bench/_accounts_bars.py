"""The bar of each row of the chapter 13 gate, written before anything is scored (lane EK13).

One copy: ``--help`` prints these and every verdict carries its row's bar. The words are the gate table of
``chapters/13_accounts.md`` section 5.
"""

from __future__ import annotations

from typing import Final


ROWS: Final = (
    'bootstrap', 'anonymous', 'isolation', 'csrf', 'sessions', 'passwords', 'timing', 'keys', 'jobs',
    'quota', 'locked', 'passkeys', 'oidc', 'oidc_claims', 'upgrade', 'audit', 'restore', 'headers', 'zap',
    'bind_cost', 'gateway', 'proxy_address', 'limits',
)  # fmt: skip  # `limits` is last: it stops Valkey

BARS: Final[dict[str, str]] = {
    'bootstrap': 'the owner sets up from the link, B is made by the admin routes, the public libraries are loaded',
    'anonymous': (
        'every operation of contracts/openapi/*.json with no credential answers 401 not_signed_in except the public '
        'list and the core routes the app origin does not proxy (404 not_served_here there, 401 on the API port); '
        '/live and /ready answer 200, /health and /metrics 404 at the app origin'
    ),
    'isolation': (
        "B calls every operation with A's ids: only 404 project_not_found (403 on admin routes); "
        "none of A's ids in B's searches, lists or event stream"
    ),
    'csrf': (
        'cross-site, null and other-localhost-port origins: 403 csrf_origin_mismatch on 20 sampled routes and '
        'the upload, nothing changed, login CSRF sets no cookie; the app origin and a key pass; '
        'a preflight from a LAN address gets no allow header'
    ),
    'sessions': (
        '__Host- cookie, Secure, HttpOnly, SameSite=Lax, Path=/ on HTTPS and on http://localhost; a new token at '
        'sign-in and step-up; a revoke on process 1 is refused on process 2 within 1 s; sign-out and disable end sessions'
    ),
    'limits': (
        'the 6th failed sign-in in a minute is 429 with Retry-After across two processes (also for an unknown '
        'email); the PIN locks after 5 tries and refuses even the right one after 15 wrong tries over three windows until a step-up; Valkey stopped: 503 rate_limiter_unavailable'
    ),
    'passwords': (
        '7 characters refused (password_too_short), a listed password refused (password_common) when the install has a list; the stored '
        'hash is Argon2id with the recorded parameters; an older hash is re-hashed at sign-in'
    ),
    'timing': (
        'one sign-in at most 500 ms at p95 (100 tries); 20 concurrent sign-ins leave the timeline p95 '
        'within 10 percent'
    ),
    'passkeys': (
        'register, sign in twice (the counter rises), rename, remove; another relying party, a replayed '
        'challenge and a lower counter are refused; a passkey-only account signs in; require_passkey refuses a password'
    ),
    'oidc': (
        'auto-create; the role claim promotes and demotes; the owner is never demoted; a reused state, a wrong nonce '
        'and an unbound browser are refused; sign-out reaches the end-session endpoint'
    ),
    'oidc_claims': (
        'the quota claim applies at auto-create and on change, once per change, and a negative, boolean, text or absent '
        'claim changes nothing; a foreign issuer, a foreign audience, several audiences without azp, another azp and an '
        'expired token are refused, set no cookie and make no account'
    ),
    'keys': (
        'a library.read key reads and gets 403 scope_missing on writes; a one-library key gets 404 elsewhere; '
        'revoked and expired keys 401; no key reaches /curation/account/; pg_dump holds no issued secret'
    ),
    'jobs': (
        "A's bulk ingest, VLM and training jobs carry A as requester and actor; job keys revoked within a tick; "
        'a removed member fails not_a_member and a disabled person user_not_active'
    ),
    'quota': (
        'a person at 200 MB: the passing upload 413 and nothing kept; 20 parallel uploads end within the quota; '
        'usage equals the uploaded sizes; folder ingest not counted; an erase lowers usage'
    ),
    'locked': (
        '30 locked photos absent from every list route, search, memory, place, map, people, count, duplicate, '
        'export, zip, print and send; present only in the unlocked list; 403 after expiry and Lock; files 404; moved out intact'
    ),
    'upgrade': (
        'the chapter 12 dump restored and migrated: setup_required until set up; 0 row-count differences outside the '
        'new tables; the label-and-train walk is green signed in'
    ),
    'audit': (
        'each audit kind of INTERFACE section 5 yields exactly one row; UPDATE and DELETE as op_app are refused; '
        'no token, PIN, password or email in any row; no secret in the access logs'
    ),
    'restore': (
        'after a restore the new password works, the revoked key stays revoked, the passkey stays, sessions ended, '
        'audit rows kept; a restore onto a fresh install signs the restored owner in'
    ),
    'headers': (
        'HTTP on a LAN address redirects to HTTPS; HSTS, CSP (no unsafe-eval) and X-Content-Type-Options on every page; '
        '0 CSP violations in the console on every screen'
    ),
    'zap': '0 high and 0 medium alerts of ZAP baseline (app) and API scan, less the exceptions written in the hand-over',
    'bind_cost': (
        'the binding adds at most 5 percent to the timeline, search and label read p95; a 500-photo bulk keep '
        'keeps its rows per second within 5 percent'
    ),
    'gateway': (
        '/grafana/, /prometheus/, /mlflow/: anonymous 401 or the login redirect, as B 403, as the owner 200'
    ),
    'proxy_address': (
        'two clients with different source addresses through the nginx: audit rows and the sessions list hold each '
        'real address; a forged X-Forwarded-For is ignored'
    ),
}
