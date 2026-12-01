# Sharing: the outside facts chapter 15 relies on (RN15)

Research note for chapter 15 (sharing: albums with family, links, partners). One section per question, each with the
pages read (URL, version, date) and a decision line. The cards read the decisions; the coordinator copies them into
`INTERFACE.md` section 17 before stage 1.

| | |
|---|---|
| Date | 2026-12-01 |
| Tree | `int/ch15` = `int/ch10` at `fba76202c` (worktree `c15-rn15`, branch `lane/c15-rn15`) |
| Pinned versions probed | uvicorn 0.55.0, Starlette 1.10.0, FastAPI 0.165.0, Python 3.12 (shared `.venv`); nginx image `nginxinc/nginx-unprivileged:1.31.7-alpine3.24` (`frontend/Dockerfile:24`); Caddy 2.11.9; Mailpit v1.34.1 (the three tags exist on Docker Hub) |
| Not run here | no Docker, database or network service (lane rules): the two spikes (sections 5 and 7) are written as commands and owed to the stage 1 wave; the in-process probes (cookie header, proxy-header middleware, email header guard) were run and their output is quoted |
| Companion | chapter 13's note, merged on `int/ch13` at `edeec89a2`: `git show int/ch13:docs/research/accounts_libraries.md` (sections 5, 7, 10, 16 are reused below, not repeated) |

## What changes a card (read this first)

Each line is a fact found by reading or probing that a card does not yet say. The section that proves it is named.

| # | Finding | Section | Who acts |
|---|---|---|---|
| 1 | Chapter 13 is not merged (its lanes are in stage 0), so C13-1 to C13-16 could be compared only with its plan, its first merged lane branch (`lane/c13-w13`: the closed lists of `src/domain/access.py`) and its merged research note. All sixteen hold in those sources; no name differs. The comparison against merged code is a table to fill at stage 1 | 1 | coordinator at stage 1 |
| 2 | Chapter 13's foreign keys to `users` never fire (a deleted person is a tombstone row, never deleted), so B15's `ON DELETE CASCADE` and `SET NULL` on `grantee_user_key`, `author_user_key`, `contributor_user_key`, `owner_user_key` and the group tables are dead text: grants, group memberships, partner shares and outbox rows of a deleted person stay unless chapter 13's deletion service (`src.services.accounts.deletion`) removes them or every read checks `state = 'active'` | 1 | B15, L-UG, L-AL (a deletion hook or an `active` join in every statement) |
| 3 | `INTERFACE.md` section 5 names the link cookie `__Host-op_link_<link_id>` (one per link); the RN15 card and the chapter plan say `__Host-op_link`. The per-link name is the right one (two links open in one browser); Starlette writes the cookie exactly as the section says and `delete_cookie` must be given `secure=True` or the browser refuses the deletion | 2 | L-SG, L-SL |
| 4 | `SameSite=Strict` is safe for the link cookie: the first navigation from an email needs no cookie, and every request the page then makes is same-site and carries it | 2 | none (confirms section 5) |
| 5 | The app-wide policy of chapter 13's `kit.csp` covers the `/s` page (the same SPA fallback) and `'self'` is enough for it, but that policy also lists the map tile origin; a second `Content-Security-Policy` header on `/s/` restricts `img-src` and `connect-src` to `'self'` (policies combine: a resource must pass every one) and needs no script hash | 3 | L-EX |
| 6 | nginx drops inherited `add_header` lines in any location that sets its own. The pinned image supports `add_header_inherit merge;` (nginx 1.29.3 and later), so the share location keeps the shared security headers without repeating them. An internal redirect to `/index.html` (the SPA fallback) loses the location's headers: the `/s/` location must serve the file itself with `try_files /index.html =404;` | 4 | L-EX |
| 7 | **OP\_TRUSTED\_PROXIES has two readers with different meanings.** Chapter 13 plans it as the front's trusted peers (default `cropwright`, compose `${OP\_TRUSTED\_PROXIES:-cropwright}`); chapter 15 section 13 uses it as nginx's `set_real_ip_from` (the proxy in front of Cropwright). An operator who sets it to Caddy's address makes the front stop trusting nginx, and every limit keys on nginx's address again. Proposal: the variable means the proxies in front of Cropwright, nginx reads it alone, compose passes the front `cropwright,${OP\_TRUSTED\_PROXIES:-}` | 7 | coordinator (section 17), L-FR (chapter 13), L-EX |
| 8 | `frontend/nginx.conf` sends `X-Forwarded-Proto $scheme`; the `$forwarded_proto` map at its top is declared and never used, so behind a TLS-terminating proxy the API sees `http`. No chapter 15 code may decide "is this https" from the request: links and cookies follow OP\_PUBLIC\_URL | 7 | L-SL, L-EM, L-EX |
| 9 | Chapter 15's own `anyio.CapacityLimiter(4)` for link-password hashing (INTERFACE section 7 step 4) doubles the memory bound chapter 13 sets for the same 64 MiB hash (`CapacityLimiter(2)` per process, RN13 finding 7: 30 workers x 2 x 64 MiB = 3.75 GiB; with 4 more, 11.25 GiB). One hasher means one limiter: link passwords should call chapter 13's `hash_limiter` and answer its 503 | 1 | L-SL (card change) |
| 10 | RFC 8058 needs an `https` unsubscribe address and a DKIM signature covering both headers: the two headers are written only when OP\_PUBLIC\_URL is `https`, and the signature is the mail provider's (the sender address must be the account's own address) | 6 | L-EM |
| 11 | Seventeen items of Immich's advisories and v3.4.0 notes were read against our design; none exposes it by construction, but two card gaps appear: zip entry names under the `keep` choice need one base-name function, and the slug pattern must be matched with `fullmatch` (Python's `$` accepts a trailing newline). Every row names the test that answers it | 8 | L-SL, L-AL, EK15 |

---

# 1. Chapter 13 as merged (C13-1 to C13-16)

Sources read this session, in order of weight: **[M]** merged code (none yet: `int/ch13` holds only the research note);
**[W]** the first chapter 13 lane branch, `lane/c13-w13` at `2884197d3` (not merged; closed lists in `src/domain/access.py`,
wire models in `src/schemas/curation/accounts.py`); **[P]** the plan, `chapters/13_lanes/INTERFACE.md` and the lane
cards; **[R]** the merged research note RN13; **[C]** the base code at `int/ch10` today.

The columns "merged code" and "result" are left empty on purpose: the coordinator fills them at stage 1 with the command
in the fourth column, in the tree `int/ch15` is cut from. A fact that does not hold in a way that changes a lane's design
(not only a name) stops the lanes named in the last column until `INTERFACE.md` section 17 records the real form.

| Fact | What the plan says, and what the sources show now | Stage 1 command (run in the `int/ch15` tree) | Merged code: file and line, or the real name | Result |
|---|---|---|---|---|
| C13-1 | [P] §4: `users(user_key identity, id uuid unique, email null, display_name, role in (admin,user), is_owner, state in (pending,active,disabled,deleting,deleted))`, tombstone, never deleted. [W] the role and user-state lists match. Gap: the plan clears credentials on a tombstone (check) but not `display_name`; comments of a deleted person resolve a name at read time, so B15 must not copy a name into a share table | `rg -n "class User\b" -A30 src/db/models/accounts.py`; `rg -n "state <> 'deleted'" src/db/migrations/schema_0036/` | | |
| C13-2 | [P] §6: `Principal` fields `kind` (user, job, service), `user_key`, `user_id`, `role`, `is_owner`, `session_key`, `api_key_key`, `scopes`, `project_id`, `reauth_fresh`, `elevated`; read through `PrincipalDep`; one async global `authenticate` in `create_app`; seven route classes. [W] `RouteClass` is a `Literal` of the seven in `src/domain/access.py:102` and `CLASS_SCOPES` maps each class to scopes: L-SG must widen both (and `ROUTE_ACCESS`), not only the table. The row format of `ROUTE_ACCESS` is not fixed by the plan (the card says a table plus `route_class(path_template)`); W13's `PUBLIC_ROUTES` is `(method, path)` pairs | `rg -n "class Principal" -A25 src/core/auth.py`; `rg -n "ROUTE_ACCESS" -B2 -A12 src/routers/_access.py`; `rg -n "RouteClass\|CLASS_SCOPES" src/domain/access.py` | | |
| C13-3 | [P] §4: `project_members.role IN ('owner')`, unique owner per project. Chapter 15 keeps it (owner question 6). [P] §7: `op_bind_scope` reads membership joined to `users` | `rg -n "uq_project_members_owner\|role IN" src/db/migrations/schema_0036/` | | |
| C13-4 | [P] §4 changes `photo_state` only by `locked`, `locked_at` and a check; no per-person column | `rg -n "locked" src/db/models/gallery.py`; no `user_key` in `photo_state` | | |
| C13-5 | [W] `SESSION_COOKIE = '__Host-op_session'`, docstring `Secure; HttpOnly; SameSite=Lax; Path=/`. [P] §6 CSRF rule in `src/core/csrf.py` with cases in `contracts/json/csrf_cases.json`: applies to every non-GET request that carries this app's cookie or is a public auth POST. Check at stage 1 that "carries this app's cookie" reads the **name list** (it must also match `__Host-op_link_*`, which section 2 of this note relies on) | `rg -n "SESSION_COOKIE\|_COOKIE" src/core/ src/domain/access.py`; `rg -n "def .*csrf" src/core/csrf.py`; read `contracts/json/csrf_cases.json` for a request with only a link cookie | | |
| C13-6 | [P] §6: `PasswordHasher()` defaults, `anyio.to_thread.run_sync`, `CapacityLimiter(2)` per process, a wait over 2 s answers 503 `sign_in_busy`. [W] `HASH_CONCURRENCY = 2`, `HASH_WAIT_SECONDS = 2.0`. [R] §1: 93 ms wall, 62 MiB resident per hash. **Conflict with chapter 15**: INTERFACE §7 step 4 plans its own `CapacityLimiter(4)` (finding 9) | `rg -n "CapacityLimiter\|PasswordHasher" src/services/accounts/`; the module path of the limiter (`hash_limiter.py`) and what it raises on a long wait | | |
| C13-7 | [P] §6: `limits` 5.8.0 on Valkey, key prefix `op:rl:`, strings in `src/domain/access.py`; 429 `too_many_attempts` with `Retry-After`; 503 `rate_limiter_unavailable`. [W] `RATE_LIMIT_KEY_PREFIX = 'op:rl:'` and the rate-limit mapping (eight named strings). [R] §5: `async+redis://` with `implementation="redispy"`, `MovingWindowRateLimiter`, `test` does not consume, `hit` per item, `get_window_stats` gives the reset time for `Retry-After`, `StorageError` on a down store: the shape INTERFACE-15 §7 step 4 needs. The call a route makes (the public function of `rate_limits.py`) is not written yet | `rg -n "def " src/services/accounts/rate_limits.py`; `rg -n "MovingWindow\|storage_from_string" src/services/accounts/` | | |
| C13-8 | [P] chapter 13 INTERFACE §8 and `L-FR_front.md`: `POST internal/ingest/v1/projects/{project}/upload_check (no leading slash: proposed, not a route yet)` answers `project_key` and `bytes_left`; the front forwards `Cookie`, `Authorization`, `Origin`, `Sec-Fetch-Site`, `User-Agent`, `X-Forwarded-For`. Today (base code) the lookup is `GET /internal/ingest/v1/projects/{project}` (`native/op_api/src/upload/mod.rs:118-140`). The link upload route (L-GU) reads `__Host-op_link_<id>` from `Cookie`, so `Cookie` must be forwarded whole | `rg -n "upload_check" src/routers/internal/ingest.py native/op_api/src/upload/`; `rg -n "FORWARDED_CREDENTIAL\|cookie" native/op_api/src/upload/python.rs` | | |
| C13-9 | [P] L-TLS: HTTPS at Cropwright's nginx, HSTS only with a supplied certificate, `kit.csp` in `frontend/sveltekit.options.js`, OP\_PUBLIC\_URL in `src/config/accounts.py`, plain HTTP refused beyond loopback. [R] §10 and finding 11: the CSP is a `<meta>` tag on the fallback page, hashes only SvelteKit's own bootstrap script, and the two inline `window.__...__` scripts of `frontend/src/app.html` must move to an external file. Sections 3 and 4 below depend on these | `rg -n "csp" frontend/sveltekit.options.js frontend/vite.config.ts`; `rg -n "OP\_PUBLIC\_URL" src/config/accounts.py`; `rg -n "add_header\|listen" frontend/nginx.conf frontend/nginx-security-headers.conf` | | |
| C13-10 | [P] revision `0036_accounts`; chapter 14's `0037_library_video`; chapter 15 takes `0038_sharing`. [C] head today: `.venv/bin/python -c "from src.db.schema_check import code_head; print(code_head())"` | the same command at the cut; B15 records the real head | | |
| C13-11 | [P] §4 and §7: `op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint)` `SECURITY DEFINER`, the only setter of `op.scope`, `op.project_id`, `op.actor_kind`, `op.user_key`; rules by (scope, actor) as the table of §7; errors `actor_not_set`, `user_not_active`, `not_a_member` with `ERRCODE = 'insufficient_privilege'`; `op_scope_user()`, `op_actor_is_system()` invoker functions. [C] today's body to be replaced: `_APPLY_SCOPE = text("SELECT set_config('op.scope', :scope, true), set_config('op.project_id', :pid, true)")` (`src/db/session.py:50-52`), re-run on every `after_begin` by `_reapply_scope` (`:72-77`). B15's fifth argument therefore changes exactly that one statement and the one function | `rg -n "op_bind_scope" -r '$0' src/db/migrations/schema_0036/`; print the function body from the migration module and copy it into B15's brief; `rg -n "_APPLY_SCOPE" -A4 src/db/session.py` | | |
| C13-12 | [P] §4: check `NOT locked OR hidden` on `photo_state`; chapter 15 adds a test only | `rg -n "locked" src/db/migrations/schema_0036/` | | |
| C13-13 | [P] §5 and [W] `AuditKind` (28 kinds, `AUDIT_KINDS`): B15 appends 13 kinds to the same `Literal` and widens the table check. `detail` is at most 2,048 bytes and holds codes, counts and public ids only | `rg -n "AuditKind" src/domain/access.py`; the check name on `audit_events.kind` in the migration | | |
| C13-14 | [P] chapter 13 §16: no people directory for non-admins; chapter 15's `GET {U}/people?q=` is the first. Nothing in [W] or [P] lists people to a non-admin | `rg -n "people" src/routers/curation/` (expect only the admin list and chapter 15's) | | |
| C13-15 | [P] `src/services/accounts/setup_links.py` answers the link to the admin; "takes a channel argument later". The name of the function and its argument are not in the sources read | `rg -n "def " src/services/accounts/setup_links.py` | | |
| C13-16 | [P] §8: every person route is under `/curation/account/` and the admin routes under `/curation/admin/`; [W] `src/schemas/curation/accounts.py` has `SessionInfo`, `AuthStatus`, `PasskeyPage` and so on under that prefix | `rg -n "/account/" src/routers/curation/` | | |

**The exact body `op_bind_scope` B15 extends.** It cannot be quoted: it is not written (chapter 13's lane B13 has not
started). The text B15 will extend is fixed by the plan as: raise `actor_not_set` when `actor_kind` is null or empty;
`system` binds any scope; `user` in scope `deployment` needs an `active` user; `user` in scope `project` needs an `active`
user and a `project_members` row; then four transaction-local `set_config` calls. B15 adds `share_ref` and the fifth
actor kind as its section 4 says; the stage 1 command above prints the real body.

## Findings from this table that touch cards

1. **Deleted people (finding 2).** Chapter 13's tombstone keeps every row that points at it. `op_share_role` and the
   `share` binding already require an `active` user, so a deleted person never gains access, but the rows stay (a
   group membership, a grant, a partner share, an outbox row, a comment's `author_user_key`). B15/L-UG/L-AL must either
   register a cleanup with chapter 13's deletion service (its module is on `SYSTEM_ACTOR_MODULES`) or state that the
   rows stay and every read joins `users.state = 'active'`. Ask at stage 1 what the deletion service already calls.
2. **One hasher (finding 9).** Replace "one process-wide `anyio.CapacityLimiter(4)`" in INTERFACE §7 step 4 by a call to
   chapter 13's limiter (C13-6) and its 503; the user-visible answer for a visitor is a served "try again in a moment".
   anyio's `to_thread.run_sync(..., limiter=)` is the documented way to bound threads
   ([anyio threads](https://anyio.readthedocs.io/en/stable/threads.html), read through RN13 section 1); the point is one
   bound for one resource, not a different number.
3. **Route classes (C13-2).** `link` and `shared` are added in three places: `RouteClass`, `CLASS_SCOPES` and
   `ROUTE_ACCESS`. A test that walks `ROUTE_ACCESS` alone would not notice a missing `Literal` member.
4. **The CSRF cookie test (C13-5).** The rule applies when "the request carries this app's cookie". For an unsafe `{V}`
   request carrying only the link cookie to be covered, the check must match the link cookie's name pattern, not only
   `__Host-op_session`; section 2 states the test.

## Pages read for section 1

The chapter 13 plan (`chapters/13_lanes/INTERFACE.md` and its lane cards, private plan files kept outside the tracked tree). Public pages: none beyond those of the sections below. Code read: `src/db/session.py:45-80` (`_APPLY_SCOPE`), `src/core/` (no `auth.py` yet), `lane/c13-w13`
`src/domain/access.py` and `src/schemas/curation/accounts.py` at `2884197d3`, `int/ch13` `docs/research/accounts_libraries.md`
at `edeec89a2`.

**Decision.** All sixteen facts hold in every source that exists today. B15 may be written against the plan; its first
commit records the head and the real `op_bind_scope` body. Findings 1 to 4 above go to the cards before stage 1.

---

# 2. The link cookie

Pages read (all 2026-12-01): [OWASP Session Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html)
(no version or date on the page); [MDN, Using HTTP cookies](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Cookies)
(the old `Web/HTTP/Cookies#cookie_prefixes` address redirects to it); [Starlette, Responses](https://starlette.dev/responses/)
(`set_cookie` and `delete_cookie`; the installed version is Starlette 1.10.0, read from the source by the probe below);
RN13 section 7 (the browser probe of `__Host-` cookies, reused).

**What the pages say.** OWASP: session cookies are `Secure`, `HttpOnly` and `SameSite=Strict` (preferred) or `Lax`;
never set `Domain`; `Path` as restrictive as possible (a `__Host-` cookie must use `Path=/`, so `/` it is); `__Host-` is the
recommended prefix; an identifier has at least 64 bits of entropy (128 recommended) from a CSPRNG; store a one-way
verifier, not the raw token; "the session ID must be renewed or regenerated by the web application after any privilege
level change". MDN: a `__Host-` cookie "must be set with the `Secure` attribute by a secure page (HTTPS)", must carry no
`Domain` and `Path=/`; a `Secure` cookie "is never sent with unsecured HTTP (except on localhost, although this exception is not
supported by Safari)"; `Strict` sends the cookie only for requests that originate from the cookie's own site, `Lax` also on
top-level navigation from another site (a link clicked in an email counts as cross-site). Starlette: `set_cookie(key,
value, max_age=None, expires=None, path="/", domain=None, secure=False, httponly=False, samesite="lax", partitioned=False)`
(defaults are `secure=False` and `samesite="lax"`, so every attribute must be passed) and `delete_cookie` takes the same
`path`, `domain`, `secure`, `httponly`, `samesite`.

**Probe** (in-process, Starlette 1.10.0, `nice -n 19 .venv/bin/python -I <script>`; the script is
`Response.set_cookie(f"__Host-op_link_{link_id}", secrets.token_urlsafe(32), max_age=7*86400, path="/", secure=True,
httponly=True, samesite="strict")`, then `delete_cookie` with the same attributes):

```
set:    __Host-op_link_<uuid>=<43 characters>; HttpOnly; Max-Age=604800; Path=/; SameSite=strict; Secure
delete: __Host-op_link_<uuid>=""; expires=<now>; HttpOnly; Max-Age=0; Path=/; SameSite=strict; Secure
default (no arguments): x=y; Path=/; SameSite=lax
name length 51, one `name=value; ` pair about 97 bytes
```

No `Domain`, `Path=/`, `Secure`: it satisfies the prefix. The deletion line keeps `Secure` only because the call passed
`secure=True`; a deletion without it would be refused by the browser because the name carries the prefix.

**Browsers on `http`** (RN13 section 7, measured with Playwright 1.65.2): Chromium 159 and Firefox 159 store and send a
`__Host-` `Secure` cookie on `http://localhost`, `http://127.0.0.1` and `http://[::1]`, and refuse it on a LAN address;
WebKit 27.2 refuses it on all three (MDN says Safari does not honour the localhost exception). So a link opened on the
owner's own computer works in Chromium and Firefox over loopback `http`, and a Safari user needs `https` even there. This
matches INTERFACE section 7 step 1 (`share_this_device_only`) and adds the Safari reason to its served sentence.

**`SameSite=Strict` for a link opened from an email.** The first request (a cross-site navigation to the static page)
carries no cookie and needs none: the page is the same file for everyone and the key is in the address fragment. The
page then posts the key from its own origin; the answer sets the cookie; every later request the page makes (fetch, image,
download) is same-site and carries it. A reload of `/s/l/<link_id>` is same-site. The only request that would lose the
cookie is a cross-site navigation straight to a `{V}` JSON route, which no link points at.

**Size.** An `__Host-op_link_<uuid>=<token>` pair is about 97 bytes. nginx's `large_client_header_buffers` default is
`4 8k`, and "a request header field cannot exceed the size of one buffer" or the answer is 400
([ngx_http_core_module](https://nginx.org/en/docs/http/ngx_http_core_module.html), read 2026-12-01). The `Cookie` header
therefore carries about 80 link cookies before nginx answers 400 for everything on the site. Cookies expire at the earlier of
the link's expiry and 7 days; the page deletes a cookie when the API answers 404 for it; no further limit is needed.

**Renewal at the password step.** OWASP asks for a new identifier after a privilege change. A `gate` session becomes `open`
when the right password is posted: L-SL issues a new token and cookie at that moment (the old row is deleted) rather than
flipping the state of the row the visitor already holds.

**CSRF (chapter 13's rule, C13-5).** The rule covers every non-GET request that carries "this app's cookie" or is a public auth
POST. Two consequences for chapter 15: (1) the "carries this app's cookie" test must match the link cookie's name pattern,
not only `__Host-op_session` (stage 1 check in section 1, finding 4); (2) the two visitor routes that are called before any
cookie exists, the open call and the password call of the `{V}` prefix, are public POSTs and are added to the rule's list of public
POSTs and its cases file, so a cross-site form cannot open a link or post guesses in a victim's browser.

**Decision.** Cookie name `__Host-op_link_<link_id>`; `Secure; HttpOnly; SameSite=Strict; Path=/`, no `Domain`; token
`secrets.token_urlsafe(32)` (256 bits), SHA-256 in the database; `Max-Age` from the earlier of link expiry and 7 days; one
builder function for `set_cookie` and one for `delete_cookie` (both pass all four attributes); a new token when the
password is accepted. Tests (L-SL, offline): the exact `Set-Cookie` string; deletion keeps `Secure`; CSRF cases for a request
that carries only a link cookie and for the two public POSTs; no `Domain` anywhere.

---

# 3. Content security policy of the `/s` page

Pages read (2026-12-01): [SvelteKit configuration, `csp`](https://svelte.dev/docs/kit/configuration#csp) (through RN13
section 10, which probed the static adapter with `ssr = false` on SvelteKit 3.4.1);
[W3C Content Security Policy Level 3](https://www.w3.org/TR/CSP3/) (a working draft; section 2.2 "multiple policies can be
applied to a single resource", section 3.3 the `<meta>` form, section 4.1.2 the request check, section 6.1.10 inline script
"will be blocked unless every policy allows" it); [MDN Referrer-Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Referrer-Policy).
Code read: `frontend/src/app.css:123` (both type families are bundled, so `font-src` needs no third-party origin),
`frontend/package.json` (`maplibre-gl` is the only component that fetches tiles), `frontend/nginx.conf`.

**Does `kit.csp` cover `/s`?** Chapter 13's L-TLS sets one `kit.csp` for the whole static app. The `/s` page is a route of
the same SPA; nginx serves it from `index.html` through the `try_files $uri $uri/ /index.html` fallback of `location /`,
so it gets the same `<meta http-equiv="content-security-policy">` that RN13 section 10 found on the fallback page: the
policy applies to it with no extra work. The meta form cannot carry `frame-ancestors` (CSP3 section 3.3), so the header
form is needed for that directive, and the existing snippet already sends `X-Frame-Options: DENY`.

**Does the link page need anything beyond `'self'`?** Everything it loads comes from its own origin:

| What the page loads | Source | Directive |
|---|---|---|
| scripts and styles of the SPA | `/_app/...` (same origin, plus SvelteKit's hashed bootstrap script) | `script-src 'self'` and the hash |
| pictures | the share's own routes under the `{V}` prefix (thumbnail, preview, full) | `img-src 'self'` |
| upload previews of chosen files | `blob:` object URLs | `img-src blob:` |
| inline placeholders | `data:` images | `img-src data:` |
| fonts | Fontsource files bundled in the build | `font-src 'self' data:` |
| API calls, uploads | same origin | `connect-src 'self'` |
| the map | not on the page: a share serves no place browsing (INTERFACE section 16) | none |

**The map tile origin is the one extra source in the app-wide policy** (L-TLS adds it to `img-src` and `connect-src`). The
link page never draws a map, so it should not be allowed to talk to that origin: a script bug or a future include could
otherwise send a visitor's address to it. Policies combine: CSP3 4.1.2 blocks a request that any enforced policy blocks, so a
second `Content-Security-Policy` header on `/s/` that lists only restrictions narrows the meta policy without touching
it. Because a directive absent from a policy is not restricted by it (no `default-src` in the second one), it must not
contain `default-src 'none'` (that would block scripts and styles too).

**Decision.** The second header, sent only on the `/s/` page location (section 4): 

```
Content-Security-Policy: img-src 'self' data: blob:; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'self'; object-src 'none'
```

It needs no script hash (so no build step feeds it). `Referrer-Policy: no-referrer` on the same location (MDN: no `Referer`
header at all; the key is in the fragment, which is never sent, but the slug and `link_id` are in the path). The page
loads no third-party script, style, font, image or frame. Tests: vitest on `frontend/nginx.conf` (the `/s/` location sends
both headers; the header text has no `default-src`); the headed audit of EK15 on the link page, desktop and 430 px, reads
the browser console for `securitypolicyviolation` and expects none.

---

# 4. nginx headers for the share page and the share API answers

Pages read (2026-12-01): [ngx_http_headers_module](https://nginx.org/en/docs/http/ngx_http_headers_module.html)
(`add_header`, `add_header_inherit`; the page carries no version, `add_header_inherit` is marked "appeared in version
1.29.3"); [ngx_http_core_module](https://nginx.org/en/docs/http/ngx_http_core_module.html) (`try_files`);
[Google, robots meta tag and `X-Robots-Tag`](https://developers.google.com/search/docs/crawling-indexing/robots-meta-tag);
MDN Referrer-Policy (section 3). The pinned image is `nginxinc/nginx-unprivileged:1.31.7-alpine3.24`
(`frontend/Dockerfile:24`), newer than 1.29.3.

**The inheritance rule.** `add_header` directives "are inherited from the previous configuration level if and only if
there are no `add_header` directives defined on the current level". Without `always`, a header is added only for the status
codes 200, 201, 204, 206, 301, 302, 303, 304, 307 and 308: a 404 `share_not_found`, a 410 `share_expired`, a 429 or a 503 would carry
none. Today's `frontend/nginx-security-headers.conf` says the same in its own words and every location that sets a header
`include`s it (the existing vitest `nginxBodyLimit.test.ts` pattern checks it). `add_header_inherit merge;` ("enables
appending values from the previous level to the values defined at the current level") is the documented way to add two
headers in one location and keep the inherited four.

**What the share locations send.**

| Location (added by L-EX) | Serves | Headers |
|---|---|---|
| `location ^~ /s/` | the static shell for `/s/<slug>`, `/s/l/<link_id>` and `/s/` (the key is in the fragment) | the page snippet (the four security headers with `Referrer-Policy: no-referrer`, trap 1), the second `Content-Security-Policy` of section 3, `X-Robots-Tag: noindex, nofollow`, `Cache-Control: no-cache, no-store, must-revalidate` (as `location = /index.html` does), all `always` |
| a regex location for the API prefix followed by `/s/` and declared before the general API location | every `{V}` answer: JSON, pictures, zips | `add_header_inherit merge;` then `X-Robots-Tag: noindex, nofollow always;`; **no** `Cache-Control` (the API sets `no-store` for JSON and `private, max-age=600` for pictures; a second line from nginx would add a duplicate field) |

**Two traps in the page location.**

1. `Referrer-Policy` is already in the snippet; a second line with a different value is two fields. The page location
   includes the snippet for the other three headers only if the snippet is split, or it restates the four headers itself.
   Decision: L-EX adds a second snippet `share-page-headers.conf` that holds the whole set for the page (the four, the two
   extras, with `no-referrer` instead of `strict-origin-when-cross-origin`); the page location includes that one and not the
   shared snippet. A vitest test checks each header name appears once per location.
2. `try_files $uri $uri/ /index.html` in `location /` ends in an internal redirect to `/index.html`, which is then served
   by `location = /index.html` and its headers: the headers of the original location are lost. `try_files`
   "checks the existence of files in the specified order and uses the first found file for request processing; the processing is
   performed in the current context. If none of the files were found, an internal redirect to the `uri` specified in the last
   parameter is made." So the page location is `try_files /index.html =404;` (the file is found, so it is served in the same
   location; the `=404` is the last parameter and never used because the file is in the image).

**Do the share headers reach both?** Yes: the page through its own location; the API answers through the regex location
(headers added by nginx are appended to the upstream's response, including its error answers because of `always`). The
general API location stays as it is and still gets the four from the server level.

**Decision.** L-EX writes the page location and the API location as above; `X-Robots-Tag: noindex, nofollow` on both (Google:
the header is the rule for non-HTML resources and works for any crawler that fetches the URL; `noarchive` is ignored by
Google Search and is left out); `Referrer-Policy: no-referrer` on the page only. Spike S3 (section 9, owed): `nginx -t`
on the image with the real config, then a header dump of `/s/abc`, `/s/l/<uuid>`, the API prefix `/s/` JSON answer with a
404, and `/` (unchanged), each field expected once.

---

# 5. Caddy and Tailscale

Pages read (2026-12-01): Caddy [reverse_proxy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy) (the
page names features of the 2.11 line), [automatic HTTPS](https://caddyserver.com/docs/automatic-https),
[tls](https://caddyserver.com/docs/caddyfile/directives/tls), [global options](https://caddyserver.com/docs/caddyfile/options),
[release v2.11.9](https://github.com/caddyserver/caddy/releases/tag/v2.11.9) (5 November; the page shows no year; the
image `caddy:2.11.9` exists); Immich's [reverse proxy guide](https://docs.immich.app/administration/reverse-proxy)
(`immich.app/docs/...` redirects to it; the page shows no version, the latest Immich release on the day is v3.4.2 of
2026-11-18); Tailscale [Serve command reference](https://tailscale.com/docs/reference/tailscale-cli/serve), [Serve overview](https://tailscale.com/docs/features/tailscale-serve),
[Enable HTTPS](https://tailscale.com/docs/how-to/set-up-https-certificates), [Funnel](https://tailscale.com/docs/features/tailscale-funnel), and the
source of Serve's proxy (`ipn/ipnlocal/serve.go` on the main branch, function `addProxyForwardedHeaders`; the latest
Tailscale release on the day is v1.104.7 of 2026-11-12); Apple's [trust a manually installed certificate profile](https://support.apple.com/en-us/102390);
Android Developers, [network security configuration](https://developer.android.com/privacy-and-security/security-config).

**What Immich's guide names, and what Caddy needs of it.** The Caddy example is three lines: a site address and
`reverse_proxy http://<host>:2283`. The nginx example sets `client_max_body_size 50000M`, `proxy_request_buffering off`,
`client_body_buffer_size 1024k`, `Host`, `X-Real-IP`, `X-Forwarded-For $proxy_add_x_forwarded_for`, `X-Forwarded-Proto`,
HTTP/1.1 with `Upgrade` and `Connection` for websockets, and `proxy_read_timeout`, `proxy_send_timeout` and `send_timeout` of
600 s. Caddy's `reverse_proxy` needs none of them written: the `http` transport has `dial_timeout` 3 s and no default for
`response_header_timeout`, `read_timeout` or `write_timeout`; the global `servers` `timeouts` default to no limit for
`read_body` and `write` (1 minute for `read_header`, 5 minutes idle); Caddy "will ignore" incoming `X-Forwarded-*` values and
set `X-Forwarded-For`, `-Proto` and `-Host` itself unless the sender is in `trusted_proxies`. The guide therefore gives
Cropwright's one-line proxy and states the three things not to add: no body limit, no timeout, no header copying. Cropwright's
own nginx already carries the 256 MiB and 2 GiB upload limits and its 600 s and 3600 s read timeouts
(`frontend/nginx.conf`). For the event stream (server-sent events) Caddy's documented switch is `flush_interval -1`
("flushes after every write"); whether it is needed for `text/event-stream` was not on the page: the spike checks it with
`curl -N`.

**`tls internal` for a LAN name.** A LAN name such as `photos.internal` (`.internal` is reserved for private use) cannot get a publicly trusted certificate (the
automatic HTTPS page lists `.local`, `.internal`, `localhost`, IP addresses and the home-network name of RFC 8375 as not publicly certifiable),
so Caddy signs with its own local authority: "uses it to sign certificates", root under `pki/authorities/local` in its data
directory; the root lives 3600 days, the intermediate 7 days, a leaf 12 hours by default (renewed automatically; the page
advises against changing it). Caddy tries to install the root into the system trust stores of the machine it runs on
(`skip_install_trust` turns that off; it fails when Caddy runs unprivileged or in a container, and then `caddy trust` or
copying the file out is the way). A phone has to be given the root by hand:

| Device | Steps (pages read) |
|---|---|
| iPhone, iPad | send `root.crt` to the device (AirDrop, mail, a local download), open it, install the profile, then Settings > General > About > Certificate Trust Settings > switch the root on ("Enable full trust for root certificates"; Apple 102390, which covers the trust switch; the page does not describe the install step) |
| Android | install the file as a CA certificate in the Security settings (Google's Pixel page documents the entry "Wi-Fi certificate"; the CA certificate entry beside it is not on the page read). The browser then trusts it; apps that target Android 7.0 (API 24) or later trust only system CAs unless they opt in (Android Developers: "apps targeting Android 6.0 (API level 23) and lower also trust the user-added CA store by default") |
| a computer | where Caddy runs: automatic; elsewhere: import `root.crt` into the system or browser store (`caddy trust` on that machine) |

A LAN-name link works for people on the home network only. The root's private key stays on the server; anyone who installs
the root trusts every certificate Caddy's authority signs, which is why the guide says to install it on family devices
only.

**Tailscale Serve to Cropwright.** `tailscale serve [flags] <target>`; the target may be a port, and the documented example is
`tailscale serve localhost:3000`; "only `http://127.0.0.1` is supported for proxies"; `--bg` runs it in the background
and Serve resumes after a reboot; `tailscale serve status` and `tailscale serve reset` show and remove it; forwarding a port
needs no root. HTTPS needs MagicDNS and "Enable HTTPS" in the admin console, the name is `<machine>.<tailnet>.ts.net`, and
**machine names go into public Certificate Transparency logs** (Tailscale: do not enable HTTPS if a machine name is
sensitive; a machine can be renamed first). Serve is tailnet-only; Funnel (`tailscale funnel <target>`) makes it public,
needs the funnel node attribute in the policy file, listens on 443, 8443 or 10000 only, uses `*.ts.net` names, is "subject to
non-configurable bandwidth limits" and needs no Tailscale on the visitor's side. So: Serve gives family on the tailnet a
real certificate with nothing to install; a link for a grandparent works only through Funnel, or through a public name
and Caddy's ACME certificate (ports 80 and 443 forwarded; public DNS), which this note does not test.
The Serve proxy's source sets `X-Forwarded-Host` to the request's host, `X-Forwarded-Proto: https` when the request came over
TLS, and `X-Forwarded-For` to the tailnet address of the source with `Header.Set`, which replaces a value the client sent.
It also strips and refills `Tailscale-User-Login`, `Tailscale-User-Name` and `Tailscale-User-Profile-Pic`; Cropwright
ignores them and must keep ignoring them (no code may read an identity from a proxy header: the identity is the session).

**Decision.** The remote-access guide (L-EX, L-CLI) offers three setups, one proxy each, and says "not two": (a) LAN,
Caddy with `tls internal` on the same host as the stack, root installed on family devices; (b) tailnet, `tailscale serve
--bg <port>` (the exact flag form is confirmed by `tailscale serve --help` at the guide's writing, not by the page
read), OP\_PUBLIC\_URL set to the `ts.net` name; (c) public, Funnel or a public name with Caddy's ACME. In all three
Cropwright's port stays bound to loopback and the proxy is on the host (chapter 13 refuses plain `http` beyond loopback).
Chapter 15 never trusts a proxy header for identity, and OP\_PUBLIC\_URL (not the request) decides every link and
cookie `Secure` expectation (section 7, finding 8).

**Spike S1 (written, not run: Docker is outside this lane; owed to the stage 1 wave, section 9).**

```bash
S=$PWD/.claude/tmp/rn15-spike; mkdir -p "$S"   # run from the repository root
cat > "$S/echo.conf" <<'CONF'
server { listen 8080; default_type text/plain;
  location / { return 200 "xff=$http_x_forwarded_for|proto=$http_x_forwarded_proto|host=$http_host|peer=$remote_addr\n"; } }
CONF
cat > "$S/Caddyfile" <<'CONF'
{ skip_install_trust }
https://photos.internal:8443 {
    tls internal
    reverse_proxy rn15-echo:8080
}
CONF
docker network create rn15-spike
docker run -d --rm --name rn15-echo --network rn15-spike -v "$S/echo.conf:/etc/nginx/conf.d/default.conf:ro" nginxinc/nginx-unprivileged:1.31.7-alpine3.24
docker run -d --rm --name rn15-caddy --network rn15-spike -p 127.0.0.1:18443:8443 \
  -v "$S/Caddyfile:/etc/caddy/Caddyfile:ro" -v rn15-caddy-data:/data caddy:2.11.9
docker cp rn15-caddy:/data/caddy/pki/authorities/local/root.crt "$S/root.crt"
R="--resolve photos.internal:18443:127.0.0.1"
curl -sS $R -k    https://photos.internal:18443/ -H 'X-Forwarded-For: 6.6.6.6'            # 1: -k answers
curl -sS $R --cacert "$S/root.crt" https://photos.internal:18443/                          # 2: the root verifies it
curl -sS $R       https://photos.internal:18443/ ; echo "exit=$?"                          # 3: no root: must fail (60)
openssl s_client -connect 127.0.0.1:18443 -servername photos.internal </dev/null 2>/dev/null | openssl x509 -noout -issuer -dates
docker rm -f rn15-caddy rn15-echo; docker network rm rn15-spike; docker volume rm rn15-caddy-data; rm -rf "$S"
```

Pass rule: command 1 and 2 answer 200 with `xff=` holding the address Caddy saw (the docker gateway) and **not** `6.6.6.6`,
`proto=https`, `host=photos.internal:18443`; command 3 fails with a certificate verification error (exit 60); the issuer
reads "Caddy Local Authority". The coordinator pastes the output under "Spike results" in section 9.

---

# 6. Email

Pages read (2026-12-01): [RFC 8058](https://www.rfc-editor.org/rfc/rfc8058.html) (one-click unsubscribe, sections 3.1,
3.2, 4, 8.1); [RFC 2369](https://www.rfc-editor.org/rfc/rfc2369.html) (the `List-` header fields); Python 3.12
[smtplib](https://docs.python.org/3.12/library/smtplib.html) and [ssl](https://docs.python.org/3.12/library/ssl.html)
(`create_default_context`, "Security considerations"; the last 32,000 characters of the ssl page were not read);
[Google, sender guidelines](https://support.google.com/a/answer/81126); [Gmail app passwords](https://support.google.com/accounts/answer/185833);
[Google Workspace, `smtp.gmail.com`](https://knowledge.workspace.google.com/admin/gmail/send-email-from-a-printer-scanner-or-app)
(the old `support.google.com/a/answer/176600` redirects to it); [Fastmail, server names and ports](https://www.fastmail.help/hc/en-us/articles/1500000278342-Server-names-and-ports);
Mailpit [SMTP configuration](https://mailpit.axllent.org/docs/configuration/smtp/), [Docker install](https://mailpit.axllent.org/docs/install/docker/),
[release v1.34.1](https://github.com/axllent/mailpit/releases/tag/v1.34.1) (30 November; no year on the page) and its
OpenAPI file `server/ui/api/v1/openapi.json` at that tag (OpenAPI 3.1; the docs page names the API `v1` and sends the reader
to it).

**The headers.** RFC 8058: send exactly one `List-Unsubscribe` with one `https` URI and a `List-Unsubscribe-Post:
List-Unsubscribe=One-Click` header; the URI "should contain an opaque or hard-to-forge component that identifies the recipient
and list"; the message "must" carry a valid DKIM signature that covers both headers (`h=`), else receivers should not offer
one-click; the receiver POSTs `List-Unsubscribe=One-Click` as `multipart/form-data` or `application/x-www-form-urlencoded`
**with no cookies or authorisation**, and the sender "must not" answer with an https redirect. RFC 2369: the field holds
URLs in angle brackets, comma separated, "preferably" a mail address; mail clients must let the person confirm before
acting. Gmail's sender page: the 5,000-messages-a-day tier requires one-click unsubscribe, SPF or DKIM applies to every
sender, and "always give recipients an easy way to unsubscribe"; a household server is far below the bulk tier, so the
headers are good practice and not a delivery requirement.

| Header | Value | Rule |
|---|---|---|
| `From` | the mail account's own address (OP\_SMTP\_FROM) | the provider signs for its own domain; a different sender domain would fail DKIM alignment |
| `Message-ID` | `email.utils.make_msgid(domain=<host of OP\_PUBLIC\_URL>)` | stable, no server name leaks |
| `List-Unsubscribe` | `<https://<public host>/curation/notifications/unsubscribe/<token>>` | only when OP\_PUBLIC\_URL is `https` (RFC 8058: an https URI) and only for the four share kinds that have a preference; not on `account_link` (transactional) |
| `List-Unsubscribe-Post` | `List-Unsubscribe=One-Click` | with the line above only |
| body | plain text; the same link written out; no tracking pixel, no photo, no file name | see below |

The route side already matches the RFC (INTERFACE section 11): `POST` with the form body, no cookie read, 200 and never a
redirect, an unknown token answers 200 too; `GET` shows a confirmation page, because mail scanners and link previews fetch
links and a GET must never unsubscribe. The token in the path is the 256-bit random value whose SHA-256 is
`unsubscribe_hash`: opaque and hard to forge.

**DKIM is the provider's, and whether it covers the two headers is not knowable from the pages.** The signature is added by
the provider's mail server after submission; the app cannot sign. RFC 8058 wants the headers inside it; the providers'
pages do not say which headers they sign. One live check with a real account (the owner's) reads the received message's
`DKIM-Signature` `h=` list; it is not in CI and not a gate bar. Decision: send the headers regardless.

**Python.** `smtplib.SMTP(host, port, local_hostname=None, [timeout,] source_address=None)`: when `timeout` is not given "the
global default timeout setting will be used", which is no timeout at all, so every call passes `timeout=10`.
`SMTP.starttls(*, context=None)`; `SMTP_SSL(host, port, local_hostname=None, *, [timeout,] context=None)`; `SMTP.login(user,
password, *, initial_response_ok=True)`; `SMTP.send_message(msg, from_addr=None, to_addrs=None, ...)` (`Bcc` is never sent).
`ssl.create_default_context()` with the server-authentication purpose gives `verify_mode = CERT_REQUIRED` and `check_hostname = True`: a
certificate that does not verify raises instead of sending. The three settings of INTERFACE section 13 map to:

| OP\_SMTP\_SECURITY | Code | Notes |
|---|---|---|
| `starttls` (default port 587) | `with SMTP(host, port, timeout=10) as s: s.starttls(context=ssl.create_default_context()); s.login(...); s.send_message(msg)` | login only after TLS |
| `tls` (port 465) | `with SMTP_SSL(host, port, timeout=10, context=ssl.create_default_context()) as s: ...` | |
| `none` | `SMTP(host, port, timeout=10)`, no login unless a username is set | refused at startup unless the host is loopback or private (the outbound registry's locality rule) |

smtplib blocks. The send runs in the periodic worker of L-EM (a job, never a request handler, rule of the API standards), one
connection per batch. Exceptions: `SMTPAuthenticationError` is permanent (the settings are wrong: `last_error_code` set, the
row kept, an admin-visible state, no retry storm), `SMTPRecipientsRefused` is permanent for that row, `SMTPServerDisconnected`,
`TimeoutError` and `OSError` retry with back-off up to the attempts limit. Nothing but wire ids and counts goes into
`last_error_code`, the log and any error body (no address, no password).

**Header and HTML injection (Immich's email advisory, section 8).** `email.message.EmailMessage` refuses a header value that
contains a line break: probe (Python 3.12, `msg["Subject"] = "hi\r\nBcc: x@y.z"`): `ValueError: Header values may not
contain linefeed or carriage return characters`; the same for `To`. A display name or an album title therefore cannot add a
header. Decision: **plain text only** in this chapter. An HTML part needs a templating library with automatic escaping; none is a
direct dependency today (`rg jinja2 requirements*.txt` finds nothing), and plain text has nothing to escape.

**Providers (examples for the guide, not tested here).**

| Provider | Server | Settings | Credential |
|---|---|---|---|
| Gmail / Google Workspace | `smtp.gmail.com` | port 465 with SSL, or 587 with TLS; authentication required; Workspace sending limit 2,000 messages a day | an app password: 2-Step Verification must be on; unavailable with security-key-only 2SV, work or school accounts, and Advanced Protection; Google says app passwords "aren't recommended and are unnecessary in most cases" |
| Fastmail | `smtp.fastmail.com` | port 465 SSL/TLS (no STARTTLS there); 587 with STARTTLS if the client needs it | full address as user name and an app password; the normal password does not work; plans without SMTP have no app passwords |

**Mailpit v1.34.1 for EK15.** Image `axllent/mailpit:v1.34.1`. SMTP on 1025 with no encryption or authentication by default; web
interface and API on 8025 (the Docker page maps both; 1025 can be left unpublished when only containers send). Authentication for
a test: MP_SMTP_AUTH_ACCEPT_ANY=1 with MP_SMTP_AUTH_ALLOW_INSECURE=1 (the page's compose example uses both). STARTTLS needs
MP_SMTP_TLS_CERT and MP_SMTP_TLS_KEY (and MP_SMTP_REQUIRE_STARTTLS=true to force it); SMTPS needs MP_SMTP_REQUIRE_TLS=true and
disables STARTTLS on that port. A self-signed certificate will not verify under `create_default_context()`, so the TLS tests give the
test process the certificate through the standard OpenSSL variable `SSL_CERT_FILE` (the lane that writes the test confirms it
on its host). The API paths in the v1.34.1 file, all under api/v1 on port 8025: messages (list with GET, delete all with DELETE), search (GET and DELETE), message/{id} with its headers, raw and part subpaths (GET), chaos (GET and PUT: inject server faults to test the retry path) and info (GET). The page shows no healthcheck; the compose
wait is the info route. EK15 reads `.../headers` for the two List headers and `.../raw` to assert that no body, subject
or header holds a file name, a place, a key or a photo of the owner's kept-out set.

**Decision.** Plain-text messages built with `EmailMessage`; the two List headers on the four share kinds when
OP\_PUBLIC\_URL is https; `smtplib` with a 10 s timeout and `ssl.create_default_context()`; the three security modes above; no
send from a request handler; Mailpit v1.34.1 with the environment above for EK15; the real-provider `h=` check is a single manual
step by the owner, recorded when done.

---

# 7. The client address behind none, one or two proxies

Pages read (2026-12-01): [ngx_http_realip_module](https://nginx.org/en/docs/http/ngx_http_realip_module.html)
(`set_real_ip_from`, `real_ip_header`, `real_ip_recursive`, `$realip_remote_addr`; a hostname is accepted since 1.13.1);
[uvicorn settings](https://uvicorn.dev/settings/) (`--proxy-headers`, `--forwarded-allow-ips`; the page does not say which
entry is used, so the installed uvicorn 0.55.0 `middleware/proxy_headers.py` was read and probed: RN13 section 16 did the
same and is not repeated); Caddy [reverse_proxy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy) and
[global options](https://caddyserver.com/docs/caddyfile/options) (`servers { trusted_proxies static <ranges> }`, "by default,
no proxies are trusted", `client_ip_headers` defaults to `X-Forwarded-For`); the Tailscale Serve source of section 5.
Code read: `frontend/nginx.conf` (every API location sets `X-Forwarded-For $proxy_add_x_forwarded_for` and
`X-Forwarded-Proto $scheme`), `native/op_api/src/forward/headers.rs:63-80` (`add_forwarded` writes the TCP peer's address
as `X-Forwarded-For` and keeps a client's `X-Forwarded-Proto`), `docker-compose.yml:523` (`api-py` starts with
`--forwarded-allow-ips=*`).

**The chain today.** browser, [proxy], Cropwright's nginx (published port), the Rust front, `api-py`. The front throws away
any `X-Forwarded-For` and writes its own peer: the address of the **nginx container**. Everything of chapter 15 that
keys on "the address" (the link open limit, the password limits, the audit rows) would be one bucket for every visitor in the
world. Chapter 13's lane L-FR changes the front (finding 7 of the table above names what it changes); this section is what
chapter 15 needs from the whole chain.

**What each hop must do.**

| Hop | Rule | Setting |
|---|---|---|
| a proxy in front (Caddy, Tailscale Serve) | tell nginx the client's address in one header it controls | Caddy: nothing for one proxy (it sets `X-Forwarded-For` and ignores a forged one); behind another proxy: `servers { trusted_proxies static <that proxy's range> }`. Serve: sets `X-Forwarded-For` to the tailnet address of the source with a replacing `Header.Set` |
| nginx (edge) | replace the peer address with the header's address only when the peer is a configured proxy; walk the chain from the right skipping configured proxies; then pass **one** address on | `set_real_ip_from <proxy>;` once per entry, `real_ip_header X-Forwarded-For;`, `real_ip_recursive on;` (docs: with recursive on, "the last non-trusted address sent in the request header field" replaces the client; with it off, the last address of the header, a proxy, would win) and in every API location `proxy_set_header X-Forwarded-For $remote_addr;` (chapter 13's B3: replace, never `$proxy_add_x_forwarded_for`) |
| the front | keep the header only from nginx, and keep it only if it is exactly one valid address; otherwise write the peer | chapter 13's L-FR rule; the trusted peer is nginx's container name `cropwright` (a name; the front resolves it itself every 30 s) |
| `api-py` (uvicorn) | believe the front's header and nothing else | `--forwarded-allow-ips`: see the probe; RN13 finding 8 says `*` lets any container on the network choose its address |

**nginx, exact.** No proxy: no `set_real_ip_from` line at all; the module then changes nothing and `$remote_addr` is the TCP
peer (a visitor's forged `X-Forwarded-For` is ignored because the peer is not trusted). One proxy on the host (the
published port is reached from the Docker bridge, so nginx sees the **bridge gateway address**, not `127.0.0.1`; the
spike measures it): one `set_real_ip_from <that address>;`. Two proxies (Tailscale Serve to Caddy to nginx, all on the host): the
header nginx receives is `<tailnet client>, 127.0.0.1` (Caddy keeps the incoming value only for a trusted sender and
appends the peer it saw), so nginx trusts both the address it sees Caddy at **and** `127.0.0.1`, and `real_ip_recursive
on` walks past both to the client. Guide rule: one proxy, not two; the two-proxy line exists for people who already run one.

```
# rendered by Cropwright's entrypoint from the trusted-proxies setting, one line per entry
set_real_ip_from 172.18.0.1;      # the address nginx sees the proxy at (spike S2 prints it)
set_real_ip_from 127.0.0.1;       # only with a second proxy
real_ip_header X-Forwarded-For;
real_ip_recursive on;
```

**One setting, two readers (finding 7).** The setting that names the proxies in front of Cropwright is read by nginx (above)
and, in chapter 13's plan, by the front as "the peers whose headers it believes", with the default `cropwright`. Set to
Caddy's address it would make the front stop believing nginx. The fix is in what compose passes: the front always trusts
`cropwright` and adds whatever the operator listed (the front's peer is always nginx, so extra entries do no harm and no
good); nginx reads the operator's list alone. L-FR and L-EX state it in one line each and chapter 13's L-CLI documents the
setting once.

**`X-Forwarded-Proto` is not the scheme (finding 8).** nginx sends `$scheme` (the map `$forwarded_proto` at the top of
`frontend/nginx.conf` is declared and never used), so behind a proxy that ends TLS the API sees `http`. Chapter 13's
`https_required` rule applies only on a non-loopback bind, where chapter 13 makes nginx itself speak TLS; the three setups of
section 5 keep the bind on loopback. Chapter 15 therefore never asks the request whether it is https: links, cookie flags
and email addresses follow the public address setting, whose `https` scheme is validated when the link is made.

**Probe (in process, uvicorn 0.55.0, `ProxyHeadersMiddleware` called with a fake ASGI scope; the script is six lines per
case, `nice -n 19 .venv/bin/python -I`).** `peer` is the address that connected to `api-py`; `trusted` is the
`--forwarded-allow-ips` value. Addresses are from the documentation ranges and the compose bridge.

| Case | trusted | peer | `X-Forwarded-For` | `request.client` |
|---|---|---|---|---|
| the front forwards one address (the intended chain) | `*` | the front | `198.51.100.7` | `198.51.100.7` |
| the same, trust limited to the front | the front's address | the front | `198.51.100.7` | `198.51.100.7` |
| another container calls `api-py` directly with a forged header | `*` | other container | `6.6.6.6` | **`6.6.6.6`** (spoofed) |
| the same | the front's address | other container | `6.6.6.6` | the container's own address (header ignored) |
| the front forwards a chain, client entry first | `*` | the front | `6.6.6.6, 198.51.100.7` | **`6.6.6.6`** (leftmost wins) |
| the same | the front's address | the front | `6.6.6.6, 198.51.100.7` | `198.51.100.7` (rightmost untrusted) |
| `X-Forwarded-Proto: https` from an untrusted peer | the front's address | other container | `1.2.3.4` | scheme stays `http` |
| `X-Forwarded-Proto: https` from the front | the front's address | the front | `1.2.3.4` | scheme `https` |

(Results read: `198.51.100.7`, `198.51.100.7`, `6.6.6.6`, `172.18.0.99`, `6.6.6.6`, `198.51.100.7`; scheme lines `http` and `https`.)
Two lessons that reach the cards: with `*` uvicorn takes the **leftmost** entry, so the front's one-address rule is what
protects the chain, and any container that can reach `api-py:4613` is a spoofing path; and a trust list of the front's address
makes the same cases safe. uvicorn compares literals and ranges only (RN13 section 16), so the trust list is the front's
address as the compose network assigns it or a range of that network, not the name `cropwright`: L-FR and L-AU pick which and
record it (chapter 13 owns this; chapter 15 only needs one address per request to exist).

**Spike S2 (written, not run; owed to the stage 1 wave, section 9).** Extends S1 with the edge rules (the nginx here is the
pinned image with the real directives; the stack's own front is not needed to prove the nginx leg):

```bash
cat > "$S/edge.conf" <<'CONF'
server { listen 8080; default_type text/plain;
  set_real_ip_from 172.16.0.0/12;  real_ip_header X-Forwarded-For;  real_ip_recursive on;
  location / { return 200 "client=$remote_addr|tcp_peer=$realip_remote_addr|xff_in=$http_x_forwarded_for\n"; } }
CONF
docker run -d --rm --name rn15-edge --network rn15-spike -v "$S/edge.conf:/etc/nginx/conf.d/default.conf:ro" nginxinc/nginx-unprivileged:1.31.7-alpine3.24
# repoint the Caddyfile's reverse_proxy at rn15-edge:8080 and add: servers { trusted_proxies static private_ranges }
# (a) no proxy: from a second LAN machine (ssh macstudio): curl -sS http://<host lan ip>:<published edge port>/ -H 'X-Forwarded-For: 6.6.6.6'
# (b) one proxy:   curl $R --cacert "$S/root.crt" https://photos.internal:18443/ -H 'X-Forwarded-For: 6.6.6.6'
# (c) two proxies: the same with -H 'X-Forwarded-For: 203.0.113.9' (the host's curl plays the outer proxy, trusted by private_ranges)
```

Pass rule: (a) `client=` is the second machine's own address and `6.6.6.6` appears only in `xff_in`, never as `client=` (the peer
is not a listed proxy); (b) `client=` is the host's address as the Docker bridge shows it (record it: it is the value for the
trusted-proxies setting) and not `6.6.6.6`; (c) `client=203.0.113.9`. Then the live leg, in the gate's stack with the real
front: the same three requests against the link open route; the address in the audit row `share_link_opened` (and the
limiter's key, read from Valkey) must be the real one in (a) and (b); the forged one must never appear. Cleanup as S1.

**Decision.** One address per request, produced by: proxy header, nginx real-ip with `real_ip_recursive on` and one
`set_real_ip_from` per listed proxy, `X-Forwarded-For $remote_addr` in every API location, the front's one-address rule, and
a uvicorn trust list that names the front only (not `*`). Chapter 15 keys every limit on chapter 13's `client_address(request)` and
reads no forwarding header itself. Tests chapter 15 owns: the limiter tests pass an address through that function; EK15's
live row repeats the spike's three cases against the link routes.

---

# 8. Security lessons from Immich's shared-link service

Pages read (2026-12-01): Immich [release v3.4.0](https://github.com/immich-app/immich/releases/tag/v3.4.0) (10 November 2026;
the latest release on the day is v3.4.2, 18 November) and the published repository security advisories
(`gh api repos/immich-app/immich/security-advisories`, 36 published advisories from July 2025 to November 2026; the ids below are theirs). Each row
says whether our design is exposed, where it is answered and which test proves it. "Ours" refers to `INTERFACE.md` sections
(chapter 15) and facts C13-n.

| # | Immich (advisory; fixed in) | What went wrong | Exposed? Where answered, and the test |
|---|---|---|---|
| 1 | GHSA-78x4-6x83-jx75 (2.6.0 line) | the link password travelled in the query string of a GET and came back in the response | No: the key is in the address fragment and then a POST body, the password is a POST body (fact 12 of part A). Test (L-SL, offline): a walk of the generated contract finds no query parameter named key, password, token or slug on any link-prefix route |
| 2 | GHSA-gjj9-fvfp-jw63 (3.4.0); release note "apply shared link metadata visibility in asset mapper" | the "show metadata" flag was honoured by one route and not by a metadata search route: EXIF, GPS, file name and disk path leaked | No search or map inside a share (section 16 of the interface); one serializer per details choice in L-SV (section 6). Test: an allow-list of fields per choice on the detail answer; EK15's ExifTool row on the `strip` and `drop` zips and on the pictures (renditions carry no metadata, fact 5) |
| 3 | GHSA-9g87-8gwq-4xqp (3.4.0) | a share-key upload ran as the link's owner, so every "owner is not the caller" check was always false | The link principal has no user and the link actor binds with a null user key (section 4). Test (database, pending wave): under the link actor the user setting is null; L-GU: an upload through a link adds nothing to any library but the album's, whatever ids the body names |
| 4 | GHSA-hvq7-hq9r-8gjr (3.0.0) | a share key passed the owner-level "may share assets" check, so a visitor could add the owner's assets | The link routes can only read, upload to the link's album, zip, post a password and set a guest name; every share read runs in a read-only transaction (section 5). Test: the authorisation matrix of section 12 calls every write route as a link visitor |
| 5 | GHSA-g4w3-c888-cr93 (3.2.0) | a link could be created naming another user's asset ids | The selection of a `photos` link is read through the owner's bound library (row security) and `where_shared` in one statement; an id that is not eligible gets the same 422 as one that does not exist (no existence oracle). Test: ids of another library, of a hidden photo and of a missing one answer identically |
| 6 | GHSA-xm8q-2hq2-gpxg (3.4.0) | a no-upload link's "duplicate check" call said whether the owner has a file, including trashed and locked ones | Upload is refused unless the link allows it; the answer to an upload must not depend on the rest of the library. Test (L-GU): the same bytes uploaded through a link answer identically when the owner has them (visible, trashed, locked) and when not, and the duplicate rule looks only inside the album's own contributions |
| 7 | GHSA-rq4j-mp2m-85qp (3.4.0); release note "only serve edited assets to shared links in archive downloads" | the archive route took a client flag that chose the original over the edited file | No client parameter picks a variant; the zip follows the link's details choice and is checked again at download (section 7 step 5). Test: a `strip` or `drop` zip contains none of the source files' metadata bytes (ExifTool on a rich fixture) |
| 8 | GHSA-jrj8-j4f9-9v85 (3.4.0); release note "do not expose album members to shared link viewers" | the link's album answer held the owner's email, name and the member list | `LinkView` carries a title, counts and what the visitor may do, no owner and no members; a signed-in recipient sees the owner's display name only. Test: a field allow-list on the link answers |
| 9 | GHSA-24fq-72x8-v7hm (2.7.3 line) | an album name was put into a server-rendered `<meta>` tag: an open redirect | The server renders no HTML: `/s` is the static shell and titles arrive as JSON that Svelte escapes. Test (e2e): an album titled with a closing quote and a refresh `meta` tag is shown as text on the link page |
| 10 | GHSA-v94m-9pp2-pm59 (3.4.0); release note "escape template variables in custom email templates" | user-controlled names went unescaped into HTML emails | Plain-text mail only (section 6), line breaks refused by `EmailMessage`. Test (L-EM): display names and album titles with markup and with CR and LF produce one text part and no extra header |
| 11 | GHSA-j722-3hvf-c9vr, GHSA-hv27-723h-qfjq, GHSA-3mh5-gqfm-phgj, GHSA-v7v2-63g5-gwf7 (3.4.0, 3.0.0, 3.1.0, 3.4.0); release notes "restrict partner timeline requests", "exclude partners' locked assets from legacy search" | a partner reached the owner's archived or locked photos (and their GPS) through the timeline when a filter was left out, the map and search | One predicate, `where_shared`, in every page, count and picture read (C13-12 makes a locked photo hidden); partner routes serve photos and month counts only, no search, no map. Test: the planted privacy set (trash, hidden, archived, locked, kept out, unprocessed) on every partner route and its counts |
| 12 | GHSA-c9mf-h82r-8p4j (3.0.3) | an album editor could promote themself to owner and remove owners | Roles are viewer, contributor and editor; only the library's owner changes grants (C13-3). Test: the matrix calls every grant route as an editor |
| 13 | GHSA-jrp5-g662-hq92 (3.0.0) | user file names became zip entry names ("zip slip") | Entry names are `photo-<n>.<ext>` unless the choice is `keep`, where the original's name is used: **gap**: L-SL must reduce it to a base name with no path separator, no `..` and no control character, in one function. Test with `../x`, an absolute path, a backslash and a newline in the name |
| 14 | GHSA-wp5v-5wj6-j2fh (3.4.0); release note "dont follow symlinks" | an external library imported a symlink to any file the server could read | A share sends through the owner routes' existing functions (`send_stored_original`, the source-file branch, allowed source roots), nothing new reads a path. EK15 row: a symlink in a source root that points outside it answers the one 404 through a share |
| 15 | GHSA-wwfq-95jq-3m3c (3.4.0); release note "sanitize EXIF template variables" | EXIF text became part of a storage path | Not exposed: files are stored under a hash key (`native/op_storage/src/keys.rs:152`); no metadata value is ever a path |
| 16 | GHSA-wjrq-m9hw-r4vq (3.4.0) | an SVG original served inline ran its script in the app's origin | Pictures are engine renditions (re-encoded); an original is sent with `UNTRUSTED_FILE_HEADERS` (`nosniff` and `default-src 'none'; style-src 'unsafe-inline'; sandbox`, `src/core/untrusted_file.py:15`) and as an attachment. Test: the share download and full-size routes answer with both headers |
| 17 | GHSA-8xfw-gq8x-8mrr (3.4.0) | an unanchored pattern accepted a host that merely contained the allowed one | No plugin hosts. Same class: the slug pattern (`^[a-z0-9][a-z0-9-]{6,62}[a-z0-9]$`, section 4) and the origin comparison. **Gap**: Python's `$` also matches before a trailing newline, so a pydantic pattern would accept a slug ending in a newline: use `fullmatch` (or `\A` and `\Z`). Test: `"valid-slug\n"` is refused by the wire model; the database check does not match it either |

Also in the v3.4.0 notes: "inline hashes in helmet CSP" and the removal of `'unsafe-inline'` for scripts (ours: section 3; the style exception of
chapter 13's L-TLS stays as written there); "hide server addresses and tokens in shared logs" (ours: the corner-cut checklist
line 8; the API log carries no query, nginx logs the path only and a link key is never in a path; an audit row holds codes
and wire ids only). Advisories on API-key scopes (GHSA-237r-x578-h5mv, GHSA-qcp2-7vph-gq64) map to chapter 13's scope rule: a `shared` route
needs `library.read` for GET and HEAD and `library.write` otherwise (section 5), tested in the matrix with a read-only key
that tries a write.

**Decision.** Our design is exposed to none of the seventeen by construction, with two card gaps (rows 13 and 17) and one
rule worth a shared helper (rows 5 and 6: an ineligible id and a missing id look the same). Each row's test is named for the lane
that writes it; EK15's matrix and metadata rows carry rows 2, 3, 4, 7, 11 and 14.

---

# 9. Owed to the stage 1 wave, and what goes into `INTERFACE.md` section 17

**Spike results.** Pasted by the coordinator after the wave (the lane ran nothing that needs Docker):

| Spike | Command block | Pass rule | Result (date, tree, output) |
|---|---|---|---|
| S1 Caddy internal authority | section 5 | HTTPS 200 from the internal authority (issuer "Caddy Local Authority"); the forged `X-Forwarded-For` does not reach the echo; without the root the call fails with exit 60 | |
| S2 client address | section 7 | (a) no proxy: the second machine's address; (b) one proxy: the bridge address, never `6.6.6.6`; (c) two proxies: the outer client; then the live leg: the audit row and limiter key hold the real address | |
| S3 nginx headers | below | every header name once per answer; the page has both policies; `nginx -t` passes; the real-ip module is present | |

```bash
# against the gate's stack, project name <name>, after L-EX; PORT is the published Cropwright port
docker compose -p <name> exec cropwright nginx -t
docker compose -p <name> exec cropwright nginx -V 2>&1 | tr ' ' '\n' | rg 'realip|auth_request'
for p in /s/abc /s/l/00000000-0000-7000-8000-000000000000 /curation/s/00000000-0000-7000-8000-000000000000 / ; do
  echo "== $p"; curl -sI "http://127.0.0.1:$PORT$p" | tr -d '\r' | cut -d: -f1 | sort | uniq -d   # any name printed twice is a failure
  curl -sI "http://127.0.0.1:$PORT$p" | rg -i '^(content-security-policy|referrer-policy|x-robots-tag|cache-control)'
done
```

Also owed: the RN13 pending items 2 and 5 (nginx build flags, the pinned image) cover the real-ip module; one manual check of the
provider's `DKIM-Signature` `h=` list (section 6); the Safari cookie probe on the Mac (RN13 pending item 4) also settles section 2's
Safari line.

**Decisions for section 17** (the coordinator copies them; each is also stated in its section):

1. Link cookie `__Host-op_link_<link_id>`, `Secure; HttpOnly; SameSite=Strict; Path=/`, one builder for set and delete (both with `secure=True`), a new token when the password is accepted; the two public visitor POST routes join chapter 13's CSRF public-POST list (section 2).
2. The `/s/` page sends a second `Content-Security-Policy` that only restricts (`img-src`, `connect-src`, `form-action`, `frame-ancestors`, `base-uri`, `object-src`), `Referrer-Policy: no-referrer`, `X-Robots-Tag`, and is served by `try_files /index.html =404` in its own location with its own header snippet; the API share location uses `add_header_inherit merge` and adds only `X-Robots-Tag` (sections 3 and 4).
3. The remote-access guide has three single-proxy setups (Caddy `tls internal`, Tailscale Serve, Funnel or a public name); Cropwright stays on loopback; no identity from a proxy header (section 5).
4. Email: plain text, `EmailMessage`, `smtplib` with a 10 s timeout and `ssl.create_default_context()`, the two List headers on the four share kinds only when the public address is https; Mailpit v1.34.1 for EK15 (section 6).
5. Client address: nginx real-ip with `real_ip_recursive on`, `X-Forwarded-For $remote_addr` in every API location, one setting for the proxies in front of Cropwright with compose passing the front `cropwright` plus the operator's list, a uvicorn trust list that names the front and not `*` (section 7; chapter 13's lanes L-FR and L-AU act, chapter 15 depends on the result).
6. No chapter 15 code reads `X-Forwarded-Proto` or decides "is https" from the request; the public address decides (section 7).
7. Link passwords use chapter 13's hasher and its limiter (one bound), not a second `CapacityLimiter(4)` (section 1).
8. B15, L-UG and L-AL handle deleted people: a deletion hook or an `active` join in every statement (section 1, finding 1).
9. Zip entry names under `keep` and the slug pattern are written with the two guards of section 8, rows 13 and 17.
