# Accounts: the pinned libraries, the browser rules and the proxy rules (RN13)

Research note for chapter 13 (accounts, sign-in and private libraries). It answers one question per section, each with
the page read (and its version) and, where the page is silent, a probe with its command and output. The backend lanes
call each library as this note says.

| | |
|---|---|
| Date | 2026-12-01 |
| Tree | `int/ch13` = `int/ch10` at `fba76202c` (worktree `c13-rn13`, branch `lane/c13-rn13`) |
| Host | 48 cores, 503 GiB RAM, Linux 6.8, Python 3.12 from the shared `.venv`, load average 12 to 18 during the probes (shared host) |
| Pinned versions probed | argon2-cffi 25.1.0, webauthn (py_webauthn) 3.0.1, `@simplewebauthn/browser` 14.0.0, Authlib 1.9.10, joserfc 1.8.0, limits 5.8.0, FastAPI 0.165.0, Starlette 1.10.0, uvicorn 0.55.0, redis (client) 8.2.0, Playwright 1.65.2 with Chromium 159.0.8154.6, Firefox 159.0 and WebKit 27.2 |
| Probes | run from a scratch folder that is deleted after the note is written; every probe worth repeating is shown below as code or as an exact command |
| Companion | the requirement-by-requirement table is `accounts_asvs_l2.md` (same folder, added by the next commit) |

Questions 1 to 6 and 9 (libraries and FastAPI) are in part A; 7, 8, 10 to 16 (browsers, CSP, Dex, the password list,
nginx, ZAP, WebAuthn changes, the proxy address) in part B.

## What changes a card (read this first)

Each line is a fact found by reading or probing that a lane card does not yet say. The section that proves it is named.

| # | Finding | Section | Who acts |
|---|---|---|---|
| 1 | Authlib 1.9.10's httpx client imports `httpx2` (a different package, 2.13.1, with `httpcore2`), and falls back to the repo's `httpx` only with a deprecation warning. Using `AsyncOAuth2Client` adds `httpx2`, `httpcore2`, `truststore` and `idna` to the runtime set | 4 | L-OIDC (requirements lines), coordinator (accept the packages) |
| 2 | joserfc 1.8.0 `jwt.decode` without `algorithms=` allows HS256, RS256 and ES256 (not EdDSA). With `algorithms` listing `none` an unsigned token is accepted. The allow-list is mandatory, not a nicety | 4 | L-OIDC |
| 3 | Authlib's own `parse_id_token` checks the issuer against the discovery document (not the configured issuer), has no `azp` rule, no refetch cooldown and takes its algorithm list from the provider's metadata. Its Starlette client keeps state in `request.session` (needs `SessionMiddleware` and the not-installed `itsdangerous`). Answer to finding F8: **L-OIDC keeps `auth_flows` with the browser-binding cookie**, uses `AsyncOAuth2Client` for the redirect and the token call, and joserfc for the ID token | 4 | L-OIDC |
| 4 | py_webauthn 3.0.1 refuses a sign count of 0 after a stored non-zero count (not only a regression between two non-zero counts); 0 after 0 is accepted. The registration call does not exclude the person's existing credentials unless the lane passes them (the same authenticator registered twice in the probe) | 2, 15 | L-PK |
| 5 | limits 5.8.0: the async Redis storage uses `coredis` unless `implementation="redispy"` is passed; the `redis` extra caps `redis<8.0.0` while the repo pins 8.2.0. Use `async+redis://` with `implementation="redispy"`, never install the extra | 5 | L-AU |
| 6 | The FastAPI app-level dependency does **not** run for `/openapi.json`, for the mounted `/docs-assets` static files or for an unknown path. `/docs` and `/redoc` are ordinary routes of this app and do run it | 9 | L-AU |
| 7 | The password-hash cost is 93 ms wall and 275 ms CPU per hash (four threads) and 62 MiB of resident memory; `CapacityLimiter(2)` per process means up to workers x 2 x 64 MiB (8 workers 1 GiB, 30 workers 3.75 GiB) | 1 | L-AU |
| 8 | `docker-compose.yml` starts `api-py` with `--forwarded-allow-ips=*`. With `*` uvicorn believes any peer and takes the **left-most** `X-Forwarded-For` entry; with a list it takes the right-most untrusted entry. A container on the compose network that calls `api-py:4613` directly can choose its own address and `X-Forwarded-Proto`. uvicorn does not resolve service names | 16 | L-FR, L-AU |
| 9 | WebKit 27.2 (Playwright's build) stores no `__Host-` `Secure` cookie on `http://localhost`, `http://127.0.0.1` or `http://[::1]`; Chromium 159 and Firefox 159 store it on all three and refuse it on a LAN IP. MDN says Safari does not make the localhost exception | 7 | L-TLS, L-CLI (served reason) |
| 10 | A passkey cannot be made on `127.0.0.1`, `[::1]` or a LAN IP: Chromium and Firefox raise `SecurityError` "invalid domain" on the two loopback IPs, and on an `http://` LAN IP `PublicKeyCredential` does not exist at all. Only `http://localhost` and an `https://` hostname work | 8 | L-PK, L-CLI |
| 11 | SvelteKit 3.4.1 `csp` on the static fallback page writes a `<meta http-equiv>` tag placed at `%sveltekit.head%` and hashes only SvelteKit's own bootstrap script. The two inline `window.__...__` assignments in `frontend/src/app.html` are not hashed: they run only because they come before the meta tag, and would be blocked if moved after it. Inline `style="..."` attributes are blocked unless `style-src` has `'unsafe-inline'` | 10 | L-TLS |
| 12 | Dex 2.46.1 serves `end_session_endpoint` only when its `sessions` block is configured and Dex's sessions feature flag is switched on | 11 | EK13 |
| 13 | With a 15-character minimum, a common-password list matters little: of SecLists' 10,000 list one entry is 15 characters or longer. The bundled list that can reject anything is the 15-to-256-character part of the large lists (5,546 entries after normalising, 98 kB) | 12 | L-AU |
| 14 | ZAP's `-j` now means the Client spider (new); `--ajax-spider` selects the AJAX spider. A `*` `OUTOFSCOPE` line of the `-c` file becomes the context's `excludePaths`, which keeps both spiders away from the sign-out URL | 14 | EK13 |

---

# Part A: libraries and FastAPI

## 1. argon2-cffi 25.1.0

Pages read: [API reference](https://argon2-cffi.readthedocs.io/en/stable/api.html) (documents 25.1.0) and
[parameters](https://argon2-cffi.readthedocs.io/en/stable/parameters.html).

**Defaults of `PasswordHasher()`** (API page: "Since 21.2.0 the defaults follow the RFC 9106 low-memory profile"):
`time_cost=3`, `memory_cost=65536` KiB (64 MiB), `parallelism=4`, `hash_len=32`, `salt_len=16`, `type=Type.ID`,
`encoding='utf-8'`. The probe confirms `PasswordHasher()._parameters == argon2.profiles.RFC_9106_LOW_MEMORY`, hash version 19,
and an encoded hash that starts `$argon2id$v=19$m=65536,t=3,p=4$`. The parameters page does not name the default profile;
it says the defaults are "probably" fine, and lists the choose-your-own steps (Argon2id; parallelism 4; memory by what a
call can afford; measure from `time_cost=1`).

**Calls** (API page):

| Call | Behaviour |
|---|---|
| `hash(password, *, salt=None)` | `str` or `bytes` in, encoded `str` out; random salt; raises `HashingError` |
| `verify(hash, password)` | returns `True`; **never returns `False`**: raises `VerifyMismatchError` for a wrong password, `VerificationError` for other failures, `InvalidHashError` for a hash too malformed to pass on |
| `check_needs_rehash(hash)` | `bool`: true when the hash was made with other parameters than this instance's; the page says to call it after each successful sign-in and rehash then |
| exceptions | `VerifyMismatchError` is a subclass of `VerificationError`; `InvalidHashError` (23.1.0, replaces the deprecated alias `InvalidHash`) is a `ValueError` and **not** a `VerificationError` |

The probe confirmed the class tree: `VerifyMismatchError -> VerificationError -> Argon2Error`; `InvalidHashError -> ValueError`.
So the sign-in code needs two `except` arms (a wrong password and a stored hash that does not parse both mean "log in
failed" but only the second is a data fault to log) and the dummy-hash path of INTERFACE section 6 is a hash made once at
start with `PasswordHasher().hash(...)`.

**Probe** (20 hashes, 20 verifies; `nice -n 19 .venv/bin/python -I probe.py`; load average 12.6):

```python
import time, resource, statistics
from argon2 import PasswordHasher
ph = PasswordHasher(); b0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
w, c = [], []
for i in range(20):
    t, p = time.perf_counter(), time.process_time()
    h = ph.hash(f"pw {i}" * 3); w.append((time.perf_counter() - t) * 1000); c.append((time.process_time() - p) * 1000)
print(statistics.median(w), statistics.median(c), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - b0)
```

| Measure | Result |
|---|---|
| `hash` wall, 20 runs | min 84.6 ms, median 94.7 ms, max 105.3 ms |
| `verify` wall, 20 runs | min 83.2 ms, median 95.2 ms, max 101.1 ms |
| CPU time per hash (four threads) | median 275 ms (second run, load 16.5: wall median 93.4 ms) |
| resident memory added by hashing | 61.9 MiB (13.5 MiB before, 75.4 MiB after; the 64 MiB parameter) |
| `check_needs_rehash` | `False` for a hash of the same parameters; `True` both ways when `time_cost` differs |

The parameters page's own guidance is a budget between 0.5 ms and 500 ms; 93 ms is inside it. The cost to plan for is the
product: the number of concurrent hashes times 64 MiB. `anyio.CapacityLimiter(2)` per process bounds it at workers x 2 x 64
MiB: `API_WORKERS` defaults to 8 in `docker-compose.yml` (1 GiB) and the installer writes it from `nproc` (30 workers:
3.75 GiB). Hashing must also never run on the event loop (`anyio.to_thread.run_sync`).

## 2. py_webauthn 3.0.1 (`webauthn` on PyPI)

Pages read: the [README](https://github.com/duo-labs/py_webauthn) (names the functions, points to `examples/` and
`CHANGELOG.md`, silent on arguments, user verification, discoverable credentials, sign counts and exceptions), the
[changelog](https://github.com/duo-labs/py_webauthn/blob/master/CHANGELOG.md) (3.0.0, 3.0.1) and the installed 3.0.1 source
(signatures printed with `inspect.signature`, behaviour probed). Everything below the README line comes from the source and
the probe.

**Names and arguments** (all keyword-only; `from webauthn import ...`):

| Call | Arguments that matter |
|---|---|
| `generate_registration_options(rp_id, rp_name, user_name, user_id=None, user_display_name=None, challenge=None, timeout=60000, attestation='none', authenticator_selection=None, exclude_credentials=None, supported_pub_key_algs=None, hints=None)` | `user_id` is `bytes` (use `uuid.bytes` of the public id, never the email); the challenge is 64 random bytes if not passed; `exclude_credentials` takes `PublicKeyCredentialDescriptor(id=bytes, transports=...)` |
| `verify_registration_response(credential, expected_challenge, expected_rp_id, expected_origin, require_user_presence=True, require_user_verification=False, supported_pub_key_algs=[EdDSA, ES256, RS256], pem_root_certs_bytes_by_fmt=None)` | returns `VerifiedRegistration` (`credential_id`, `credential_public_key`, `sign_count`, `aaguid` as a string, `fmt`, `user_verified`, `credential_device_type`, `credential_backed_up`) |
| `generate_authentication_options(rp_id, challenge=None, timeout=60000, allow_credentials=None, user_verification='preferred')` | an empty or absent `allow_credentials` gives the discoverable (usernameless) flow; the JSON carries `"allowCredentials": []` |
| `verify_authentication_response(credential, expected_challenge, expected_rp_id, expected_origin, credential_public_key, credential_current_sign_count, require_user_verification=False)` | returns `VerifiedAuthentication` (`credential_id`, `new_sign_count`, `credential_device_type`, `credential_backed_up`, `user_verified`) |
| `options_to_json(options)` | a `str` of JSON with every `bytes` as base64url, ready for `startRegistration({ optionsJSON })` |
| `base64url_to_bytes`; `webauthn.helpers.bytes_to_base64url`, `parse_registration_credential_json`, `parse_authentication_credential_json` | the two `verify_*` calls accept the browser's JSON as a `str` or `dict` and parse it themselves; the `parse_*` helpers are only needed to read a field before verifying |

**What the library does not do for the lane:** `require_user_verification` defaults to `False` and
`user_verification` to `preferred`: set both to required (`UserVerificationRequirement.REQUIRED`) as D4 says. Discoverable
credentials need `AuthenticatorSelectionCriteria(resident_key=ResidentKeyRequirement.REQUIRED, user_verification=REQUIRED)`
at registration; the library then also sets `requireResidentKey: true`. Challenges are returned, not stored: the lane keeps
the `bytes` in `auth_flows.challenge`.

**What `verify_*` raises** (source of `webauthn/helpers/exceptions.py`): every library error derives from
`WebAuthnException`: `InvalidRegistrationResponse` and `InvalidAuthenticationResponse` for a refused ceremony,
`InvalidJSONStructure` for a body that is not the expected JSON shape (probe: `"{not json"` and `{"id":"x"}` both raise
it), plus `InvalidCBORData`, `InvalidAuthenticatorDataStructure`, `InvalidBackupFlags`, `UnsupportedPublicKeyType` and
`InvalidCertificateChain` for malformed or unsupported material. One `except WebAuthnException` maps all of them to 401
`passkey_failed`; the message text is for the log only, never for the person.

**Probe** (a software ES256 authenticator built with `cryptography` and `cbor2`, `fmt: none`, signing real
`authenticatorData` and `clientDataJSON`; `.venv/bin/python -I`). Results:

| Case | Result |
|---|---|
| registration options JSON keys | `attestation, authenticatorSelection, challenge, excludeCredentials, pubKeyCredParams, rp, timeout, user`; `pubKeyCredParams` algs `[-8, -7, -257]` (EdDSA first), `authenticatorSelection` = `residentKey required, requireResidentKey true, userVerification required` |
| registration verifies | `sign_count 0`, `aaguid 0000...`, `fmt none`, `uv true`, `device_type single_device`, `backed_up false` |
| wrong origin, wrong challenge, UV flag missing while required, wrong rp id | each `InvalidRegistrationResponse` (messages: "Unexpected client data origin", "Client data challenge was not expected challenge", "User verification is required but user was not verified during attestation", "Unexpected RP ID hash") |
| `expected_origin` | a `str` or a **list**: the list is searched for the client's origin ("expected one of [...]") |
| authentication, sign count 0 after stored 0 | accepted (`new_sign_count=0`): a synced passkey that reports 0 always |
| 1 after 0; 6 after 5 | accepted |
| 5 after 5 (replay); 3 after 5 (regression); **0 after 5 (counter reset)** | refused, `InvalidAuthenticationResponse: Response sign count of N was not greater than current count of 5` |
| user verification required, flag missing | refused ("User verification is required but user was not verified during authentication") |
| backup flags BE and BS set | accepted, `credential_backed_up=True`; the lane stores `backup_eligible` and `backed_up` from `credential_device_type` and `credential_backed_up` |
| `userHandle` of the assertion | the base64url of `user_id` (it decodes to the uuid): a discoverable sign-in finds the person by it; the lane still looks the credential up by `credential_id` |

The rule in the source is `(new > 0 or stored > 0) and new <= stored` raises. INTERFACE says "a regression with both
non-zero is refused and shown"; the library also refuses a reset to 0, and its exception cannot be told from a bad
signature except by message. The lane either lets all three be `passkey_failed`, or reads `AuthenticatorData` itself
(`parse_authenticator_data`) before verifying to name a regression in the person's activity. Overriding the rule is not
possible without changing the library; do not.

## 3. `@simplewebauthn/browser` 14.0.0

Pages read: [SimpleWebAuthn browser docs](https://simplewebauthn.dev/docs/packages/browser) (the page documents **14.1.x**;
npm's `latest` is 14.0.0, published 2026-09-02, MIT, no dependencies, so the pin is the newest published version and the
page's 14.1.x-only text was checked against the 14.0.0 type files from `npm pack` before relying on it). `npm view
@simplewebauthn/browser@14.0.0 version license dependencies` prints `14.0.0`, `MIT`, no dependencies.

**Arguments** (14.0.0 `esm/methods/*.d.ts`; the page says the legacy form was replaced in v11 and answers
`TypeError: Cannot read properties of undefined (reading 'challenge')`):

```ts
startRegistration(options: { optionsJSON: PublicKeyCredentialCreationOptionsJSON; useAutoRegister?: boolean }): Promise<RegistrationResponseJSON>
startAuthentication(options: { optionsJSON: PublicKeyCredentialRequestOptionsJSON; useBrowserAutofill?: boolean; verifyBrowserAutofillInput?: boolean }): Promise<AuthenticationResponseJSON>
```

`optionsJSON` is exactly what py_webauthn's `options_to_json` writes; the returned object is exactly what
`verify_*_response` takes (probe below: no field was renamed in either direction). Other exports of 14.0.0:
`browserSupportsWebAuthn()` (sync), `browserSupportsPasskeys()` (async, `getClientCapabilities`; the page recommends it),
`browserSupportsWebAuthnAutofill()`, `platformAuthenticatorIsAvailable()`, `getBrowserCapabilities()`,
`WebAuthnAbortService.cancelCeremony()`, `WebAuthnError`, `base64URLStringToBuffer`, `bufferToBase64URLString`.
`useBrowserAutofill` needs an `<input autocomplete="webauthn">` on the page. A later `startAuthentication` cancels a
pending one (`WebAuthnAbortService`): in a SPA call `cancelCeremony()` when leaving the sign-in route.

**What it throws** (14.0.0 `identifyRegistrationError.js` and `identifyAuthenticationError.js`, and the Chromium probe of
section 8). `WebAuthnError` has `name`, `message`, `code` and `cause` (the raw DOM error). Rows marked (probe) were seen in
Chromium 159 with a virtual authenticator; the others are read from the 14.0.0 source:

| Situation | `error.name` | `error.code` |
|---|---|---|
| (probe) no credential on the authenticator, user cancels or declines, timeout, UV required but not performed | `NotAllowedError` | `ERROR_PASSTHROUGH_SEE_CAUSE_PROPERTY` (the library passes `NotAllowedError` through on purpose: platforms reuse it) |
| rp id is not valid for the page's host | `SecurityError` | `ERROR_INVALID_RP_ID` |
| (probe) the page's host is not a domain (an IP) | `SecurityError` | `ERROR_INVALID_DOMAIN` |
| authenticator already holds a credential of `excludeCredentials` | `InvalidStateError` | `ERROR_AUTHENTICATOR_PREVIOUSLY_REGISTERED` |
| a pending ceremony was replaced | `AbortError` | `ERROR_CEREMONY_ABORTED` (the page: "can usually be ignored") |
| (probe) no `PublicKeyCredential` (insecure context) | plain `Error` | none; message "WebAuthn is not supported in this browser" |

A cancel cannot be told from "wrong authenticator" or "timed out": the screen says one served sentence for
`NotAllowedError` and offers to try again. F13a must not branch on the message text.

## 4. Authlib 1.9.10 with httpx, and joserfc 1.8.0

Pages read: [Authlib httpx client](https://docs.authlib.org/en/stable/oauth2/client/http/httpx.html) (thin: constructor
examples with a secret, `fetch_token`, `update_token`, `async with`; silent on PKCE, `create_authorization_url`,
`timeout` and the transport), [Authlib upgrade note, jose to joserfc](https://docs.authlib.org/en/latest/upgrades/jose.html)
(`authlib.jose` deprecated from 1.7.0, removed in 2.0; keys must be typed `OctKey`, `RSAKey`, `ECKey`, `OKPKey` or
`KeySet`), [joserfc JWT guide](https://jose.authlib.org/en/guide/jwt/) (`jwt.decode(text, key)`, `KeySet`,
`JWTClaimsRegistry` with `essential`, `value`, `values`; `ExpiredTokenError`, `MissingClaimError`, `InvalidClaimError`; "by
default only the recommended algorithms are allowed"; silent on `none`, `leeway`, `now`, `nonce`) and the
[Authlib Starlette client page](https://docs.authlib.org/en/stable/oauth2/client/web/starlette.html) (silent on where
state, nonce and verifier are kept; says `parse_id_token` runs inside `authorize_access_token`). Where a page is silent
the installed source was read and a probe run.

**The client is httpx2, not httpx.** `authlib/integrations/httpx_client/_compat.py` (1.9.10): `import httpx2`; on
`ImportError` it imports `httpx` and calls `deprecate("The httpx module is deprecated; please use httpx2 instead.")`. The
shared venv has `httpx2 2.13.1` (requires `httpcore2==2.13.1`, `anyio`, `idna>=3.18`, `truststore>=0.10`) beside the repo's
`httpx 0.29.0` and `httpcore 1.0.9`. Passing an `httpx.MockTransport` to `AsyncOAuth2Client` fails an `assert` inside
httpx2 (probe), so tests build the mock with `httpx2.MockTransport`. The runtime set gains four packages (`httpx2`,
`httpcore2`, `truststore`, `idna`) if the lane uses Authlib's client; the other course is plain `httpx` for the two GETs and
the token POST with Authlib's PKCE helpers, which is a hand-written token exchange the card rules out. Recommendation: pin
the four packages and keep `httpx` for everything else.

**The calls** (signatures from the installed source; probe against a mock provider through `httpx2.MockTransport`):

```python
client = AsyncOAuth2Client(client_id=ID, client_secret=SECRET, scope="openid email profile",
    redirect_uri=CALLBACK, code_challenge_method="S256", token_endpoint_auth_method="client_secret_basic",
    timeout=httpx2.Timeout(5.0, connect=2.0))                      # default timeout is None
url, state = client.create_authorization_url(authorization_endpoint, state=STATE, code_verifier=VERIFIER, nonce=NONCE)
token = await client.fetch_token(token_endpoint, code=CODE, code_verifier=VERIFIER, grant_type="authorization_code")
```

Probe output: the authorisation URL has `client_id, code_challenge, code_challenge_method=S256 (43-character
challenge), nonce, redirect_uri, response_type, scope, state`; the token request body is `code, code_verifier,
grant_type, redirect_uri` with an `Authorization: Basic` header; the answer keeps `id_token`, `access_token`, `expires_at`.
`AsyncOAuth2Client` has no discovery method (the Starlette `OAuth` registry has `server_metadata_url`): the lane fetches
`/.well-known/openid-configuration` itself with the same httpx2 client, a 5 s timeout and a size cap, and keeps the
document in memory with a refetch interval.

**ID token with joserfc** (probe against a locally signed RS256 and ES256 token; a 2048-bit RSA and a P-256 key made with
joserfc):

```python
token = jwt.decode(id_token, KeySet.import_key_set(jwks), algorithms=["RS256", "ES256", "EdDSA"])
JWTClaimsRegistry(now=lambda: now, leeway=60,
    iss={"essential": True, "value": CONFIGURED_ISSUER}, aud={"essential": True, "value": CLIENT_ID},
    exp={"essential": True}, iat={"essential": True}, sub={"essential": True},
    nonce={"essential": True, "value": NONCE}).validate(token.claims)
```

| Case | Result |
|---|---|
| good RS256, good ES256 | accepted |
| wrong `iss`, wrong `aud`, wrong `nonce` | `InvalidClaimError` |
| missing `nonce`, `exp` or `sub` | `MissingClaimError` |
| `exp` in the past | `ExpiredTokenError` |
| `iat` 1000 s in the future (leeway 60) | `InvalidClaimError` "The token was issued in the future" |
| `kid` not in the key set | `InvalidKeyIdError` (this is the event that triggers one JWKS refetch) |
| `alg: none`, not in the allow-list | `UnsupportedAlgorithmError` |
| `alg: none`, allow-list **includes** `"none"` | **accepted** (never list it; joserfc also warns `SecurityWarning`) |
| HS256 signed with the RSA public key's PEM | `UnsupportedAlgorithmError` (HS256 not in our list); joserfc also refuses `OctKey.import_key(pem)` of a public-key PEM |
| HS256 wrongly added to the list, key found by `kid` is RSA | `InvalidKeyTypeError` |
| payload changed after signing | `BadSignatureError` |
| `aud` list containing the client id | accepted: `azp` is **not** checked by joserfc |

Rules for L-OIDC that follow: (1) pass `algorithms=["RS256", "ES256", "EdDSA"]` always: joserfc's default when none is
passed is HS256, RS256 and ES256 (EdDSA absent); (2) compare `iss` to the **configured** issuer, and refuse the
discovery document when its `issuer` field differs from the configured one (ASVS 10.5.3), as the claim registry does not
know the document; (3) when `aud` is a list, require `azp == client_id` (OIDC Core 3.1.3.7) with a few lines of our own;
(4) `iat` and `exp` essential, 60 s leeway; (5) catch `joserfc.errors.JoseError` once at the callback and answer the
generic `oidc_failed`.

**JWKS fetch and refresh.** Authlib's `parse_id_token` (`integrations/base_client/async_openid.py`) fetches `jwks_uri` once
and caches it in the metadata; on `InvalidKeyIdError` it fetches again with `force=True`, with **no cooldown**; its
algorithm list is `id_token_signing_alg_values_supported` from the provider's own document (default `["RS256"]`), its
issuer rule is the discovery document's `issuer`, and it has no `azp` rule. That is why the lane calls joserfc itself.
The refetch rule the lane writes (a few lines, not a library feature): keep `(key_set, fetched_at)` per issuer in memory;
on `InvalidKeyIdError` refetch only if `now - fetched_at >= 60 s`, else refuse; also refetch at most once per hour with
no trigger; fetch with the 5 s timeout and a 1 MiB cap.

**Can Authlib's Starlette client carry the state in a short `__Host-` cookie (finding F8)?** Not without a new middleware
and package. `StarletteIntegration` (`integrations/starlette_client/integration.py`) stores `{state, nonce,
code_verifier...}` under `_state_<name>_<state>` in `request.session`, which needs Starlette's `SessionMiddleware`
(signed with `itsdangerous`, which is not installed; the cookie holds the verifier readable by the browser), or in a
`cache` object with only a session marker in the cookie. It keeps no "used once" record and counts nothing, while
INTERFACE needs `auth_flows` rows for `oidc_reauth`, the per-address flow limit and `used_at`. Answer: **no, L-OIDC keeps
`auth_flows` with the `__Host-` browser-binding cookie** of INTERFACE section 4, as the card already says.

## 5. limits 5.8.0

Pages read: [storage](https://limits.readthedocs.io/en/stable/storage.html) (documents 5.8.0; the `async+` URI prefix; Redis
and Valkey servers tested 7.0 to 8.0 and Valkey 7.2 and 8.0; async Redis "defaults to coredis", `redis` selectable through
`implementation`) and [async](https://limits.readthedocs.io/en/stable/async.html) (the quick start with
`storage_from_string("async+redis://...")` and `MovingWindowRateLimiter`; silent on `get_window_stats`, `test`, `clear`,
`parse_many`, read from the installed source).

**Which storage adds the fewest packages.** `limits` 5.8.0 requires `Deprecated`, `packaging` and `typing-extensions`
(metadata). Its Redis storage supports three clients: `coredis` (the default for `async+redis://`), `redis` (redis-py) and
`valkey`. The repo already pins `redis==8.2.0` (`requirements.txt:126`, the Celery and kombu client). Passing
`implementation="redispy"` uses it: the only new packages are `limits`, `Deprecated` 3.0.1 and `wrapt` 2.5.2 (`packaging` and
`typing-extensions` are already there). Do **not** install the `limits[redis]` extra: its metadata says `redis!=4.5.2,!=4.5.3,<8.0.0`, which conflicts with 8.2.0; and
not `limits[async-redis]` (adds `coredis`) or `limits[async-valkey]` (adds `valkey`).

```python
storage = storage_from_string(QUEUE_URL.replace("redis://", "async+redis://", 1), implementation="redispy",
                              key_prefix="op:rl:", wrap_exceptions=True,
                              socket_connect_timeout=0.5, socket_timeout=0.5)
limiter = MovingWindowRateLimiter(storage)
items = parse_many("5/minute;20/hour")          # [(5, 60 s), (20, 3600 s)]
```

**Probe** (the async memory storage, which has the same strategy API, and a Redis storage pointed at a closed port; no
Valkey server was started in this lane, see "pending wave run" at the end):

| Call | Result |
|---|---|
| 7 `hit()` against `5/minute` | `[True x5, False, False]` |
| `get_window_stats(item, *ids)` | a `WindowStats(reset_time, remaining)`: `remaining 0`, `reset_time` an epoch second 60 s ahead after the burst; `Retry-After = ceil(reset_time - now)` (60 here) |
| `test(item, *ids)` | `True`, does not consume (call it before the password check, `hit` only on a failure: the card counts failures only) |
| `clear(item, *ids)` | resets that key (use on a successful sign-in) |
| `RedisStorage(..., implementation="redispy", wrap_exceptions=True)` against a closed port | `limits.errors.StorageError` raised by `hit` after 0.01 s with `__cause__` a `ConnectionError`; `check()` returns `False`; `coredis` is not imported (`find_spec` is `None`) |

For two limits on one route (`5/minute;20/hour`) call `hit` for each item and answer with the largest `Retry-After` of
those that failed; `StorageError` becomes 503 `rate_limiter_unavailable` and nothing else. The Valkey server of the compose
file is `valkey/valkey:9.2.1` with `noeviction` (`docker-compose.yml:661-683`); limits' tested list stops at Valkey 8.0, the
moving-window Lua scripts (`acquire_moving_window.lua`, `moving_window.lua` of the installed package) call only `LINDEX`, `LPUSH`,
`LTRIM` and `EXPIRE`, and the first live wave confirms it.

## 6. A user-agent parser for the sessions list

Page read: [ua-parser on PyPI](https://pypi.org/project/ua-parser/) (release 1.0.2, 2026-04-05; the JSON API of PyPI gave the licence, sizes and dependencies).

| Package | Version | Licence | Size | Notes |
|---|---|---|---|---|
| `ua-parser` | 1.0.2 | Apache-2.0 | 30 kB wheel, 244 kB installed | pure Python, Python >= 3.10, maintained by the uap-python project |
| `ua-parser-builtins` | 202610 | Apache 2.0 | 90 kB wheel, 848 kB installed | the precompiled rules, required by `ua-parser` |
| `user-agents` | 2.2.0 | MIT | | last release 2020, not used |

Probe in a throwaway venv (`pip install ua-parser==1.0.2 ua-parser-builtins==202610` in a scratch folder, never in the
shared venv): `parse(ua)` returns `.user_agent.family`, `.user_agent.major`, `.os.family`. Results: Firefox 133 on Linux;
HeadlessChrome 141 on Linux; Safari 18 on Mac OS X; Mobile Safari 18 on iOS; `python-httpx/0.29.0` gives `None` family;
`curl/8.5.0` gives `curl` 8 with no OS; an empty or 600-character junk string gives `None`. 2,000 uncached parses took
1.2 ms each, so a page of 200 sessions parses in at most 0.25 s unless it is cached per distinct string. Recommendation:
use it, parse at read time (`user_sessions.user_agent` is already capped at 512 bytes), cache by string, and serve
"Unknown browser" when the family is `None`; the served label is built from the family and the OS family only. Without it
the alternative is the raw string cut to 80 characters, which a person cannot read. The licence is compatible with the
repo's AGPL; `ATTRIBUTION.md` gets two lines.

## 9. FastAPI 0.165.0: dependencies and context variables

Page read: [FastAPI global dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/global-dependencies/) (app-level
`dependencies=[Depends(...)]` apply to every path operation; the page says nothing about order against router or decorator
dependencies, and nothing about routes FastAPI adds itself). Probed on 0.165.0 and Starlette 1.10.0 with
`fastapi.testclient.TestClient`.

| Case | Result |
|---|---|
| order for one request | app dependency, then the dependencies of `include_router(..., dependencies=...)`, then the router's `dependencies`, then the route's `dependencies` (`['app', 'include_router-dep', 'router', 'route-dep']`) |
| a context variable set by an `async def` app dependency | visible in an `async def` endpoint and in a plain `def` endpoint (which runs in a worker thread that copies the context at call time) |
| a context variable set by a **sync** `def` dependency | not visible to the endpoint (set in a worker thread's copy): the dependency must be `async def` (INTERFACE fact 13) |
| `request.state.<x>` set by the app dependency | visible in the endpoint |
| unknown path (404), `/openapi.json`, a mounted sub-app, **a `StaticFiles` mount** | the app dependency does **not** run |

This repo builds its app with `docs_url=None, redoc_url=None` and adds `/docs`, `/docs/oauth2-redirect` and `/redoc` with
`@app.get(...)` in `src/routers/api_docs.py` (they are ordinary routes and **do** run the app dependency) and mounts
`StaticFiles` at `/docs-assets` (swagger and redoc scripts: public, no secrets). `/openapi.json` is added by FastAPI itself
as a plain Starlette route, so it is open unless L-AU passes `openapi_url=None` and registers its own route with the
authentication dependency. The `ROUTE_ACCESS` walk of INTERFACE section 6 must walk `app.routes` including `Route` and
`Mount` entries, not only `APIRoute`, or `/openapi.json` and `/docs-assets` stay outside the table. The existing
`dependencies=[Depends(enforce_file_cap)]` at `src/app/factory.py:87` shows the pattern; the authentication dependency goes
in front of it in the same list.

---

# Part B: browsers, CSP, Dex, the password list, nginx, ZAP, WebAuthn changes, the proxy address

## 7. `__Host-` cookies on `http://localhost` and `http://127.0.0.1`

Page read: [MDN, Using HTTP cookies](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Cookies) (the old
`Web/HTTP/Cookies#cookie_prefixes` address redirects there). It says: a `__Host-` cookie "must be set with the `Secure`
attribute by a secure page (HTTPS)", must carry no `Domain` and `Path=/`; a `Secure` cookie "is never sent with unsecured
HTTP (except on localhost, although this exception is not supported by Safari)"; and "Insecure sites (with `http:` in the
URL) can't set cookies with the `Secure` attribute". The page does not say whether a loopback page counts as secure for
*setting* a prefixed cookie, so it was probed.

**Probe.** A stdlib `ThreadingHTTPServer` on `0.0.0.0` and `::1` (one random port) answers the route `/cookie` (a POST) with three
`Set-Cookie` headers (`__Host-op_session=...; Secure; HttpOnly; SameSite=Lax; Path=/; Max-Age=600`, the same for
`__Host-op_flow`, and a control `op_control=1; HttpOnly; SameSite=Lax; Path=/`) and the route `/echo` (a GET) with the `Cookie` header it
received. Playwright 1.65.2 loads `http://<host>:<port>/` in a fresh context per host, runs `fetch('/cookie', {method:
'POST'})` then `fetch('/echo')` and reads `context.cookies(url)`:

```python
page.goto(url + "/")
page.evaluate("async()=>{await fetch('/cookie',{method:'POST'}); return (await (await fetch('/echo')).json()).cookie_header}")
[c["name"] for c in ctx.cookies(url)]
```

(`.venv/bin/python -m playwright install firefox webkit` was run once to fetch the builds that match Playwright 1.65.2:
Firefox 159.0 and WebKit 27.2, into `~/.cache/ms-playwright`; Chromium 159.0.8154.6 was present.)

| Host | Chromium 159 | Firefox 159 | WebKit 27.2 |
|---|---|---|---|
| `http://localhost:<p>` | both `__Host-` cookies stored and sent back | stored and sent back | **refused** (only `op_control` stored) |
| `http://127.0.0.1:<p>` | stored and sent back | stored and sent back | **refused** |
| `http://[::1]:<p>` | stored and sent back | stored and sent back | **refused** (not even the control cookie was stored for `[::1]` in the `context.cookies` list, yet the echo returned it) |
| `http://<lan-ip>:<p>` (a LAN IP) | refused; `isSecureContext` is `false` | refused; `isSecureContext` is `false` | refused; `isSecureContext` is `false` |

Result for INTERFACE section 6: **Chromium and Firefox do not refuse** the cookie on any loopback form, so no change note is
needed before L-AU starts (the stop condition of the card does not hold). The card's extra question: WebKit does refuse it,
as the MDN page says Safari's behaviour is. Playwright's Linux WebKit is not Safari on macOS (a different network stack), so
this is a strong indication and not a measurement of Safari. Consequences recorded for L-TLS and L-CLI: a person on Safari
(a Mac, an iPhone) must reach the server over HTTPS even on loopback and on their own machine; the sign-in page serves that
reason when the cookie did not stick (a `GET` of the session right after a successful sign-in answers 401 while the sign-in
itself answered 200 is the signal the page can use, since the server cannot see the browser's engine reliably); `docs-site`
says it. INTERFACE section 6 stays as it is. Pending wave run: the same probe page in Safari through `ssh macstudio`.

## 8. Passkeys on `localhost` and on a LAN address

Pages read: [W3C WebAuthn Level 3, relying party identifier](https://www.w3.org/TR/webauthn-3/#relying-party-identifier)
("a relying party identifier is a valid domain string"; "By default, the RP ID ... is set to the caller's origin's
effective domain. This default MAY be overridden ... as long as the caller-specified RP ID value is a registrable domain
suffix of or is equal to the caller's origin's effective domain"; "user agents only expose this API to callers in secure
contexts") and [Chrome DevTools, WebAuthn](https://developer.chrome.com/docs/devtools/webauthn) (a virtual authenticator
with protocol, transport, resident keys and user verification; "DevTools supports only one active virtual authenticator at
a time"; the page does not mention the CDP WebAuthn domain, which was used here: `WebAuthn.enable`,
`WebAuthn.addVirtualAuthenticator`, `WebAuthn.clearCredentials`, `WebAuthn.setUserVerified`).

**Probe.** The same server as section 7 gained four routes backed by py_webauthn 3.0.1 (registration options and verify,
authentication options and verify; the relying-party id was taken from the page's `Origin` host and `expected_origin` from
`Origin`, so the browser, not the server, decided what was refused). The page loads `@simplewebauthn/browser` 14.0.0's
`dist/bundle/index.umd.min.js` (from `npm pack`, unpacked in its own empty folder) and calls
`SimpleWebAuthnBrowser.startRegistration({optionsJSON})` and `startAuthentication({optionsJSON})`. Chromium got a CDP
virtual authenticator `{protocol: ctap2, transport: internal, hasResidentKey: true, hasUserVerification: true,
isUserVerified: true, automaticPresenceSimulation: true}`.

| Host (Chromium 159, virtual authenticator) | Result |
|---|---|
| `http://localhost:<p>` | `startRegistration` ok with `rpId: "localhost"`; py_webauthn verified it (`sign_count 1`, `device_type single_device`, `fmt none`); then a **discoverable** `startAuthentication` with `allowCredentials: []` verified (`new_sign_count 2`, `userHandle` present) |
| `http://127.0.0.1:<p>` | `SecurityError`, library code `ERROR_INVALID_DOMAIN`, "127.0.0.1 is an invalid domain" |
| `http://[::1]:<p>` | the same, "[::1] is an invalid domain" |
| `http://<lan-ip>:<p>` | `PublicKeyCredential` is undefined (`isSecureContext` false): "WebAuthn is not supported in this browser" |
| `localhost`: register again, no `excludeCredentials` sent | accepted again (a second credential for the same authenticator and user) |
| `localhost`: sign in after `WebAuthn.clearCredentials` | `NotAllowedError` / `ERROR_PASSTHROUGH_SEE_CAUSE_PROPERTY` |
| `localhost`: register with UV required and the authenticator set to not verified | `NotAllowedError` / `ERROR_PASSTHROUGH_SEE_CAUSE_PROPERTY` |

Firefox 159 gave the same two refusals (`ERROR_INVALID_DOMAIN` on `127.0.0.1`, `[::1]` not driven; no `PublicKeyCredential` on the LAN IP) and
reports `isSecureContext` true on `localhost` and `PublicKeyCredential` defined; its registration needs a real prompt, so
it was not driven. WebKit 27.2 (Playwright's Linux build) has `navigator.credentials.create` undefined even on `localhost`
(a build without WebAuthn): not informative for Safari.

Consequences: (1) passkeys exist on `http://localhost` and on any `https://<domain>` the browser trusts; an IP address,
loopback or LAN, never works, which is INTERFACE fact 15 confirmed by two browsers and the W3C text; (2) a passkey made on
`https://photos.example.org` does not exist on `http://localhost` (the relying-party id differs), so the account page shows each
passkey's `rp_id` as the card says; (3) the options route derives `rp_id` from the validated `Origin` host (section 15) and
answers `passkey_unavailable` for an IP host instead of letting the browser fail; (4) the one real end-to-end ceremony
(browser library, CDP virtual authenticator, py_webauthn) works with no field renamed, which is the contract L-PK and F13a
can rely on.

## 10. SvelteKit `kit.csp` with the static adapter and `ssr = false`

Page read: [SvelteKit configuration, csp](https://svelte.dev/docs/kit/configuration#csp) (mode `hash`, `nonce` or `auto`;
"`auto` uses hashes for prerendered pages and nonces for dynamically rendered pages"; for prerendered pages the policy
"is added through a `<meta http-equiv>` tag" and "`frame-ancestors`, `report-uri` and `sandbox` directives will be
ignored"; nonces on prerendered pages are "forbidden"; scripts or links added in `src/app.html` need the
`%sveltekit.nonce%` placeholder). The page says nothing about the SPA fallback page of the static adapter; probed with the
versions the frontend pins (`@sveltejs/kit` 3.4.1, `@sveltejs/adapter-static` 4.0.1, `svelte` 5.59.2, `vite` 8.4.0): a
scratch SvelteKit app in a throwaway folder with the frontend's `node_modules` linked, `adapter({fallback: 'index.html'})`,
`ssr = false`, `prerender = false`, SvelteKit 3 options passed to the `sveltekit()` plugin, `csp: {mode, directives:
{'default-src': ['self'], 'script-src': ['self'], 'style-src': ['self'], 'img-src': ['self','data:','blob:'],
'object-src': ['none'], 'base-uri': ['self']}}`, built with `node node_modules/vite/bin/vite.js build`, then served from a
tiny static server with an SPA fallback and loaded in Chromium 159 while listening for `securitypolicyviolation`.

| Question | Result |
|---|---|
| does the fallback page get hashes? | yes, in modes `hash` and `auto` alike: `build/index.html` carries `<meta http-equiv="content-security-policy" content="...script-src 'self' 'sha256-...'...">` with the hash of SvelteKit's own inline bootstrap `<script>` (it contains the build `version`, so the hash changes every build) |
| does it hash an inline script written in `app.html`? | **no**, only the one SvelteKit generates |
| a manual inline script **before** `%sveltekit.head%` (as `frontend/src/app.html` has today) | runs (value was set), because a `<meta>` policy applies only to content that follows it |
| the same inline script **after** `%sveltekit.head%` | blocked: "Executing inline script violates ... script-src 'self' 'sha256-...'" |
| an external `<script src="/config.js">` after the head | runs (`'self'`) |
| inline `style="..."` attributes (`<div style="display: contents">` in `app.html`, `style="color: red"` in a component) | the wrapper's attribute is blocked under `style-src 'self'` (computed `display: block`), reported as `style-src-attr`; the component's `style="color: red"` attribute still applied |
| the page itself (button counter, `$state`) | boots and works under the policy |

Consequences for L-TLS: (1) the two inline assignments in `frontend/src/app.html` (`__CROPWRIGHT_INGEST_MAX_REQUEST_MB__`
and `__CROPWRIGHT_DATASET_UPLOAD_MAX_MB__`, whose text `docker-entrypoint.sh` rewrites at container start) cannot be
hashed at build time and would be blocked by any strict policy that is also delivered as a header; move them to a small
`/config.js` the entrypoint writes at start, loaded as an external script (the probe's variant B), or generate the hash of
the rewritten script in the entrypoint; (2) put `%sveltekit.head%` before any manual script so the meta policy covers it, or
better deliver the policy as an nginx header (the meta form cannot carry `frame-ancestors`, which ASVS 3.4.6 asks for);
the bootstrap hash then has to reach nginx: the entrypoint can compute it from the built `index.html` and write the header
include, or L-TLS keeps `kit.csp` for the hash and adds the header-only directives (`frame-ancestors`, `report-uri`) in
nginx; (3) `style-src` needs `'unsafe-inline'` (written exception, review finding F14): the app sets many inline style
attributes. Pending wave run: the same check on the real frontend build served by Cropwright's nginx (the headed audit).

## 11. Dex, the OIDC test provider of EK13

Pages read: [Dex documentation](https://dexidp.io/docs/) and its [OAuth2 settings page](https://dexidp.io/docs/configuration/oauth2/)
(`responseTypes`, `skipApprovalScreen`, `alwaysShowLoginScreen`, `passwordConnector`; silent on PKCE and logout), and the
release's own files at tag `v2.46.1` (`config.yaml.dist`, `server/discovery/discovery.go`, `server/logout/logout.go`,
read from `raw.githubusercontent.com`).

| Question | Answer |
|---|---|
| current release | `v2.46.1`, 2026-10-21, Apache-2.0; image `dexidp/dex:v2.46.1` (multi-arch manifest digest `sha256:65b72ca0f4b0bf6d4ada84ec21da8851782563404ac7b8f926923d27ceced9ab` on Docker Hub, read 2026-12-01) |
| a static client | `staticClients: [{id, secret (or secretEnv), redirectURIs: [...], name}]`; `public: true` for a client without a secret; `postLogoutRedirectURIs` (`storage/storage.go`) is the list `logout.go` checks |
| the password connector | `enablePasswordDB: true` and `staticPasswords: [{email, hash (bcrypt), username, userID, name?, emailVerified? (default true), preferredUsername?, groups?}]` |
| PKCE | `oauth2.pkce.enforce` (default false) and `codeChallengeMethodsSupported` (default `["S256","plain"]`: set `["S256"]`); the discovery document lists `code_challenge_methods_supported` from it |
| discovery document | `issuer`, `authorization_endpoint`, `token_endpoint`, `jwks_uri`, `userinfo_endpoint`, `introspection_endpoint`, `device_authorization_endpoint`, `grant_types_supported`, `response_types_supported`, `subject_types_supported`, `id_token_signing_alg_values_supported` (RS256 by default), `code_challenge_methods_supported`, `scopes_supported`, `token_endpoint_auth_methods_supported`, `claims_supported` |
| `end_session_endpoint` | **present only when sessions are enabled**: `if h.SessionsEnabled { d.EndSession = ".../logout" ... }` and `SessionsEnabled` is `c.SessionConfig != nil`, which `cmd/dex/config.go` rejects unless Dex's sessions feature flag (named in `cmd/dex/config.go`) is switched on; the config then has a `sessions:` block. Without it the document has no `end_session_endpoint` and L-OIDC's logout falls back to local sign-out |
| logout request | the route `/logout` (GET or POST) with the query `id_token_hint`, `post_logout_redirect_uri` and `state`; the session cookie decides whose session ends; `post_logout_redirect_uri` is refused without `id_token_hint` and unless registered; Authlib's `create_logout_url` builds this URL |
| expiry settings | an `expiry:` block (`config.yaml.dist` lines 88 to 91: `idTokens` and others); the kit sets short ones so a test reaches expiry |

For EK13's `docker/test/compose.oidc.yml`: pin by digest, `issuer` equal to the URL the API sees (a provider whose
discovery `issuer` differs from the configured issuer is exactly the case ASVS 10.5.3 refuses), one static client with
`S256` only, one static user per role, and the `sessions` block plus that feature flag if the logout row is run.

## 12. The common-password list

Page read: [SecLists](https://github.com/danielmiessler/SecLists) (MIT, repository licence read through the GitHub API;
release `2026.2` of 2026-10-27; the file `Passwords/Common-Credentials/10k-most-common.txt` last changed 2026-09-08).
Files fetched at tag `2026.2` into their own folder and counted with a script (lines non-empty; "long" = at least 15
characters; compared after NFKC and `casefold`):

| File | Lines | At least 8 | At least 15 |
|---|---|---|---|
| `10k-most-common.txt` (the card's list) | 10,001 | 2,087 | **1** |
| `100k-most-used-passwords-NCSC.txt` | 99,839 | 47,324 | 331 |
| `Pwdb_top-100000.txt` | 100,000 | 49,056 | 205 |
| `xato-net-10-million-passwords-100000.txt` | 99,999 | 39,329 | 72 |
| `Pwdb_top-1000000.txt` | 1,000,000 | 577,789 | 5,406 |
| union of the four lists above, 15 to 256 characters, NFKC, `casefold`, de-duplicated | | | **5,546 lines, 98,372 bytes** |

The password policy refuses anything under 15 characters (NIST SP 800-63B-4 section 3.1.1.2, INTERFACE section 6), so the
10,000-entry list can only reject one candidate; ASVS 6.2.4 ("at least the top 3000 passwords which match the application's
password policy") is met by the length rule itself (no entry of the top 3000 is 15 characters long). Recommendation for
L-AU: bundle `src/domain/common_passwords.txt` as the 15-to-256-character part of the four lists (5,546 lines, 98 kB: far
less than the 100,000 lines the review assumed, because the rest could never pass the length check), compare after NFKC and
`casefold`, and record its source files, tag `2026.2` and the filter in `ATTRIBUTION.md` (MIT notice). Command that builds it
from clean downloads, run in an empty working folder:

```python
import unicodedata
out = set()
for name in ("Pwdb_top-1000000.txt", "100k-most-used-passwords-NCSC.txt", "xato-net-10-million-passwords-100000.txt", "10k-most-common.txt"):
    for line in open(name, encoding="utf-8", errors="replace"):
        w = unicodedata.normalize("NFKC", line.rstrip("\n")).casefold()
        if 15 <= len(w) <= 256: out.add(w)
open("common_passwords.txt", "w").write("\n".join(sorted(out)) + "\n")   # 5,546 lines
```

ASVS 6.2.12 asks for "a set of breached passwords"; 5,546 entries is a small local corpus, not a breached-password service:
the table of `accounts_asvs_l2.md` records it as a partial row with that size.

## 13. nginx: `auth_request` and `error_page 497`

Pages read: [ngx_http_auth_request_module](https://nginx.org/en/docs/http/ngx_http_auth_request_module.html) ("1.5.4+";
2xx allows, 401 and 403 deny, anything else is an error; for 401 the client also gets the subrequest's
`WWW-Authenticate`; "This module is not built by default, it should be enabled with the
`--with-http_auth_request_module` configuration parameter"; `auth_request` and `auth_request_set` in http, server and
location) and [ngx_http_ssl_module](https://nginx.org/en/docs/http/ngx_http_ssl_module.html) (error `497`: "a regular
request has been sent to the HTTPS port"; the redirect from `error_page` "happens after the request is fully parsed and
the variables, such as `$request_uri`, `$uri`, `$args`, are available"; the page has no 497 example).

The pinned image is `nginxinc/nginx-unprivileged:1.31.7-alpine3.24@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e`
(`frontend/Dockerfile:24`). It is not on this host, and a lane may not start containers, so `nginx -V` was **not run**. Evidence
instead: the Alpine packages of the nginx.org images are built from `alpine/Makefile` of `github.com/nginx/pkg-oss`, whose
`BASE_CONFIGURE_ARGS` (line 80, master) lists `--with-http_auth_request_module`, as the base package of every mainline
image. Combined with the page above, the module is expected in the pinned image. `error_page 497 =301
https://$host:$server_port$request_uri;` is the documented mechanism (a `listen ... ssl` port answers a plain request with
497; a port is either TLS or not).

Pending wave run (EK13's `gateway` row or the L-TLS audit, one `docker run` each, no stack):
`docker run --rm --entrypoint nginx <the pinned image> -V 2>&1 | tr ' ' '\n' | rg -c with-http_auth_request_module` must print
`1`; and a minimal server with `listen 8443 ssl; error_page 497 =301 https://$host:$server_port$request_uri;` answers
`curl -si http://127.0.0.1:8443/x` with `301` and `Location: https://127.0.0.1:8443/x`. If the first prints 0, stop: B4's
gateway guard needs another mechanism before L-TLS starts.

## 14. ZAP

Pages read: [baseline scan](https://www.zaproxy.org/docs/docker/baseline-scan/) and
[API scan](https://www.zaproxy.org/docs/docker/api-scan/), plus the scripts `docker/zap-baseline.py`, `docker/zap-api-scan.py`
and `docker/zap_common.py` of the `zaproxy/zaproxy` repository (main branch, read 2026-12-01; the pages are older than the
scripts in one place, noted below). Nothing was executed: ZAP runs in a container and lanes start none.

| Question | Answer |
|---|---|
| image | `ghcr.io/zaproxy/zaproxy:stable`; `stable` moves, so pin the digest: the OCI index was `sha256:d0fa70b1d435b883ed66ab97f8b50a5406dc75e9fbaeef80a8884293c8f9437c` on 2026-12-01 (read from the registry API; numbered tags `2.14.0` and `2.15.0` also exist) |
| baseline for the SPA | `zap-baseline.py -t URL -j -J report.json -c rules.conf -I` (`-J` JSON report, `-c` rule actions, `-I` exit 0 on a warning, `-j` also spiders with a modern spider). The baseline script's help text: "`-j` use the modern spider in addition to the traditional one (default: Ajax spider)" and "`--ajax-spider` use the Ajax spider instead of the Client spider when -j is specified", "`--client-spider` ... (default)": in the current script `-j` runs the **Client spider** (the documentation page still says AJAX). Both execute JavaScript, which an SPA with `ssr = false` needs; EK13 states which one it used |
| config file | one rule per line: `<rule id><TAB><IGNORE or WARN or FAIL>`; `*<TAB>OUTOFSCOPE<TAB><regex>` excludes a URL for every rule; without a file every alert is a `WARN`, so the exit code (0 pass, 1 FAIL, 2 WARN, 3 other) means nothing and the JSON report must be counted by risk code |
| API scan | `zap-api-scan.py -t openapi.json -f openapi -S -J api.json -I`: `-t` the definition (file or URL), `-f openapi`, `-S` "safe mode: skips the active scan and performs a baseline scan", `-O` overrides the hostname of a remote definition. The baseline script does not read an OpenAPI file |
| send the session cookie | the pages cover authentication only through a context file (`-n` and `-U user`; with the Automation Framework these are listed as unsupported options of the baseline script, which then falls back). The replacer add-on can add a request header on every request: AF job `type: replacer` with `rules: [{description, matchType: req_header, matchString: Cookie, replacementString: "__Host-op_session=<token>", ...}]` ([replacer automation page](https://www.zaproxy.org/docs/desktop/addons/replacer/automation/)). Run `zap-baseline.py ... --plan-only` once to write the generated `zap.yaml` to the mapped folder, add the replacer job to it and run the plan with `zap.sh -cmd -autorun`. The exact `-z "-config replacer.full_list(0)..."` key names are not on any page read, so they were not relied on |
| keep the spider away from Sign out | `zap_common.py` `get_af_env`: every `*` `OUTOFSCOPE` regex of the `-c` file becomes the context's `excludePaths` in the generated plan; a line `*<TAB>OUTOFSCOPE<TAB>.*/curation/auth/logout.*` (and the same for the logout page of the app) keeps both spiders and the scanner off it. The API scan runs `-S`, which sends no mutating request |
| who the scan is | a disposable third person made for the run (never person A or B of the isolation rows) |

Pending wave run: the EK13 `zap` row itself; its shakedown confirms the replacer job key names against the ZAP 2.x release
of the pinned digest, because the two ZAP pages read do not give them.

## 15. py_webauthn 3.0.1: what 3.0.0 changed and what the lane must do

Pages read: py_webauthn [CHANGELOG](https://github.com/duo-labs/py_webauthn/blob/master/CHANGELOG.md) (3.0.0: ML-DSA-44,
-65, -87 supported; "`generate_registration_options()` encourages authenticators to create EdDSA keypairs when available",
ES256 and RS256 still accepted; duplicate-key CBOR refused; 3.0.1: `verify_registration_response()` refuses a non-string
`fmt`), and the probe of section 2.

- **EdDSA first.** `pubKeyCredParams` is `[-8, -7, -257]`; `verify_registration_response` accepts those three by default
  (`supported_pub_key_algs`) and refuses others ("Unsupported credential public key alg"). Store `public_key` as the bytes the
  library returns and pass them back unchanged to `verify_authentication_response`.
- **A synced passkey may report 0.** Accepted when stored is 0; once a non-zero count is stored, 0 or a lower number is
  refused (section 2's table). Store `sign_count` from `new_sign_count` after each success; a person whose provider resets the
  counter has to remove and re-add the passkey; the activity row says "passkey refused" (a code, no detail).
- **`expected_origin` takes a list.** Pass the list of allowed origins of INTERFACE section 13 when there is more than one
  (the public-URL origin plus the loopback ports); `expected_rp_id` is **one** string.
- **The relying-party id comes from a validated `Origin`.** Read `Origin`, require it to be in the allowed list, take
  `urlparse(origin).hostname`, refuse an IP literal (section 8) with `passkey_unavailable`, and use that host for
  `generate_*_options(rp_id=...)` and for `expected_rp_id` at verify time; never `Host`, never a free setting. Store the host
  with the credential row's flow so verification uses the same value.
- **Existing credentials excluded.** Registration must pass `exclude_credentials=[PublicKeyCredentialDescriptor(id=...)]` for
  every passkey of the person (section 8: without it the same authenticator registered a second credential).
- **User handle** is `uuid.bytes` of the person's public id (16 bytes, no email), as the probe used; `startRegistration` accepts it.

## 16. uvicorn `--forwarded-allow-ips` and `ProxyHeadersMiddleware`

Page read: [uvicorn settings](https://www.uvicorn.org/settings/) could not be fetched from this host (name resolution
failed); instead the installed uvicorn 0.55.0 source was read (`config.py` lines 224 to 227, 360 to 364 and 542 to 543,
`middleware/proxy_headers.py`) and probed. The defaults: `proxy_headers=True`; `forwarded_allow_ips` from the argument, else
what the process's `FORWARDED_ALLOW_IPS` holds, else `127.0.0.1,::1`; the middleware wraps the app when proxy headers are on.

`docker-compose.yml:523` starts `api-py` with `--forwarded-allow-ips=*`. Probe (`ProxyHeadersMiddleware(app,
trusted_hosts=...)` called with a fake ASGI scope; `client` is `request.client`):

| Peer, trusted setting, headers | `scope["client"]` becomes |
|---|---|
| peer `172.18.0.5` (trusted), `X-Forwarded-For: 198.51.100.7`, proto `https` | `198.51.100.7`, scheme `https` (the case the card builds: the front keeps a one-address header) |
| trusted peer, `X-Forwarded-For: 6.6.6.6, 198.51.100.7` | `198.51.100.7`: the **right-most untrusted** entry |
| trusted peer, chain `203.0.113.9, 198.51.100.7, 172.18.0.5` with the last trusted | `198.51.100.7` |
| two `X-Forwarded-For` header lines | joined with `, ` then the same rule |
| bracketed IPv6 with a port | host `2001:db8::1`, port 4711 |
| empty `X-Forwarded-For` value | unchanged (the peer) |
| untrusted peer `172.18.0.99` sending a forged header | unchanged (the peer): the forged header is ignored |
| trusted setting `*`, peer `172.18.0.99` (any container), forged `X-Forwarded-For: 6.6.6.6` | **`6.6.6.6`** (with `*` uvicorn takes the first, left-most entry and believes every peer) |
| trusted as `172.18.0.0/16`; peer inside | the forwarded address |
| trusted as the service name `cropwright` | **not resolved**: the peer stays `172.18.0.5` (names are compared as literals) |
| `X-Forwarded-Proto: javascript` from a trusted peer | ignored (only `http`, `https`, `ws`, `wss` are applied) |

Which entry becomes `request.client` when the front keeps a one-address header from a trusted proxy: that one address, in
every setting except `*` with a forged chain. Findings for the cards: (1) `--forwarded-allow-ips=*` must go: with it the
Python rate limits, the audit `ip`, `client_address(request)` and the `https_required` rule (which reads `X-Forwarded-Proto`)
are all spoofable by any container on the compose network that can reach `api-py:4613` (the jobs worker, the detection
worker and the trainer all can, INTERFACE fact 7); (2) uvicorn trusts IP literals and CIDR ranges only, so the setting cannot
be the `cropwright` service name that INTERFACE section 13 lets the **front** use (the front resolves names itself): L-FR and
L-AU pick one of a CIDR for the compose network, a resolved list written at start, or an own check of the peer before reading
the header (what `client_address` is for), and record which; (3) the front's own peer is the nginx container, so the same
rule applies one hop earlier in `native/op_api/src/forward/headers.rs` (L-FR).

## Pending wave run

Nothing below was run in this lane (no containers, database or live stack). Each item is a command or row for the
coordinator's wave:

1. limits against the real Valkey 9.2.1 of the compose file (section 5): `hit`, `get_window_stats` and the closed-port case with
   `implementation="redispy"` and the password in the URL; the code path is the one in section 5.
2. `docker run --rm --entrypoint nginx <pinned image> -V` and the `error_page 497` redirect (section 13).
3. The ZAP replacer job key names and the choice of Client or AJAX spider (section 14), in EK13's `zap` row.
4. The cookie probe of section 7 in Safari on the Mac (`ssh macstudio`), to turn the WebKit indication into a measurement.
5. The CSP check of section 10 against the real frontend build served by Cropwright's nginx.
