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
| Companion | the requirement-by-requirement table `accounts_asvs_l2.md` (same folder) |

Questions 1 to 6 and 9 (libraries and FastAPI) are in part A.

## What changes a card (read this first)

Each line is a fact found by reading or probing that a lane card does not yet say. The section that proves it is named.

| # | Finding | Section | Who acts |
|---|---|---|---|
| 1 | Authlib 1.9.10's httpx client imports `httpx2` (a different package, 2.13.1, with `httpcore2`), and falls back to the repo's `httpx` only with a deprecation warning. Using `AsyncOAuth2Client` adds `httpx2`, `httpcore2`, `truststore` and `idna` to the runtime set | 4 | L-OIDC (requirements lines), coordinator (accept the packages) |
| 2 | joserfc 1.8.0 `jwt.decode` without `algorithms=` allows HS256, RS256 and ES256 (not EdDSA). With `algorithms` listing `none` an unsigned token is accepted. The allow-list is mandatory, not a nicety | 4 | L-OIDC |
| 3 | Authlib's own `parse_id_token` checks the issuer against the discovery document (not the configured issuer), has no `azp` rule, no refetch cooldown and takes its algorithm list from the provider's metadata. Its Starlette client keeps state in `request.session` (needs `SessionMiddleware` and the not-installed `itsdangerous`). Answer to finding F8: **L-OIDC keeps `auth_flows` with the browser-binding cookie**, uses `AsyncOAuth2Client` for the redirect and the token call, and joserfc for the ID token | 4 | L-OIDC |
| 4 | py_webauthn 3.0.1 refuses a sign count of 0 after a stored non-zero count (not only a regression between two non-zero counts); 0 after 0 is accepted. The registration call does not exclude the person's existing credentials unless the lane passes them (the same authenticator registered twice in the probe) | 2 | L-PK |
| 5 | limits 5.8.0: the async Redis storage uses `coredis` unless `implementation="redispy"` is passed; the `redis` extra caps `redis<8.0.0` while the repo pins 8.2.0. Use `async+redis://` with `implementation="redispy"`, never install the extra | 5 | L-AU |
| 6 | The FastAPI app-level dependency does **not** run for `/openapi.json`, for the mounted `/docs-assets` static files or for an unknown path. `/docs` and `/redoc` are ordinary routes of this app and do run it | 9 | L-AU |
| 7 | The password-hash cost is 93 ms wall and 275 ms CPU per hash (four threads) and 62 MiB of resident memory; `CapacityLimiter(2)` per process means up to workers x 2 x 64 MiB (8 workers 1 GiB, 30 workers 3.75 GiB) | 1 | L-AU |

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

## Pending wave run (part A)

- limits against the real Valkey 9.2.1 of the compose file: `hit`, `get_window_stats` and the closed-port case with
  `implementation="redispy"` and the password in the URL (the queue URL of `src/config/queue.py`). The code path to run is
  the one in section 5.
