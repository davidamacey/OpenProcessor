# Connect a phone by approving it on the signed-in computer

Status: **built and merged; kept as the design the code cites** (checked 14 Dec 2026, `int/v080` at `b426208575`): no open step; delete it when the docstrings of `src/services/accounts/device_pairing.py`, `src/routers/curation/account_devices.py`, `src/db/migrations/versions/0064_phone_pairing.py`, `tests/db/_phone_pairing_plan.py` and `frontend/src/lib/components/library/phones/phonePairing.svelte.ts` stop naming it (user-facing text is in `docs/PHONE.md`). 6 Dec 2026. Server built (revision `0064_phone_pairing`, service, routes, contracts), the Rust phone core and FFI,
the web dialog and both apps built. Built differently from the first draft: pairing rows live in
`phone_connect_codes` (see "Schema") and the computer's routes are `/curation/account/devices/pairings...`.

## Why

The owner pairs an iPhone from the Phones page on a Mac where he is already signed in. Today the QR code
holds only the server address, the library slug and the certificate pin (`PhoneConnect`, `GET {L}/phone/connect`).
The app then opens the system browser (RFC 8252, `ASWebAuthenticationSession` / Custom Tabs) at
`/connect/phone`, and the phone has to sign in again. With a long password that means typing it on the phone.
That path is correct, and it stays as the fallback (the phone may be paired with no computer at hand). But
when a signed-in screen is already showing the QR code, the industry pattern is to approve on that screen:

- OAuth 2.0 Device Authorization Grant, [RFC 8628](https://www.rfc-editor.org/rfc/rfc8628): a code that
  expires and is used once (section 3.2), polling with `authorization_pending` / `slow_down` /
  `access_denied` / `expired_token` (section 3.5), and the brute-force and remote-phishing notes
  (sections 5.1, 5.2, 5.4).
- "Approve on a signed-in device", as Signal, WhatsApp and Google "scan to sign in" do. Here the QR code is
  made by the approver's own session. The device does not make it, so the RFC 8628 section 5.4 remote
  phishing case, where an attacker gets a victim to enter the attacker's code, cannot happen.

## Security model check (chapter 13 and chapter 16 L-DC)

| Rule | Where | Kept how |
|---|---|---|
| A device key is made only for a person proven by a cookie session with step-up (10-minute window) | `chapters/13_accounts.md` D2/D10, L-DC goal | Making the pairing code and approving it are both `session`-class routes that need step-up (`reauth_at`) and the CSRF rule. The key is made only after approval |
| A key made through chapter 13's key service only, scopes `DEVICE_KEY_SCOPES`, named for the phone, revocable on the Phones page and the key list | `src/services/accounts/device_connect.py` | The same `api_keys.create_key(...)` call and `within=` audit hook as `redeem_code`. Refactor the shared tail into one function; do not copy it |
| One-time code, 256 bits, at most 5 minutes, found by its SHA-256, never logged or audited | `device_connect.py` (`CODE_BYTES`, `CODE_TTL`, `code_digest`) | Same constants and helpers |
| PKCE S256 binds the redeemer to the claimer | RFC 7636, `challenge_matches` | The phone sends its `challenge` when it claims and its verifier when it polls. Someone who photographs the QR code and claims first is shown on the computer under their device name, and is never approved. Someone who claims second is refused |
| Rate limits on Valkey, fail closed (503 when unreachable) | D10, `src/domain/access.py` limits | New limits per address: preview, claim and poll, plus a per-code poll interval (`slow_down`). Values sit next to `device_token_address` |
| Audit | `src/domain/access.py` actions | New `device_pairing_approved` and `device_pairing_denied`. `device_connected` is written when the key is made, as today |

Verdict: no chapter 13 rule is weakened. Step-up, the key service, the scopes, the one-time code and PKCE all
stay. What changes is that the person who proves themselves is the one at the computer, and they approve a
named device.

## Flow

1. **Computer, signed in** (Phones page, "Connect a phone" dialog): `POST /curation/account/devices/pairings` with `{project}` (class `session`,
   step-up, CSRF). Makes a row: SHA-256 of a 32-byte code, `user_key`, `project_key`, `expires_at = now + 5 min`,
   state `open`. Answers `{pairing_id, code, expires_at}`. The QR code is the existing `PhoneConnect` payload
   plus `pairing` (the code). The dialog keeps the text copy and the fallback line.
2. **Phone, scanned**: `POST /curation/auth/device/pairing/preview {code}` (public, limited per address).
   Answers the account's display name and the library title only, or the one 401 `device_code_invalid`.
   The phone shows "Join <library> as <name>?" with Join and Cancel.
3. **Phone, Join**: `POST /curation/auth/device/pairing/claim {code, device_name, platform, challenge}`
   (public, limited). This works once (`open` becomes `claimed`). A second claim gets the one 401.
4. **Computer, waiting**: the dialog polls `GET /curation/account/devices/pairings/{pairing_id}` (session), for at most 5
   minutes. It waits the served `poll_after_s` between polls, the way `$lib/promoteJobController` does, and
   follows that pattern rather than starting a second one. When the state is `waiting`, it shows "<device_name> (<platform>) is waiting" with
   Approve and Deny. `POST /curation/account/devices/pairings/{pairing_id}/approve` or `/deny` (session, step-up; the
   ReauthDialog opens when the step-up window has passed). Each writes its audit row.
5. **Phone, polling**: `POST /curation/auth/device/pairing/token {code, code_verifier}` every `interval` seconds
   (served, 5 s; RFC 8628 section 3.5). The answer is one of:
   - 200 `ApiKeyCreated` once approved (spends the row in the same transaction, the way `_spend` does);
   - 400 `authorization_pending`, or `slow_down` when it polls too fast;
   - 400 `access_denied` when denied, or `expired_token` after 5 minutes;
   - 401 `device_code_invalid` for anything else.

   The answers carry `Cache-Control: no-store`. The phone then does exactly what it does after
   `/auth/device/token` today (store the key in the Keychain / Keystore, then pick the library).
6. **Revoke**: the key is a normal device key, so the Phones page "Forget" and the key list already revoke it.
   Nothing new is needed.

The system-browser path (`POST /account/devices/connect` and `POST /auth/device/token`) stays as it is. The
app falls back to it when the QR code has no `pairing` field, when the address was typed by hand, or when
the person picks "Sign in instead" on the confirm screen.

## Schema (as built)

A pairing is a connect code, so it is a row of `phone_connect_codes` (same SHA-256 key, owner, library, expiry, single
use, prune and policy), not a table of its own. `0064_phone_pairing` adds `pairing_id` (unique, the computer's public
id), `claimed_at`, `approved_at`, `denied_at` and `polled_at`, makes `device_name`, `platform`, `challenge` and `state`
nullable, and adds `ck_phone_connect_codes_kind` (a browser-path row is whole as before; a pairing's device columns
arrive with its claim) and `ck_phone_connect_codes_verdict` (one verdict, only after a claim). The browser path's
`LOCK_SQL` names `pairing_id IS NULL`, so a claimed pairing can never be redeemed without approval. `audit_events.kind`
gains `device_pairing_approved` and `device_pairing_denied`. Plan tests: `tests/db/test_device_connect_plans.py`.

## Files

- Server (built): `src/services/accounts/device_pairing.py` (shares `make_device_key` with
  `device_connect.py`), `src/db/repos/phone_pairing.py`, `src/routers/curation/account_devices.py` (the four
  computer routes, thin), `src/routers/curation/auth_device.py` (the three public routes, thin),
  `src/routers/_access.py` (one row each), `src/schemas/curation/phone.py` (`PhonePairingRequest`,
  `PhonePairing`, `PhonePairingStarted`, `DevicePairingCode`, `DevicePairingPreview`, `DevicePairingClaim`; the
  token poll reuses `DeviceTokenRequest`; the QR JSON gains `pairing` in the web dialog), `src/domain/access.py`
  (public routes, audit kinds; the limits reuse `flow_create_address`, `device_token_address`, `device_code_wrong`), `src/domain/phone_words.py` (sentences), the migration, then `make contracts`.
- Tests: `tests/phone/test_device_pairing_offline.py` (state machine, the PKCE bind, the RFC 8628 error
  choice), `tests/phone/test_device_pairing.py` (`-m db`: a used code, an expired code, a denied pairing, a
  second claim, a wrong verifier, approval needing step-up, another person's pairing being invisible,
  `slow_down`, no secret in logs or audit rows, the key being revocable).
- Rust phone core (shared by both apps through the FFI): `engine/crates/op_phone_core/src/wire.rs` (the payloads),
  `src/client/devices.rs` and `src/client/mod.rs` (preview, claim and token routes), and a stub test in
  `engine/crates/op_phone_core/tests/net/client.rs`; then the FFI records in `engine/crates/op_phone_ffi/src/records.rs`.
- iOS: `phone/ios/Cropwright/Support/ServerAddress.swift` (`ConnectPayload.pairing`),
  `phone/ios/Cropwright/Connect/ConnectView.swift` (confirm screen, waiting state, the "Sign in instead"
  fallback), and tests in `phone/ios/CropwrightTests/ConnectTests.swift`. Build and run unit tests only, on the
  Mac (`ssh macstudio`, `tools/mac_build.sh`, simulator). Never the owner's iPhone.
- Android: `support/ConnectRequest.kt`, `ui/connect/ConnectScreen.kt`, and
  `src/test/.../support/ConnectRequestTest.kt`.
- Web: `frontend/src/lib/components/library/phones/ConnectPhoneDialog.svelte` (pairing code in the QR, the
  waiting and approve states), `$lib/api_libraryPhones.ts`, vitest, a stubbed e2e in
  `frontend/e2e/stubbed/library/test_connect_phone_page.py`, the CHANGELOG, and `docs/PHONE.md`.

## Order

Server and contracts (done), then the Rust core and FFI, then iOS,
Android and web in parallel. One commit per concern. Waves run the `-m db` tests, the Rust net tests, and the
iOS and Android unit tests.
