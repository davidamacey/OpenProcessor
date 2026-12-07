/**
 * Sign-in and account routes (`{prefix}/auth/*` and `{prefix}/account*`): the sign-in page, the
 * setup page of a link, and a person's own account (profile, password, passkeys, sessions, API
 * keys, the locked-folder PIN, activity). Every sentence, label and option on these screens is
 * served by the wire models of `contracts/ts/libraryWire.ts` (generated from
 * `src/schemas/curation/accounts.py`); the screens render them.
 */
import type {
  AccountPatch,
  AccountView,
  ApiKeyCreate,
  ApiKeyCreated,
  ApiKeyPage,
  ApiKeyView,
  AuditEventView,
  AuditPage,
  AuthMethodOffer,
  AuthStatus,
  LabelledChoice,
  LoginRequest,
  LogoutAnswer,
  PasskeyOptions,
  PasskeyPage,
  PasskeyPatch,
  PasskeyVerifyRequest,
  PasskeyView,
  PasswordChange,
  PinSet,
  ReauthRequest,
  ScopeOption,
  SessionInfo,
  SessionPage,
  SessionView,
  SetupInfo,
  SetupPasskeyVerifyRequest,
  SetupPasswordRequest,
  UsageView,
  UserSelf,
} from '$contracts/ts/libraryWire';
import { apiFetch, API_PREFIX, qs } from '$lib/api';

export type {
  AccountPatch,
  AccountView,
  ApiKeyCreate,
  ApiKeyCreated,
  ApiKeyPage,
  ApiKeyView,
  AuditEventView,
  AuditPage,
  AuthMethodOffer,
  AuthStatus,
  LabelledChoice,
  LoginRequest,
  LogoutAnswer,
  PasskeyOptions,
  PasskeyPage,
  PasskeyPatch,
  PasskeyVerifyRequest,
  PasskeyView,
  PasswordChange,
  PinSet,
  ReauthRequest,
  ScopeOption,
  SessionInfo,
  SessionPage,
  SessionView,
  SetupInfo,
  SetupPasskeyVerifyRequest,
  SetupPasswordRequest,
  UsageView,
  UserSelf,
};

/** A patch names only what changes (the generated type lists every field). */
export type AccountChange = Partial<AccountPatch>;

// -- the routes -----------------------------------------------------------

const AUTH = `${API_PREFIX}/auth`;
const ACCOUNT = `${API_PREFIX}/account`;
const id = encodeURIComponent;

function post<T>(path: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method: 'POST',
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
}

/** `GET /auth/status` (public): whether setup is needed and which ways in are offered. */
export function getAuthStatus(signal?: AbortSignal): Promise<AuthStatus> {
  return apiFetch<AuthStatus>(`${AUTH}/status`, {}, signal);
}

/** `POST /auth/login` (public): 401 `login_failed`, 429 `too_many_attempts`. */
export function login(body: LoginRequest): Promise<SessionInfo> {
  return post<SessionInfo>(`${AUTH}/login`, body);
}

/** `POST /auth/logout` */
export function logout(): Promise<LogoutAnswer> {
  return post<LogoutAnswer>(`${AUTH}/logout`);
}

/** `GET /auth/session`: the person and the session; 401 when nobody is signed in. */
export function getSession(signal?: AbortSignal): Promise<SessionInfo> {
  return apiFetch<SessionInfo>(`${AUTH}/session`, {}, signal);
}

/** `POST /auth/reauth`: the password step-up. */
export function reauthWithPassword(body: ReauthRequest): Promise<void> {
  return post<void>(`${AUTH}/reauth`, body);
}

/** `POST /auth/reauth/passkey/options` and `.../verify`: the passkey step-up. */
export function reauthPasskeyOptions(): Promise<PasskeyOptions> {
  return post<PasskeyOptions>(`${AUTH}/reauth/passkey/options`);
}
export function reauthPasskeyVerify(body: PasskeyVerifyRequest): Promise<void> {
  return post<void>(`${AUTH}/reauth/passkey/verify`, body);
}

/** `GET /auth/setup/{token}` (public): who the link is for and the ways to set up. */
export function getSetupInfo(token: string, signal?: AbortSignal): Promise<SetupInfo> {
  return apiFetch<SetupInfo>(`${AUTH}/setup/${id(token)}`, {}, signal);
}

/** `POST /auth/setup/{token}/password` (public) */
export function setupWithPassword(
  token: string,
  body: SetupPasswordRequest,
): Promise<SessionInfo> {
  return post<SessionInfo>(`${AUTH}/setup/${id(token)}/password`, body);
}

/** `POST /auth/setup/{token}/passkey/options` and `.../verify` (public) */
export function setupPasskeyOptions(token: string): Promise<PasskeyOptions> {
  return post<PasskeyOptions>(`${AUTH}/setup/${id(token)}/passkey/options`);
}
export function setupPasskeyVerify(
  token: string,
  body: SetupPasskeyVerifyRequest,
): Promise<SessionInfo> {
  return post<SessionInfo>(`${AUTH}/setup/${id(token)}/passkey/verify`, body);
}

/** `POST /auth/passkey/sign_in/options` and `.../verify` (public) */
export function passkeySignInOptions(): Promise<PasskeyOptions> {
  return post<PasskeyOptions>(`${AUTH}/passkey/sign_in/options`);
}
export function passkeySignInVerify(body: PasskeyVerifyRequest): Promise<SessionInfo> {
  return post<SessionInfo>(`${AUTH}/passkey/sign_in/verify`, body);
}

/** The provider's sign-in is a page navigation (a 303 to the provider), so it is an address. */
export function oidcStartHref(returnTo: string | null): string {
  return `${AUTH}/oidc/start${qs({ return_to: returnTo })}`;
}

/** The provider's step-up is a page navigation (a 303 to the provider), so it is an address,
 *  not a call. */
export function oidcReauthHref(): string {
  return `${AUTH}/oidc/reauth`;
}

/** `GET /account`, `PATCH /account` (a new email is step-up) */
export function getAccount(signal?: AbortSignal): Promise<AccountView> {
  return apiFetch<AccountView>(ACCOUNT, {}, signal);
}
export function patchAccount(body: AccountChange): Promise<AccountView> {
  return apiFetch<AccountView>(ACCOUNT, { method: 'PATCH', body: JSON.stringify(body) });
}

/** `POST /account/password` (step-up): every other session ends. */
export function changePassword(body: PasswordChange): Promise<void> {
  return post<void>(`${ACCOUNT}/password`, body);
}

/** `GET /account/passkeys`; `POST /account/passkeys/options` and `POST /account/passkeys`
 *  (step-up); `PATCH` and `DELETE /account/passkeys/{passkey_id}` (delete is step-up). */
export function listPasskeys(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<PasskeyPage> {
  return apiFetch<PasskeyPage>(
    `${ACCOUNT}/passkeys${qs({ cursor, limit: 200 })}`,
    {},
    signal,
  );
}
export function passkeyRegisterOptions(): Promise<PasskeyOptions> {
  return post<PasskeyOptions>(`${ACCOUNT}/passkeys/options`);
}
export function registerPasskey(body: PasskeyVerifyRequest): Promise<PasskeyView> {
  return post<PasskeyView>(`${ACCOUNT}/passkeys`, body);
}
export function patchPasskey(
  passkeyId: string,
  body: PasskeyPatch,
): Promise<PasskeyView> {
  return apiFetch<PasskeyView>(`${ACCOUNT}/passkeys/${id(passkeyId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });
}
export function deletePasskey(passkeyId: string): Promise<void> {
  return apiFetch<void>(`${ACCOUNT}/passkeys/${id(passkeyId)}`, { method: 'DELETE' });
}

/** `GET /account/sessions`; `DELETE /account/sessions/{session_id}` and
 *  `POST /account/sessions/revoke_others` (both step-up). */
export function listSessions(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SessionPage> {
  return apiFetch<SessionPage>(
    `${ACCOUNT}/sessions${qs({ cursor, limit: 200 })}`,
    {},
    signal,
  );
}
export function revokeSession(sessionId: string): Promise<void> {
  return apiFetch<void>(`${ACCOUNT}/sessions/${id(sessionId)}`, { method: 'DELETE' });
}
export function revokeOtherSessions(): Promise<void> {
  return post<void>(`${ACCOUNT}/sessions/revoke_others`);
}

/** `GET /account/api_keys`; `POST /account/api_keys` (step-up);
 *  `DELETE /account/api_keys/{key_id}` */
export function listApiKeys(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<ApiKeyPage> {
  return apiFetch<ApiKeyPage>(
    `${ACCOUNT}/api_keys${qs({ cursor, limit: 200 })}`,
    {},
    signal,
  );
}
export function createApiKey(body: ApiKeyCreate): Promise<ApiKeyCreated> {
  return post<ApiKeyCreated>(`${ACCOUNT}/api_keys`, body);
}
export function revokeApiKey(keyId: string): Promise<void> {
  return apiFetch<void>(`${ACCOUNT}/api_keys/${id(keyId)}`, { method: 'DELETE' });
}

/** `PUT /account/pin` (step-up) */
export function setPin(body: PinSet): Promise<void> {
  return apiFetch<void>(`${ACCOUNT}/pin`, { method: 'PUT', body: JSON.stringify(body) });
}

/** `GET /account/activity`: the person's own audit rows, newest first. */
export function listActivity(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<AuditPage> {
  return apiFetch<AuditPage>(
    `${ACCOUNT}/activity${qs({ cursor, limit: 50 })}`,
    {},
    signal,
  );
}

/** `GET /account/usage`: what the person has used of their space, in the server's words. */
export function getUsage(signal?: AbortSignal): Promise<UsageView> {
  return apiFetch<UsageView>(`${ACCOUNT}/usage`, {}, signal);
}
