/**
 * Sign-in and account routes (`{prefix}/auth/*` and `{prefix}/account*`): the sign-in page, the
 * setup page of a link, and a person's own account (profile, password, passkeys, sessions, API
 * keys, the locked-folder PIN, activity). Every sentence, label and option on these screens is
 * served by the models below; the screens render them.
 *
 * The wire models are those of `src/schemas/curation/accounts.py` (the backend's account models). Until their
 * `contracts/ts/` module is merged they are written out here, field by field, from
 * `chapters/13_lanes/INTERFACE.md` sections 4, 6 and 8; when it lands this block is replaced by
 * one `import type` from it and the compiler lists every field that differs.
 */
import { apiFetch, API_PREFIX, qs } from '$lib/api';

// -- wire models (provisional: see the header) ----------------------------

/** The ways in, as `auth_method` names them (INTERFACE section 4); a screen branches on these
 *  closed ids only, never on a label. */
export type AuthMethodId = 'password' | 'passkey' | 'oidc';

/** One way to sign in, with the served words for its button and, when it is off, the reason. */
export interface AuthMethodOffer {
  method: AuthMethodId;
  label: string;
  offered: boolean;
  /** The served sentence for a method that is not offered (`passkey_unavailable`,
   *  `https_required`, `oidc_not_configured`), else null. */
  reason: string | null;
  /** The served sentence to show when this method's browser step fails or the browser cannot do
   *  it (`passkey_failed`, `passkey_unavailable`). */
  failure_message: string;
}

export interface AuthStatus {
  setup_required: boolean;
  /** The served sentence naming the command that makes the first link (`setup_required`). */
  setup_message: string | null;
  methods: AuthMethodOffer[];
  /** The served sentence for each code `/login?error=<code>` can carry (a provider round trip
   *  that failed), keyed by the code. */
  messages: Record<string, string>;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface UserSelf {
  id: string;
  display_name: string;
  email: string | null;
  role: string;
  role_label: string;
  is_owner: boolean;
}

export interface SessionView {
  id: string;
  auth_method: AuthMethodId | 'setup';
  auth_method_label: string;
  /** The served label of the browser and system, read from the user agent. */
  device_label: string;
  ip: string | null;
  created_at: string;
  last_seen_at: string;
  expires_at: string;
  current: boolean;
}

export interface SessionInfo {
  user: UserSelf;
  session: SessionView;
  reauth_until: string | null;
  elevated_until: string | null;
  /** The ways this person can prove who they are again, for the step-up dialog. */
  reauth_methods: AuthMethodOffer[];
}

export interface SessionPage {
  items: SessionView[];
  next_cursor: string | null;
}

export interface ReauthRequest {
  password: string;
}

export interface SetupInfo {
  display_name: string;
  email: string | null;
  email_editable: boolean;
  methods: AuthMethodOffer[];
  /** One line of help under the password field (its length rule), served. */
  password_hint: string;
}

export interface SetupPasswordRequest {
  display_name: string;
  email: string | null;
  password: string;
}

export interface PasskeyOptions {
  flow_id: string;
  /** The WebAuthn options as JSON, handed to `@simplewebauthn/browser` untouched. */
  options: Record<string, unknown>;
}

export interface PasskeyVerifyRequest {
  flow_id: string;
  credential: Record<string, unknown>;
}

export interface PasskeyView {
  id: string;
  name: string;
  /** The relying-party id the passkey belongs to: a passkey made on one address does not exist
   *  on another. */
  rp_id: string;
  backed_up: boolean;
  created_at: string;
  last_used_at: string | null;
}

export interface PasskeyPage {
  items: PasskeyView[];
  next_cursor: string | null;
  /** The served sentence for a passkey step the browser could not finish. */
  failure_message: string;
}

export interface PasskeyPatch {
  name: string;
}

export interface AccountView {
  display_name: string;
  email: string | null;
  email_editable: boolean;
  role_label: string;
  is_owner: boolean;
  has_password: boolean;
  /** One line of help under the new-password field, served. */
  password_hint: string;
  pin_set: boolean;
  created_at: string;
  last_sign_in_at: string | null;
}

export interface AccountPatch {
  display_name?: string;
  email?: string;
}

export interface PasswordChange {
  new_password: string;
}

export interface ScopeOption {
  id: string;
  label: string;
  description: string;
}

export interface LibraryOption {
  id: string;
  name: string;
}

export interface ApiKeyView {
  id: string;
  name: string;
  /** The first characters of the key, enough to recognise it; never the secret. */
  prefix: string;
  scope_labels: string[];
  library_name: string | null;
  created_at: string;
  last_used_at: string | null;
  expires_at: string | null;
}

export interface ApiKeyPage {
  items: ApiKeyView[];
  next_cursor: string | null;
  /** The scopes this person may give a key, with words; the screen offers exactly these. */
  scope_options: ScopeOption[];
  /** The libraries this person owns, for the optional one-library limit. */
  library_options: LibraryOption[];
}

export interface ApiKeyCreate {
  name: string;
  scopes: string[];
  project_id: string | null;
  expires_at: string | null;
}

export interface ApiKeyCreated {
  key: ApiKeyView;
  /** Shown once. */
  secret: string;
  /** The served warning that it is shown once. */
  warning: string;
}

export interface PinSet {
  pin: string;
}

export interface AuditEventView {
  id: string;
  at: string;
  kind_label: string;
  outcome: 'ok' | 'refused' | 'failed';
  outcome_label: string;
  /** The served sentence for the row. */
  sentence: string;
  ip: string | null;
  device_label: string;
}

export interface AuditPage {
  items: AuditEventView[];
  next_cursor: string | null;
}

export interface LogoutAnswer {
  /** The single sign-on provider's end-session address, or null. */
  end_session_url: string | null;
}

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
  body: PasskeyVerifyRequest,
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
export function patchAccount(body: AccountPatch): Promise<AccountView> {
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
