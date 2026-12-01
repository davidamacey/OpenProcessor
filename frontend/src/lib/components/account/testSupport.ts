/** Shared fixtures of the account component tests. */
import { ApiError } from '$lib/api_errors';

export const reauthRequired = (): ApiError =>
  new ApiError(403, '/x', {
    detail: { error: 'reauth_required', message: 'Confirm it is you first.' },
  });

export const refusal = (status: number, error: string, message: string): ApiError =>
  new ApiError(status, '/x', { detail: { error, message } });

export const session = (over: Record<string, unknown> = {}) => ({
  session_id: 's1',
  current: false,
  state: 'active',
  state_label: 'Signed in',
  auth_method: 'password',
  auth_method_label: 'Password',
  device: 'Firefox on Linux',
  address: '192.168.1.20',
  created_at: '2026-12-01T08:00:00Z',
  last_seen_at: '2026-12-01T09:30:00Z',
  expires_at: '2026-12-31T08:00:00Z',
  revoked_at: null,
  revoked_label: null,
  ...over,
});

export const passkey = (over: Record<string, unknown> = {}) => ({
  passkey_id: 'p1',
  name: 'Laptop',
  created_at: '2026-11-20T08:00:00Z',
  last_used_at: null,
  transports: ['internal'],
  backed_up: true,
  synced_label: 'Synced across your devices',
  ...over,
});

export const userSelf = (over: Record<string, unknown> = {}) => ({
  user_id: 'u1',
  email: 'sam@example.test',
  display_name: 'Sam Owner',
  role: 'admin',
  role_label: 'Owner',
  is_owner: true,
  has_password: true,
  has_pin: false,
  passkey_count: 1,
  require_passkey: false,
  ...over,
});

export const account = (over: Record<string, unknown> = {}) => ({
  user: userSelf(),
  email_editable: true,
  sign_in_methods: [{ value: 'password', label: 'Email and password' }],
  created_at: '2026-10-01T08:00:00Z',
  last_sign_in_at: '2026-12-01T08:00:00Z',
  password_changed_at: null,
  password_hint: 'At least 15 characters.',
  ...over,
});

export const q = (el: ParentNode, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

export function typeInto(el: ParentNode, id: string, value: string): void {
  const input = q(el, id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

export const never = (): Promise<never> => new Promise(() => undefined);

export const apiKey = (over: Record<string, unknown> = {}) => ({
  key_id: 'k1',
  name: 'Backup script',
  prefix: 'abcd1234',
  scopes: ['library.read'],
  project_id: null,
  project_name: null,
  state: 'active',
  state_label: 'In use',
  created_at: '2026-11-25T08:00:00Z',
  last_used_at: null,
  expires_at: null,
  revoked_at: null,
  ...over,
});

export const keyPage = (keys: unknown[]) => ({
  keys,
  next_cursor: null,
  scope_options: [
    {
      scope: 'library.read',
      label: 'Read photos',
      help: 'See and download your photos.',
    },
    { scope: 'upload', label: 'Upload photos', help: 'Add photos to your library.' },
  ],
  library_options: [{ value: 'lib-1', label: 'Family photos' }],
});
