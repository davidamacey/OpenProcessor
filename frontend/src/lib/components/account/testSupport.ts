/** Shared fixtures of the account component tests. */
import { ApiError } from '$lib/api_errors';

export const reauthRequired = (): ApiError =>
  new ApiError(403, '/x', {
    detail: { error: 'reauth_required', message: 'Confirm it is you first.' },
  });

export const refusal = (status: number, error: string, message: string): ApiError =>
  new ApiError(status, '/x', { detail: { error, message } });

export const session = (over: Record<string, unknown> = {}) => ({
  id: 's1',
  auth_method: 'password',
  auth_method_label: 'Password',
  device_label: 'Firefox on Linux',
  ip: '192.168.1.20',
  created_at: '2026-12-01T08:00:00Z',
  last_seen_at: '2026-12-01T09:30:00Z',
  expires_at: '2026-12-31T08:00:00Z',
  current: false,
  ...over,
});

export const passkey = (over: Record<string, unknown> = {}) => ({
  id: 'p1',
  name: 'Laptop',
  rp_id: 'photos.example.test',
  backed_up: true,
  created_at: '2026-11-20T08:00:00Z',
  last_used_at: null,
  ...over,
});

export const account = (over: Record<string, unknown> = {}) => ({
  display_name: 'Sam Owner',
  email: 'sam@example.test',
  email_editable: true,
  role_label: 'Owner',
  is_owner: true,
  has_password: true,
  password_hint: 'At least 15 characters.',
  pin_set: false,
  created_at: '2026-10-01T08:00:00Z',
  last_sign_in_at: '2026-12-01T08:00:00Z',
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
  id: 'k1',
  name: 'Backup script',
  prefix: 'abcd1234',
  scope_labels: ['Read photos'],
  library_name: null,
  created_at: '2026-11-25T08:00:00Z',
  last_used_at: null,
  expires_at: null,
  ...over,
});

export const keyPage = (items: unknown[]) => ({
  items,
  next_cursor: null,
  scope_options: [
    {
      id: 'library.read',
      label: 'Read photos',
      description: 'See and download your photos.',
    },
    { id: 'upload', label: 'Upload photos', description: 'Add photos to your library.' },
  ],
  library_options: [{ id: 'lib-1', name: 'Family photos' }],
});
