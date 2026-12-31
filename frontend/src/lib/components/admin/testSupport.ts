/** Shared fixtures of the admin component tests (the shape is `AdminUserView`). */
export const adminUser = (over: Record<string, unknown> = {}) => ({
  user_id: 'u2',
  email: 'ben@example.test',
  display_name: 'Ben',
  role: 'user',
  role_label: 'Member',
  state: 'active',
  state_label: 'Active',
  is_owner: false,
  owner_protected: false,
  setup_link_allowed: true,
  require_passkey: false,
  has_password: true,
  passkey_count: 0,
  oidc_linked: false,
  quota_bytes: 200_000_000_000,
  used_bytes: 48_000_000_000,
  library_count: 2,
  photo_count: 12_400,
  source_roots: ['family'],
  created_at: '2026-11-20T10:00:00Z',
  last_sign_in_at: '2026-12-01T08:00:00Z',
  disabled_at: null,
  delete_after: null,
  delete_cancellable: false,
  ...over,
});

export const owner = (over: Record<string, unknown> = {}) =>
  adminUser({
    user_id: 'u1',
    email: 'sam@example.test',
    display_name: 'Sam Owner',
    role: 'admin',
    role_label: 'Administrator',
    is_owner: true,
    owner_protected: true,
    setup_link_allowed: false,
    ...over,
  });

export const usersPage = (users: unknown[]) => ({
  users,
  role_options: [
    { value: 'user', label: 'Member' },
    { value: 'admin', label: 'Administrator' },
  ],
  state_options: [
    { value: 'active', label: 'Active' },
    { value: 'disabled', label: 'Disabled' },
  ],
  next_cursor: null,
});

export const created = (over: Record<string, unknown> = {}) => ({
  user: adminUser({ state: 'pending', state_label: 'Waiting to set up' }),
  setup_link: 'https://photos.example.test:5184/setup/abc123',
  setup_expires_at: '2026-12-04T09:30:00Z',
  warning: 'Copy this link now. It is shown once.',
  ...over,
});
