import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { adminUser, owner, usersPage } from './testSupport';

const api = vi.hoisted(() => ({
  getSourceRoots: vi.fn(),
  patchAdminUser: vi.fn(),
  putSourceRoots: vi.fn(),
  listUserSessions: vi.fn(),
  revokeUserSessions: vi.fn(),
}));
vi.mock('$lib/api_admin', async (orig) => ({
  ...(await orig<typeof import('$lib/api_admin')>()),
  ...api,
}));

import UserEditDrawer from './UserEditDrawer.svelte';

const roles = usersPage([]).role_options;
const states = usersPage([]).state_options;
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const type = (id: string, value: string) => {
  const input = q(id) as HTMLInputElement | HTMLSelectElement;
  input.value = value;
  input.dispatchEvent(
    new Event(input instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }),
  );
};
const open = (user = adminUser()) => {
  const handlers = { onsaved: vi.fn(), onlink: vi.fn(), onclose: vi.fn() };
  mountUi(UserEditDrawer, { user, roles, states, ...handlers });
  return handlers;
};

describe('UserEditDrawer', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    api.getSourceRoots.mockResolvedValue({
      roots: [
        { root_name: 'family', label: 'family', granted_count: 2 },
        { root_name: 'work', label: 'work', granted_count: 0 },
      ],
    });
    api.listUserSessions.mockResolvedValue({ sessions: [], next_cursor: null });
  });

  it('Save is off until something changed', () => {
    open();
    expect(q('user-save')!.hasAttribute('aria-disabled')).toBe(true);
    expect(q('user-save')!.getAttribute('title')).toBe('Nothing has changed yet');
  });

  it('sends only what changed: the quota in bytes and the passkey switch', async () => {
    api.patchAdminUser.mockResolvedValue(adminUser());
    const h = open();
    type('user-quota', '500');
    (q('user-require-passkey') as HTMLInputElement).click();
    flushSync();
    q('user-save')!.click();
    await vi.waitFor(() =>
      expect(api.patchAdminUser).toHaveBeenCalledWith('u2', {
        quota_bytes: 500_000_000_000,
        require_passkey: true,
      }),
    );
    expect(api.putSourceRoots).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(h.onsaved).toHaveBeenCalled());
  });

  it('empty space means no limit and is sent as null', async () => {
    api.patchAdminUser.mockResolvedValue(adminUser());
    open();
    type('user-quota', '');
    flushSync();
    q('user-save')!.click();
    await vi.waitFor(() =>
      expect(api.patchAdminUser).toHaveBeenCalledWith('u2', { quota_bytes: null }),
    );
  });

  it('source folders are the served ones; a changed grant is sent in full', async () => {
    api.putSourceRoots.mockResolvedValue(undefined);
    open();
    await vi.waitFor(() => expect(q('user-root-work')).not.toBeNull());
    expect((q('user-root-family') as HTMLInputElement).checked).toBe(true);
    (q('user-root-work') as HTMLInputElement).click();
    flushSync();
    q('user-save')!.click();
    await vi.waitFor(() =>
      expect(api.putSourceRoots).toHaveBeenCalledWith('u2', {
        root_names: ['family', 'work'],
      }),
    );
    expect(api.patchAdminUser).not.toHaveBeenCalled();
  });

  it('offers the setup link when the served row allows it', () => {
    const h = open();
    q('user-edit-link')!.click();
    expect(h.onlink).toHaveBeenCalled();
  });

  it('the owner has no role or state to change and no setup link', () => {
    open(owner());
    expect(q('user-role')).toBeNull();
    expect(q('user-state')).toBeNull();
    expect(q('user-edit-link')).toBeNull();
    expect(q('user-require-passkey')).not.toBeNull();
  });

  it('shows the served usage of the person with formatted counts', () => {
    open();
    expect(q('user-usage')!.textContent).toContain('48.0 GB');
    expect(q('user-usage')!.textContent).toContain('2 libraries');
    expect(q('user-usage')!.textContent).toContain('12,400 photos');
  });

  it('an administrator is told they can use every source folder, and no list is shown', () => {
    open(owner());
    expect(q('user-roots-admin')).not.toBeNull();
    expect(q('user-root-family')).toBeNull();
    expect(api.getSourceRoots).toHaveBeenCalled();
  });

  it('a refusal of the passkey switch shows the served sentence', async () => {
    const { refusal } = await import('$components/account/testSupport');
    const { toastStore } = await import('$stores/toast.svelte');
    toastStore.toasts = [];
    api.patchAdminUser.mockRejectedValue(
      refusal(409, 'passkey_required', 'This person has no passkey yet.'),
    );
    open();
    (q('user-require-passkey') as HTMLInputElement).click();
    flushSync();
    q('user-save')!.click();
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'This person has no passkey yet.',
      ),
    );
  });
});
