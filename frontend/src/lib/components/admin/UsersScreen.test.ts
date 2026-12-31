import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { stepUp } from '$components/account/stepUp.svelte';
import { reauthRequired } from '$components/account/testSupport';
import { adminUser, created, owner, usersPage } from './testSupport';

const api = vi.hoisted(() => ({
  listAdminUsers: vi.fn(),
  createAdminUser: vi.fn(),
  issueSetupLink: vi.fn(),
  patchAdminUser: vi.fn(),
  deleteAdminUser: vi.fn(),
  restoreAdminUser: vi.fn(),
}));
vi.mock('$lib/api_admin', async (orig) => ({
  ...(await orig<typeof import('$lib/api_admin')>()),
  ...api,
}));

import UsersScreen from './UsersScreen.svelte';

const LINK = 'https://photos.example.test:5184/setup/abc123';
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const type = (id: string, value: string) => {
  const input = q(id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
};
const ready = async () => {
  const el = mountUi(UsersScreen);
  await vi.waitFor(() => expect(q('user-u1')).not.toBeNull());
  return el;
};

describe('UsersScreen', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    toastStore.toasts = [];
    api.listAdminUsers.mockResolvedValue(usersPage([owner(), adminUser()]));
  });

  it('lists the people with the served words', async () => {
    await ready();
    expect(q('user-u2')!.textContent).toContain('Ben');
    expect(q('user-u1')!.textContent).toContain('Administrator');
  });

  it('adds a person, sends the quota in bytes and shows the setup link once', async () => {
    api.createAdminUser.mockResolvedValue(created());
    await ready();
    q('user-add')!.click();
    flushSync();
    type('user-name', 'Ben');
    type('user-email', 'ben@example.test');
    type('user-quota', '200');
    flushSync();
    q('user-create')!.click();
    await vi.waitFor(() => expect(q('setup-link')).not.toBeNull());
    expect(api.createAdminUser).toHaveBeenCalledWith({
      email: 'ben@example.test',
      display_name: 'Ben',
      role: 'user',
      quota_bytes: 200_000_000_000,
      require_passkey: false,
    });
    expect(q('setup-link')!.textContent).toContain(LINK);
    expect(q('setup-link-warning')!.textContent).toContain('shown once');
    // The list was read again; the link is in no answer of it.
    expect(api.listAdminUsers).toHaveBeenCalledTimes(2);
  });

  it('the setup link is gone from the page when its dialog closes', async () => {
    api.createAdminUser.mockResolvedValue(created());
    await ready();
    q('user-add')!.click();
    flushSync();
    type('user-name', 'Ben');
    type('user-email', 'ben@example.test');
    flushSync();
    q('user-create')!.click();
    await vi.waitFor(() => expect(q('setup-link')).not.toBeNull());
    q('setup-link-done')!.click();
    flushSync();
    expect(q('setup-link')).toBeNull();
    expect(document.body.textContent).not.toContain('abc123');
  });

  it('asks for a fresh proof before it adds a person', async () => {
    api.createAdminUser
      .mockRejectedValueOnce(reauthRequired())
      .mockResolvedValue(created());
    await ready();
    q('user-add')!.click();
    flushSync();
    type('user-name', 'Ben');
    type('user-email', 'ben@example.test');
    flushSync();
    q('user-create')!.click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await vi.waitFor(() => expect(q('setup-link')).not.toBeNull());
    expect(api.createAdminUser).toHaveBeenCalledTimes(2);
  });

  it('disable sends only the state', async () => {
    api.patchAdminUser.mockResolvedValue(adminUser({ state: 'disabled' }));
    await ready();
    q('user-u2')!.querySelector<HTMLButtonElement>('[data-testid="user-more"]')!.click();
    await vi.waitFor(() => expect(q('user-disable')).not.toBeNull());
    q('user-disable')!.click();
    await vi.waitFor(() =>
      expect(api.patchAdminUser).toHaveBeenCalledWith('u2', { state: 'disabled' }),
    );
  });

  it('deleting shows the served counts, then the served day and a way to cancel it', async () => {
    api.deleteAdminUser.mockResolvedValue(
      adminUser({
        state: 'deleting',
        state_label: 'Being deleted',
        delete_after: '2026-12-08',
        delete_cancellable: true,
      }),
    );
    api.restoreAdminUser.mockResolvedValue(adminUser());
    await ready();
    q('user-u2')!.querySelector<HTMLButtonElement>('[data-testid="user-more"]')!.click();
    await vi.waitFor(() => expect(q('user-delete')).not.toBeNull());
    q('user-delete')!.click();
    await vi.waitFor(() => expect(q('delete-counts')).not.toBeNull());
    expect(q('delete-counts')!.textContent).toContain('12,400 photos');
    document.body
      .querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!
      .click();
    await vi.waitFor(() => expect(q('delete-date')).not.toBeNull());
    expect(q('delete-date')!.textContent).toContain('Dec 8, 2026');
    q('delete-cancel')!.click();
    await vi.waitFor(() => expect(api.restoreAdminUser).toHaveBeenCalledWith('u2'));
    await vi.waitFor(() => expect(q('delete-date')).toBeNull());
  });

  it('a new setup link for a person is shown once, and the owner has none to ask for', async () => {
    api.issueSetupLink.mockResolvedValue({
      setup_link: LINK,
      setup_expires_at: '2026-12-04T09:30:00Z',
      warning: 'Copy this link now. It is shown once.',
    });
    await ready();
    q('user-u2')!.querySelector<HTMLButtonElement>('[data-testid="user-more"]')!.click();
    await vi.waitFor(() => expect(q('user-link')).not.toBeNull());
    q('user-link')!.click();
    await vi.waitFor(() => expect(q('setup-link')).not.toBeNull());
    expect(api.issueSetupLink).toHaveBeenCalledWith('u2');
    // The owner's row has no menu at all: his link comes from the server's terminal.
    expect(q('user-u1')!.querySelector('[data-testid="user-more"]')).toBeNull();
  });

  it('a failed read shows its error and retries', async () => {
    api.listAdminUsers.mockRejectedValueOnce(new Error('could not read'));
    mountUi(UsersScreen);
    await vi.waitFor(() => expect(q('error-state')).not.toBeNull());
    api.listAdminUsers.mockResolvedValue(usersPage([owner()]));
    q('error-state')!.querySelector('button')!.click();
    await vi.waitFor(() => expect(q('user-u1')).not.toBeNull());
  });

  it('with nobody listed it says why and offers adding', async () => {
    api.listAdminUsers.mockResolvedValue(usersPage([]));
    mountUi(UsersScreen);
    await vi.waitFor(() => expect(q('empty-state')).not.toBeNull());
  });
});
