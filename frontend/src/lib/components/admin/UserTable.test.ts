import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { adminUser, owner } from './testSupport';
import UserTable from './UserTable.svelte';

const props = () => ({
  onedit: vi.fn(),
  onlink: vi.fn(),
  onstate: vi.fn(),
  ondelete: vi.fn(),
  onrestore: vi.fn(),
});
const q = (el: ParentNode, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const openMore = (row: HTMLElement) =>
  row.querySelector<HTMLButtonElement>('[data-testid="user-more"]')!.click();
const menu = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('UserTable', () => {
  it('shows the served words of each person and the space they use', () => {
    const el = mountUi(UserTable, { users: [adminUser()], ...props() });
    const row = q(el, 'user-u2')!;
    expect(row.textContent).toContain('Ben');
    expect(row.textContent).toContain('ben@example.test');
    expect(row.textContent).toContain('Member');
    expect(row.textContent).toContain('Active');
    expect(row.textContent).toContain('48.0 GB');
    expect(row.textContent).toContain('of 200.0 GB');
  });

  it('offers a person every act, and each act hands the person back', async () => {
    const p = props();
    const person = adminUser();
    const el = mountUi(UserTable, { users: [person], ...p });
    q(el, 'user-edit')!.click();
    expect(p.onedit).toHaveBeenCalledWith(person);
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-link')).not.toBeNull());
    menu('user-link')!.click();
    expect(p.onlink).toHaveBeenCalledWith(person);
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-disable')).not.toBeNull());
    menu('user-disable')!.click();
    expect(p.onstate).toHaveBeenCalledWith(person, 'disabled');
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-delete')).not.toBeNull());
    menu('user-delete')!.click();
    expect(p.ondelete).toHaveBeenCalledWith(person);
  });

  it('a person with no quota reads as no limit', () => {
    const el = mountUi(UserTable, {
      users: [adminUser({ quota_bytes: null })],
      ...props(),
    });
    expect(q(el, 'user-u2')!.textContent).toContain('with no limit');
  });

  it('the install owner has no setup link, no disable and no delete', () => {
    const el = mountUi(UserTable, { users: [owner()], ...props() });
    expect(q(el, 'user-edit')).not.toBeNull();
    expect(q(el, 'user-more')).toBeNull();
  });

  it('a person who cannot be given a link offers none', async () => {
    const el = mountUi(UserTable, {
      users: [adminUser({ setup_link_allowed: false })],
      ...props(),
    });
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-disable')).not.toBeNull());
    expect(menu('user-link')).toBeNull();
  });

  it('a person being deleted offers only to cancel the deletion', async () => {
    const p = props();
    const person = adminUser({
      state: 'deleting',
      state_label: 'Being deleted',
      delete_cancellable: true,
    });
    const el = mountUi(UserTable, { users: [person], ...p });
    expect(q(el, 'user-edit')).toBeNull();
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-restore')).not.toBeNull());
    expect(menu('user-delete')).toBeNull();
    menu('user-restore')!.click();
    expect(p.onrestore).toHaveBeenCalledWith(person);
  });

  it('offers no cancel once the time to cancel is over', () => {
    const person = adminUser({ state: 'deleting', state_label: 'Being deleted' });
    const el = mountUi(UserTable, { users: [person], ...props() });
    expect(q(el, 'user-more')).toBeNull();
    expect(q(el, 'user-edit')).toBeNull();
  });

  it('says why a person whose days are over is still here', () => {
    const why = 'Deleting this person is waiting on Holiday 2025.';
    const person = adminUser({
      state: 'deleting',
      state_label: 'Being deleted',
      blocked_reason: why,
    });
    const el = mountUi(UserTable, { users: [person], ...props() });
    expect(q(el, 'user-blocked')!.textContent).toContain(why);
  });

  it('a disabled person can be enabled again', async () => {
    const p = props();
    const person = adminUser({ state: 'disabled', state_label: 'Disabled' });
    const el = mountUi(UserTable, { users: [person], ...p });
    openMore(q(el, 'user-u2')!);
    await vi.waitFor(() => expect(menu('user-enable')).not.toBeNull());
    expect(menu('user-disable')).toBeNull();
    menu('user-enable')!.click();
    expect(p.onstate).toHaveBeenCalledWith(person, 'active');
  });
});
