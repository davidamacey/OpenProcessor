import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { account, q, refusal, reauthRequired, typeInto, userSelf } from './testSupport';

const api = vi.hoisted(() => ({
  getUsage: vi.fn(),
  patchAccount: vi.fn(),
  changePassword: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

import PasswordChangeForm from './PasswordChangeForm.svelte';
import ProfileTab from './ProfileTab.svelte';
import { stepUp } from './stepUp.svelte';

describe('ProfileTab', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    toastStore.toasts = [];
  });

  it('Save is off until something changed, and says why', () => {
    const el = mountUi(ProfileTab, { account: account(), onsaved: vi.fn() });
    expect(q(el, 'profile-save')!.hasAttribute('aria-disabled')).toBe(true);
    expect(q(el, 'profile-save')!.getAttribute('title')).toBe('Nothing has changed yet');
    expect(q(el, 'profile-role')!.textContent).toBe('Owner');
  });

  it('saves the name and the email; a changed email asks for a fresh proof first', async () => {
    api.patchAccount.mockRejectedValueOnce(reauthRequired()).mockResolvedValue(
      account({
        user: userSelf({ display_name: 'Sam O', email: 'sam.o@example.test' }),
      }),
    );
    const onsaved = vi.fn();
    const el = mountUi(ProfileTab, { account: account(), onsaved });
    typeInto(el, 'profile-name', 'Sam O');
    typeInto(el, 'profile-email', 'sam.o@example.test');
    flushSync();
    q(el, 'profile-save')!.click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await vi.waitFor(() => expect(onsaved).toHaveBeenCalled());
    expect(api.patchAccount).toHaveBeenCalledTimes(2);
    expect(api.patchAccount).toHaveBeenLastCalledWith({
      display_name: 'Sam O',
      email: 'sam.o@example.test',
    });
    expect(toastStore.toasts.some((t) => t.text === 'Profile saved')).toBe(true);
  });

  it('an account whose email comes from a provider shows it read-only and never sends it', async () => {
    api.patchAccount.mockResolvedValue(account());
    const el = mountUi(ProfileTab, {
      account: account({ email_editable: false }),
      onsaved: vi.fn(),
    });
    expect((q(el, 'profile-email') as HTMLInputElement).readOnly).toBe(true);
    typeInto(el, 'profile-name', 'New name');
    flushSync();
    q(el, 'profile-save')!.click();
    await vi.waitFor(() => expect(api.patchAccount).toHaveBeenCalled());
    expect(api.patchAccount).toHaveBeenCalledWith({ display_name: 'New name' });
  });

  it('shows the served refusal of an email already taken', async () => {
    api.patchAccount.mockRejectedValue(
      refusal(409, 'email_taken', 'That email cannot be used.'),
    );
    const el = mountUi(ProfileTab, { account: account(), onsaved: vi.fn() });
    typeInto(el, 'profile-email', 'x@example.test');
    flushSync();
    q(el, 'profile-save')!.click();
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'That email cannot be used.',
      ),
    );
  });
});

describe('PasswordChangeForm', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    toastStore.toasts = [];
  });

  it('is a new-password field with the served hint; paste is not blocked', () => {
    const el = mountUi(PasswordChangeForm, { hint: 'At least 15 characters.' });
    const input = q(el, 'new-password') as HTMLInputElement;
    expect(input.getAttribute('autocomplete')).toBe('new-password');
    expect(el.textContent).toContain('At least 15 characters.');
    const paste = new Event('paste', { bubbles: true, cancelable: true });
    input.dispatchEvent(paste);
    expect(paste.defaultPrevented).toBe(false);
  });

  it('changes the password after a fresh proof and clears the field', async () => {
    api.changePassword
      .mockRejectedValueOnce(reauthRequired())
      .mockResolvedValue(undefined);
    const el = mountUi(PasswordChangeForm, { hint: 'h' });
    typeInto(el, 'current-password', 'the old pass phrase');
    typeInto(el, 'new-password', 'a brand new long pass phrase');
    flushSync();
    q(el, 'password-change-submit')!.click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await vi.waitFor(() => expect(api.changePassword).toHaveBeenCalledTimes(2));
    expect(api.changePassword).toHaveBeenLastCalledWith({
      current_password: 'the old pass phrase',
      new_password: 'a brand new long pass phrase',
    });
    await vi.waitFor(() =>
      expect((q(el, 'new-password') as HTMLInputElement).value).toBe(''),
    );
  });

  it('shows the served refusal (too common) and keeps the field', async () => {
    api.changePassword.mockRejectedValue(
      refusal(422, 'password_common', 'That password is too common.'),
    );
    const el = mountUi(PasswordChangeForm, { hint: 'h' });
    typeInto(el, 'current-password', 'the old pass phrase');
    typeInto(el, 'new-password', 'password');
    flushSync();
    q(el, 'password-change-submit')!.click();
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'That password is too common.',
      ),
    );
    expect((q(el, 'new-password') as HTMLInputElement).value).toBe('password');
  });
});
