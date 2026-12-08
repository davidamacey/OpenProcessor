import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { toastStore } from '$stores/toast.svelte';
import {
  account,
  userSelf,
  never,
  q,
  reauthRequired,
  refusal,
  typeInto,
} from './testSupport';

const api = vi.hoisted(() => ({
  getAccount: vi.fn(),
  setPin: vi.fn(),
  listActivity: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

import ActivityTab from './ActivityTab.svelte';
import LockedFolderTab from './LockedFolderTab.svelte';
import { stepUp } from './stepUp.svelte';

const sentinels = stubSentinels();

beforeEach(() => {
  for (const f of Object.values(api)) f.mockReset();
  toastStore.toasts = [];
});

describe('LockedFolderTab and PinDialog', () => {
  const open = (over = {}, onsaved = vi.fn()) => {
    const el = mountUi(LockedFolderTab, { account: account(over), onsaved });
    q(el, 'pin-open')!.click();
    flushSync();
    return { el, onsaved };
  };

  it('says whether a PIN is set and offers Set or Change accordingly', () => {
    let el = mountUi(LockedFolderTab, { account: account(), onsaved: vi.fn() });
    expect(q(el, 'pin-status')!.textContent).toBe('No PIN is set yet.');
    expect(q(el, 'pin-open')!.textContent!.trim()).toBe('Set a PIN');
    el = mountUi(LockedFolderTab, {
      account: account({ user: userSelf({ has_pin: true }) }),
      onsaved: vi.fn(),
    });
    expect(q(el, 'pin-open')!.textContent!.trim()).toBe('Change PIN');
  });

  it('asks a phone for the numeric keyboard and takes six digits only', () => {
    open();
    const input = q(document.body, 'pin-input') as HTMLInputElement;
    expect(input.getAttribute('inputmode')).toBe('numeric');
    expect(input.maxLength).toBe(6);
    typeInto(document.body, 'pin-input', '12345');
    typeInto(document.body, 'pin-again', '12345');
    flushSync();
    expect(q(document.body, 'pin-save')!.hasAttribute('aria-disabled')).toBe(true);
    typeInto(document.body, 'pin-input', '12a456');
    typeInto(document.body, 'pin-again', '12a456');
    flushSync();
    expect(q(document.body, 'pin-save')!.hasAttribute('aria-disabled')).toBe(true);
  });

  it('two different PINs cannot be saved, and say why', () => {
    open();
    typeInto(document.body, 'pin-input', '123456');
    typeInto(document.body, 'pin-again', '654321');
    flushSync();
    expect(q(document.body, 'pin-save')!.getAttribute('title')).toBe(
      'The two PINs are different',
    );
  });

  it('saves after a fresh proof, then reads the account again', async () => {
    api.setPin.mockRejectedValueOnce(reauthRequired()).mockResolvedValue(undefined);
    api.getAccount.mockResolvedValue(account({ user: userSelf({ has_pin: true }) }));
    const { onsaved } = open();
    typeInto(document.body, 'pin-input', '123456');
    typeInto(document.body, 'pin-again', '123456');
    flushSync();
    q(document.body, 'pin-save')!.click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await vi.waitFor(() =>
      expect(onsaved).toHaveBeenCalledWith(
        account({ user: userSelf({ has_pin: true }) }),
      ),
    );
    expect(api.setPin).toHaveBeenCalledTimes(2);
    expect(api.setPin).toHaveBeenLastCalledWith({ pin: '123456' });
    expect(document.querySelector('[role="dialog"]')).toBeNull();
  });

  it('a refusal shows the served sentence and keeps the dialog; the PIN is in no toast', async () => {
    api.setPin.mockRejectedValue(
      refusal(422, 'pin_weak', 'Choose a PIN that is harder to guess.'),
    );
    open();
    typeInto(document.body, 'pin-input', '111111');
    typeInto(document.body, 'pin-again', '111111');
    flushSync();
    q(document.body, 'pin-save')!.click();
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'Choose a PIN that is harder to guess.',
      ),
    );
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    expect(JSON.stringify(toastStore.toasts)).not.toContain('111111');
  });
});

describe('ActivityTab', () => {
  const row = (over = {}) => ({
    event_id: 'e1',
    at: '2026-12-01T08:00:00Z',
    kind_label: 'Signed in',
    outcome: 'ok',
    outcome_label: 'Done',
    summary: 'You signed in with a password.',
    address: '192.168.1.20',
    device: 'Firefox on Linux',
    ...over,
  });

  it('loading, empty, failed', async () => {
    api.listActivity.mockReturnValue(never());
    expect(
      mountUi(ActivityTab).querySelector('[role="status"][aria-label="Loading"]'),
    ).not.toBeNull();
    api.listActivity.mockResolvedValue({ events: [], next_cursor: null });
    const empty = mountUi(ActivityTab);
    await vi.waitFor(() => expect(q(empty, 'empty-state')).not.toBeNull());
    api.listActivity.mockRejectedValue(new Error('no'));
    const failed = mountUi(ActivityTab);
    await vi.waitFor(() => expect(q(failed, 'error-state')).not.toBeNull());
  });

  it('shows the served sentence and outcome of each row, and reads the next page by itself', async () => {
    api.listActivity
      .mockResolvedValueOnce({
        events: [
          row(),
          row({
            event_id: 'e2',
            outcome: 'refused',
            outcome_label: 'Refused',
            summary: 'A sign-in was refused.',
          }),
        ],
        next_cursor: 'c2',
      })
      .mockResolvedValueOnce({
        events: [row({ event_id: 'e3', summary: 'You changed your password.' })],
        next_cursor: null,
      });
    const el = mountUi(ActivityTab);
    await vi.waitFor(() => expect(q(el, 'activity-e1')).not.toBeNull());
    expect(q(el, 'activity-e2')!.textContent).toContain('A sign-in was refused.');
    expect(q(el, 'activity-e2')!.textContent).toContain('Refused');
    sentinels.enter();
    await vi.waitFor(() => expect(q(el, 'activity-e3')).not.toBeNull());
    expect(api.listActivity.mock.calls[1]![0]).toBe('c2');
    expect(q(el, 'list-more')).toBeNull();
  });
});
