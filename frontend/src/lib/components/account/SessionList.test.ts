import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { never, q, reauthRequired, session } from './testSupport';

const api = vi.hoisted(() => ({
  listSessions: vi.fn(),
  revokeSession: vi.fn(),
  revokeOtherSessions: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

import SessionList from './SessionList.svelte';
import { stepUp } from './stepUp.svelte';

const page = (sessions: unknown[]) => ({ sessions, next_cursor: null });
const THIS = session({ session_id: 'cur', device: 'Chrome on Mac', current: true });
const OTHER = session({ session_id: 'oth', device: 'Safari on iPhone' });
const confirmButton = () =>
  [
    ...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button.btn-danger'),
  ][0]!;

describe('SessionList', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    toastStore.toasts = [];
  });

  it('loading shows a skeleton of the list', () => {
    api.listSessions.mockReturnValue(never());
    const el = mountUi(SessionList);
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
  });

  it('empty says why', async () => {
    api.listSessions.mockResolvedValue(page([]));
    const el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'empty-state')).not.toBeNull());
  });

  it('failed shows the served sentence and retries', async () => {
    api.listSessions.mockRejectedValueOnce(new Error('could not read'));
    const el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'error-state')).not.toBeNull());
    api.listSessions.mockResolvedValue(page([THIS]));
    el.querySelector<HTMLButtonElement>('[data-testid="error-state"] button')!.click();
    await vi.waitFor(() => expect(q(el, 'session-cur')).not.toBeNull());
  });

  it('marks this session and offers no sign-out for it', async () => {
    api.listSessions.mockResolvedValue(page([THIS, OTHER]));
    const el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'session-cur')).not.toBeNull());
    expect(q(el, 'session-cur')!.textContent).toContain('This session');
    expect(q(el, 'session-cur')!.querySelector('[data-testid="session-end"]')).toBeNull();
    expect(
      q(el, 'session-oth')!.querySelector('[data-testid="session-end"]'),
    ).not.toBeNull();
  });

  it('signs another session out after one confirmation and reloads', async () => {
    api.listSessions.mockResolvedValue(page([THIS, OTHER]));
    api.revokeSession.mockResolvedValue(undefined);
    const el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'session-oth')).not.toBeNull());
    q(el, 'session-oth')!
      .querySelector<HTMLButtonElement>('[data-testid="session-end"]')!
      .click();
    flushSync();
    expect(document.body.textContent).toContain('Safari on iPhone will be signed out');
    confirmButton().click();
    await vi.waitFor(() => expect(api.revokeSession).toHaveBeenCalledWith('oth'));
    await vi.waitFor(() => expect(api.listSessions).toHaveBeenCalledTimes(2));
    expect(toastStore.toasts.some((t) => t.text === 'Session signed out')).toBe(true);
  });

  it('sign out everywhere else says how many, and is off with nothing else to end', async () => {
    api.listSessions.mockResolvedValue(page([THIS]));
    let el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'session-cur')).not.toBeNull());
    expect(q(el, 'sessions-end-others')!.hasAttribute('aria-disabled')).toBe(true);

    api.listSessions.mockResolvedValue(
      page([THIS, OTHER, session({ session_id: 'o2' })]),
    );
    api.revokeOtherSessions.mockResolvedValue(undefined);
    el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'session-o2')).not.toBeNull());
    q(el, 'sessions-end-others')!.click();
    flushSync();
    expect(document.body.textContent).toContain('2 other sessions will be signed out');
    confirmButton().click();
    await vi.waitFor(() => expect(api.revokeOtherSessions).toHaveBeenCalledTimes(1));
  });

  it('a refusal for a stale step-up opens the dialog, then the act runs once more', async () => {
    api.listSessions.mockResolvedValue(page([THIS, OTHER]));
    api.revokeSession
      .mockRejectedValueOnce(reauthRequired())
      .mockResolvedValue(undefined);
    const el = mountUi(SessionList);
    await vi.waitFor(() => expect(q(el, 'session-oth')).not.toBeNull());
    q(el, 'session-oth')!
      .querySelector<HTMLButtonElement>('[data-testid="session-end"]')!
      .click();
    flushSync();
    confirmButton().click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    // The question was answered: the confirm dialog is gone, so the step-up opens alone.
    expect(document.body.textContent).not.toContain('will be signed out');
    stepUp.done();
    await vi.waitFor(() => expect(api.revokeSession).toHaveBeenCalledTimes(2));
  });
});
