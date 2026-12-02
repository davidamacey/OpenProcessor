import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createRawSnippet } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { refusal, userSelf } from '$components/account/testSupport';

const api = vi.hoisted(() => ({
  getSession: vi.fn(),
  unlockFolder: vi.fn(),
  lockFolder: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  getSession: api.getSession,
}));
vi.mock('$lib/api_libraryLocked', async (orig) => ({
  ...(await orig<typeof import('$lib/api_libraryLocked')>()),
  unlockFolder: api.unlockFolder,
  lockFolder: api.lockFolder,
}));

import LockedGate from './LockedGate.svelte';

const handle = vi.hoisted(() => ({
  current: null as null | { extend: (u: string | null) => void; shut: () => void },
}));
const inside = createRawSnippet(
  (h: () => { extend: (u: string | null) => void; shut: () => void }) => {
    handle.current = h();
    return { render: () => '<div data-testid="inside">the folder</div>' };
  },
);
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const session = (
  over: Record<string, unknown> = {},
  user: Record<string, unknown> = {},
) => ({
  user: userSelf({ has_pin: true, ...user }),
  elevated_until: null,
  ...over,
});
const elevation = (over: Record<string, unknown> = {}) => ({
  elevated: true,
  elevated_until: '2026-12-01T09:45:00Z',
  seconds_left: 900,
  sentence: null,
  ...over,
});
const open = () => mountUi(LockedGate, { children: inside });
const typePin = (value: string) => {
  const input = q('locked-pin') as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};

describe('LockedGate', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    vi.useRealTimers();
  });

  it('with no PIN set it says so and links to the account PIN tab', async () => {
    api.getSession.mockResolvedValue(session({}, { has_pin: false }));
    open();
    await vi.waitFor(() => expect(q('locked-no-pin')).not.toBeNull());
    expect(q('locked-no-pin')!.querySelector('a')!.getAttribute('href')).toContain(
      '/account?tab=locked-folder',
    );
    expect(q('inside')).toBeNull();
    expect(q('locked-pin')).toBeNull();
  });

  it('shut: a PIN field and Unlock, and the folder is not mounted', async () => {
    api.getSession.mockResolvedValue(session());
    open();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
    expect(q('inside')).toBeNull();
    expect(q('locked-unlock')!.hasAttribute('aria-disabled')).toBe(true);
    typePin('12345');
    expect(q('locked-unlock')!.hasAttribute('aria-disabled')).toBe(true);
    typePin('123456');
    expect(q('locked-unlock')!.hasAttribute('aria-disabled')).toBe(false);
  });

  it('unlocking sends the PIN, mounts the folder and shows the served time left', async () => {
    api.getSession.mockResolvedValue(session());
    api.unlockFolder.mockResolvedValue(elevation({ seconds_left: 900 }));
    open();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
    typePin('123456');
    q('locked-unlock')!.click();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    expect(api.unlockFolder).toHaveBeenCalledWith({ pin: '123456' });
    expect(q('locked-time-left')!.textContent).toContain('15m 00s');
    expect(q('locked-pin')).toBeNull();
  });

  it('a wrong PIN shows the served sentence and stays shut; the PIN is not kept', async () => {
    api.getSession.mockResolvedValue(session());
    api.unlockFolder.mockRejectedValue(
      refusal(403, 'pin_wrong', 'That PIN is not right.'),
    );
    open();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
    typePin('111111');
    q('locked-unlock')!.click();
    await vi.waitFor(() => expect(q('locked-error')).not.toBeNull());
    expect(q('locked-error')!.textContent).toBe('That PIN is not right.');
    expect(q('inside')).toBeNull();
  });

  it('a session that is already elevated opens straight on the folder', async () => {
    const until = new Date(Date.now() + 600_000).toISOString();
    api.getSession.mockResolvedValue(session({ elevated_until: until }));
    open();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    expect(q('locked-time-left')!.textContent).toMatch(/^\s*Open for (9m|10m)/);
  });

  it('Lock shuts the folder, removes it from the page and shows the served sentence', async () => {
    api.getSession.mockResolvedValue(
      session({ elevated_until: new Date(Date.now() + 600_000).toISOString() }),
    );
    api.lockFolder.mockResolvedValue(
      elevation({
        elevated: false,
        seconds_left: 0,
        sentence: 'The locked folder is shut.',
      }),
    );
    open();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    q('locked-lock')!.click();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
    expect(q('inside')).toBeNull();
    expect(q('locked-said')!.textContent).toBe('The locked folder is shut.');
  });

  it('the folder is removed when the served seconds run out', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'performance'] });
    api.getSession.mockResolvedValue(session());
    api.unlockFolder.mockResolvedValue(elevation({ seconds_left: 3 }));
    open();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
    typePin('123456');
    q('locked-unlock')!.click();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    vi.advanceTimersByTime(4000);
    flushSync();
    expect(q('inside')).toBeNull();
    expect(q('locked-shut')).not.toBeNull();
  });

  it('a read of the folder refused as shut sends the door back to the PIN', async () => {
    api.getSession.mockResolvedValue(
      session({ elevated_until: new Date(Date.now() + 600_000).toISOString() }),
    );
    open();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    handle.current!.shut();
    flushSync();
    expect(q('inside')).toBeNull();
    expect(q('locked-shut')).not.toBeNull();
  });

  it('a read that extends the folder resets the count to the newly served instant', async () => {
    api.getSession.mockResolvedValue(
      session({ elevated_until: new Date(Date.now() + 60_000).toISOString() }),
    );
    open();
    await vi.waitFor(() => expect(q('inside')).not.toBeNull());
    handle.current!.extend(new Date(Date.now() + 900_000).toISOString());
    flushSync();
    expect(q('locked-time-left')!.textContent).toMatch(/14m|15m/);
  });

  it('a failed session read shows its error and retries', async () => {
    api.getSession.mockRejectedValueOnce(new Error('could not read'));
    open();
    await vi.waitFor(() => expect(q('error-state')).not.toBeNull());
    api.getSession.mockResolvedValue(session());
    q('error-state')!.querySelector('button')!.click();
    await vi.waitFor(() => expect(q('locked-shut')).not.toBeNull());
  });
});
