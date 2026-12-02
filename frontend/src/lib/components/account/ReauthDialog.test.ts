import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { StepUpCancelled, stepUp } from './stepUp.svelte';
import { never, q, reauthRequired, refusal, typeInto } from './testSupport';

const api = vi.hoisted(() => ({
  getSession: vi.fn(),
  reauthWithPassword: vi.fn(),
  reauthPasskeyOptions: vi.fn(),
  reauthPasskeyVerify: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));
const webauthn = vi.hoisted(() => ({
  startAuthentication: vi.fn(),
  browserSupportsWebAuthn: vi.fn(() => true),
}));
vi.mock('@simplewebauthn/browser', () => webauthn);

import ReauthDialog from './ReauthDialog.svelte';

const offer = (method: string, label: string, over: Record<string, unknown> = {}) => ({
  method,
  label,
  offered: true,
  reason: null,
  failure_message: 'The passkey step did not work.',
  ...over,
});
const sessionWith = (methods: unknown[]) => ({ reauth_methods: methods });
const BOTH = [offer('password', 'Confirm'), offer('passkey', 'Use a passkey')];

/** Starts an act that needs the step-up and waits for the dialog. */
async function ask(): Promise<{ result: Promise<string>; el: HTMLElement }> {
  const el = mountUi(ReauthDialog);
  const act = vi.fn().mockRejectedValueOnce(reauthRequired()).mockResolvedValue('done');
  const result = stepUp.run<string>(act);
  await vi.waitFor(() => expect(stepUp.open).toBe(true));
  flushSync();
  return { result, el };
}

describe('ReauthDialog', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    webauthn.startAuthentication.mockReset();
    webauthn.browserSupportsWebAuthn.mockReturnValue(true);
  });
  afterEach(() => stepUp.cancel());

  it('is not on the page until an act needs it', () => {
    const el = mountUi(ReauthDialog);
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(el.querySelector('[role="dialog"]')).toBeNull();
  });

  it('shows a skeleton while the ways are read', async () => {
    api.getSession.mockReturnValue(never());
    const { result } = await ask();
    expect(
      document.querySelector('[role="status"][aria-label="Loading"]'),
    ).not.toBeNull();
    stepUp.cancel();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
  });

  it('a password proves it and the act runs again', async () => {
    api.getSession.mockResolvedValue(sessionWith(BOTH));
    api.reauthWithPassword.mockResolvedValue(undefined);
    const { result } = await ask();
    await vi.waitFor(() => expect(q(document.body, 'reauth-password')).not.toBeNull());
    const input = q(document.body, 'reauth-password') as HTMLInputElement;
    expect(input.getAttribute('autocomplete')).toBe('current-password');
    typeInto(document.body, 'reauth-password', 'my password');
    flushSync();
    q(document.body, 'reauth-confirm')!.click();
    await vi.waitFor(() =>
      expect(api.reauthWithPassword).toHaveBeenCalledWith({ password: 'my password' }),
    );
    expect(await result).toBe('done');
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
  });

  it('a wrong password shows the served sentence and keeps the dialog', async () => {
    api.getSession.mockResolvedValue(sessionWith(BOTH));
    api.reauthWithPassword.mockRejectedValue(
      refusal(401, 'login_failed', 'That password is not right.'),
    );
    const { result } = await ask();
    await vi.waitFor(() => expect(q(document.body, 'reauth-password')).not.toBeNull());
    typeInto(document.body, 'reauth-password', 'nope');
    flushSync();
    q(document.body, 'reauth-confirm')!.click();
    await vi.waitFor(() =>
      expect(q(document.body, 'reauth-error')!.textContent).toBe(
        'That password is not right.',
      ),
    );
    expect(stepUp.open).toBe(true);
    stepUp.cancel();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
  });

  it('a passkey proves it through the browser', async () => {
    api.getSession.mockResolvedValue(sessionWith(BOTH));
    const served = { flow_id: 'r1', options: { challenge: 'c' } };
    api.reauthPasskeyOptions.mockResolvedValue(served);
    webauthn.startAuthentication.mockResolvedValue({ id: 'cred' });
    api.reauthPasskeyVerify.mockResolvedValue(undefined);
    const { result } = await ask();
    await vi.waitFor(() => expect(q(document.body, 'reauth-passkey')).not.toBeNull());
    q(document.body, 'reauth-passkey')!.click();
    expect(await result).toBe('done');
    expect(api.reauthPasskeyVerify).toHaveBeenCalledWith({
      flow_id: 'r1',
      credential: { id: 'cred' },
    });
  });

  it('a way that is off shows its served reason and offers nothing to press', async () => {
    api.getSession.mockResolvedValue(
      sessionWith([
        offer('password', 'Confirm', {
          offered: false,
          reason: 'Passwords are off here.',
        }),
        offer('passkey', 'Use a passkey', {
          offered: false,
          reason: 'Passkeys are not available.',
        }),
      ]),
    );
    const { result } = await ask();
    await vi.waitFor(() =>
      expect(document.body.textContent).toContain('Passwords are off here.'),
    );
    expect(document.body.textContent).toContain('Passkeys are not available.');
    expect(q(document.body, 'reauth-confirm')).toBeNull();
    expect(q(document.body, 'reauth-passkey')).toBeNull();
    stepUp.cancel();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
  });

  it('next to a way that works, the reason another way is off is not shown', async () => {
    api.getSession.mockResolvedValue(
      sessionWith([
        offer('password', 'Confirm'),
        offer('oidc', 'Continue with the provider', {
          offered: false,
          reason: 'No provider is set up on this server.',
        }),
      ]),
    );
    const { result } = await ask();
    await vi.waitFor(() => expect(q(document.body, 'reauth-password')).not.toBeNull());
    expect(document.body.textContent).not.toContain('No provider is set up');
    stepUp.cancel();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
  });

  it('Cancel closes it and ends the act without a retry', async () => {
    api.getSession.mockResolvedValue(sessionWith(BOTH));
    const { result } = await ask();
    q(document.body, 'reauth-cancel')!.click();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
    expect(stepUp.open).toBe(false);
  });
});
