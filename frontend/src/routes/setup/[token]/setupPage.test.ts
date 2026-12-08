import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/setup/tok123'), params: { token: 'tok123' } },
}));
vi.mock('$app/state', () => state);
const nav = vi.hoisted(() => ({ replaceState: vi.fn() }));
vi.mock('$app/navigation', () => nav);

const api = vi.hoisted(() => ({
  getSetupInfo: vi.fn(),
  setupWithPassword: vi.fn(),
  setupPasskeyOptions: vi.fn(),
  setupPasskeyVerify: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));
const webauthn = vi.hoisted(() => ({
  startRegistration: vi.fn(),
  browserSupportsWebAuthn: vi.fn(() => true),
}));
vi.mock('@simplewebauthn/browser', () => webauthn);

import { setNavigator } from '$lib/api';
import Page from './+page.svelte';

const offer = (method: string, label: string, over: Record<string, unknown> = {}) => ({
  method,
  label,
  offered: true,
  reason: null,
  failure_message: 'The passkey step did not work.',
  ...over,
});
const info = (over: Record<string, unknown> = {}) => ({
  display_name: 'Alex Guest',
  email: 'alex@example.test',
  email_editable: false,
  password_hint: 'At least 15 characters.',
  methods: [offer('password', 'Set password'), offer('passkey', 'Use a passkey instead')],
  ...over,
});
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
async function shown(i: unknown): Promise<HTMLElement> {
  api.getSetupInfo.mockResolvedValue(i);
  const el = mountUi(Page);
  await vi.waitFor(() => expect(q(el, 'setup-form')).not.toBeNull());
  return el;
}
function type(el: HTMLElement, id: string, value: string): void {
  const input = q(el, id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

describe('setup page', () => {
  const left = vi.fn();
  beforeEach(() => {
    left.mockReset();
    nav.replaceState.mockReset();
    for (const f of Object.values(api)) f.mockReset();
    webauthn.startRegistration.mockReset();
    setNavigator(left, true);
  });
  afterEach(() => {
    setNavigator(null, true);
    document.head.querySelectorAll('meta[name="referrer"]').forEach((m) => m.remove());
  });

  it('reads the link once, then takes the token out of the address bar', async () => {
    await shown(info());
    expect(api.getSetupInfo.mock.calls[0]![0]).toBe('tok123');
    expect(nav.replaceState).toHaveBeenCalledTimes(1);
    expect(nav.replaceState.mock.calls[0]![0]).toBe('/setup');
    expect(String(nav.replaceState.mock.calls[0]![0])).not.toContain('tok123');
  });

  it('sends no referrer', async () => {
    await shown(info());
    expect(
      document.head.querySelector('meta[name="referrer"]')!.getAttribute('content'),
    ).toBe('no-referrer');
  });

  it('shows a skeleton while the link is read', () => {
    api.getSetupInfo.mockReturnValue(new Promise(() => undefined));
    const el = mountUi(Page);
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
  });

  it.each([
    ['expired', 410, 'This link has expired. Ask for a new one.'],
    ['used', 404, 'This link has already been used.'],
  ])(
    'a link that is %s shows the served sentence and a way to sign in',
    async (_n, code, message) => {
      api.getSetupInfo.mockRejectedValue(
        new ApiError(code, '/x', { detail: { error: 'setup_link_invalid', message } }),
      );
      const el = mountUi(Page);
      await vi.waitFor(() => expect(q(el, 'setup-link-refused')).not.toBeNull());
      expect(q(el, 'setup-link-refused')!.textContent).toContain(message);
      expect(el.querySelector('a[href="/login"]')).not.toBeNull();
      expect(q(el, 'setup-form')).toBeNull();
    },
  );

  it('a failure that is not the link shows a retry', async () => {
    api.getSetupInfo.mockRejectedValue(new ApiError(500, '/x', { detail: 'broke' }));
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'error-state')).not.toBeNull());
  });

  it('fixed email is read-only; an editable one is an input; paste and autocomplete are right', async () => {
    let el = await shown(info());
    expect((q(el, 'setup-email') as HTMLInputElement).readOnly).toBe(true);
    const password = q(el, 'setup-password') as HTMLInputElement;
    expect(password.getAttribute('autocomplete')).toBe('new-password');
    expect(el.textContent).toContain('At least 15 characters.');
    const paste = new Event('paste', { bubbles: true, cancelable: true });
    password.dispatchEvent(paste);
    expect(paste.defaultPrevented).toBe(false);

    el = await shown(info({ email_editable: true }));
    expect((q(el, 'setup-email') as HTMLInputElement).readOnly).toBe(false);
  });

  it('sets the password and goes to the app', async () => {
    api.setupWithPassword.mockResolvedValue({});
    const el = await shown(info({ email_editable: true }));
    type(el, 'setup-name', 'Alex G');
    type(el, 'setup-email', 'alex.g@example.test');
    type(el, 'setup-password', 'a long enough pass phrase');
    q(el, 'setup-submit')!.click();
    await vi.waitFor(() =>
      expect(api.setupWithPassword).toHaveBeenCalledWith('tok123', {
        display_name: 'Alex G',
        email: 'alex.g@example.test',
        password: 'a long enough pass phrase',
      }),
    );
    await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/'));
  });

  it('shows the served refusal of a password (too short, too common)', async () => {
    api.setupWithPassword.mockRejectedValue(
      new ApiError(422, '/x', {
        detail: { error: 'password_common', message: 'That password is too common.' },
      }),
    );
    const el = await shown(info());
    type(el, 'setup-password', 'password');
    q(el, 'setup-submit')!.click();
    await vi.waitFor(() =>
      expect(q(el, 'setup-error')!.textContent).toBe('That password is too common.'),
    );
    expect(left).not.toHaveBeenCalled();
  });

  it('a passkey registers through the browser and the link', async () => {
    const served = { flow_id: 'f9', options: { challenge: 'c' } };
    api.setupPasskeyOptions.mockResolvedValue(served);
    webauthn.startRegistration.mockResolvedValue({ id: 'new' });
    api.setupPasskeyVerify.mockResolvedValue({});
    const el = await shown(info());
    q(el, 'setup-passkey')!.click();
    await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/'));
    expect(webauthn.startRegistration).toHaveBeenCalledWith({
      optionsJSON: served.options,
    });
    expect(api.setupPasskeyVerify).toHaveBeenCalledWith('tok123', {
      flow_id: 'f9',
      credential: { id: 'new' },
      display_name: 'Alex Guest',
      email: null,
    });
  });

  it('a passkey with an editable empty email stops before the browser ceremony', async () => {
    const el = await shown(info({ email: null, email_editable: true }));
    q(el, 'setup-passkey')!.click();
    await new Promise((r) => setTimeout(r, 20));
    expect(webauthn.startRegistration).not.toHaveBeenCalled();
    expect(api.setupPasskeyOptions).not.toHaveBeenCalled();
  });

  it('a passkey sends the typed email when the link leaves it editable', async () => {
    api.setupPasskeyOptions.mockResolvedValue({ flow_id: 'f1', options: {} });
    webauthn.startRegistration.mockResolvedValue({ id: 'n' });
    api.setupPasskeyVerify.mockResolvedValue({});
    const el = await shown(info({ email: null, email_editable: true }));
    type(el, 'setup-email', 'me@example.test');
    q(el, 'setup-passkey')!.click();
    await vi.waitFor(() => expect(api.setupPasskeyVerify).toHaveBeenCalled());
    expect(api.setupPasskeyVerify.mock.calls[0]![1].email).toBe('me@example.test');
  });

  it('shows the served reason a way is off and cannot be used', async () => {
    const el = await shown(
      info({
        methods: [
          offer('password', 'Set password', {
            offered: false,
            reason: 'Passwords are off here.',
          }),
          offer('passkey', 'Use a passkey instead', {
            offered: false,
            reason: 'Passkeys need a secure address.',
          }),
        ],
      }),
    );
    expect(q(el, 'setup-password-reason')!.textContent).toContain('Passwords are off');
    expect(q(el, 'setup-passkey-reason')!.textContent).toContain('secure address');
    expect(q(el, 'setup-submit')!.hasAttribute('aria-disabled')).toBe(true);
    expect(q(el, 'setup-passkey')!.hasAttribute('aria-disabled')).toBe(true);
  });
});
