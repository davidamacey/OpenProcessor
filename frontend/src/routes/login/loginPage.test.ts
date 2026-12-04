import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/login'), params: {} },
}));
vi.mock('$app/state', () => state);

const api = vi.hoisted(() => ({
  getAuthStatus: vi.fn(),
  login: vi.fn(),
  passkeySignInOptions: vi.fn(),
  passkeySignInVerify: vi.fn(),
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
const status = (over: Record<string, unknown> = {}) => ({
  setup_required: false,
  setup_message: null,
  messages: {},
  account_help: 'No account yet? Ask the person who runs this server.',
  methods: [
    offer('password', 'Sign in'),
    offer('passkey', 'Sign in with a passkey'),
    offer('oidc', 'Sign in with the household provider', {
      offered: false,
      reason: 'A sign-in provider has not been set up on this server.',
    }),
  ],
  ...over,
});
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
async function shown(status_: unknown, url = 'http://x/login'): Promise<HTMLElement> {
  state.page.url = new URL(url);
  api.getAuthStatus.mockResolvedValue(status_);
  const el = mountUi(Page);
  await vi.waitFor(() =>
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).toBeNull(),
  );
  return el;
}
async function type(el: HTMLElement, id: string, value: string): Promise<void> {
  const input = q(el, id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

describe('sign-in page', () => {
  const left = vi.fn();
  beforeEach(() => {
    left.mockReset();
    for (const f of Object.values(api)) f.mockReset();
    webauthn.startAuthentication.mockReset();
    webauthn.browserSupportsWebAuthn.mockReturnValue(true);
    setNavigator(left, true);
  });
  afterEach(() => setNavigator(null, true));

  it('shows a skeleton while the status loads', () => {
    api.getAuthStatus.mockReturnValue(new Promise(() => undefined));
    const el = mountUi(Page);
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
    expect(q(el, 'password-form')).toBeNull();
  });

  it('shows the failed read with a retry', async () => {
    api.getAuthStatus.mockRejectedValue(new ApiError(500, '/x', { detail: 'broke' }));
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'error-state')).not.toBeNull());
    api.getAuthStatus.mockResolvedValue(status());
    el.querySelector<HTMLButtonElement>('[data-testid="error-state"] button')!.click();
    await vi.waitFor(() => expect(q(el, 'password-form')).not.toBeNull());
  });

  it('a server not set up shows only the served sentence', async () => {
    const el = await shown(
      status({
        setup_required: true,
        setup_message: 'Run the setup command on the server.',
      }),
    );
    expect(q(el, 'setup-required')!.textContent).toContain('Run the setup command');
    expect(q(el, 'password-form')).toBeNull();
    expect(q(el, 'signin-passkey')).toBeNull();
  });

  it('shows each way as served, with the reason a way is off', async () => {
    const el = await shown(status());
    expect(q(el, 'signin-submit')!.textContent).toContain('Sign in');
    expect(q(el, 'signin-passkey')!.textContent).toContain('Sign in with a passkey');
    expect(q(el, 'signin-oidc')!.textContent).toContain('household provider');
    expect(q(el, 'signin-oidc')!.hasAttribute('aria-disabled')).toBe(true);
    expect(q(el, 'signin-oidc-reason')!.textContent).toContain('has not been set up');
  });

  it('says who to ask for an account, in the served words', async () => {
    const el = await shown(status());
    expect(q(el, 'signin-help')!.textContent).toBe(
      'No account yet? Ask the person who runs this server.',
    );
  });

  it('a provider that is on is a link to the API route, carrying where to return', async () => {
    const el = await shown(
      status({
        methods: [offer('oidc', 'Sign in with the household provider')],
      }),
      'http://x/login?return_to=%2Fp%2Fdefault%2Fdashboard',
    );
    const a = q(el, 'signin-oidc') as HTMLAnchorElement;
    expect(a.getAttribute('href')).toBe(
      '/curation/auth/oidc/start?return_to=%2Fp%2Fdefault%2Fdashboard',
    );
  });

  it('shows the served reason a password is off (https_required) and cannot be sent', async () => {
    const el = await shown(
      status({
        methods: [
          offer('password', 'Sign in', {
            offered: false,
            reason: 'Open this server over HTTPS to sign in.',
          }),
        ],
      }),
    );
    expect(q(el, 'signin-password-reason')!.textContent).toContain('over HTTPS');
    expect(q(el, 'signin-submit')!.hasAttribute('aria-disabled')).toBe(true);
  });

  it('password fields allow paste and carry the autocomplete values of a password manager', async () => {
    const el = await shown(status());
    expect(q(el, 'signin-email')!.getAttribute('autocomplete')).toBe('username');
    const password = q(el, 'signin-password') as HTMLInputElement;
    expect(password.getAttribute('autocomplete')).toBe('current-password');
    expect(password.type).toBe('password');
    const paste = new Event('paste', { bubbles: true, cancelable: true });
    password.dispatchEvent(paste);
    expect(paste.defaultPrevented).toBe(false);
  });

  it('Sign in is not greyed out for empty fields: the browser asks for them (required)', async () => {
    const el = await shown(status());
    expect(q(el, 'signin-submit')!.hasAttribute('aria-disabled')).toBe(false);
    expect(q(el, 'signin-submit')!.hasAttribute('disabled')).toBe(false);
    expect((q(el, 'signin-email') as HTMLInputElement).required).toBe(true);
    expect((q(el, 'signin-password') as HTMLInputElement).required).toBe(true);
  });

  it('signs in with a password and goes to where the person was', async () => {
    api.login.mockResolvedValue({});
    const el = await shown(
      status(),
      'http://x/login?return_to=%2Fp%2Fdefault%2Fdashboard',
    );
    await type(el, 'signin-email', 'sam@example.test');
    await type(el, 'signin-password', 'a long enough pass phrase');
    q(el, 'signin-submit')!.click();
    await vi.waitFor(() =>
      expect(api.login).toHaveBeenCalledWith({
        email: 'sam@example.test',
        password: 'a long enough pass phrase',
      }),
    );
    await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/p/default/dashboard'));
  });

  it('never follows a return_to that leaves the app', async () => {
    api.login.mockResolvedValue({});
    const el = await shown(status(), 'http://x/login?return_to=%2F%2Fevil.test');
    await type(el, 'signin-email', 'a@b.test');
    await type(el, 'signin-password', 'x');
    q(el, 'signin-submit')!.click();
    await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/'));
  });

  it.each([
    ['login_failed', 401, 'That email and password do not match.'],
    ['too_many_attempts', 429, 'Too many attempts. Try again in 60 seconds.'],
    ['sign_in_busy', 503, 'Sign-in is busy. Try again in a moment.'],
    ['passkey_required', 401, 'This account signs in with a passkey.'],
  ])(
    'shows the served sentence of %s and stays on the page',
    async (code, status_, message) => {
      api.login.mockRejectedValue(
        new ApiError(status_, '/x', { detail: { error: code, message } }),
      );
      const el = await shown(status());
      await type(el, 'signin-email', 'a@b.test');
      await type(el, 'signin-password', 'x');
      q(el, 'signin-submit')!.click();
      await vi.waitFor(() => expect(q(el, 'signin-error')!.textContent).toBe(message));
      expect(left).not.toHaveBeenCalled();
    },
  );

  it('shows the served sentence for the error a provider return carries', async () => {
    const el = await shown(
      status({ messages: { oidc_failed: 'The provider did not sign you in.' } }),
      'http://x/login?error=oidc_failed',
    );
    expect(q(el, 'signin-arrived-error')!.textContent).toContain('did not sign you in');
  });

  describe('passkey', () => {
    const served = { flow_id: 'f1', options: { challenge: 'abc' } };
    it('asks the browser with the served options and sends the credential back', async () => {
      api.passkeySignInOptions.mockResolvedValue(served);
      webauthn.startAuthentication.mockResolvedValue({ id: 'cred' });
      api.passkeySignInVerify.mockResolvedValue({});
      const el = await shown(status());
      q(el, 'signin-passkey')!.click();
      await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/'));
      expect(webauthn.startAuthentication).toHaveBeenCalledWith({
        optionsJSON: served.options,
      });
      expect(api.passkeySignInVerify).toHaveBeenCalledWith({
        flow_id: 'f1',
        credential: { id: 'cred' },
      });
    });

    it('closing the browser prompt is not an error', async () => {
      api.passkeySignInOptions.mockResolvedValue(served);
      const cancelled = new Error('closed');
      cancelled.name = 'NotAllowedError';
      webauthn.startAuthentication.mockRejectedValue(cancelled);
      const el = await shown(status());
      q(el, 'signin-passkey')!.click();
      await vi.waitFor(() => expect(webauthn.startAuthentication).toHaveBeenCalled());
      await vi.waitFor(() =>
        expect(q(el, 'signin-passkey')!.hasAttribute('disabled')).toBe(false),
      );
      expect(q(el, 'signin-error')).toBeNull();
    });

    it('another browser failure shows the served failure sentence', async () => {
      api.passkeySignInOptions.mockResolvedValue(served);
      webauthn.startAuthentication.mockRejectedValue(new Error('hardware'));
      const el = await shown(status());
      q(el, 'signin-passkey')!.click();
      await vi.waitFor(() =>
        expect(q(el, 'signin-error')!.textContent).toBe('The passkey step did not work.'),
      );
    });

    it('a browser without passkeys says why from the served sentence', async () => {
      webauthn.browserSupportsWebAuthn.mockReturnValue(false);
      const el = await shown(status());
      expect(q(el, 'signin-passkey')!.hasAttribute('aria-disabled')).toBe(true);
      expect(q(el, 'signin-passkey-reason')!.textContent).toContain('did not work');
    });
  });
});
