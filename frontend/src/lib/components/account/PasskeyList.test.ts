import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { never, passkey, q, refusal, typeInto } from './testSupport';

const api = vi.hoisted(() => ({
  getAuthStatus: vi.fn(),
  listPasskeys: vi.fn(),
  passkeyRegisterOptions: vi.fn(),
  registerPasskey: vi.fn(),
  patchPasskey: vi.fn(),
  deletePasskey: vi.fn(),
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

import PasskeyList from './PasskeyList.svelte';

const SYNC_HELP = 'A passkey that is synced also works on your other devices.';
const page = (passkeys: unknown[]) => ({
  passkeys,
  next_cursor: null,
  sync_help: SYNC_HELP,
});
const status = (over: Record<string, unknown> = {}) => ({
  methods: [
    {
      method: 'passkey',
      label: 'Passkey',
      offered: true,
      reason_code: null,
      reason: null,
      button_text: null,
      failure_message: 'The passkey was not added. Try again.',
      ...over,
    },
  ],
});
const dangerConfirm = () =>
  document.querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!;

describe('PasskeyList', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    webauthn.startRegistration.mockReset();
    webauthn.browserSupportsWebAuthn.mockReturnValue(true);
    toastStore.toasts = [];
    api.getAuthStatus.mockResolvedValue(status());
  });

  it('loads, shows empty and failed states', async () => {
    api.listPasskeys.mockReturnValue(never());
    expect(
      mountUi(PasskeyList).querySelector('[role="status"][aria-label="Loading"]'),
    ).not.toBeNull();

    api.listPasskeys.mockResolvedValue(page([]));
    const empty = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(empty, 'empty-state')).not.toBeNull());

    api.listPasskeys.mockRejectedValue(new Error('nope'));
    const failed = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(failed, 'error-state')).not.toBeNull());
  });

  it('lists each passkey with the served words for how it is kept', async () => {
    api.listPasskeys.mockResolvedValue(page([passkey()]));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(el, 'passkey-p1')).not.toBeNull());
    expect(q(el, 'passkey-p1')!.textContent).toContain('Laptop');
    expect(q(el, 'passkey-p1')!.textContent).toContain('Synced across your devices');
  });

  it('shows the served help on synced passkeys beside the list', async () => {
    api.listPasskeys.mockResolvedValue(page([passkey()]));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(el, 'passkey-p1')).not.toBeNull());
    expect(q(el, 'passkey-sync-help')!.textContent).toContain(SYNC_HELP);
  });

  it('adds a passkey: served options to the browser, credential back, list reloaded', async () => {
    api.listPasskeys.mockResolvedValue(page([]));
    const served = { flow_id: 'f2', options: { challenge: 'c' } };
    api.passkeyRegisterOptions.mockResolvedValue(served);
    webauthn.startRegistration.mockResolvedValue({ id: 'new' });
    api.registerPasskey.mockResolvedValue(passkey());
    const el = mountUi(PasskeyList);
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.hasAttribute('disabled')).toBe(false),
    );
    q(el, 'passkey-add')!.click();
    await vi.waitFor(() =>
      expect(api.registerPasskey).toHaveBeenCalledWith({
        flow_id: 'f2',
        credential: { id: 'new' },
      }),
    );
    expect(webauthn.startRegistration).toHaveBeenCalledWith({
      optionsJSON: served.options,
    });
    await vi.waitFor(() => expect(api.listPasskeys).toHaveBeenCalledTimes(2));
    expect(toastStore.toasts.some((t) => t.text === 'Passkey added')).toBe(true);
  });

  it('closing the browser prompt adds nothing and says nothing', async () => {
    api.listPasskeys.mockResolvedValue(page([]));
    api.passkeyRegisterOptions.mockResolvedValue({ flow_id: 'f', options: {} });
    const closed = new Error('closed');
    closed.name = 'NotAllowedError';
    webauthn.startRegistration.mockRejectedValue(closed);
    const el = mountUi(PasskeyList);
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.hasAttribute('disabled')).toBe(false),
    );
    q(el, 'passkey-add')!.click();
    await vi.waitFor(() => expect(webauthn.startRegistration).toHaveBeenCalled());
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.hasAttribute('disabled')).toBe(false),
    );
    expect(api.registerPasskey).not.toHaveBeenCalled();
    expect(toastStore.toasts).toEqual([]);
  });

  it('another browser failure shows the served sentence', async () => {
    api.listPasskeys.mockResolvedValue(page([]));
    api.passkeyRegisterOptions.mockResolvedValue({ flow_id: 'f', options: {} });
    webauthn.startRegistration.mockRejectedValue(new Error('hardware'));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.hasAttribute('disabled')).toBe(false),
    );
    q(el, 'passkey-add')!.click();
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'The passkey was not added. Try again.',
      ),
    );
  });

  it('renames through a dialog', async () => {
    api.listPasskeys.mockResolvedValue(page([passkey()]));
    api.patchPasskey.mockResolvedValue(passkey({ name: 'Work laptop' }));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(el, 'passkey-p1')).not.toBeNull());
    q(el, 'passkey-p1')!
      .querySelector<HTMLButtonElement>('[aria-label="Rename Laptop"]')!
      .click();
    flushSync();
    typeInto(document.body, 'prompt-input', 'Work laptop');
    flushSync();
    document.querySelector<HTMLButtonElement>('[data-testid="prompt-confirm"]')!.click();
    await vi.waitFor(() =>
      expect(api.patchPasskey).toHaveBeenCalledWith('p1', { name: 'Work laptop' }),
    );
  });

  it('removes after a confirmation; the last way in refuses with the served sentence', async () => {
    api.listPasskeys.mockResolvedValue(page([passkey()]));
    api.deletePasskey.mockRejectedValue(
      refusal(409, 'last_sign_in_method', 'This is your only way to sign in.'),
    );
    const el = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(el, 'passkey-p1')).not.toBeNull());
    q(el, 'passkey-p1')!
      .querySelector<HTMLButtonElement>('[aria-label="Remove Laptop"]')!
      .click();
    flushSync();
    dangerConfirm().click();
    await vi.waitFor(() => expect(api.deletePasskey).toHaveBeenCalledWith('p1'));
    await vi.waitFor(() =>
      expect(toastStore.toasts.map((t) => t.text)).toContain(
        'This is your only way to sign in.',
      ),
    );
  });

  it('a browser without passkeys disables Add and says why from the served sentence', async () => {
    webauthn.browserSupportsWebAuthn.mockReturnValue(false);
    api.listPasskeys.mockResolvedValue(page([]));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() => expect(q(el, 'empty-state')).not.toBeNull());
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.getAttribute('title')).toBe(
        'The passkey was not added. Try again.',
      ),
    );
    expect(q(el, 'passkey-add')!.hasAttribute('aria-disabled')).toBe(true);
  });

  it('a server that cannot do passkeys disables Add with its served reason', async () => {
    api.getAuthStatus.mockResolvedValue(
      status({
        offered: false,
        reason_code: 'https_required',
        reason: 'Passkeys need this server to be opened over HTTPS.',
      }),
    );
    api.listPasskeys.mockResolvedValue(page([]));
    const el = mountUi(PasskeyList);
    await vi.waitFor(() =>
      expect(q(el, 'passkey-add')!.getAttribute('title')).toBe(
        'Passkeys need this server to be opened over HTTPS.',
      ),
    );
    expect(q(el, 'passkey-add')!.hasAttribute('aria-disabled')).toBe(true);
  });
});
