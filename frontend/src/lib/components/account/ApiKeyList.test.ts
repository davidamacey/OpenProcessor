import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { apiKey, keyPage, never, q, reauthRequired, typeInto } from './testSupport';

const api = vi.hoisted(() => ({
  listApiKeys: vi.fn(),
  createApiKey: vi.fn(),
  revokeApiKey: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

import ApiKeyList from './ApiKeyList.svelte';
import { stepUp } from './stepUp.svelte';

const SECRET = `op_abcd1234_${'x'.repeat(40)}`;
const created = () => ({
  key: apiKey({ id: 'k2', name: 'New key' }),
  secret: SECRET,
  warning: 'Copy this key now. It will not be shown again.',
});
const open = async (): Promise<HTMLElement> => {
  const el = mountUi(ApiKeyList);
  await vi.waitFor(() =>
    expect(q(el, 'api-key-new')!.hasAttribute('disabled')).toBe(false),
  );
  return el;
};
const dialogs = () => document.querySelectorAll('[role="dialog"]');

describe('ApiKeyList', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    toastStore.toasts = [];
  });

  it('loading, empty, failed and full', async () => {
    api.listApiKeys.mockReturnValue(never());
    expect(
      mountUi(ApiKeyList).querySelector('[role="status"][aria-label="Loading"]'),
    ).not.toBeNull();

    api.listApiKeys.mockResolvedValue(keyPage([]));
    const empty = mountUi(ApiKeyList);
    await vi.waitFor(() => expect(q(empty, 'empty-state')).not.toBeNull());

    api.listApiKeys.mockRejectedValue(new Error('no'));
    const failed = mountUi(ApiKeyList);
    await vi.waitFor(() => expect(q(failed, 'error-state')).not.toBeNull());

    api.listApiKeys.mockResolvedValue(keyPage([apiKey()]));
    const full = mountUi(ApiKeyList);
    await vi.waitFor(() => expect(q(full, 'api-key-k1')).not.toBeNull());
    expect(q(full, 'api-key-k1')!.textContent).toContain('abcd1234');
    expect(q(full, 'api-key-k1')!.textContent).toContain('Read photos');
    expect(q(full, 'api-key-k1')!.textContent).not.toContain('xxxx');
  });

  it('offers exactly the served scopes and libraries; Create waits for a name and a scope', async () => {
    api.listApiKeys.mockResolvedValue(keyPage([]));
    const el = await open();
    q(el, 'api-key-new')!.click();
    flushSync();
    const boxes = [
      ...document.querySelectorAll<HTMLInputElement>('[data-testid^="api-key-scope-"]'),
    ];
    expect(boxes.map((b) => b.value)).toEqual(['library.read', 'upload']);
    expect(document.body.textContent).toContain('See and download your photos.');
    const options = [...q(document.body, 'api-key-library')!.querySelectorAll('option')];
    expect(options.map((o) => o.textContent)).toEqual([
      'All my libraries',
      'Family photos',
    ]);
    expect(q(document.body, 'api-key-create')!.hasAttribute('aria-disabled')).toBe(true);
    typeInto(document.body, 'api-key-name', 'My key');
    flushSync();
    // A name alone is not enough: the key needs at least one permission.
    expect(q(document.body, 'api-key-create')!.getAttribute('title')).toBe(
      'Choose at least one permission',
    );
    expect(q(document.body, 'api-key-create')!.hasAttribute('aria-disabled')).toBe(true);
    boxes[0]!.click();
    flushSync();
    expect(q(document.body, 'api-key-create')!.hasAttribute('aria-disabled')).toBe(false);
  });

  it('creates a key after a fresh proof, shows the secret once with its warning and then drops it', async () => {
    api.listApiKeys.mockResolvedValue(keyPage([]));
    api.createApiKey.mockRejectedValueOnce(reauthRequired()).mockResolvedValue(created());
    const el = await open();
    q(el, 'api-key-new')!.click();
    flushSync();
    typeInto(document.body, 'api-key-name', 'New key');
    const box = q(document.body, 'api-key-scope-library.read') as HTMLInputElement;
    box.click();
    (q(document.body, 'api-key-library') as HTMLSelectElement).value = 'lib-1';
    q(document.body, 'api-key-library')!.dispatchEvent(
      new Event('change', { bubbles: true }),
    );
    typeInto(document.body, 'api-key-expires', '2099-01-31');
    flushSync();
    q(document.body, 'api-key-create')!.click();
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await vi.waitFor(() => expect(q(document.body, 'api-key-secret')).not.toBeNull());

    expect(api.createApiKey).toHaveBeenCalledTimes(2);
    const sent = api.createApiKey.mock.calls[1]![0];
    expect(sent.name).toBe('New key');
    expect(sent.scopes).toEqual(['library.read']);
    expect(sent.project_id).toBe('lib-1');
    // The last day counts to its end in the person's own time zone.
    expect(sent.expires_at).toBe(new Date('2099-01-31T23:59:59').toISOString());
    expect(q(document.body, 'api-key-secret')!.textContent!.trim()).toBe(SECRET);
    expect(q(document.body, 'api-key-warning')!.textContent).toContain(
      'will not be shown again',
    );

    q(document.body, 'api-key-done')!.click();
    await vi.waitFor(() => expect(dialogs().length).toBe(0));
    // Nothing keeps the secret: not the page, not the toasts, not the list the page holds.
    expect(document.body.textContent).not.toContain(SECRET);
    expect(JSON.stringify(toastStore.toasts)).not.toContain(SECRET);
    expect(JSON.stringify(api.listApiKeys.mock.results)).not.toContain(SECRET);
  });

  it('Copy puts the secret on the clipboard', async () => {
    api.listApiKeys.mockResolvedValue(keyPage([]));
    api.createApiKey.mockResolvedValue(created());
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } });
    const el = await open();
    q(el, 'api-key-new')!.click();
    flushSync();
    typeInto(document.body, 'api-key-name', 'New key');
    (q(document.body, 'api-key-scope-upload') as HTMLInputElement).click();
    flushSync();
    q(document.body, 'api-key-create')!.click();
    await vi.waitFor(() => expect(q(document.body, 'api-key-copy')).not.toBeNull());
    q(document.body, 'api-key-copy')!.click();
    await vi.waitFor(() => expect(writeText).toHaveBeenCalledWith(SECRET));
    vi.unstubAllGlobals();
  });

  it('revokes after one confirmation that names the key', async () => {
    api.listApiKeys.mockResolvedValue(keyPage([apiKey()]));
    api.revokeApiKey.mockResolvedValue(undefined);
    const el = mountUi(ApiKeyList);
    await vi.waitFor(() => expect(q(el, 'api-key-k1')).not.toBeNull());
    q(el, 'api-key-k1')!
      .querySelector<HTMLButtonElement>('[data-testid="api-key-revoke"]')!
      .click();
    flushSync();
    expect(document.body.textContent).toContain(
      'Anything using Backup script stops working',
    );
    document
      .querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!
      .click();
    await vi.waitFor(() => expect(api.revokeApiKey).toHaveBeenCalledWith('k1'));
    await vi.waitFor(() => expect(api.listApiKeys).toHaveBeenCalledTimes(2));
  });
});
