import { afterEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/unsubscribe/tok123'), params: { token: 'tok123' } },
}));
vi.mock('$app/state', () => state);
const nav = vi.hoisted(() => ({ replaceState: vi.fn() }));
vi.mock('$app/navigation', () => nav);

const api = vi.hoisted(() => ({ getUnsubscribe: vi.fn(), postUnsubscribe: vi.fn() }));
vi.mock('$lib/api_sharing', async (orig) => ({
  ...(await orig<typeof import('$lib/api_sharing')>()),
  ...api,
}));

import Page from './+page.svelte';

const view = {
  kind: 'photos_added',
  label: 'When photos are added to an album shared with me',
  sentence: 'Stop emails about photos added to shared albums?',
};
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

afterEach(() => vi.clearAllMocks());

describe('the unsubscribe page', () => {
  it('shows what will be switched off and does nothing until the button is pressed', async () => {
    api.getUnsubscribe.mockResolvedValue(view);
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'unsubscribe-confirm')).not.toBeNull());
    expect(el.textContent).toContain(view.sentence);
    expect(api.getUnsubscribe).toHaveBeenCalledWith('tok123', expect.anything());
    expect(api.postUnsubscribe).not.toHaveBeenCalled();
  });

  it('posts once on the button and then says it is done', async () => {
    api.getUnsubscribe.mockResolvedValue(view);
    api.postUnsubscribe.mockResolvedValue(undefined);
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'unsubscribe-confirm')).not.toBeNull());
    q(el, 'unsubscribe-confirm')!.click();
    await vi.waitFor(() => expect(q(el, 'unsubscribe-done')).not.toBeNull());
    expect(api.postUnsubscribe).toHaveBeenCalledTimes(1);
    expect(api.postUnsubscribe).toHaveBeenCalledWith('tok123');
    expect(q(el, 'unsubscribe-confirm')).toBeNull();
  });

  it('says so when the post fails and lets the person try again', async () => {
    api.getUnsubscribe.mockResolvedValue(view);
    api.postUnsubscribe.mockRejectedValue(new Error('network down'));
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'unsubscribe-confirm')).not.toBeNull());
    q(el, 'unsubscribe-confirm')!.click();
    await vi.waitFor(() => expect(q(el, 'unsubscribe-failed')).not.toBeNull());
    expect(q(el, 'unsubscribe-done')).toBeNull();
    expect(q(el, 'unsubscribe-confirm')).not.toBeNull();
  });

  it('shows the refusal of an unknown link and offers no button', async () => {
    api.getUnsubscribe.mockRejectedValue(
      new ApiError(404, '/x', { detail: 'That link is not valid.' }),
    );
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'unsubscribe-refused')).not.toBeNull());
    expect(q(el, 'unsubscribe-confirm')).toBeNull();
  });
});
