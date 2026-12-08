/**
 * The page of an opaque link: the key is read from the address fragment, posted once in a body,
 * and the address is replaced (no key in it, no key in a later history entry) the moment the
 * server answers. A key never travels in a path or query.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { linkView, sharedPhotos } from '$lib/test/fixtures/sharingLink';
import { stubCanvasLayout } from '$lib/test/canvasLayout';
import { mountUi } from '$lib/test/mountUi';

const nav = vi.hoisted(() => ({ goto: vi.fn() }));
vi.mock('$app/navigation', () => nav);
const api = vi.hoisted(() => ({
  openLink: vi.fn(),
  sendLinkPassword: vi.fn(),
  getLinkView: vi.fn(),
  getLinkPhotos: vi.fn(),
  getLinkPhoto: vi.fn(),
  putGuestName: vi.fn(),
  startLinkZip: vi.fn(),
  getLinkZip: vi.fn(),
}));
vi.mock('$lib/api_sharing', () => api);

import Page from './+page.svelte';

// jsdom lays nothing out: the grid is given a width when it is observed.
class Observer {
  observe(target: Element): void {
    void target;
  }
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', Observer);
stubCanvasLayout(1000, 800);

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('/s', () => {
  beforeEach(() => {
    for (const fn of [...Object.values(api), nav.goto]) fn.mockReset();
    api.openLink.mockResolvedValue({ link_id: 'l1', needs_password: false, title: 'P' });
    api.getLinkView.mockResolvedValue(linkView());
    api.getLinkPhotos.mockResolvedValue(sharedPhotos());
  });
  afterEach(() => window.history.replaceState(null, '', '/'));

  it('posts the key from the fragment once, then replaces the address with the visit path', async () => {
    window.history.replaceState(null, '', '/s/#the-key-0123');
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'link-gallery')).not.toBeNull());
    expect(api.openLink).toHaveBeenCalledTimes(1);
    expect(api.openLink).toHaveBeenCalledWith({ key: 'the-key-0123', slug: null });
    expect(nav.goto).toHaveBeenCalledWith('/s/l/l1', { shallow: true, replace: true });
    // Nothing else that was called carries the key.
    const calls = JSON.stringify(
      [api.getLinkView, api.getLinkPhotos].flatMap((f) => f.mock.calls),
    );
    expect(calls).not.toContain('the-key-0123');
  });

  it('says so when the address has no key, and posts nothing', () => {
    window.history.replaceState(null, '', '/s/');
    const el = mountUi(Page);
    expect(q(el, 'link-no-key')).not.toBeNull();
    expect(api.openLink).not.toHaveBeenCalled();
  });

  it('keeps the address when the server refuses the key', async () => {
    const { ApiError } = await import('$lib/api_errors');
    api.openLink.mockRejectedValue(new ApiError(404, '/x', { detail: 'Not found.' }));
    window.history.replaceState(null, '', '/s/#bad-key');
    const el = mountUi(Page);
    await vi.waitFor(() => expect(q(el, 'link-refusal')).not.toBeNull());
    expect(nav.goto).not.toHaveBeenCalled();
  });
});
