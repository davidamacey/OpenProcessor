import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { linkView, sharedPhoto, sharedPhotos } from '$lib/test/fixtures/sharingLink';
import { stubCanvasLayout } from '$lib/test/canvasLayout';
import { mountUi } from '$lib/test/mountUi';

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

import LinkGate from './LinkGate.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function openGate(view = linkView(), photos = sharedPhotos()) {
  api.openLink.mockResolvedValue({
    link_id: 'l1',
    needs_password: false,
    title: view.title,
  });
  api.getLinkView.mockResolvedValue(view);
  api.getLinkPhotos.mockResolvedValue(photos);
}

// jsdom lays nothing out: the grid is given a 1,000 px width, read once when it is observed.
class Observer {
  constructor(private readonly callback: ResizeObserverCallback) {}
  observe(target: Element): void {
    this.callback(
      [
        {
          target,
          borderBoxSize: [{ inlineSize: 1000, blockSize: 800 }],
        } as unknown as ResizeObserverEntry,
      ],
      this as unknown as ResizeObserver,
    );
  }
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', Observer);
stubCanvasLayout(1000, 800);

describe('LinkGate', () => {
  it('opens a key link into the gallery: the served title, sentence and tiles', async () => {
    openGate();
    const onopened = vi.fn();
    const el = mountUi(LinkGate, { entry: { kind: 'key', key: 'k' }, onopened });
    await vi.waitFor(() => expect(q(el, 'link-gallery')).not.toBeNull());
    expect(onopened).toHaveBeenCalledWith('l1');
    expect(el.querySelector('h1')!.textContent).toBe('Portugal 2019');
    expect(el.textContent).toContain(
      'Shared by Sam. This link works until December 31, 2026.',
    );
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=link-photo]').length).toBe(2),
    );
    // A guest can make the tiles bigger or smaller for this visit.
    expect(q(el, 'tile-size')).not.toBeNull();
    // Pictures come from the served addresses only.
    const srcs = [...el.querySelectorAll('[data-testid=link-photo] img')].map((i) =>
      i.getAttribute('src'),
    );
    expect(srcs).toEqual([
      '/served/l1/photos/p1/thumbnail',
      '/served/l1/photos/p2/thumbnail',
    ]);
  });

  it('gives each photo tile a tooltip with the words of its name', async () => {
    openGate();
    const el = mountUi(LinkGate, { entry: { kind: 'key', key: 'k' }, onopened: vi.fn() });
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=link-photo]').length).toBe(2),
    );
    for (const tile of el.querySelectorAll('[data-testid=link-photo]')) {
      expect(tile.getAttribute('title')).toBe(tile.getAttribute('aria-label'));
      expect(tile.getAttribute('title')).toMatch(/^Photo taken /);
    }
  });

  it('has no app chrome: no navigation, no sidebar, no link out of the page', async () => {
    openGate();
    const el = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(el, 'link-gallery')).not.toBeNull());
    expect(el.querySelector('nav, aside')).toBeNull();
    expect(
      [...el.querySelectorAll('a')].filter((a) =>
        a.getAttribute('href')?.startsWith('/p/'),
      ),
    ).toEqual([]);
  });

  it('shows the served sentence of a refused link and no photo', async () => {
    api.getLinkView.mockRejectedValue(
      new ApiError(404, '/x', { detail: 'Open the link you were sent again.' }),
    );
    const el = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(el, 'link-refusal')).not.toBeNull());
    expect(q(el, 'link-refusal')!.textContent!.trim()).toBe(
      'Open the link you were sent again.',
    );
    expect(el.querySelector('h1')!.textContent).toBe('This link cannot be opened');
  });

  it('goes through the password step to the gallery', async () => {
    openGate();
    api.openLink.mockResolvedValue({ link_id: 'l1', needs_password: true, title: null });
    api.sendLinkPassword.mockResolvedValue({
      link_id: 'l1',
      needs_password: false,
      title: 'P',
    });
    const el = mountUi(LinkGate, { entry: { kind: 'slug', slug: 'portugal-2019' } });
    await vi.waitFor(() => expect(q(el, 'link-password-form')).not.toBeNull());
    expect(el.querySelector('h1')!.textContent).toBe('This link needs a password');
    const input = q(el, 'link-password') as HTMLInputElement;
    input.value = 'pw';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    q(el, 'link-password-form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    await vi.waitFor(() => expect(q(el, 'link-gallery')).not.toBeNull());
  });

  it('offers Download all only when the link allows downloads, and Add photos only when it takes uploads', async () => {
    openGate(linkView({ allow_download: false, can_zip: false, allow_upload: false }));
    const plain = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(plain, 'link-gallery')).not.toBeNull());
    expect(q(plain, 'zip-start')).toBeNull();
    expect(q(plain, 'link-add')).toBeNull();

    openGate(linkView({ allow_upload: true }));
    const full = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(full, 'zip-start')).not.toBeNull());
    expect(q(full, 'link-add')).not.toBeNull();
  });

  it('says why the gallery is empty and keeps Retry for a failed read', async () => {
    openGate(linkView({ n_photos: 0 }), sharedPhotos([]));
    const empty = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(empty, 'empty-state')).not.toBeNull());

    openGate();
    api.getLinkPhotos.mockRejectedValue(
      new ApiError(500, '/x', { detail: 'The photos could not be read.' }),
    );
    const failed = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(failed, 'error-state')).not.toBeNull());
    expect(q(failed, 'error-state-message')!.textContent).toContain('could not be read');
  });

  it('opens the viewer on a tile', async () => {
    openGate(linkView(), sharedPhotos([sharedPhoto('p1')]));
    api.getLinkPhoto.mockResolvedValue({
      ...sharedPhoto('p1'),
      place: null,
      position: null,
      camera: null,
      lens: null,
      exposure: null,
      file_name: null,
      people: [],
      can_download: true,
      can_comment: false,
    });
    const el = mountUi(LinkGate, { entry: { kind: 'resume', linkId: 'l1' } });
    await vi.waitFor(() => expect(q(el, 'link-photo')).not.toBeNull());
    q(el, 'link-photo')!.click();
    flushSync();
    expect(document.querySelector('[data-testid=link-viewer]')).not.toBeNull();
  });
});
