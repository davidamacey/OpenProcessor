import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { photoDetail, sharedPhoto } from '$lib/test/fixtures/sharingLink';

const api = vi.hoisted(() => ({
  getLinkPhoto: vi.fn(),
  getSharedVideoPlayback: vi.fn(),
}));
vi.mock('$lib/api_sharing', () => api);

import LinkViewer from './LinkViewer.svelte';

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const photos = [sharedPhoto('p1'), sharedPhoto('p2')];

function open(index = 0, onindex = vi.fn(), details = false) {
  mountUi(LinkViewer, { linkId: 'l1', photos, index, onindex, onclose: vi.fn() });
  // A phone's viewer starts with the details closed; one press opens them.
  if (details) q('link-viewer-details-toggle')!.click();
  return onindex;
}

describe('LinkViewer', () => {
  it('shows the served preview and only the served details', async () => {
    api.getLinkPhoto.mockResolvedValue(photoDetail('p1'));
    open(0, vi.fn(), true);
    expect(q('link-viewer-image')!.getAttribute('src')).toBe(
      '/served/l1/photos/p1/preview',
    );
    await vi.waitFor(() =>
      expect(q('link-viewer-details')!.textContent).toContain('Lisbon'),
    );
    const text = q('link-viewer-details')!.textContent!;
    expect(text).toContain('Canon EOS R6');
    expect(text).toContain('38.72, -9.14');
    // The lens and the file name were not served: no row, no placeholder.
    expect(text).not.toContain('Lens');
    expect(text).not.toContain('File');
  });

  it('offers Download only when the answer allows it, at the served address', async () => {
    api.getLinkPhoto.mockResolvedValue(photoDetail('p1'));
    open();
    await vi.waitFor(() => expect(q('link-viewer-download')).not.toBeNull());
    expect(q('link-viewer-download')!.getAttribute('href')).toBe(
      '/served/l1/photos/p1/download',
    );
  });

  it('has no Download when the answer does not allow it', async () => {
    api.getLinkPhoto.mockResolvedValue(
      photoDetail('p1', { can_download: false, download_url: null }),
    );
    open(0, vi.fn(), true);
    await vi.waitFor(() =>
      expect(q('link-viewer-details')!.textContent).toContain('Lisbon'),
    );
    expect(q('link-viewer-download')).toBeNull();
  });

  it('draws the served people names as text, never as markup', async () => {
    api.getLinkPhoto.mockResolvedValue(
      photoDetail('p1', { people: [{ name: '<img src=x onerror=alert(1)>' }] }),
    );
    open(0, vi.fn(), true);
    await vi.waitFor(() =>
      expect(q('link-viewer-details')!.textContent).toContain('<img'),
    );
    expect(q('link-viewer-details')!.querySelector('img')).toBeNull();
  });

  it('steps with the buttons and the arrow keys, and stops at the ends', async () => {
    api.getLinkPhoto.mockResolvedValue(photoDetail('p1'));
    const onindex = open(0);
    expect((q('link-viewer-prev') as HTMLButtonElement).disabled).toBe(true);
    q('link-viewer-next')!.click();
    expect(onindex).toHaveBeenCalledWith(1);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    expect(onindex).toHaveBeenCalledTimes(2);
  });

  it('plays a video in the video component, with its served download address', async () => {
    api.getLinkPhoto.mockResolvedValue(photoDetail('v1'));
    api.getSharedVideoPlayback.mockResolvedValue({
      state: 'preparing',
      file_url: null,
      poster_url: '/served/l1/photos/v1/preview',
      duration_s: 5,
      width: 1920,
      height: 1080,
      mime: null,
      words: 'Covering faces and plates.',
      retry_after_s: 60,
    });
    mountUi(LinkViewer, {
      linkId: 'l1',
      photos: [
        sharedPhoto('v1', {
          media_kind: 'video',
          playback_url: '/curation/s/l1/videos/v1/playback',
          download_url: '/curation/s/l1/videos/v1/download',
        }),
      ],
      index: 0,
      onindex: vi.fn(),
      onclose: vi.fn(),
    });
    await vi.waitFor(() => expect(q('shared-video-preparing')).not.toBeNull());
    expect(q('shared-video-download')!.getAttribute('href')).toBe(
      '/curation/s/l1/videos/v1/download',
    );
    expect(q('link-viewer-image')).toBeNull();
  });

  it('draws the placeholder for a picture_pending photo', () => {
    api.getLinkPhoto.mockResolvedValue(photoDetail('p1'));
    mountUi(LinkViewer, {
      linkId: 'l1',
      photos: [sharedPhoto('p1', { picture_pending: true })],
      index: 0,
      onindex: vi.fn(),
      onclose: vi.fn(),
    });
    expect(q('picture-placeholder')).not.toBeNull();
  });
});
