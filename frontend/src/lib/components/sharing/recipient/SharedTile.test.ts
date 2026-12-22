import { describe, expect, it, vi } from 'vitest';
import { sharedPhoto } from '$lib/test/fixtures/sharingRecipient';
import { mountUi } from '$lib/test/mountUi';
import SharedTile from './SharedTile.svelte';

const box = { top: 0, left: 0, width: 200, height: 150 };
const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function tile(over = {}) {
  mountUi(SharedTile, {
    photo: sharedPhoto('p1', over),
    box,
    mode: 'view',
    selected: false,
    onopen: vi.fn(),
  });
}

describe('SharedTile', () => {
  it('draws the placeholder for a picture_pending item and no image request', () => {
    tile({ picture_pending: true });
    expect(q('picture-placeholder')).not.toBeNull();
    expect(document.querySelector('img')).toBeNull();
  });

  it('draws the placeholder when the thumbnail answers an error', () => {
    tile();
    document.querySelector('img')!.dispatchEvent(new Event('error'));
    return vi.waitFor(() => expect(q('picture-placeholder')).not.toBeNull());
  });

  it('marks a video with its served length', () => {
    tile({ media_kind: 'video', duration_s: 65, playback_url: '/x/playback' });
    expect(q('video-badge')!.textContent).toContain('1m 05s');
    expect(q('shared-photo')!.getAttribute('aria-label')).toContain('Video');
  });

  it('stacks the video length above the name of who added it, so neither covers the other', () => {
    tile({
      media_kind: 'video',
      duration_s: 65,
      added_by: { kind: 'guest', name: 'Gran' },
    });
    const length = q('video-badge')!;
    const name = q('added-by')!;
    expect(length.parentElement).toBe(name.parentElement);
    expect(length.parentElement!.className).toContain('flex-col');
    expect(length.compareDocumentPosition(name)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
  });
});
