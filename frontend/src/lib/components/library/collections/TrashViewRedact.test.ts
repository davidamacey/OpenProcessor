/**
 * The trash draws a trashed photo with the blur or cover the server served for it, and covers the
 * whole picture while the server says its boxes are pending.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import TrashView from './TrashView.svelte';

const listTrash = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  listTrash: (...a: unknown[]) => listTrash(...a),
  emptyTrash: vi.fn(),
  restorePhotos: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => ({ moveTracks: vi.fn(), moveVideos: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

laidOut();
beforeEach(() => listTrash.mockReset());

async function open(over: Record<string, unknown>): Promise<HTMLElement> {
  listTrash.mockResolvedValue({
    next_cursor: null,
    total: 1,
    total_capped: false,
    total_unknown: false,
    photos: [
      {
        image_id: 'p1',
        thumbnail_url: '/t/p1',
        alt: 'p1',
        days_left: 5,
        aspect: 1.5,
        redact: [],
        redact_pending: false,
        ...over,
      },
    ],
    tracks: [],
    n_tracks: 0,
    retention_days: 30,
  });
  const el = mountUi(TrashView);
  await settle();
  return el;
}

describe('TrashView redaction', () => {
  it('draws the served blur and cover over a trashed photo', async () => {
    const el = await open({
      redact: [
        { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] },
        { kind: 'plate', style: 'cover', box: [0.5, 0.5, 0.8, 0.7] },
      ],
    });
    expect(
      [...el.querySelectorAll('[data-testid=redact-box]')].map((e) =>
        e.getAttribute('data-style'),
      ),
    ).toEqual(['blur', 'cover']);
  });

  it('covers a trashed photo whose boxes are pending', async () => {
    const el = await open({ redact_pending: true });
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });
});
