import { afterEach, describe, expect, it, vi } from 'vitest';
import { getPreviewBox, getPreviewUrl } from './api_cropRead';

describe('getPreviewUrl', () => {
  it('asks the preview route for the box alone, enlarged', () => {
    const url = new URL(getPreviewUrl('crop 1', 'tight'), 'http://x');
    expect(url.pathname).toMatch(/\/crops\/crop%201\/preview$/);
    expect(url.searchParams.get('pad')).toBe('0');
  });

  it('asks for the box with its surroundings in context mode', () => {
    const url = new URL(getPreviewUrl('c', 'context'), 'http://x');
    expect(url.searchParams.get('pad')).toBe('0.6');
  });

  it('never asks the server to draw the outline', () => {
    for (const mode of ['tight', 'context'] as const) {
      expect(
        new URL(getPreviewUrl('c', mode), 'http://x').searchParams.has('outline'),
      ).toBe(false);
    }
  });
});

describe('getPreviewBox', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('reads the box from the route with the same cut as the picture', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ box: [0.1, 0.2, 0.3, 0.4] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const box = await getPreviewBox('crop 1', 'context');

    expect(box).toEqual([0.1, 0.2, 0.3, 0.4]);
    const url = new URL(String(fetchMock.mock.calls[0][0]), 'http://x');
    expect(url.pathname).toMatch(/\/crops\/crop%201\/preview_box$/);
    expect(url.searchParams.get('pad')).toBe(
      new URL(getPreviewUrl('crop 1', 'context'), 'http://x').searchParams.get('pad'),
    );
  });
});
