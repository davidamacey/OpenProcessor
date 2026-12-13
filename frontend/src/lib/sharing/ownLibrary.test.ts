import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ownLibraryReader } from './ownLibrary';

const fetchMock = vi.fn();
const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
const call = (n: number) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  return { url: new URL(url, 'http://x'), init: init ?? {} };
};

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
});

const tile = (id: string) => ({
  image_id: id,
  alt: `alt ${id}`,
  thumbnail_url: `/t/${id}`,
  aspect: 1.5,
  redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }],
  redact_pending: false,
});

describe('ownLibraryReader', () => {
  it('walks the months of the served prefix, newest first, one page per read', async () => {
    fetchMock
      .mockResolvedValueOnce(
        json({
          buckets: [
            { key: '2024-06', count: 2 },
            { key: '2024-05', count: 0 },
            { key: '2024-04', count: 1 },
          ],
        }),
      )
      .mockResolvedValueOnce(json({ photos: [tile('a'), tile('b')], next_cursor: null }))
      .mockResolvedValueOnce(json({ photos: [tile('c')], next_cursor: null }));
    const read = ownLibraryReader({ prefix: '/curation/projects/mine' });
    const first = await read(null, new AbortController().signal);
    expect(first.photos.map((p) => p.image_id)).toEqual(['a', 'b']);
    expect(first.photos[0]).toMatchObject({ alt: 'alt a', mark: null });
    // The picker draws what the server served to cover, so the reader carries it through.
    expect(first.photos[0]).toMatchObject({
      aspect: 1.5,
      redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }],
      redact_pending: false,
    });
    expect(first.next_cursor).not.toBeNull();
    const second = await read(first.next_cursor, new AbortController().signal);
    expect(second.photos.map((p) => p.image_id)).toEqual(['c']);
    expect(second.next_cursor).toBeNull();
    expect(call(0).url.pathname).toBe('/curation/projects/mine/library/timeline/buckets');
    expect(call(1).url.pathname).toBe('/curation/projects/mine/library/timeline/photos');
    expect(call(1).url.searchParams.get('bucket')).toBe('2024-06');
    expect(call(2).url.searchParams.get('bucket')).toBe('2024-04');
  });

  it('is empty, with no cursor, for a library without photos', async () => {
    fetchMock.mockResolvedValueOnce(json({ buckets: [] }));
    const read = ownLibraryReader({ prefix: '/curation/projects/mine' });
    expect(await read(null, new AbortController().signal)).toEqual({
      photos: [],
      next_cursor: null,
    });
  });
});
