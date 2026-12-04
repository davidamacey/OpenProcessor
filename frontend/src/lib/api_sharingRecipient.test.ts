import { beforeEach, describe, expect, it, vi } from 'vitest';
import { uploadToSharedAlbum } from '$lib/api_sharingRecipient';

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

describe('uploadToSharedAlbum', () => {
  it('posts the files in the curation upload dialect to the share, never a project path', async () => {
    fetchMock.mockResolvedValueOnce(json({ status: 'success', results: [] }));
    const files = [new File(['x'], 'one.jpg'), new File(['y'], 'two.jpg')];
    await uploadToSharedAlbum('s/1', files);
    const { url, init } = call(0);
    expect(url.pathname).toBe('/curation/shared/albums/s%2F1/upload');
    expect(init.method).toBe('POST');
    const form = init.body as FormData;
    expect(form.getAll('images').map((f) => (f as File).name)).toEqual([
      'one.jpg',
      'two.jpg',
    ]);
    expect(JSON.parse(form.get('image_paths') as string)).toEqual(['one.jpg', 'two.jpg']);
  });

  it('reads the served answer: how many photos were accepted and the reasons of the refused', async () => {
    fetchMock.mockResolvedValueOnce(
      json({
        status: 'partial',
        results: [
          { status: 'success', error: null },
          { status: 'failed', error: 'Too big.' },
          { status: 'duplicate', error: null },
        ],
      }),
    );
    const out = await uploadToSharedAlbum('s1', [new File(['x'], 'a.jpg')]);
    expect(out).toEqual({ accepted: 2, refused: ['Too big.'] });
  });
});
