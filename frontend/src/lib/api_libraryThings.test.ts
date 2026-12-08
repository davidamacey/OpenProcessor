import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  THINGS_PAGE_LIMIT,
  THING_PHOTOS_LIMIT,
  getPhotoThings,
  getThing,
  getThingPhotos,
  getThings,
  getThingsStatus,
  removeThingFromPhoto,
} from '$lib/api_libraryThings';

const fetchMock = vi.fn();
const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  return { url: new URL(url, 'http://x'), init: init ?? {} };
};

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('things routes', () => {
  it('reads the page of things with its cursor and limit, and the status', async () => {
    await getThings({ cursor: 'c2' });
    await getThingsStatus();
    const first = call(0);
    expect(first.url.pathname).toBe('/curation/projects/holiday/library/meanings');
    expect(first.url.searchParams.get('cursor')).toBe('c2');
    expect(first.url.searchParams.get('limit')).toBe(String(THINGS_PAGE_LIMIT));
    expect(first.url.searchParams.has('kind')).toBe(false);
    expect(call(1).url.pathname).toBe(
      '/curation/projects/holiday/library/meanings/status',
    );
  });

  it('reads one thing by its id', async () => {
    await getThing('m 1');
    expect(call().url.pathname).toBe('/curation/projects/holiday/library/meanings/m%201');
  });

  it('reads the photos of one thing by its id, paged by the served cursor', async () => {
    await getThingPhotos('m 1', { cursor: null });
    const { url } = call();
    expect(url.pathname).toBe('/curation/projects/holiday/library/meanings/m%201/photos');
    expect(url.searchParams.has('cursor')).toBe(false);
    expect(url.searchParams.get('limit')).toBe(String(THING_PHOTOS_LIMIT));
  });

  it('reads the things of one photo', async () => {
    await getPhotoThings('p 1');
    expect(call().url.pathname).toBe(
      '/curation/projects/holiday/library/photos/p%201/meanings',
    );
  });

  it('removes one match with a DELETE and answers the operation to undo', async () => {
    fetchMock.mockImplementation(() =>
      Promise.resolve(
        json({ dry_run: false, n_photos: 1, changes: {}, op_id: 'op-9', job_id: null }),
      ),
    );
    const res = await removeThingFromPhoto('m1', 'p1');
    const { url, init } = call();
    expect(url.pathname).toBe('/curation/projects/holiday/library/meanings/m1/photos/p1');
    expect(init.method).toBe('DELETE');
    expect(res.op_id).toBe('op-9');
  });
});
