import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  dismissCalendarAlbum,
  getToday,
  markMemoryOpened,
  saveCalendarAlbum,
} from '$lib/api_libraryToday';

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
const L = '/curation/projects/holiday/library';

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('the day routes', () => {
  it('reads today and marks a memory opened', async () => {
    await getToday();
    await markMemoryOpened('m/1');
    expect(call(0).url.pathname).toBe(`${L}/today`);
    expect(call(1).url.pathname).toBe(`${L}/memories/m%2F1/opened`);
    expect(call(1).init.method).toBe('POST');
  });

  it('saves and dismisses an album suggestion by its own routes', async () => {
    await saveCalendarAlbum('a1');
    await dismissCalendarAlbum('a1');
    expect(call(0).url.pathname).toBe(`${L}/calendar/albums/a1/save`);
    expect(call(1).url.pathname).toBe(`${L}/calendar/albums/a1/dismiss`);
  });
});
