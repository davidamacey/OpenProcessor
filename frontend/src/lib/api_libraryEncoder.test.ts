import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { getLibraryEncoder, reEmbedLibrary } from '$lib/api_libraryEncoder';

const fetchMock = vi.fn();
const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  return { url: new URL(url, 'http://x'), init: (init ?? {}) as RequestInit };
};

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({ state: 'ready' })));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('library encoder routes', () => {
  it('reads the status with a GET of the project scoped route', async () => {
    const got = await getLibraryEncoder();
    expect(got.state).toBe('ready');
    expect(call().url.pathname).toBe('/curation/projects/holiday/library/encoder');
    expect(call().init.method ?? 'GET').toBe('GET');
  });

  it('starts the re-embed with a POST that carries the given Idempotency-Key', async () => {
    await reEmbedLibrary('click-0001');
    const c = call();
    expect(c.url.pathname).toBe('/curation/projects/holiday/library/encoder/re_embed');
    expect(c.init.method).toBe('POST');
    expect(new Headers(c.init.headers).get('Idempotency-Key')).toBe('click-0001');
  });

  it('answers the status of a 202 and of a 200 alike', async () => {
    fetchMock.mockImplementationOnce(() =>
      Promise.resolve(json({ state: 're_embedding' }, 202)),
    );
    expect((await reEmbedLibrary('click-0002')).state).toBe('re_embedding');
    fetchMock.mockImplementationOnce(() =>
      Promise.resolve(json({ state: 'ready' }, 200)),
    );
    expect((await reEmbedLibrary('click-0003')).state).toBe('ready');
  });
});
