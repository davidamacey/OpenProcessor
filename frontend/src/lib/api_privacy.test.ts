import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { getPrivacy, putPrivacy } from '$lib/api_privacy';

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
  setScopedPrefix('/curation/projects/shop');
});

describe('the privacy routes', () => {
  it('reads the settings from the project scope', async () => {
    await getPrivacy();
    expect(call().url.pathname).toBe('/curation/projects/shop/privacy');
  });

  it('writes the whole row as a PUT with the revision last read', async () => {
    const body = {
      plate_mode: 'raw',
      raw_retention_days: 90,
      faces: { in_app: 'show', shares: 'blur', exports: 'blur' },
      plates: { in_app: 'show', shares: 'hide', exports: 'hide' },
      expected_revision: 3,
    };
    await putPrivacy(body);
    const { url, init } = call();
    expect(url.pathname).toBe('/curation/projects/shop/privacy');
    expect(init.method).toBe('PUT');
    expect(JSON.parse(init.body as string)).toEqual(body);
  });
});
