import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  getIdentityTextPolicy,
  getIdentityTextWords,
  listIdentityTextGroups,
  listPhotosOfText,
  putIdentityTextPolicy,
} from '$lib/api_identityText';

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

describe('the words route', () => {
  it('reads the served words from the project scope', async () => {
    await getIdentityTextWords();
    expect(call().url.pathname).toBe('/curation/projects/shop/identity_text/words');
  });
});

describe('the privacy policy routes', () => {
  it('reads the policy from the project scope, not the library scope', async () => {
    await getIdentityTextPolicy();
    expect(call().url.pathname).toBe('/curation/projects/shop/identity_text/policy');
  });

  it('writes the policy as a PUT of the picked mode and the revision last read', async () => {
    await putIdentityTextPolicy({
      mode: 'raw',
      raw_retention_days: 90,
      expected_revision: 3,
    });
    const { url, init } = call();
    expect(url.pathname).toBe('/curation/projects/shop/identity_text/policy');
    expect(init.method).toBe('PUT');
    expect(JSON.parse(init.body as string)).toEqual({
      mode: 'raw',
      raw_retention_days: 90,
      expected_revision: 3,
    });
  });
});

describe('the groups route', () => {
  it('pages by the served cursor with a bounded limit', async () => {
    await listIdentityTextGroups('c1', 40);
    const { url } = call();
    expect(url.pathname).toBe('/curation/projects/shop/identity_text/groups');
    expect(url.searchParams.get('cursor')).toBe('c1');
    expect(url.searchParams.get('limit')).toBe('40');
  });

  it('sends no cursor on the first page', async () => {
    await listIdentityTextGroups(null, 40);
    expect(call().url.searchParams.has('cursor')).toBe(false);
  });
});

describe('the photos of a text', () => {
  const page = { crops: [], next_cursor: null, total: 0, limit: 30 };
  beforeEach(() => fetchMock.mockImplementation(() => Promise.resolve(json(page))));

  it('searches the crops list by reading and match mode', async () => {
    await listPhotosOfText({ text: 'AB01', match: 'fragment' }, null, 30);
    const { url } = call();
    expect(url.pathname).toBe('/curation/projects/shop/crops');
    expect(url.searchParams.get('region_text')).toBe('AB01');
    expect(url.searchParams.get('region_text_match')).toBe('fragment');
    expect(url.searchParams.has('same_text_as')).toBe(false);
  });

  it('opens one group by the box that stands for it', async () => {
    await listPhotosOfText({ sameTextAs: 'c1:b2' }, 'next', 30);
    const { url } = call();
    expect(url.searchParams.get('same_text_as')).toBe('c1:b2');
    expect(url.searchParams.get('cursor')).toBe('next');
    expect(url.searchParams.has('region_text')).toBe(false);
  });
});
