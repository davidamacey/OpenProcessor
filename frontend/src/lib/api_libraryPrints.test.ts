import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import type { PrintCreate, PrintEdit } from '$contracts/ts/libraryWire';
import {
  PRINTS_LIMIT,
  createPrint,
  getPrint,
  getPrintCandidates,
  getPrintProfiles,
  getPrintTemplates,
  listPrints,
  putPrint,
} from '$lib/api_libraryPrints';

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

describe('print routes: start a document', () => {
  it('reads the profiles and one document by its wire id', async () => {
    await getPrintProfiles();
    await getPrint('p/1');
    expect(call(0).url.pathname).toBe(`${L}/prints/profiles`);
    expect(call(1).url.pathname).toBe(`${L}/prints/p%2F1`);
  });

  it('posts the creation body as JSON', async () => {
    const body: PrintCreate = {
      kind: 'book',
      source: { memory_id: 'm1', album_id: null, range: null, selection: null },
      profile_id: 'office',
      page_size_id: 'a4',
      title: null,
      options: { kind: 'book', captions: true },
    };
    await createPrint(body);
    expect(call(0).url.pathname).toBe(`${L}/prints`);
    expect(call(0).init.method).toBe('POST');
    expect(JSON.parse(call(0).init.body as string)).toEqual(body);
  });
});

describe('print routes: the list', () => {
  it('pages the documents by the served cursor, named cursor, at the bounded page size', async () => {
    await listPrints(null);
    await listPrints('c2');
    expect(call(0).url.pathname).toBe(`${L}/prints`);
    expect(call(0).url.searchParams.has('cursor')).toBe(false);
    expect(call(0).url.searchParams.get('limit')).toBe(String(PRINTS_LIMIT));
    expect(call(1).url.searchParams.get('cursor')).toBe('c2');
  });
});

describe('print routes: editing', () => {
  it('puts an edit as JSON against the document', async () => {
    const edit: PrintEdit = {
      expected_revision: 4,
      title: null,
      page_order: null,
      pages: [],
    };
    await putPrint('p1', edit);
    expect(call(0).url.pathname).toBe(`${L}/prints/p1`);
    expect(call(0).init.method).toBe('PUT');
    expect(JSON.parse(call(0).init.body as string)).toEqual(edit);
  });

  it('reads the candidates of one slot by the served cursor', async () => {
    await getPrintCandidates('p1', 'pg 1', 's1', null);
    await getPrintCandidates('p1', 'pg 1', 's1', 'c2');
    expect(call(0).url.pathname).toBe(`${L}/prints/p1/candidates`);
    expect(call(0).url.searchParams.get('page_id')).toBe('pg 1');
    expect(call(0).url.searchParams.get('slot_id')).toBe('s1');
    expect(call(0).url.searchParams.has('cursor')).toBe(false);
    expect(call(1).url.searchParams.get('cursor')).toBe('c2');
  });
});

describe('print routes: templates', () => {
  it('reads the templates of one kind', async () => {
    await getPrintTemplates('book');
    expect(call(0).url.pathname).toBe(`${L}/prints/templates`);
    expect(call(0).url.searchParams.get('kind')).toBe('book');
  });
});
