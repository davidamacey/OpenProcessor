import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  addToAlbum,
  createAlbum,
  deleteSmartAlbum,
  emptyTrash,
  getAlbumPhotos,
  getRuleSchema,
  listAlbums,
  listKeywords,
  listTrash,
  previewRule,
  removeFromAlbum,
  reorderAlbum,
  restorePhotos,
  saveSmartAlbum,
} from '$lib/api_libraryCollections';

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

describe('collection routes', () => {
  it('reads albums, keywords and the trash from the library scope', async () => {
    await listAlbums(null);
    await listKeywords('c1');
    await listTrash(null);
    expect(call(0).url.pathname).toBe('/curation/projects/holiday/library/albums');
    expect(call(1).url.pathname).toBe('/curation/projects/holiday/library/keywords');
    expect(call(1).url.searchParams.get('cursor')).toBe('c1');
    expect(call(2).url.pathname).toBe('/curation/projects/holiday/library/trash');
  });

  it('reads an album in its own order and posts a move against its revision', async () => {
    await getAlbumPhotos('a/1', 'c2');
    await reorderAlbum('a/1', {
      image_ids: ['p1'],
      after_image_id: null,
      expected_revision: 3,
    });
    expect(call(0).url.pathname).toBe(
      '/curation/projects/holiday/library/albums/a%2F1/photos',
    );
    expect(call(0).url.searchParams.get('cursor')).toBe('c2');
    expect(call(1).url.pathname).toBe(
      '/curation/projects/holiday/library/albums/a%2F1/photos/reorder',
    );
    expect(call(1).init.method).toBe('POST');
    expect(JSON.parse(call(1).init.body as string)).toEqual({
      image_ids: ['p1'],
      after_image_id: null,
      expected_revision: 3,
    });
  });

  it('writes an album and a selection removal as JSON', async () => {
    await createAlbum({ title: 'Trip', description: null, sort: 'position' });
    await removeFromAlbum('a/1', {
      selection: { image_ids: ['p1'], filter: null, buckets: null },
      dry_run: false,
    });
    expect(call(0).init.method).toBe('POST');
    expect(JSON.parse(call(0).init.body as string)).toMatchObject({ title: 'Trip' });
    expect(call(1).url.pathname).toBe(
      '/curation/projects/holiday/library/albums/a%2F1/photos/remove',
    );
  });

  it('uses PUT to save and DELETE to remove a smart album, POST to preview a rule', async () => {
    const rule = { match: 'all', rules: [{ field: 'favourite', op: 'is', value: true }] };
    await saveSmartAlbum('s1', { title: 'T', kind: 'smart_album', rule, pinned: false });
    await deleteSmartAlbum('s1');
    await previewRule({ rule });
    await getRuleSchema();
    expect(call(0).init.method).toBe('PUT');
    expect(call(1).init.method).toBe('DELETE');
    expect(call(2).url.pathname).toBe(
      '/curation/projects/holiday/library/smart_albums/preview',
    );
    expect(call(3).url.pathname).toBe('/curation/projects/holiday/library/rules/schema');
  });

  it('asks the trash for one kind, photos by default', async () => {
    await listTrash(null);
    await listTrash('c1', undefined, 'video');
    expect(call(0).url.searchParams.get('kind')).toBe('photo');
    expect(call(1).url.searchParams.get('kind')).toBe('video');
    expect(call(1).url.searchParams.get('cursor')).toBe('c1');
  });

  it('sends the count the person saw when the trash is emptied', async () => {
    await restorePhotos({
      selection: { image_ids: ['p1'], filter: null, buckets: null },
      dry_run: false,
    });
    await emptyTrash({ dry_run: false, confirm_count: 12 });
    expect(call(0).url.pathname).toBe(
      '/curation/projects/holiday/library/photos/restore',
    );
    expect(JSON.parse(call(1).init.body as string)).toEqual({
      dry_run: false,
      confirm_count: 12,
    });
  });

  it('adds a selection to the end of an album with one POST', async () => {
    const selection = { image_ids: ['a'], buckets: [] } as never;
    await addToAlbum('alb 1', { selection, dry_run: false });
    expect(call(0).url.pathname).toBe(
      '/curation/projects/holiday/library/albums/alb%201/photos',
    );
    expect(call(0).init.method).toBe('POST');
    expect(JSON.parse(String(call(0).init.body))).toEqual({ selection, dry_run: false });
  });
});
