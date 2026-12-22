import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  addMemoryPhotos,
  deleteMusic,
  finishMemory,
  getMemoryCandidates,
  refreshMemory,
  removeMemoryPhotos,
  getFeatured,
  getMemory,
  getRender,
  getSuggestedMusic,
  getTimeline,
  listMemories,
  listMemoryRenders,
  listMusic,
  patchMemory,
  putTimeline,
  startRender,
  uploadMusic,
} from '$lib/api_libraryMemories';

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

describe('memory routes', () => {
  it('reads the list narrowed by state, one memory, its timeline and the featured photos', async () => {
    await listMemories({ state: 'saved', kind: null, stage: null, cursor: 'c1' });
    await getMemory('m/1');
    await getTimeline('m1');
    await getFeatured();
    expect(call(0).url.pathname).toBe(`${L}/memories`);
    expect(call(0).url.searchParams.get('state')).toBe('saved');
    expect(call(0).url.searchParams.get('cursor')).toBe('c1');
    expect(call(0).url.searchParams.has('mark_seen')).toBe(false);
    expect(call(0).url.searchParams.get('limit')).toBe('50');
    expect(call(1).url.pathname).toBe(`${L}/memories/m%2F1`);
    expect(call(2).url.pathname).toBe(`${L}/memories/m1/timeline`);
    expect(call(3).url.pathname).toBe(`${L}/featured`);
  });

  it('asks the list not to mark the memories seen when a chooser reads it', async () => {
    await listMemories({
      state: null,
      kind: null,
      stage: null,
      cursor: null,
      mark_seen: false,
    });
    expect(call(0).url.searchParams.get('mark_seen')).toBe('false');
  });

  it('writes a memory with PATCH and its timeline with PUT, both with the revision', async () => {
    await patchMemory('m1', {
      title: 'T',
      subtitle: null,
      state: null,
      note: null,
      expected_revision: 4,
    });
    await putTimeline('m1', {
      timeline: {
        version: 1,
        preset: 'landscape_1080p',
        fps: 30,
        music: null,
        title_card: null,
        items: [],
        end_card: null,
      },
      expected_revision: 2,
    });
    expect(call(0).init.method).toBe('PATCH');
    expect(JSON.parse(call(0).init.body as string)).toMatchObject({
      expected_revision: 4,
    });
    expect(call(1).init.method).toBe('PUT');
    expect(JSON.parse(call(1).init.body as string)).toMatchObject({
      expected_revision: 2,
    });
  });
});

describe('music and render routes', () => {
  it('lists, suggests and deletes tracks', async () => {
    await listMusic();
    await getSuggestedMusic('m1');
    await deleteMusic('t1');
    expect(call(0).url.pathname).toBe(`${L}/music`);
    expect(call(1).url.pathname).toBe(`${L}/memories/m1/music/suggested`);
    expect(call(2).init.method).toBe('DELETE');
    expect(call(2).url.pathname).toBe(`${L}/music/t1`);
  });

  it('uploads a track as a multipart form of the file and the license fields', async () => {
    const file = new File(['x'], 'dawn.mp3', { type: 'audio/mpeg' });
    await uploadMusic(file, {
      title: 'Dawn',
      artist: 'A',
      licence: 'CC0',
      licence_url: 'https://example.org/l',
      attribution: null,
      mood: 'calm',
    });
    const form = call(0).init.body as FormData;
    expect(call(0).init.method).toBe('POST');
    expect(form).toBeInstanceOf(FormData);
    expect((form.get('file') as File).name).toBe('dawn.mp3');
    expect(form.get('mood')).toBe('calm');
    expect(form.has('attribution')).toBe(false);
  });

  it('starts a render with the preset and reads it back', async () => {
    await startRender('m1', { preset: 'square_1080p', length: null });
    await getRender('r1');
    expect(call(0).url.pathname).toBe(`${L}/memories/m1/renders`);
    expect(JSON.parse(call(0).init.body as string)).toEqual({
      preset: 'square_1080p',
      length: null,
    });
    expect(call(1).url.pathname).toBe(`${L}/renders/r1`);
    await listMemoryRenders('m1');
    expect(call(2).url.pathname).toBe(`${L}/memories/m1/renders`);
    expect(call(2).init?.method).toBeUndefined();
  });
});

describe('the memory lifecycle routes', () => {
  it('sends the kind and the stage of the list as query keys, and leaves out nulls', async () => {
    await listMemories({ state: 'saved', kind: 'trip', stage: 'draft', cursor: null });
    await listMemories({ state: null, kind: null, stage: null, cursor: 'c2' });
    expect(Object.fromEntries(call(0).url.searchParams)).toMatchObject({
      state: 'saved',
      kind: 'trip',
      stage: 'draft',
    });
    expect([...call(1).url.searchParams.keys()].sort()).toEqual(['cursor', 'limit']);
  });

  it('finishes and refreshes by their routes', async () => {
    await finishMemory('m1');
    await refreshMemory('m1');
    expect(call(0).url.pathname).toBe(`${L}/memories/m1/ready`);
    expect(call(1).url.pathname).toBe(`${L}/memories/m1/refresh`);
  });

  it('reads candidates and adds and removes photos with their ids as JSON', async () => {
    await getMemoryCandidates('m1', 'c9');
    await addMemoryPhotos('m1', ['p1', 'p2']);
    await removeMemoryPhotos('m1', ['p3']);
    expect(call(0).url.pathname).toBe(`${L}/memories/m1/candidates`);
    expect(call(0).url.searchParams.get('cursor')).toBe('c9');
    expect(call(1).url.pathname).toBe(`${L}/memories/m1/photos`);
    expect(JSON.parse(call(1).init.body as string)).toEqual({ image_ids: ['p1', 'p2'] });
    expect(call(2).url.pathname).toBe(`${L}/memories/m1/photos/remove`);
  });
});
