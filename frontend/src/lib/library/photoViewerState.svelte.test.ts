import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryMetadata', () => ({
  getPhotoDetail: vi.fn(),
  getPhotoNeighbours: vi.fn(),
}));
import { getPhotoDetail, getPhotoNeighbours } from '$lib/api_libraryMetadata';
import { MAX_NEIGHBOUR_REACH } from '$lib/library/neighbourWindow';
import { PhotoViewerState, STRIP_REACH } from '$lib/library/photoViewerState.svelte';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const CTX = { context: 'timeline', filter: NO_FILTER };

/** The thumbnail URL the wire serves for `id`, with its cache key. */
const served = (id: string) => `/curation/projects/p/images/${id}/thumbnail?c=key-${id}`;
const preview = (id: string) =>
  `/curation/projects/p/library/photos/${id}/preview?c=key-${id}`;

/** What the route draws over a photo that carries nothing to cover. */
const clear = () => ({ redact: [], redact_pending: false });

/** What the neighbours route answers for `id` in the served list `list`: `reach` each side. */
function answer(list: string[], id: string, reach: number) {
  const i = list.indexOf(id);
  const before = list.slice(Math.max(0, i - reach), i).reverse();
  const after = list.slice(i + 1, i + 1 + reach);
  return {
    before,
    after,
    before_kinds: before.map(() => 'photo'),
    after_kinds: after.map(() => 'photo'),
    before_thumbnail_urls: before.map(served),
    after_thumbnail_urls: after.map(served),
    before_preview_urls: before.map(preview),
    after_preview_urls: after.map(preview),
    before_redactions: before.map(clear),
    after_redactions: after.map(clear),
    position: i,
    total: list.length,
    total_capped: false,
    total_unknown: false,
  } as never;
}

/** A context of photos in the served order: the neighbours route answers from it. */
function serveContext(ids: string[]): void {
  vi.mocked(getPhotoDetail).mockImplementation(
    async (id: string) =>
      ({
        image_id: id,
        preview_url: `/curation/projects/p/images/${id}/preview?c=key-${id}`,
        redact: [],
        redact_pending: false,
      }) as never,
  );
  vi.mocked(getPhotoNeighbours).mockImplementation(async (id, query) =>
    answer(ids, id, query.reach),
  );
}
const IDS = Array.from({ length: 10 }, (_, i) => `p${i}`);
const reads = () => vi.mocked(getPhotoNeighbours).mock.calls;

afterEach(() => vi.resetAllMocks());

describe('PhotoViewerState', () => {
  it('reads the photo and its place in the served context', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    expect(s.status).toBe('ready');
    expect(s.detail?.image_id).toBe('p4');
    expect(s.previousId).toBe('p3');
    expect(s.nextId).toBe('p5');
    expect(s.position).toBe(4);
    expect(s.total).toBe(10);
  });

  it('builds a filmstrip around the photo from one read, a bounded reach each way', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    expect(s.strip.map((t) => t.id)).toEqual(
      IDS.slice(5 - STRIP_REACH, 5 + STRIP_REACH + 1),
    );
    expect(reads()).toHaveLength(1);
  });

  it('opens a photo with one neighbors read for a 13-tile strip', async () => {
    const ids = Array.from({ length: 30 }, (_, i) => `p${i}`);
    serveContext(ids);
    const s = new PhotoViewerState();
    s.setReach(6);
    await s.show('p15', CTX);
    expect(s.strip.map((t) => t.id)).toEqual(ids.slice(9, 22));
    expect(reads()).toHaveLength(1);
    expect(reads()[0]?.[1]).toMatchObject({ reach: 6 });
  });

  it('widens the strip with one read when its measured width fits more', async () => {
    const ids = Array.from({ length: 30 }, (_, i) => `p${i}`);
    serveContext(ids);
    const s = new PhotoViewerState();
    await s.show('p15', CTX);
    expect(s.strip.length).toBe(2 * STRIP_REACH + 1);
    vi.mocked(getPhotoNeighbours).mockClear();
    s.setReach(6);
    await vi.waitFor(() => expect(s.strip.map((t) => t.id)).toEqual(ids.slice(9, 22)));
    expect(reads().map((c) => [c[0], c[1].reach])).toEqual([['p15', 6]]);
  });

  it('narrowing the strip reads nothing', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    s.setReach(4);
    await s.show('p5', CTX);
    vi.mocked(getPhotoNeighbours).mockClear();
    s.setReach(2);
    expect(s.strip.map((t) => t.id)).toEqual(['p3', 'p4', 'p5', 'p6', 'p7']);
    expect(reads()).toHaveLength(0);
  });

  it('a width measured while the photo is still being read widens the strip once that read is in', async () => {
    const ids = Array.from({ length: 30 }, (_, i) => `p${i}`);
    serveContext(ids);
    const s = new PhotoViewerState();
    const opening = s.show('p15', CTX);
    s.setReach(6);
    await opening;
    expect(s.strip.map((t) => t.id)).toEqual(ids.slice(9, 22));
    expect(reads().map((c) => c[1].reach)).toEqual([STRIP_REACH, 6]);
  });

  it('never asks for more than the route allows, and says so by the reach it holds', async () => {
    const ids = Array.from({ length: 80 }, (_, i) => `p${i}`);
    serveContext(ids);
    const s = new PhotoViewerState();
    s.setReach(40);
    expect(s.reach).toBe(MAX_NEIGHBOUR_REACH);
    await s.show('p40', CTX);
    expect(reads()).toHaveLength(1);
    expect(reads()[0]?.[1].reach).toBe(MAX_NEIGHBOUR_REACH);
    expect(s.strip).toHaveLength(2 * MAX_NEIGHBOUR_REACH + 1);
  });

  it('stepping on is answered from the window at once and reads one window for the new edge', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    vi.mocked(getPhotoNeighbours).mockClear();
    const stepping = s.show('p6', CTX);
    // before any read comes back the arrows and the strip already belong to p6
    expect(s.previousId).toBe('p5');
    expect(s.nextId).toBe('p7');
    expect(s.position).toBe(6);
    expect(s.strip.map((t) => t.id)).toEqual(['p3', 'p4', 'p5', 'p6', 'p7', 'p8']);
    await stepping;
    expect(s.strip.at(-1)?.id).toBe(`p${6 + STRIP_REACH}`);
    expect(reads().map((c) => [c[0], c[1].reach])).toEqual([['p6', STRIP_REACH]]);
  });

  it('steps from the photo being opened, never from the last one, while its neighbors are read', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    // p9 is outside the window read: opening it must not leave p5's neighbours in charge.
    let release: (n: never) => void = () => {};
    vi.mocked(getPhotoNeighbours).mockImplementation(
      () => new Promise((r) => (release = r as never)),
    );
    const opening = s.show('p9', CTX);
    await vi.waitFor(() => expect(s.detail?.image_id).toBe('p9'));
    expect(s.nextId).toBeNull();
    expect(s.previousId).toBeNull();
    release(answer(IDS, 'p9', 1));
    await opening;
    expect(s.previousId).toBe('p8');
  });

  it('opening what is already being opened reads nothing again (the address catching up with a step)', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    const first = s.show('p2', CTX);
    void s.show('p2', CTX);
    await first;
    expect(vi.mocked(getPhotoDetail)).toHaveBeenCalledTimes(1);
    expect(reads()).toHaveLength(1);
  });

  it("a step past the end of the window it holds waits for that photo's read, never drops the key", async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    // p8 is the last photo of the window read for p5: its own neighbours are not known yet.
    const opening = s.show('p8', CTX);
    expect(s.nextId).toBeNull();
    expect(await s.neighbourToStep('after')).toBe('p9');
    await opening;
    expect(s.nextId).toBe('p9');
  });

  it('a step to a side the window already knows answers at once, without waiting for a read', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    vi.mocked(getPhotoNeighbours).mockImplementation(() => new Promise(() => {}));
    void s.show('p6', CTX);
    expect(await s.neighbourToStep('before')).toBe('p5');
    expect(await s.neighbourToStep('after')).toBe('p7');
  });

  it('a step at the true end of the list answers null instead of waiting', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p9', CTX);
    expect(await s.neighbourToStep('after')).toBeNull();
    expect(await s.neighbourToStep('before')).toBe('p8');
  });

  it('has no previous at the start of the context and says so', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p0', CTX);
    expect(s.previousId).toBeNull();
    expect(s.nextId).toBe('p1');
  });

  it('fails with the error when the photo cannot be read', async () => {
    vi.mocked(getPhotoDetail).mockRejectedValue(new Error('This photo is gone.'));
    vi.mocked(getPhotoNeighbours).mockResolvedValue({} as never);
    const s = new PhotoViewerState();
    await s.show('p1', CTX);
    expect(s.status).toBe('failed');
    expect((s.error as Error).message).toBe('This photo is gone.');
  });

  it('keeps the photo when only its neighbors fail: it opens, stepping is off', async () => {
    serveContext(IDS);
    vi.mocked(getPhotoNeighbours).mockRejectedValue(new Error('no'));
    const s = new PhotoViewerState();
    await s.show('p1', CTX);
    expect(s.status).toBe('ready');
    expect(s.previousId).toBeNull();
    expect(s.nextId).toBeNull();
    expect(s.contextFailed).toBe(true);
  });

  it('keeps stepping inside the window it holds when the read for the new edge fails', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    vi.mocked(getPhotoNeighbours).mockRejectedValue(new Error('no'));
    await s.show('p6', CTX);
    expect(s.contextFailed).toBe(false);
    expect(s.previousId).toBe('p5');
    expect(s.nextId).toBe('p7');
  });

  it('reads the window again after an edit: what it held may no longer be the list', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    vi.mocked(getPhotoNeighbours).mockClear();
    await s.refresh();
    expect(reads().map((c) => c[0])).toEqual(['p5']);
  });

  it('after a flag edit keeps the photo shown: ready all along, the picture address unchanged', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    const before = s.detail;
    const states: string[] = [];
    vi.mocked(getPhotoDetail).mockImplementation(async (id: string) => {
      states.push(s.status);
      return {
        image_id: id,
        annotations: { favourite: true },
        preview_url: before!.preview_url,
      } as never;
    });
    const refreshing = s.refresh();
    expect(s.status).toBe('ready');
    expect(s.detail).toBe(before);
    await refreshing;
    expect(states).toEqual(['ready']);
    expect(s.status).toBe('ready');
    expect(s.detail).not.toBe(before);
    expect(s.detail?.preview_url).toBe(before?.preview_url);
    expect(s.strip.map((t) => t.id)).toEqual(
      IDS.slice(5 - STRIP_REACH, 5 + STRIP_REACH + 1),
    );
  });
});

const ids = (s: PhotoViewerState) => s.strip.map((t) => t.id);
/** The strip the served order `order` makes around `id`: STRIP_REACH each way, edges cut. */
const windowAround = (order: string[], id: string) => {
  const i = order.indexOf(id);
  return order.slice(Math.max(0, i - STRIP_REACH), i + STRIP_REACH + 1);
};
/** Opens `id` and checks its strip is complete. */
async function settle(s: PhotoViewerState, id: string, order = IDS, ctx = CTX) {
  await s.show(id, ctx);
  expect(ids(s)).toEqual(windowAround(order, id));
}

describe('PhotoViewerState: the filmstrip follows the photo that was clicked', () => {
  it('a click opens exactly that photo, and the strip re-centers on it, tile after tile', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p5');
    // edge tile, then back to the other edge of the new window, then a middle one, a jump
    // outside the window and the first and last photos
    for (const id of ['p8', 'p5', 'p7', 'p9', 'p4', 'p0', 'p1']) {
      await settle(s, id);
      expect(s.detail?.image_id).toBe(id);
      expect(s.activeId).toBe(id);
      expect(s.position).toBe(IDS.indexOf(id));
      expect(s.previousId).toBe(IDS[IDS.indexOf(id) - 1] ?? null);
      expect(s.nextId).toBe(IDS[IDS.indexOf(id) + 1] ?? null);
    }
  });

  it('marks the clicked tile at once, and the strip is already the window around it', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p5');
    const opening = s.show('p8', CTX);
    expect(s.activeId).toBe('p8');
    expect(ids(s)).toContain('p8');
    // p8 is inside the window read, so the strip does not wait for its detail or its own read
    expect(ids(s).slice(0, 4)).toEqual(['p5', 'p6', 'p7', 'p8']);
    await opening;
  });

  it('has no tiles before the first photo and none after the last', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p0');
    expect(ids(s)).toEqual(['p0', 'p1', 'p2', 'p3']);
    await settle(s, 'p9');
    expect(ids(s)).toEqual(['p6', 'p7', 'p8', 'p9']);
    expect(s.nextId).toBeNull();
  });

  it('a click on a photo outside the strip shows it in the strip while its neighbors load', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p1');
    let release: (n: never) => void = () => {};
    vi.mocked(getPhotoNeighbours).mockImplementation(
      () => new Promise((r) => (release = r as never)),
    );
    const opening = s.show('p8', CTX);
    expect(s.activeId).toBe('p8');
    expect(ids(s)).toContain('p8');
    serveContext(IDS);
    release(answer(IDS, 'p8', STRIP_REACH));
    await opening;
    expect(ids(s)).toEqual(windowAround(IDS, 'p8'));
  });

  it('a click while the strip is still reading wins, and the late reads change nothing', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p5');
    const held = new Map<string, () => void>();
    const real = vi.mocked(getPhotoNeighbours).getMockImplementation()!;
    // hold the read of every photo the clicks open
    vi.mocked(getPhotoNeighbours).mockImplementation(
      (id, q, signal) =>
        new Promise((r) => held.set(id, () => r(real(id, q, signal) as never))),
    );
    const first = s.show('p8', CTX);
    await vi.waitFor(() => expect(held.has('p8')).toBe(true));
    const second = s.show('p7', CTX);
    await vi.waitFor(() => expect(held.has('p7')).toBe(true));
    // the answers arrive newest first, then the one the click left behind
    held.get('p7')!();
    await second;
    held.get('p8')!();
    await first;
    expect(ids(s)).toEqual(windowAround(IDS, 'p7'));
    expect(s.detail?.image_id).toBe('p7');
    expect(s.activeId).toBe('p7');
    expect(s.nextId).toBe('p8');
  });

  it('a slow answer for an earlier photo never replaces the photo opened after it', async () => {
    serveContext(IDS);
    const release = new Map<string, () => void>();
    vi.mocked(getPhotoDetail).mockImplementation((id: string) =>
      id === 'p2'
        ? new Promise((r) => release.set(id, () => r({ image_id: id } as never)))
        : Promise.resolve({ image_id: id } as never),
    );
    const s = new PhotoViewerState();
    const slow = s.show('p2', CTX);
    await s.show('p6', CTX);
    release.get('p2')!();
    await slow;
    expect(s.detail?.image_id).toBe('p6');
    expect(s.status).toBe('ready');
    expect(s.nextId).toBe('p7');
  });

  it('neighbors read in another context never fill this one (a filter changed under a read)', async () => {
    serveContext(IDS);
    const FAVOURITES = ['p1', 'p3', 'p5', 'p7'];
    let late: () => void = () => {};
    vi.mocked(getPhotoNeighbours).mockImplementation((id, query) =>
      query.favourite
        ? new Promise((r) => (late = () => r(answer(FAVOURITES, id, query.reach))))
        : Promise.resolve(answer(IDS, id, query.reach)),
    );
    const s = new PhotoViewerState();
    const favourites = { context: 'timeline', filter: { ...NO_FILTER, favourite: true } };
    const stale = s.show('p5', favourites);
    await vi.waitFor(() => expect(vi.mocked(getPhotoNeighbours)).toHaveBeenCalled());
    await s.show('p5', CTX);
    late();
    await stale;
    await settle(s, 'p6');
    expect(ids(s)).toEqual(windowAround(IDS, 'p6'));
    expect(s.previousId).toBe('p5');
  });

  it('asks every neighbor read in the list the gallery showed, and reads again when it changes', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    const filter = { ...NO_FILTER, favourite: true, keyword: ['trip'] };
    const ctx = { context: 'smart_album:a1', filter, order: 'added' as const };
    await settle(s, 'p5', IDS, ctx);
    for (const call of reads()) {
      expect(call[1]).toEqual({
        ...filter,
        context: 'smart_album:a1',
        order: 'added',
        q: null,
        language: null,
        example_image_id: null,
        reach: STRIP_REACH,
      });
    }
    vi.mocked(getPhotoNeighbours).mockClear();
    await s.show('p5', { ...ctx, filter: { ...filter, favourite: false } });
    expect(reads()[0]?.[0]).toBe('p5');
  });

  it('follows the served order, not the order of the ids (a sort is active)', async () => {
    const newestFirst = [...IDS].reverse();
    serveContext(newestFirst);
    const s = new PhotoViewerState();
    await settle(s, 'p5', newestFirst);
    expect(ids(s)).toEqual(['p8', 'p7', 'p6', 'p5', 'p4', 'p3', 'p2']);
    expect(s.previousId).toBe('p6');
    expect(s.nextId).toBe('p4');
  });
});

describe('PhotoViewerState: tiles use the served thumbnail URLs', () => {
  it('each neighbor tile carries the URL the neighbors route served, with its c key', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    for (const t of s.strip.filter((x) => x.id !== 'p4'))
      expect(t.thumbUrl).toBe(served(t.id));
  });

  it('builds no URL from an id: the open photo takes its served preview_url, never a built path', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    expect(s.strip.find((t) => t.id === 'p4')?.thumbUrl).toBe(
      '/curation/projects/p/images/p4/preview?c=key-p4',
    );
  });

  it('each tile carries what the route and the detail served to draw over its thumbnail', async () => {
    const face = { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.3] };
    vi.mocked(getPhotoDetail).mockResolvedValue({
      image_id: 'p4',
      preview_url: '/curation/projects/p/images/p4/preview?c=key-p4',
      redact: [face],
      redact_pending: false,
    } as never);
    vi.mocked(getPhotoNeighbours).mockResolvedValue({
      ...(answer(IDS, 'p4', 1) as object),
      before_redactions: [{ redact: [], redact_pending: true }],
      after_redactions: [{ redact: [face], redact_pending: false }],
    } as never);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    const of = (id: string) => s.strip.find((t) => t.id === id)!.redact;
    expect(of('p3')).toEqual({ redact: [], redact_pending: true });
    expect(of('p4')).toEqual({ redact: [face], redact_pending: false });
    expect(of('p5')).toEqual({ redact: [face], redact_pending: false });
  });

  it('a neighbour the route served no redaction for is covered whole', async () => {
    serveContext(IDS);
    vi.mocked(getPhotoNeighbours).mockResolvedValue({
      ...(answer(IDS, 'p4', 1) as object),
      before_redactions: [],
    } as never);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    expect(s.strip.find((t) => t.id === 'p3')!.redact.redact_pending).toBe(true);
  });

  it('a photo the wire served no URL for shows no picture, not a built one', async () => {
    vi.mocked(getPhotoDetail).mockResolvedValue({
      image_id: 'p4',
      preview_url: '',
    } as never);
    vi.mocked(getPhotoNeighbours).mockResolvedValue({
      ...(answer(IDS, 'p4', 1) as object),
      before_thumbnail_urls: [],
      after_thumbnail_urls: [],
    } as never);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    expect(s.strip.map((t) => t.thumbUrl)).toEqual([undefined, undefined, undefined]);
  });

  it('after the context is forgotten a changed photo shows its new key, not the old one', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p4', CTX);
    const changed = (id: string) =>
      `/curation/projects/p/images/${id}/thumbnail?c=new-${id}`;
    vi.mocked(getPhotoNeighbours).mockImplementation(
      async (id, query) =>
        ({
          ...(answer(IDS, id, query.reach) as object),
          before_thumbnail_urls: [changed('p3')],
          after_thumbnail_urls: [changed('p5')],
        }) as never,
    );
    await s.refresh();
    expect(s.strip.find((t) => t.id === 'p3')?.thumbUrl).toBe(changed('p3'));
  });

  describe('preloadUrls', () => {
    it('are the previews of the previous and the next photo, as the route served them', async () => {
      serveContext(IDS);
      const s = new PhotoViewerState();
      await s.show('p4', CTX);
      expect(s.preloadUrls).toEqual([preview('p3'), preview('p5')]);
    });

    it('leave out a video neighbor and the ends of the list', async () => {
      serveContext(IDS);
      const s = new PhotoViewerState();
      await s.show('p0', CTX);
      expect(s.preloadUrls).toEqual([preview('p1')]);
      vi.mocked(getPhotoNeighbours).mockResolvedValue({
        ...(answer(IDS, 'p4', 1) as object),
        after_kinds: ['video'],
      } as never);
      const t = new PhotoViewerState();
      await t.show('p4', CTX);
      expect(t.preloadUrls).toEqual([preview('p3')]);
    });
  });
});
