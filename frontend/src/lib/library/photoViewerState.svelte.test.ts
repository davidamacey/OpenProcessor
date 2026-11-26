import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryMetadata', () => ({
  getPhotoDetail: vi.fn(),
  getPhotoNeighbours: vi.fn(),
  photoThumbnailUrl: (id: string) => `/t/${id}`,
}));
import { getPhotoDetail, getPhotoNeighbours } from '$lib/api_libraryMetadata';
import { PhotoViewerState, STRIP_REACH } from '$lib/library/photoViewerState.svelte';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const CTX = { context: 'timeline', filter: NO_FILTER };

/** A context of photos p0..p9 in the served order: the neighbours route answers from it. */
function serveContext(ids: string[]): void {
  vi.mocked(getPhotoDetail).mockImplementation(
    async (id: string) => ({ image_id: id, preview_url: `/p/${id}` }) as never,
  );
  vi.mocked(getPhotoNeighbours).mockImplementation(async (id: string) => {
    const i = ids.indexOf(id);
    return {
      previous_image_id: ids[i - 1] ?? null,
      next_image_id: ids[i + 1] ?? null,
      position: i,
      total: ids.length,
      total_capped: false,
      total_unknown: false,
    };
  });
}
const IDS = Array.from({ length: 10 }, (_, i) => `p${i}`);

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

  it('builds a filmstrip around the photo from the served neighbours, a bounded reach each way', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    await vi.waitFor(() =>
      expect(s.strip.map((t) => t.id)).toEqual(
        IDS.slice(5 - STRIP_REACH, 5 + STRIP_REACH + 1),
      ),
    );
  });

  it('widens the strip when its measured width fits more, reading only the photos it lacks', async () => {
    const ids = Array.from({ length: 30 }, (_, i) => `p${i}`);
    serveContext(ids);
    const s = new PhotoViewerState();
    await s.show('p15', CTX);
    await vi.waitFor(() => expect(s.strip.length).toBe(2 * STRIP_REACH + 1));
    vi.mocked(getPhotoNeighbours).mockClear();
    s.setReach(6);
    await vi.waitFor(() => expect(s.strip.map((t) => t.id)).toEqual(ids.slice(9, 22)));
    const read = vi.mocked(getPhotoNeighbours).mock.calls.map((c) => c[0]);
    expect(read.sort()).toEqual(['p10', 'p11', 'p19', 'p20', 'p21', 'p9']);
  });

  it('stepping on reads only the new edge of the strip', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    await vi.waitFor(() => expect(s.strip.length).toBe(2 * STRIP_REACH + 1));
    vi.mocked(getPhotoNeighbours).mockClear();
    await s.show('p6', CTX);
    await vi.waitFor(() => expect(s.strip.at(-1)?.id).toBe(`p${6 + STRIP_REACH}`));
    expect(vi.mocked(getPhotoNeighbours).mock.calls.map((c) => c[0])).toEqual([
      `p${6 + STRIP_REACH}`,
    ]);
  });

  it('steps from the photo being opened, never from the last one, while its neighbours are read', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await s.show('p5', CTX);
    await vi.waitFor(() => expect(s.strip.length).toBe(2 * STRIP_REACH + 1));
    // p9 is not read ahead: opening it must not leave p5's neighbours in charge.
    let release: (n: never) => void = () => {};
    vi.mocked(getPhotoNeighbours).mockImplementation(
      () => new Promise((r) => (release = r as never)),
    );
    const opening = s.show('p9', CTX);
    await vi.waitFor(() => expect(s.detail?.image_id).toBe('p9'));
    expect(s.nextId).toBeNull();
    expect(s.previousId).toBeNull();
    release({
      previous_image_id: 'p8',
      next_image_id: null,
      position: 9,
      total: 10,
    } as never);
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

  it('keeps the photo when only its neighbours fail: it opens, stepping is off', async () => {
    serveContext(IDS);
    vi.mocked(getPhotoNeighbours).mockRejectedValue(new Error('no'));
    const s = new PhotoViewerState();
    await s.show('p1', CTX);
    expect(s.status).toBe('ready');
    expect(s.previousId).toBeNull();
    expect(s.nextId).toBeNull();
    expect(s.contextFailed).toBe(true);
  });
});

const ids = (s: PhotoViewerState) => s.strip.map((t) => t.id);
/** The strip the served order `order` makes around `id`: STRIP_REACH each way, edges cut. */
const windowAround = (order: string[], id: string) => {
  const i = order.indexOf(id);
  return order.slice(Math.max(0, i - STRIP_REACH), i + STRIP_REACH + 1);
};
/** Opens `id` and waits until its strip is complete. */
async function settle(s: PhotoViewerState, id: string, order = IDS, ctx = CTX) {
  await s.show(id, ctx);
  await vi.waitFor(() => expect(ids(s)).toEqual(windowAround(order, id)));
}

describe('PhotoViewerState: the filmstrip follows the photo that was clicked', () => {
  it('a click opens exactly that photo, and the strip re-centres on it, tile after tile', async () => {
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
    // p8's neighbours were read ahead, so the strip does not wait for its detail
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

  it('a click on a photo outside the strip shows it in the strip while its neighbours load', async () => {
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
    release({
      previous_image_id: 'p7',
      next_image_id: 'p9',
      position: 8,
      total: 10,
    } as never);
    await opening;
    await vi.waitFor(() => expect(ids(s)).toEqual(windowAround(IDS, 'p8')));
  });

  it('a click while the strip is still reading ahead wins, and the late reads change nothing', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    await settle(s, 'p5');
    const held: (() => void)[] = [];
    const real = vi.mocked(getPhotoNeighbours).getMockImplementation()!;
    // hold the read of p9, which both p8's and p7's strips need
    vi.mocked(getPhotoNeighbours).mockImplementation((id, q, signal) =>
      id === 'p9'
        ? new Promise((r) => held.push(() => r(real(id, q, signal) as never)))
        : real(id, q, signal),
    );
    const first = s.show('p8', CTX);
    await vi.waitFor(() => expect(held).toHaveLength(1));
    const second = s.show('p7', CTX);
    await vi.waitFor(() => expect(held).toHaveLength(2));
    // the answers arrive newest first, then the one the click left behind
    held[1]!();
    await second;
    held[0]!();
    await first;
    await vi.waitFor(() => expect(ids(s)).toEqual(windowAround(IDS, 'p7')));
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

  it('neighbours read in another context never fill this one (a filter changed under a read)', async () => {
    serveContext(IDS);
    const FAVOURITES = ['p1', 'p3', 'p5', 'p7'];
    const answer = (list: string[], id: string) => {
      const i = list.indexOf(id);
      return {
        previous_image_id: list[i - 1] ?? null,
        next_image_id: list[i + 1] ?? null,
        position: i,
        total: list.length,
        total_capped: false,
        total_unknown: false,
      } as never;
    };
    let late: () => void = () => {};
    vi.mocked(getPhotoNeighbours).mockImplementation((id, query) =>
      query.favourite
        ? new Promise((r) => (late = () => r(answer(FAVOURITES, id))))
        : Promise.resolve(answer(IDS, id)),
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

  it('asks every neighbour read in the list the gallery showed, and reads again when it changes', async () => {
    serveContext(IDS);
    const s = new PhotoViewerState();
    const filter = { ...NO_FILTER, favourite: true, keyword: ['trip'] };
    const ctx = { context: 'smart_album:a1', filter, order: 'added' as const };
    await settle(s, 'p5', IDS, ctx);
    for (const call of vi.mocked(getPhotoNeighbours).mock.calls) {
      expect(call[1]).toEqual({
        ...filter,
        context: 'smart_album:a1',
        order: 'added',
        q: null,
        example_image_id: null,
      });
    }
    vi.mocked(getPhotoNeighbours).mockClear();
    await s.show('p5', { ...ctx, filter: { ...filter, favourite: false } });
    expect(vi.mocked(getPhotoNeighbours).mock.calls[0]?.[0]).toBe('p5');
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
