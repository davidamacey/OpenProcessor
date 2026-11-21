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
