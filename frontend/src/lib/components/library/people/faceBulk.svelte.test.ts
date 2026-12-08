import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryPeople', () => ({ actOnFaces: vi.fn(), moveFaces: vi.fn() }));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
import { undoLibraryOperation } from '$lib/api_library';
import { actOnFaces, moveFaces } from '$lib/api_libraryPeople';
import type { FaceCard, PeopleWriteResponse } from '$contracts/ts/libraryWire';
import { CursorList } from '$lib/components/library/people/cursorList.svelte';
import { FaceBulk } from '$lib/components/library/people/faceBulk.svelte';
import { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { toastStore } from '$stores/toast.svelte';
import { person } from '$lib/test/fixtures/libraryWire';

const face = (id: string, state = 'suggested'): FaceCard => ({
  face_id: id,
  image_id: `img-${id}`,
  thumbnail_url: `/t/${id}`,
  score: 0.9,
  state,
  quality: 0.8,
});

const answer = (over: Partial<PeopleWriteResponse> = {}): PeopleWriteResponse => ({
  n_faces: 3,
  n_photos: 3,
  n_skipped: 0,
  dry_run: false,
  person_id: 'p1',
  op_id: 'op-7',
  ...over,
});

async function setup(yesLeaves = true) {
  const rows = ['a', 'b', 'c', 'd', 'e'].map((i) => face(i));
  const list = new CursorList<FaceCard>(async () => ({
    items: rows,
    next_cursor: 'next',
    total: 40,
    total_capped: false,
    total_unknown: false,
  }));
  await list.load();
  const selection = new FaceSelection(
    () => list.total,
    () => ({ source: 'suggestions', state: null }),
  );
  const onchanged = vi.fn();
  const bulk = new FaceBulk({
    personId: () => 'p1',
    name: () => 'Ana',
    list,
    selection,
    yesLeaves: () => yesLeaves,
    onchanged,
  });
  return { list, selection, bulk, onchanged };
}

beforeEach(() => {
  vi.mocked(actOnFaces).mockReset();
  vi.mocked(moveFaces).mockReset();
  vi.mocked(undoLibraryOperation).mockReset();
});
afterEach(() => vi.restoreAllMocks());

describe('FaceBulk', () => {
  it('asks the server to count first, with a dry run, and writes nothing', async () => {
    const { bulk, selection, list } = await setup();
    selection.toggle('a');
    selection.toggle('b');
    vi.mocked(actOnFaces).mockResolvedValue(
      answer({ n_faces: 2, dry_run: true, op_id: null }),
    );
    await bulk.open('confirm');
    expect(actOnFaces).toHaveBeenCalledWith('confirm', 'p1', {
      face_ids: ['a', 'b'],
      dry_run: true,
    });
    expect(bulk.preview?.n_faces).toBe(2);
    expect(list.items).toHaveLength(5);
  });

  it('applies in ONE request, takes the faces off the list before it answers, and offers Undo', async () => {
    const { bulk, selection, list, onchanged } = await setup();
    selection.toggle('a');
    selection.toggle('c');
    vi.mocked(actOnFaces).mockResolvedValueOnce(
      answer({ n_faces: 2, dry_run: true, op_id: null }),
    );
    await bulk.open('confirm');
    let release!: (r: PeopleWriteResponse) => void;
    vi.mocked(actOnFaces).mockReturnValueOnce(new Promise((r) => (release = r)));
    const done = bulk.apply();
    expect(list.items.map((f) => f.face_id)).toEqual(['b', 'd', 'e']);
    expect(list.total).toBe(38);
    release(answer({ n_faces: 2 }));
    await done;
    expect(vi.mocked(actOnFaces).mock.calls).toHaveLength(2);
    expect(vi.mocked(actOnFaces).mock.calls[1]).toEqual([
      'confirm',
      'p1',
      { face_ids: ['a', 'c'], dry_run: false },
    ]);
    expect(selection.empty).toBe(true);
    expect(bulk.act).toBeNull();
    expect(onchanged).toHaveBeenCalled();
    const toast = toastStore.toasts.at(-1)!;
    expect(toast.text).toBe('2 faces confirmed as Ana');
    expect(toast.action?.label).toBe('Undo');
  });

  it('puts the faces back and shows the served reason when the write is refused', async () => {
    const { bulk, selection, list } = await setup();
    selection.toggle('a');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 1, dry_run: true }));
    await bulk.open('reject');
    vi.mocked(actOnFaces).mockRejectedValueOnce(new Error('The list changed.'));
    await bulk.apply();
    expect(list.items.map((f) => f.face_id)).toEqual(['a', 'b', 'c', 'd', 'e']);
    expect(list.total).toBe(40);
    expect(selection.has('a')).toBe(true);
    expect(toastStore.toasts.at(-1)!.text).toBe('The list changed.');
  });

  it('Undo takes the act back and puts the faces back in the grid where they were', async () => {
    const { bulk, selection, list } = await setup();
    selection.toggle('b');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 1, dry_run: true }));
    await bulk.open('confirm');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 1 }));
    await bulk.apply();
    expect(list.items.map((f) => f.face_id)).toEqual(['a', 'c', 'd', 'e']);
    vi.mocked(undoLibraryOperation).mockResolvedValue({} as never);
    toastStore.toasts.at(-1)!.action!.run();
    await vi.waitFor(() => expect(list.items).toHaveLength(5));
    expect(undoLibraryOperation).toHaveBeenCalledWith('op-7');
    expect(list.items.map((f) => f.face_id)).toEqual(['a', 'b', 'c', 'd', 'e']);
  });

  it('a whole list sends the filter and the count the dry run saw', async () => {
    const { bulk, selection } = await setup();
    selection.selectAll();
    selection.toggle('a');
    vi.mocked(actOnFaces).mockResolvedValueOnce(
      answer({ n_faces: 38, n_skipped: 1, dry_run: true, op_id: null }),
    );
    await bulk.open('confirm');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 38 }));
    await bulk.apply();
    expect(vi.mocked(actOnFaces).mock.calls[1]![2]).toEqual({
      select: { source: 'suggestions', state: null, except_face_ids: ['a'] },
      dry_run: false,
      expected_count: 39,
    });
  });

  it('a yes on a list that keeps the faces marks them confirmed instead of taking them off', async () => {
    const { bulk, selection, list } = await setup(false);
    selection.toggle('a');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 1, dry_run: true }));
    await bulk.open('confirm');
    vi.mocked(actOnFaces).mockResolvedValueOnce(answer({ n_faces: 1 }));
    await bulk.apply();
    expect(list.items).toHaveLength(5);
    expect(list.items[0]!.state).toBe('confirmed');
    expect(list.items[1]!.state).toBe('suggested');
  });

  it('a move names the person first, counts, then moves', async () => {
    const { bulk, selection, list } = await setup();
    selection.toggle('a');
    await bulk.open('move');
    expect(actOnFaces).not.toHaveBeenCalled();
    expect(moveFaces).not.toHaveBeenCalled();
    vi.mocked(moveFaces).mockResolvedValueOnce(
      answer({ n_faces: 1, dry_run: true, person_id: 'p9' }),
    );
    await bulk.choose(person({ person_id: 'p9', name: 'Bo' }));
    expect(moveFaces).toHaveBeenCalledWith('p1', 'p9', {
      face_ids: ['a'],
      dry_run: true,
    });
    vi.mocked(moveFaces).mockResolvedValueOnce(answer({ n_faces: 1, person_id: 'p9' }));
    await bulk.apply();
    expect(list.items.map((f) => f.face_id)).toEqual(['b', 'c', 'd', 'e']);
    expect(toastStore.toasts.at(-1)!.text).toBe('1 face moved to Bo');
  });

  it('a refused count keeps the dialog closed and says why', async () => {
    const { bulk, selection } = await setup();
    selection.toggle('a');
    vi.mocked(actOnFaces).mockRejectedValueOnce(new Error('More than 5,000 faces.'));
    await bulk.open('confirm');
    expect(bulk.preview).toBeNull();
    expect(bulk.error).toBe('More than 5,000 faces.');
  });
});
