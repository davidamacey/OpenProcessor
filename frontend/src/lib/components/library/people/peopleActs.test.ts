import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryPeople', () => ({
  confirmFaces: vi.fn(),
  rejectFaces: vi.fn(),
  getPerson: vi.fn(),
  patchPerson: vi.fn(),
  mergePeople: vi.fn(),
}));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
import { undoLibraryOperation } from '$lib/api_library';
import {
  confirmFaces,
  getPerson,
  mergePeople,
  patchPerson,
  rejectFaces,
} from '$lib/api_libraryPeople';
import {
  judgeFaces,
  mergeInto,
  personLabel,
  setPeopleHidden,
} from '$lib/components/library/people/peopleActs';
import { toastStore } from '$stores/toast.svelte';

const answer = (n: number) => ({ n_faces: n, person_id: 'p1', op_id: 'op-3' });

afterEach(() => {
  vi.restoreAllMocks();
  vi.mocked(confirmFaces).mockReset();
  vi.mocked(rejectFaces).mockReset();
  vi.mocked(undoLibraryOperation).mockReset();
  vi.mocked(getPerson).mockReset();
  vi.mocked(patchPerson).mockReset();
  vi.mocked(mergePeople).mockReset();
});

describe('personLabel', () => {
  it('names the person, or says "this person" while unnamed', () => {
    expect(personLabel('Ana')).toBe('Ana');
    expect(personLabel(null)).toBe('this person');
  });
});

describe('judgeFaces', () => {
  it('confirms, tells the served count and undoes by the recorded operation', async () => {
    const push = vi.spyOn(toastStore, 'push');
    vi.mocked(confirmFaces).mockResolvedValue(answer(3));
    const onchanged = vi.fn();
    expect(await judgeFaces('confirm', 'p1', 'Ana', ['a', 'b', 'c'], onchanged)).toBe(
      true,
    );
    expect(confirmFaces).toHaveBeenCalledWith('p1', ['a', 'b', 'c']);
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('3 faces confirmed as Ana');
    expect(onchanged).toHaveBeenCalledTimes(1);
    vi.mocked(undoLibraryOperation).mockResolvedValue({} as never);
    toast.action!.run();
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledTimes(2));
    expect(undoLibraryOperation).toHaveBeenCalledWith('op-3');
  });

  it('rejects with its own words and route', async () => {
    const push = vi.spyOn(toastStore, 'push');
    vi.mocked(rejectFaces).mockResolvedValue(answer(1));
    await judgeFaces('reject', 'p1', null, ['a'], vi.fn());
    expect(rejectFaces).toHaveBeenCalledWith('p1', ['a']);
    expect(confirmFaces).not.toHaveBeenCalled();
    expect(push.mock.calls[0]![0].text).toBe('1 face marked as not this person');
  });

  it('shows the served reason when the write fails', async () => {
    const error = vi.spyOn(toastStore, 'error');
    vi.mocked(confirmFaces).mockRejectedValue(
      new Error('Someone else changed this person.'),
    );
    const onchanged = vi.fn();
    expect(await judgeFaces('confirm', 'p1', 'Ana', ['a'], onchanged)).toBe(false);
    expect(error).toHaveBeenCalledWith('Someone else changed this person.');
    expect(onchanged).not.toHaveBeenCalled();
  });
});

const card = (id: string, revision: number, name: string | null = id) => ({
  person_id: id,
  name,
  hidden: false,
  photo_count: 2,
  cover_url: null,
  face_count: 3,
  suggested_count: 0,
  state: 'named',
  revision,
  birth_date: null,
  age_years: null,
});

describe('mergeInto', () => {
  it('merges the others into the kept person against every current revision', async () => {
    vi.mocked(getPerson).mockImplementation(async (id) =>
      card(id, id === 'a' ? 4 : id === 'b' ? 2 : 7),
    );
    vi.mocked(mergePeople).mockResolvedValue(card('a', 5, 'Ana'));
    const success = vi.spyOn(toastStore, 'success');
    const merged = await mergeInto(['a', 'b', 'c'], 'a');
    expect(merged?.name).toBe('Ana');
    expect(mergePeople).toHaveBeenCalledWith({
      person_ids: ['b', 'c'],
      into_person_id: 'a',
      expected_revisions: { a: 4, b: 2, c: 7 },
    });
    expect(success).toHaveBeenCalledWith('3 people merged into Ana');
  });

  it('shows the served reason and merges nothing when a person changed', async () => {
    vi.mocked(getPerson).mockResolvedValue(card('a', 1));
    vi.mocked(mergePeople).mockRejectedValue(new Error('Ana changed. Try again.'));
    const error = vi.spyOn(toastStore, 'error');
    expect(await mergeInto(['a', 'b'], 'a')).toBeNull();
    expect(error).toHaveBeenCalledWith('Ana changed. Try again.');
  });
});

describe('setPeopleHidden', () => {
  it('hides each person at their revision and offers Undo that shows them again', async () => {
    vi.mocked(getPerson).mockImplementation(async (id) => card(id, id === 'a' ? 4 : 9));
    vi.mocked(patchPerson).mockResolvedValue(card('a', 5));
    const push = vi.spyOn(toastStore, 'push');
    const onchanged = vi.fn();
    expect(await setPeopleHidden(['a', 'b'], true, onchanged)).toBe(true);
    expect(
      vi
        .mocked(patchPerson)
        .mock.calls.map((c) => [c[0], c[1].hidden, c[1].expected_revision]),
    ).toEqual([
      ['a', true, 4],
      ['b', true, 9],
    ]);
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('2 people hidden from People');
    toast.action!.run();
    await vi.waitFor(() => expect(vi.mocked(patchPerson)).toHaveBeenCalledTimes(4));
    expect(vi.mocked(patchPerson).mock.calls[2]![1].hidden).toBe(false);
  });
});
