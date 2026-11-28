import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryPeople', () => ({ getPerson: vi.fn(), patchPerson: vi.fn() }));
import { getPerson, patchPerson } from '$lib/api_libraryPeople';
import { PersonStore } from '$lib/components/library/people/personStore.svelte';
import { toastStore } from '$stores/toast.svelte';
import type { Person } from '$contracts/ts/libraryWire';
import { person as personFixture } from '$lib/test/fixtures/libraryWire';

const person = (revision: number, over: Partial<Person> = {}) =>
  personFixture({
    name: 'Ana',
    photo_count: 4,
    face_count: 5,
    suggested_count: 2,
    state: 'named',
    revision,
    ...over,
  });

afterEach(() => {
  vi.restoreAllMocks();
  vi.mocked(getPerson).mockReset();
  vi.mocked(patchPerson).mockReset();
});

describe('PersonStore', () => {
  it('reads the person and fails with the error when it cannot', async () => {
    vi.mocked(getPerson).mockResolvedValueOnce(person(4));
    const store = new PersonStore('p1');
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.person?.name).toBe('Ana');

    vi.mocked(getPerson).mockRejectedValueOnce(new Error('gone'));
    await store.load();
    expect(store.status).toBe('failed');
  });

  it('writes against the revision on screen and takes the new card', async () => {
    vi.mocked(getPerson).mockResolvedValue(person(4));
    const store = new PersonStore('p1');
    await store.load();
    vi.mocked(patchPerson).mockResolvedValue(person(5, { name: 'Ana Maria' }));
    expect(await store.change({ name: 'Ana Maria' })).toBe(true);
    expect(patchPerson).toHaveBeenCalledWith('p1', {
      name: 'Ana Maria',
      hidden: null,
      cover_face_id: null,
      expected_revision: 4,
    });
    expect(store.person?.revision).toBe(5);
  });

  it('shows the served reason and reads the person again when the revision is stale', async () => {
    vi.mocked(getPerson).mockResolvedValue(person(4));
    const store = new PersonStore('p1');
    await store.load();
    const error = vi.spyOn(toastStore, 'error');
    vi.mocked(patchPerson).mockRejectedValue(
      new Error('This person changed. Try again.'),
    );
    vi.mocked(getPerson).mockResolvedValue(person(6));
    expect(await store.change({ hidden: true })).toBe(false);
    expect(error).toHaveBeenCalledWith('This person changed. Try again.');
    await vi.waitFor(() => expect(store.person?.revision).toBe(6));
  });

  it('sets the birth date against the revision, and clears it with null', async () => {
    vi.mocked(getPerson).mockResolvedValue(person(4));
    const store = new PersonStore('p1');
    await store.load();
    vi.mocked(patchPerson).mockResolvedValue(person(5));
    const date = { day: 12, month: 3, year: null };
    expect(await store.setBirthDate(date)).toEqual({ ok: true });
    expect(patchPerson).toHaveBeenCalledWith('p1', {
      name: null,
      hidden: null,
      cover_face_id: null,
      birth_date: date,
      expected_revision: 4,
    });
    vi.mocked(patchPerson).mockResolvedValue(person(6));
    await store.setBirthDate(null);
    expect(vi.mocked(patchPerson).mock.calls[1]?.[1].birth_date).toBeNull();
  });

  it('returns the served sentence when a birth date is refused', async () => {
    vi.mocked(getPerson).mockResolvedValue(person(4));
    const store = new PersonStore('p1');
    await store.load();
    vi.mocked(patchPerson).mockRejectedValue(new Error('April has 30 days.'));
    expect(await store.setBirthDate({ day: 31, month: 4, year: null })).toEqual({
      ok: false,
      error: 'April has 30 days.',
    });
  });
});
