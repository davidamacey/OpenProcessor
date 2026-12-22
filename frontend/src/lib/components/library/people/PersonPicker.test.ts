import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import PersonPicker from './PersonPicker.svelte';

const getPeople = vi.fn();
vi.mock('$lib/api_libraryPeople', () => ({
  PEOPLE_PAGE_LIMIT: 60,
  getPeople: (...a: unknown[]) => getPeople(...a),
}));

const page = (...names: string[]) => ({
  people: names.map((name, i) => ({
    person_id: `p-${name}`,
    name,
    photo_count: i + 1,
    cover_url: null,
  })),
  next_cursor: null,
  total: names.length,
  total_capped: false,
  total_unknown: false,
});
const settle = async (ms = 0) => {
  await vi.advanceTimersByTimeAsync(ms);
  flushSync();
};
const search = () =>
  document.querySelector<HTMLInputElement>('[data-testid="picker-search"]')!;
const type = (value: string) => {
  search().value = value;
  search().dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};
const names = () =>
  [...document.querySelectorAll('[data-testid="picker-person"]')].map((b) =>
    b.getAttribute('data-person-id'),
  );

beforeEach(() => {
  vi.useFakeTimers();
  getPeople.mockReset().mockResolvedValue(page('Ana', 'Bo'));
  document.body.innerHTML = '';
  return () => vi.useRealTimers();
});

describe('PersonPicker search', () => {
  it('asks the server for the typed words after a pause, and for everyone when cleared', async () => {
    mountUi(PersonPicker, { exceptId: '', onpick: vi.fn() });
    await settle();
    expect(getPeople.mock.calls[0]![0].q).toBeNull();
    getPeople.mockResolvedValue(page('Bo'));
    type('b');
    type('bo ');
    expect(getPeople).toHaveBeenCalledTimes(1);
    await settle(300);
    expect(getPeople).toHaveBeenCalledTimes(2);
    expect(getPeople.mock.calls[1]![0]).toMatchObject({ q: 'bo', named: true });
    expect(names()).toEqual(['p-Bo']);
    getPeople.mockResolvedValue(page('Ana', 'Bo'));
    type('');
    await settle();
    expect(getPeople.mock.calls[2]![0].q).toBeNull();
    expect(names()).toEqual(['p-Ana', 'p-Bo']);
  });

  it('says when no name matches, and keeps the box to change the words', async () => {
    mountUi(PersonPicker, { exceptId: '', emptyText: 'Nobody yet.', onpick: vi.fn() });
    await settle();
    getPeople.mockResolvedValue(page());
    type('zz');
    await settle(300);
    expect(document.body.textContent).toContain('No person matches "zz".');
    expect(document.body.textContent).not.toContain('Nobody yet.');
    expect(search().value).toBe('zz');
  });
});
