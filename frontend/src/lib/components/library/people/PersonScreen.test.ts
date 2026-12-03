import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Person } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import { visit } from '$lib/test/pageState.svelte';
import PersonScreen from '$lib/components/library/people/PersonScreen.svelte';

vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  afterNavigate: vi.fn(),
  beforeNavigate: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$lib/api_libraryPeople', () => ({
  getPerson: vi.fn(),
  patchPerson: vi.fn(),
  getPersonFaces: vi.fn(),
  FACES_PAGE_LIMIT: 60,
}));
import { getPerson, getPersonFaces } from '$lib/api_libraryPeople';

const person: Person = {
  person_id: 'p1',
  name: 'Ana',
  hidden: false,
  photo_count: 4,
  cover_url: null,
  face_count: 0,
  suggested_count: 0,
  state: 'named',
  revision: 1,
  birth_date: null,
  age_years: null,
};

beforeEach(() => {
  visit('/p/default/library/people/p1?tab=faces');
  vi.mocked(getPerson).mockResolvedValue(person);
  vi.mocked(getPersonFaces).mockResolvedValue({
    faces: [],
    next_cursor: null,
    total: 0,
    total_capped: false,
    total_unknown: false,
  } as never);
});

afterEach(() => {
  document.body.textContent = '';
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

function escape(): void {
  document
    .querySelector('[role=dialog]')!
    .dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
}

describe('PersonScreen', () => {
  it('puts focus back on the birth-date button when its dialog closes', async () => {
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    const opener = q('person-birth')!;
    opener.focus();
    opener.click();
    await settle();
    expect(document.querySelector('[role=dialog]')).not.toBeNull();
    escape();
    await settle();
    expect(document.querySelector('[role=dialog]')).toBeNull();
    expect(document.activeElement).toBe(q('person-birth'));
  });

  it('puts focus back on the menu button when a dialog the menu opened closes', async () => {
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    q('person-menu')!.click();
    flushSync();
    document.querySelector<HTMLElement>('[role=menuitem]:not([disabled])')!.click();
    await settle();
    expect(document.querySelector('[role=dialog]')).not.toBeNull();
    escape();
    await settle();
    expect(document.querySelector('[role=dialog]')).toBeNull();
    expect(document.activeElement).toBe(q('person-menu'));
  });
});
