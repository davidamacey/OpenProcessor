import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Person } from '$contracts/ts/libraryWire';
import { goto } from '$app/navigation';
import { noteNavigation } from '$lib/navigation/historyBack';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { visit } from '$lib/test/pageState.svelte';
import PersonScreen from '$lib/components/library/people/PersonScreen.svelte';

type Arrived = (nav: { from: { url: URL } | null }) => void;
const sentinels = stubSentinels();
laidOut();

const arrived: Arrived[] = [];

vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  beforeNavigate: vi.fn(),
  afterNavigate: (cb: Arrived) => arrived.push(cb),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$lib/api_libraryPeople', async (importActual) => ({
  ...(await importActual<typeof import('$lib/api_libraryPeople')>()),
  getPerson: vi.fn(),
  patchPerson: vi.fn(),
  getPersonFaces: vi.fn(),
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
  pinned: false,
  often_with: [],
  groups: [],
};

const face = (n: number) => ({
  face_id: `f${n}`,
  image_id: `i${n}`,
  thumbnail_url: `/t/${n}`,
  score: 0.9,
  state: 'confirmed',
  quality: 0.8,
});
const faceCount = { total: 3, total_capped: false, total_unknown: false };

beforeEach(() => {
  arrived.length = 0;
  sessionStorage.clear();
  visit('/p/default/library/people/p1?tab=faces');
  vi.mocked(getPerson).mockResolvedValue(person);
  vi.mocked(getPersonFaces).mockImplementation(((
    _id: string,
    q: { cursor: string | null },
  ) =>
    Promise.resolve(
      q.cursor === null
        ? { faces: [face(1), face(2)], next_cursor: 'c2', ...faceCount }
        : { faces: [face(3)], next_cursor: null, ...faceCount },
    )) as never);
  // A click on a link must not navigate jsdom; the router does that in the app.
  document.addEventListener('click', preventNavigation);
});

const preventNavigation = (e: Event) => e.preventDefault();
afterEach(() => {
  document.removeEventListener('click', preventNavigation);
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

describe('PersonScreen navigation', () => {
  it('switches Photos and Faces by replacing the history entry, not adding one', async () => {
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    vi.mocked(goto).mockClear();
    const photosTab = document.querySelector<HTMLElement>('[data-tab="photos"]')!;
    photosTab.click();
    expect(goto).toHaveBeenCalledWith(expect.stringContaining('/library/people/p1'), {
      replaceState: true,
    });
    document.querySelector<HTMLElement>('[data-tab="faces"]')!.click();
    expect(goto).toHaveBeenLastCalledWith(expect.stringContaining('?tab=faces'), {
      replaceState: true,
    });
  });

  it('goes to the People list from any tab, whatever the history holds', async () => {
    noteNavigation({ url: new URL('http://localhost/p/default/library/photo/i1') });
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    const link = q('page-back') as HTMLAnchorElement;
    expect(link.getAttribute('href')).toContain('/library/people');
    expect(link.getAttribute('href')).not.toContain('/people/p1');
    const click = new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 });
    link.dispatchEvent(click);
    expect(back).not.toHaveBeenCalled();
    back.mockRestore();
  });
});

describe('PersonScreen', () => {
  it('shows who the person is often with above the photos', async () => {
    vi.mocked(getPerson).mockResolvedValue({
      ...person,
      often_with: [
        { person_id: 'p2', name: 'Bruno', n_days: 4, last_date: '2026-06-14' },
      ],
    });
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    expect(q('person-often-with')!.textContent).toContain('Bruno');
    expect(q('person-groups')).toBeNull();
  });

  it('keeps one primary: the review link steps back while faces are chosen', async () => {
    vi.mocked(getPerson).mockResolvedValue({ ...person, suggested_count: 7 });
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    expect(q('person-review')!.className).toContain('btn-primary');
    q('faces-bar-select-loaded')!.click();
    await settle();
    expect(q('faces-bar-confirm')).not.toBeNull();
    expect(q('person-review')!.className).not.toContain('btn-primary');
    q('faces-bar-clear')!.click();
    await settle();
    expect(q('person-review')!.className).toContain('btn-primary');
  });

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

  it('back from the viewer, puts focus on the face whose photo was opened, reading on to its page', async () => {
    mountUi(PersonScreen, { personId: 'p1' });
    await settle();
    sentinels.enter();
    await settle();
    document.querySelector<HTMLElement>('[data-image-id="i3"] a')!.click();
    document.body.textContent = '';

    // The person's page is mounted again, and told it came back from the viewer while the person
    // is still being read: the faces tab is not on the page yet.
    mountUi(PersonScreen, { personId: 'p1' });
    arrived[arrived.length - 1]!({
      from: { url: new URL('http://localhost/p/default/library/photo/i3') },
    });
    await settle();
    await settle();
    await settle();
    expect(document.activeElement).toBe(document.querySelector('[data-image-id="i3"] a'));
  });
});
