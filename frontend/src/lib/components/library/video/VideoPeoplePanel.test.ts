/** The people panel: loading, failed with retry, each person with the served spans that seek, and the served note. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoPeople } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import VideoPeoplePanel from './VideoPeoplePanel.svelte';

const api = vi.hoisted(() => ({ getVideoPeople: vi.fn() }));
vi.mock('$lib/api_libraryVideo', () => api);

const people = (over: Partial<VideoPeople> = {}): VideoPeople => ({
  image_id: 'i1',
  note: '',
  people: [
    {
      person_id: 'p1',
      name: 'Ana',
      cover_url: '/curation/projects/holiday/library/people/p1/cover',
      spans: [
        { start_s: 12, end_s: 20, words: '0:12 to 0:20' },
        { start_s: 70, end_s: 75, words: '1:10 to 1:15' },
      ],
    },
    { person_id: 'p2', name: null, cover_url: null, spans: [] },
  ],
  ...over,
});
const spans = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLElement>('[data-testid="video-person-span"]'),
];

beforeEach(() => api.getVideoPeople.mockReset());

describe('VideoPeoplePanel', () => {
  it('lists each person by name with the served words of every span', async () => {
    api.getVideoPeople.mockResolvedValue(people());
    const el = mountUi(VideoPeoplePanel, { imageId: 'i1', onseek: vi.fn() });
    expect(el.querySelector('[data-testid="video-people-loading"]')).not.toBeNull();
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid="video-person"]').length).toBe(2),
    );
    const first = el.querySelector('[data-testid="video-person"]')!;
    expect(first.textContent).toContain('Ana');
    expect(first.querySelector('img')!.getAttribute('src')).toContain('/people/p1/cover');
    expect(spans(el).map((s) => s.textContent!.trim())).toEqual([
      '0:12 to 0:20',
      '1:10 to 1:15',
    ]);
    expect(el.textContent).toContain('Unnamed person');
  });

  it('moves the player to the start of a pressed span', async () => {
    api.getVideoPeople.mockResolvedValue(people());
    const onseek = vi.fn();
    const el = mountUi(VideoPeoplePanel, { imageId: 'i1', onseek });
    await vi.waitFor(() => expect(spans(el).length).toBe(2));
    spans(el)[1]!.click();
    expect(onseek).toHaveBeenCalledWith(70);
  });

  it('says the served note when no one is listed', async () => {
    api.getVideoPeople.mockResolvedValue(
      people({ people: [], note: 'This video has not been analyzed yet.' }),
    );
    const el = mountUi(VideoPeoplePanel, { imageId: 'i1', onseek: vi.fn() });
    await vi.waitFor(() =>
      expect(
        el.querySelector('[data-testid="video-people-note"]')!.textContent,
      ).toContain('not been analyzed yet'),
    );
  });

  it('shows the failure with a retry that reads again', async () => {
    api.getVideoPeople.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VideoPeoplePanel, { imageId: 'i1', onseek: vi.fn() });
    await vi.waitFor(() => expect(el.textContent).toContain('The people did not load'));
    api.getVideoPeople.mockResolvedValue(people());
    const retry = [...el.querySelectorAll('button')].find((b) =>
      /try again|retry/i.test(b.textContent ?? ''),
    );
    expect(retry).toBeDefined();
    retry!.click();
    await vi.waitFor(() => expect(spans(el).length).toBe(2));
  });
});
