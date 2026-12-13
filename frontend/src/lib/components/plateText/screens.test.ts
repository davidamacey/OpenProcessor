/**
 * The text-on-an-object screens against a mocked client: what each draws for the served modes,
 * groups and photos. The browser flows (tabs, links, widths) are in the stubbed e2e files.
 */
import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { API_PREFIX, setScopedPrefix } from '$lib/api';
import { ApiError } from '$lib/api_errors';
import { testProject } from '$lib/test/fixtures/projects';
import { mountUi, snip } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { projectsStore } from '$stores/projects.svelte';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import type {
  PlateTextGroup,
  PlateTextGroups,
  PrivacySettings,
} from '$contracts/ts/libraryWire';

const sentinels = stubSentinels();
const api = vi.hoisted(() => ({
  getPlateTextWords: vi.fn(),
  listPlateTextGroups: vi.fn(),
  listPhotosOfText: vi.fn(),
}));
vi.mock('$lib/api_plateText', () => api);
const privacyApi = vi.hoisted(() => ({ getPrivacy: vi.fn(), putPrivacy: vi.fn() }));
vi.mock('$lib/api_privacy', () => privacyApi);

import GroupsList from './GroupsList.svelte';
import ModeGate from './ModeGate.svelte';
import TextPhotos from './TextPhotos.svelte';
import TextSearch from './TextSearch.svelte';

const POLICY: PrivacySettings = {
  plate_mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: 90,
  faces: { in_app: 'show', shares: 'show', exports: 'show' },
  plates: { in_app: 'show', shares: 'show', exports: 'show' },
  faces_enabled: null,
  outbound_covers: false,
  revision: 3,
  purge_job_id: null,
};
const GROUP: PlateTextGroup = {
  text: 'AB0112XYZ987',
  n_items: 14,
  first_indexed_at: '2026-06-02T08:14:00Z',
  last_indexed_at: '2026-06-02T08:16:30Z',
  representative: {
    crop_id: 'c1',
    box_id: 'b2',
    bbox_norm: [0.42, 0.55, 0.61, 0.63],
    thumbnail_url: '/curation/crops/c1/region_thumbnail?box_id=b2',
    same_text_as: 'c1:b2',
  },
};
const page = (over: Partial<PlateTextGroups> = {}): PlateTextGroups => ({
  next_cursor: null,
  total: 1,
  total_capped: false,
  total_unknown: false,
  effective_mode: 'raw',
  groups: [GROUP],
  ...over,
});
const words = (el: Element) => (el.textContent ?? '').replace(/\s+/g, ' ').trim();

beforeEach(() => {
  vi.resetAllMocks();
  plateTextWords.reset();
  api.getPlateTextWords.mockResolvedValue(WORDS_FIXTURE);
  setScopedPrefix('/curation/projects/shop');
  projectsStore.current = testProject({ slug: 'shop', prefix: API_PREFIX });
});
afterEach(() => {
  document.body.textContent = '';
});

describe('the mode gate', () => {
  const gate = () =>
    mountUi(ModeGate, { children: snip('<p data-testid="inside">content</p>') });

  it('draws its content while text is on', async () => {
    privacyApi.getPrivacy.mockResolvedValue(POLICY);
    const el = gate();
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=inside]')).not.toBeNull(),
    );
  });

  it('says text is switched off, and draws no content, while the effective mode is off', async () => {
    privacyApi.getPrivacy.mockResolvedValue({
      ...POLICY,
      ceiling: 'off',
      effective_mode: 'off',
    });
    const el = gate();
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=empty-state]')).not.toBeNull(),
    );
    expect(words(el)).toContain('Plate text is switched off');
    expect(el.querySelector('[data-testid=inside]')).toBeNull();
    expect(
      el.querySelector('[data-testid=plate-text-open-privacy]')!.getAttribute('href'),
    ).toBe('/p/shop/plate_text/privacy');
  });
});

describe('the groups', () => {
  it('draws each group with its text, count and a link that names the box, not the text', async () => {
    api.listPlateTextGroups.mockResolvedValue(page());
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=group-card]')).not.toBeNull(),
    );
    expect(el.querySelector('[data-testid=group-text]')!.textContent).toBe(
      'AB0112XYZ987',
    );
    expect(words(el.querySelector('[data-testid=group-card]')!)).toContain('14 photos');
    const href = el.querySelector('[data-testid=group-card]')!.getAttribute('href')!;
    expect(href).toBe('/p/shop/plate_text/group?same_text_as=c1%3Ab2');
    expect(href).not.toContain('AB0112');
    expect(words(el.querySelector('[data-testid=groups-total]')!)).toBe(
      '1 group, in text order',
    );
  });

  it('draws a placeholder, no picture, for a group whose plate crop the server withholds', async () => {
    api.listPlateTextGroups.mockResolvedValue(
      page({
        groups: [
          {
            ...GROUP,
            representative: { ...GROUP.representative, thumbnail_url: null },
          },
        ],
      }),
    );
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=group-card]')).not.toBeNull(),
    );
    expect(el.querySelector('[data-testid=group-card] img')).toBeNull();
    expect(words(el.querySelector('[data-testid=group-card]')!)).toContain('No preview');
  });

  it('says one day for a group found on one day, and a span for a group found over several', async () => {
    api.listPlateTextGroups.mockResolvedValue(
      page({
        groups: [
          GROUP,
          {
            ...GROUP,
            representative: { ...GROUP.representative, same_text_as: 'c9:b1' },
            last_indexed_at: '2026-06-09T08:16:30Z',
          },
        ],
        total: 2,
      }),
    );
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=group-card]')).toHaveLength(2),
    );
    const [one, span] = [...el.querySelectorAll('[data-testid=group-card]')].map(words);
    expect(one).not.toContain(' to ');
    expect(span).toContain(' to ');
  });

  it('says a capped total as "10,000+"', async () => {
    api.listPlateTextGroups.mockResolvedValue(
      page({ total: 10000, total_capped: true, next_cursor: 'c2' }),
    );
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=groups-total]')).not.toBeNull(),
    );
    expect(words(el.querySelector('[data-testid=groups-total]')!)).toContain(
      '10,000+ groups',
    );
    expect(el.querySelector('[data-testid=groups-more]')).not.toBeNull();
  });

  it('adds the next page when the end of the list nears, once, and drops a repeated group', async () => {
    const second = { ...GROUP, text: 'ZX9988QWE123' };
    second.representative = { ...GROUP.representative, same_text_as: 'c7:b2' };
    api.listPlateTextGroups
      .mockResolvedValueOnce(page({ next_cursor: 'c2', total: 3 }))
      .mockResolvedValueOnce(
        page({ groups: [GROUP, second], next_cursor: null, total: 3 }),
      );
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=groups-more]')).not.toBeNull(),
    );
    sentinels.enter();
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=group-card]')).toHaveLength(2),
    );
    expect(api.listPlateTextGroups).toHaveBeenLastCalledWith('c2', 40);
    expect(el.querySelector('[data-testid=groups-more]')).toBeNull();
  });

  it('shows that nothing is stored, not an empty list, when the mode is off', async () => {
    api.listPlateTextGroups.mockResolvedValue(
      page({ effective_mode: 'off', groups: [], total: 0 }),
    );
    const el = mountUi(GroupsList);
    await vi.waitFor(() => expect(words(el)).toContain('Plate text is switched off'));
    expect(el.querySelector('[data-testid=group-card]')).toBeNull();
  });

  it('says no text was found when text is on and there is no group', async () => {
    api.listPlateTextGroups.mockResolvedValue(page({ groups: [], total: 0 }));
    const el = mountUi(GroupsList);
    await vi.waitFor(() => expect(words(el)).toContain('No text found yet'));
  });

  it('shows the served failure with a retry', async () => {
    api.listPlateTextGroups.mockRejectedValue(
      new ApiError(500, '/x', { detail: 'Broken.' }),
    );
    const el = mountUi(GroupsList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=error-state]')).not.toBeNull(),
    );
    expect(words(el)).toContain('Broken.');
  });
});

describe('the served words', () => {
  it('say why they did not load, instead of a screen with no words', async () => {
    api.getPlateTextWords.mockRejectedValue(
      new ApiError(500, '/x', { detail: 'No words.' }),
    );
    privacyApi.getPrivacy.mockResolvedValue({
      ...POLICY,
      ceiling: 'off',
      effective_mode: 'off',
    });
    const el = mountUi(ModeGate, { children: snip('<div data-testid="inside"></div>') });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=error-state]')).not.toBeNull(),
    );
    expect(words(el)).toContain('No words.');
  });

  it('label the match kinds and the modes the screens offer', async () => {
    privacyApi.getPrivacy.mockResolvedValue(POLICY);
    const search = mountUi(TextSearch);
    await vi.waitFor(() => expect(search.querySelector('[role=radio]')).not.toBeNull());
    expect([...search.querySelectorAll('[role=radio]')].map((r) => words(r))).toEqual([
      'Exact',
      'Close',
      'Contains',
    ]);
  });
});

describe('the search', () => {
  const photos = {
    items: [],
    next_cursor: null,
    total: 0,
    limit: 60,
    empty_message: 'None.',
  };

  it('cannot search an empty text and sends the text with the match kind', async () => {
    api.listPhotosOfText.mockResolvedValue(photos);
    const el = mountUi(TextSearch);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=text-search-submit]')).not.toBeNull(),
    );
    const submit = el.querySelector<HTMLButtonElement>(
      '[data-testid=text-search-submit]',
    )!;
    expect(submit.disabled).toBe(true);
    const input = el.querySelector<HTMLInputElement>('[data-testid=text-search-input]')!;
    input.value = '  AB01 ';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    [...el.querySelectorAll<HTMLButtonElement>('[role=radio]')]
      .find((r) => words(r) === 'Contains')!
      .click();
    flushSync();
    submit.click();
    await vi.waitFor(() => expect(api.listPhotosOfText).toHaveBeenCalled());
    expect(api.listPhotosOfText.mock.calls[0]![0]).toEqual({
      text: 'AB01',
      match: 'fragment',
    });
  });
});

describe('the photos of a text', () => {
  const crop = (id: string) => ({ id, class_name: id === 'k2' ? null : 'widget' });
  const served = (ids: string[], next: string | null) => ({
    items: ids.map(crop),
    total: 3,
    next_cursor: next,
    limit: 60,
  });

  it('draws a tile per photo that opens the item in the Workspace, and pages by the served cursor', async () => {
    api.listPhotosOfText
      .mockResolvedValueOnce(served(['k1', 'k2'], 'n2'))
      .mockResolvedValueOnce(served(['k3'], null));
    const el = mountUi(TextPhotos, { query: { sameTextAs: 'c1:b2' } });
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=photo-tile]')).toHaveLength(2),
    );
    const tiles = [...el.querySelectorAll('[data-testid=photo-tile]')];
    expect(tiles[0]!.getAttribute('href')).toBe(
      '/p/shop/workspace?view=gallery&focus=item%3Ak1',
    );
    expect(words(tiles[1]!)).toContain('No class yet');
    expect(words(el.querySelector('[data-testid=photos-total]')!)).toBe('3 photos');
    sentinels.enter();
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid=photo-tile]')).toHaveLength(3),
    );
    expect(api.listPhotosOfText.mock.calls[1]).toEqual([
      { sameTextAs: 'c1:b2' },
      'n2',
      60,
    ]);
  });

  it('says the served sentence of an empty search when the list names none', async () => {
    api.listPhotosOfText.mockResolvedValue({
      items: [],
      next_cursor: null,
      total: 0,
      limit: 60,
    });
    const el = mountUi(TextPhotos, { query: { text: 'X' } });
    await vi.waitFor(() => expect(words(el)).toContain(WORDS_FIXTURE.no_photos_sentence));
  });

  it('says the served sentence when no photo is found', async () => {
    api.listPhotosOfText.mockResolvedValue({
      ...served([], null),
      total: 0,
      empty_message: 'Nothing here.',
    });
    const el = mountUi(TextPhotos, { query: { text: 'X' } });
    await vi.waitFor(() => expect(words(el)).toContain('Nothing here.'));
  });
});
