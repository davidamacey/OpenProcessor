import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';

vi.mock('$lib/api_librarySettings', async () => {
  const actual = await vi.importActual<typeof import('$lib/api_librarySettings')>(
    '$lib/api_librarySettings',
  );
  return { ...actual, getLibrarySettings: vi.fn(), patchLibrarySettings: vi.fn() };
});
vi.mock('$lib/api_libraryThings', () => ({
  getThingsStatus: vi.fn().mockResolvedValue({
    state: 'off',
    reason: '',
    n_meanings: 0,
    last_run_at: null,
  }),
}));
vi.mock('$components/library/settings/PeopleSettings.svelte', async () => ({
  default: (await import('$lib/test/SettingsSectionProbe.svelte')).default,
}));
vi.mock('$components/library/settings/TidySettings.svelte', async () => ({
  default: (await import('$lib/test/SettingsSectionProbe.svelte')).default,
}));
vi.mock('$components/library/encoder/LibraryEncoderRow.svelte', () => ({
  default: () => {},
}));
vi.mock('$components/library/calendar/RankingSection.svelte', () => ({
  default: () => {},
}));

import { getLibrarySettings, patchLibrarySettings } from '$lib/api_librarySettings';
import LibrarySettings from '$components/library/calendar/LibrarySettings.svelte';
import { librarySettings } from '$lib/test/fixtures/libraryWire';

afterEach(() => vi.mocked(patchLibrarySettings).mockReset());

describe('the settings page and its sections', () => {
  it('links to the Processing page', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings({ revision: 7 }));
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=settings-processing-link]')).not.toBeNull(),
    );
    expect(
      host.querySelector('[data-testid=settings-processing-link]')!.getAttribute('href'),
    ).toMatch(/\/settings\/processing$/);
  });

  it('sends the served machine_captions key from its own switch', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(
      librarySettings({ revision: 9, machine_captions: true }),
    );
    vi.mocked(patchLibrarySettings).mockResolvedValue(
      librarySettings({ revision: 10, machine_captions: false }),
    );
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=setting-machine-captions]')).not.toBeNull(),
    );
    const box = host.querySelector<HTMLInputElement>(
      '[data-testid=setting-machine-captions]',
    )!;
    expect(box.checked).toBe(true);
    box.click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(vi.mocked(patchLibrarySettings).mock.calls[0]![0]).toEqual({
      machine_captions: false,
      expected_revision: 9,
    });
  });

  it('hands each section the page settings and its one writer, so there is one revision', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings({ revision: 7 }));
    vi.mocked(patchLibrarySettings).mockResolvedValue(librarySettings({ revision: 8 }));
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(
        host.querySelectorAll('[data-testid=probe-revision]').length,
      ).toBeGreaterThan(1),
    );
    const probes = (): HTMLElement[] => [
      ...host.querySelectorAll<HTMLElement>('[data-testid=section-probe]'),
    ];
    expect(
      probes().map((p) => p.querySelector('[data-testid=probe-revision]')!.textContent),
    ).toEqual(expect.arrayContaining(['7']));

    // A write from a section goes against the page's revision and updates it for everyone.
    host.querySelector<HTMLButtonElement>('[data-testid=probe-write]')!.click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(vi.mocked(patchLibrarySettings).mock.calls[0]![0]).toMatchObject({
      quarantine_days: 45,
      expected_revision: 7,
    });
    await vi.waitFor(() => {
      flushSync();
      expect(
        probes().every(
          (p) => p.querySelector('[data-testid=probe-revision]')!.textContent === '8',
        ),
      ).toBe(true);
    });

    // The page's own next write is against the revision the section's write produced.
    host
      .querySelector<HTMLInputElement>('[data-testid=setting-memories-enabled]')
      ?.click();
    host.querySelector<HTMLButtonElement>('[data-testid=probe-write]')!.click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(2));
    expect(vi.mocked(patchLibrarySettings).mock.calls[1]![0]).toMatchObject({
      expected_revision: 8,
    });
  });

  it('lists the served search languages and writes a changed choice', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(
      librarySettings({
        revision: 3,
        search_languages: ['es', 'fr'],
        search_language_options: ['de', 'es', 'fr'],
        search_translation: 'local',
      }),
    );
    vi.mocked(patchLibrarySettings).mockResolvedValue(librarySettings({ revision: 4 }));
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(
        host.querySelector('[data-testid=setting-search-language-de]'),
      ).not.toBeNull(),
    );
    const box = (code: string): HTMLInputElement =>
      host.querySelector<HTMLInputElement>(
        `[data-testid=setting-search-language-${code}]`,
      )!;
    expect(['de', 'es', 'fr'].map((c) => box(c).checked)).toEqual([false, true, true]);
    expect(host.querySelector('[data-testid=setting-search-language-zh]')).toBeNull();

    box('de').click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(vi.mocked(patchLibrarySettings).mock.calls[0]![0]).toMatchObject({
      search_languages: ['de', 'es', 'fr'],
      expected_revision: 3,
    });
  });

  it('writes the translation choice from the three labeled options', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings({ revision: 5 }));
    vi.mocked(patchLibrarySettings).mockResolvedValue(librarySettings({ revision: 6 }));
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(
        host.querySelector('[data-testid=setting-search-translation]'),
      ).not.toBeNull(),
    );
    const select = host.querySelector<HTMLSelectElement>(
      '[data-testid=setting-search-translation]',
    )!;
    expect([...select.options].map((o) => o.value)).toEqual([
      'off',
      'local',
      'hosted_text_only',
    ]);
    expect(select.value).toBe('local');
    select.value = 'hosted_text_only';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(vi.mocked(patchLibrarySettings).mock.calls[0]![0]).toMatchObject({
      search_translation: 'hosted_text_only',
      expected_revision: 5,
    });
  });
});
