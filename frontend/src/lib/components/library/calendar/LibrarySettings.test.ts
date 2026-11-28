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
});
