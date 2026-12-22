import { afterEach, describe, expect, it, vi } from 'vitest';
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
vi.mock('$lib/api_libraryTidy', () => ({
  getQuarantine: vi.fn().mockResolvedValue({ sentence: 'Quarantine line.' }),
  getStorageTree: vi.fn().mockResolvedValue({
    sentence: 'Tree line.',
    refusal: null,
    n_links: 0,
    n_pending: 0,
    last_built_at: null,
  }),
  postStorageTreeBuild: vi.fn(),
  getExportTemplate: vi.fn().mockResolvedValue({
    creator: null,
    rights: null,
    credit: null,
    usage_terms: null,
    revision: 0,
    json_schema: {},
  }),
  putExportTemplate: vi.fn(),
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

afterEach(() => {
  vi.mocked(getLibrarySettings).mockReset();
  vi.mocked(patchLibrarySettings).mockReset();
});

describe('the settings page with its real people and tidy sections', () => {
  it('chains one revision through a write from each section and the page itself', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings({ revision: 7 }));
    let current = librarySettings({ revision: 7 });
    vi.mocked(patchLibrarySettings).mockImplementation(async (patch) => {
      current = Object.assign({}, current, patch, { revision: current.revision + 1 });
      return current;
    });
    const host = mountUi(LibrarySettings);
    const switchOf = (id: string) =>
      vi.waitFor(() => {
        const box = host.querySelector<HTMLInputElement>(`[data-testid=${id}]`);
        expect(box).not.toBeNull();
        return box!;
      });
    const nth = (n: number) => vi.mocked(patchLibrarySettings).mock.calls[n]![0];

    (await switchOf('setting-faces-enabled')).click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(nth(0)).toMatchObject({ faces_enabled: false, expected_revision: 7 });

    await vi.waitFor(() =>
      expect(
        host.querySelector<HTMLInputElement>('[data-testid=setting-quarantine]')!
          .disabled,
      ).toBe(false),
    );
    host.querySelector<HTMLInputElement>('[data-testid=setting-quarantine]')!.click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(2));
    expect(nth(1)).toMatchObject({ quarantine: true, expected_revision: 8 });

    await vi.waitFor(() =>
      expect(
        host.querySelector<HTMLInputElement>('[data-testid=setting-memories-enabled]')!
          .disabled,
      ).toBe(false),
    );
    host
      .querySelector<HTMLInputElement>('[data-testid=setting-memories-enabled]')!
      .click();
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(3));
    expect(nth(2)).toMatchObject({ expected_revision: 9 });
    // no section read the settings of its own: the page read them once
    expect(getLibrarySettings).toHaveBeenCalledTimes(1);
  });

  it('shows a refusal once, beside the control that was refused', async () => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings());
    vi.mocked(patchLibrarySettings).mockRejectedValue(
      new Error('The settings changed since you opened them.'),
    );
    const host = mountUi(LibrarySettings);
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=setting-quarantine]')).not.toBeNull(),
    );
    host.querySelector<HTMLInputElement>('[data-testid=setting-quarantine]')!.click();
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=settings-error]')!.textContent).toContain(
        'The settings changed since you opened them.',
      ),
    );
    expect(host.querySelectorAll('[role=alert]')).toHaveLength(1);
    const alert = host.querySelector('[data-testid=settings-error]')!;
    expect(
      alert.previousElementSibling!.querySelector('[data-testid=setting-quarantine]'),
    ).not.toBeNull();
  });

  it.each([
    ['setting-faces-enabled'],
    ['setting-memories-enabled'],
    ['setting-machine-captions'],
  ])('puts the refusal of %s beside it', async (testid) => {
    vi.mocked(getLibrarySettings).mockResolvedValue(librarySettings());
    vi.mocked(patchLibrarySettings).mockRejectedValue(new Error('Refused.'));
    const host = mountUi(LibrarySettings);
    const box = await vi.waitFor(() => {
      const el = host.querySelector<HTMLInputElement>(`[data-testid=${testid}]`);
      expect(el).not.toBeNull();
      return el!;
    });
    box.click();
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=settings-error]')).not.toBeNull(),
    );
    expect(
      host
        .querySelector('[data-testid=settings-error]')!
        .previousElementSibling!.querySelector(`[data-testid=${testid}]`),
    ).not.toBeNull();
  });
});
