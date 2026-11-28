import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { LibrarySettings } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_librarySettings', () => ({
  getLibrarySettings: vi.fn(),
  patchLibrarySettings: vi.fn(),
}));
import { getLibrarySettings, patchLibrarySettings } from '$lib/api_librarySettings';
import PeopleSettings from '$lib/components/library/settings/PeopleSettings.svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

const settings = (over: Partial<LibrarySettings> = {}) =>
  ({
    faces_enabled: true,
    face_regions_import: false,
    face_regions_export: false,
    revision: 3,
    ...over,
  }) as LibrarySettings;

afterEach(() => {
  vi.mocked(getLibrarySettings).mockReset();
  vi.mocked(patchLibrarySettings).mockReset();
  vi.restoreAllMocks();
});

async function mount(read = settings()) {
  vi.mocked(getLibrarySettings).mockResolvedValue(read);
  const host = mountUi(PeopleSettings);
  await vi.waitFor(() =>
    expect(host.querySelector('[data-testid=setting-faces-enabled]')).not.toBeNull(),
  );
  return host;
}

const box = (host: HTMLElement, id: string) =>
  host.querySelector<HTMLInputElement>(`[data-testid=${id}]`)!;

describe('PeopleSettings', () => {
  it('shows the two sections with each switch as saved', async () => {
    const host = await mount(settings({ face_regions_import: true }));
    const headings = [...host.querySelectorAll('h2')].map((h) => h.textContent);
    expect(headings).toEqual(['Faces', 'Face names in files']);
    expect(box(host, 'setting-faces-enabled').checked).toBe(true);
    expect(box(host, 'setting-face-regions-import').checked).toBe(true);
    expect(box(host, 'setting-face-regions-export').checked).toBe(false);
  });

  it('writes a switch against the revision just read and offers Undo', async () => {
    const host = await mount();
    const push = vi.spyOn(toastStore, 'push');
    vi.mocked(patchLibrarySettings).mockResolvedValue(
      settings({ faces_enabled: false, revision: 4 }),
    );
    vi.mocked(getLibrarySettings).mockResolvedValue(settings({ revision: 5 }));
    const faces = box(host, 'setting-faces-enabled');
    faces.checked = false;
    faces.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(patchLibrarySettings).toHaveBeenCalledTimes(1));
    expect(patchLibrarySettings).toHaveBeenCalledWith({
      faces_enabled: false,
      expected_revision: 5,
    });
    await vi.waitFor(() => expect(push).toHaveBeenCalled());
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('Face recognition is off');
    expect(toast.action!.label).toBe('Undo');
  });

  it('shows the served refusal and puts the switch back', async () => {
    const host = await mount();
    vi.mocked(patchLibrarySettings).mockRejectedValue(
      new Error('The settings changed since you opened them.'),
    );
    const imp = box(host, 'setting-face-regions-import');
    imp.checked = true;
    imp.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=people-settings-error]')).not.toBeNull(),
    );
    flushSync();
    expect(
      host.querySelector('[data-testid=people-settings-error]')!.textContent,
    ).toContain('The settings changed since you opened them.');
    expect(imp.checked).toBe(false);
  });

  it('says the settings could not be read and reads them again', async () => {
    vi.mocked(getLibrarySettings).mockRejectedValueOnce(new Error('down'));
    const host = mountUi(PeopleSettings);
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=people-settings-failed]')).not.toBeNull(),
    );
    vi.mocked(getLibrarySettings).mockResolvedValue(settings());
    host.querySelector<HTMLButtonElement>('[data-testid=people-settings-retry]')!.click();
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=setting-faces-enabled]')).not.toBeNull(),
    );
  });
});
