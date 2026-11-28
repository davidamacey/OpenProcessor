import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import TidySettings from './TidySettings.svelte';

const getLibrarySettings = vi.fn();
const patchLibrarySettings = vi.fn();
const getQuarantine = vi.fn();
const getStorageTree = vi.fn();
vi.mock('$lib/api_librarySettings', () => ({
  getLibrarySettings: (...a: unknown[]) => getLibrarySettings(...a),
  patchLibrarySettings: (...a: unknown[]) => patchLibrarySettings(...a),
}));
vi.mock('$lib/api_libraryTidy', () => ({
  getQuarantine: (...a: unknown[]) => getQuarantine(...a),
  getStorageTree: (...a: unknown[]) => getStorageTree(...a),
  postStorageTreeBuild: vi.fn(),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const settings = (over: Record<string, unknown> = {}) => ({
  quarantine: false,
  quarantine_days: 30,
  storage_tree: false,
  storage_tree_template: '{yyyy}/{filename}',
  revision: 4,
  ...over,
});

beforeEach(() => {
  for (const m of [
    getLibrarySettings,
    patchLibrarySettings,
    getQuarantine,
    getStorageTree,
  ]) {
    m.mockReset();
  }
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
  getQuarantine.mockResolvedValue({ sentence: 'Served quarantine line.' });
  getStorageTree.mockResolvedValue({
    sentence: 'Served tree line.',
    refusal: null,
    n_links: 0,
    n_pending: 0,
    last_built_at: null,
  });
});

describe('TidySettings', () => {
  it('writes against the revision on screen and Undo writes the opposite', async () => {
    getLibrarySettings.mockResolvedValue(settings());
    patchLibrarySettings.mockResolvedValue(settings({ quarantine: true, revision: 5 }));
    const el = mountUi(TidySettings, {});
    await settle();
    expect(el.querySelector('[data-testid="quarantine-help"]')!.textContent).toBe(
      'Served quarantine line.',
    );
    el.querySelector<HTMLInputElement>('[data-testid="setting-quarantine"]')!.click();
    await settle();
    expect(patchLibrarySettings).toHaveBeenCalledWith({
      quarantine: true,
      expected_revision: 4,
    });
    toastStore.toasts[0]!.action!.run();
    await settle();
    expect(patchLibrarySettings).toHaveBeenLastCalledWith({
      quarantine: false,
      expected_revision: 5,
    });
  });

  it('shows the served refusal and puts the switch back', async () => {
    getLibrarySettings.mockResolvedValue(settings());
    patchLibrarySettings.mockRejectedValue(
      new Error('Turn on the quarantine overlay first.'),
    );
    const el = mountUi(TidySettings, {});
    await settle();
    const box = el.querySelector<HTMLInputElement>('[data-testid="setting-quarantine"]')!;
    box.click();
    await settle();
    expect(el.querySelector('[data-testid="tidy-error"]')!.textContent).toContain(
      'Turn on the quarantine overlay first.',
    );
    expect(box.checked).toBe(false);
  });

  it('turns the tree switch off and says why when the server refuses the tree', async () => {
    getLibrarySettings.mockResolvedValue(settings());
    getStorageTree.mockResolvedValue({
      sentence: 'Served tree line.',
      refusal: 'A bucket store cannot keep a tree.',
      n_links: 0,
      n_pending: 0,
      last_built_at: null,
    });
    const el = mountUi(TidySettings, {});
    await settle();
    expect(
      el.querySelector<HTMLInputElement>('[data-testid="setting-storage-tree"]')!
        .disabled,
    ).toBe(true);
    expect(el.querySelector('[data-testid="storage-tree-refusal"]')!.textContent).toBe(
      'A bucket store cannot keep a tree.',
    );
  });
});
