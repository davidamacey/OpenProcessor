import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import type { LibrarySettings } from '$contracts/ts/libraryWire';
import { librarySettings } from '$lib/test/fixtures/libraryWire';
import { deferredJob, startedRef } from '$lib/test/jobFixture';
import TidySettings from './TidySettings.svelte';

const getLibrarySettings = vi.fn();
const patchLibrarySettings = vi.fn();
const getQuarantine = vi.fn();
const getStorageTree = vi.fn();
const postStorageTreeBuild = vi.fn();
vi.mock('$lib/api_librarySettings', () => ({
  getLibrarySettings: (...a: unknown[]) => getLibrarySettings(...a),
  patchLibrarySettings: (...a: unknown[]) => patchLibrarySettings(...a),
}));
const getJob = vi.fn();
vi.mock('$lib/api_jobs', () => ({ getJob: (...a: unknown[]) => getJob(...a) }));
vi.mock('$lib/api_libraryTidy', () => ({
  getQuarantine: (...a: unknown[]) => getQuarantine(...a),
  getStorageTree: (...a: unknown[]) => getStorageTree(...a),
  postStorageTreeBuild: (...a: unknown[]) => postStorageTreeBuild(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const tree = (over: Record<string, unknown> = {}) => ({
  sentence: 'Served tree line.',
  refusal: null,
  n_links: 0,
  n_pending: 0,
  last_built_at: null,
  ...over,
});

/** Mounts the section the way the settings page does: the page's settings and writer as props. */
function open(over: Partial<LibrarySettings> = {}) {
  const page = $state({
    settings: librarySettings({ revision: 4, ...over }),
    busy: false,
  });
  const apply = vi.fn().mockResolvedValue(true);
  const target = document.createElement('div');
  document.body.appendChild(target);
  const instance = mount(TidySettings, {
    target,
    props: {
      get settings() {
        return page.settings;
      },
      apply,
      get busy() {
        return page.busy;
      },
    },
  });
  return {
    page,
    apply,
    el: target,
    close: () => {
      unmount(instance);
      target.remove();
    },
  };
}

beforeEach(() => {
  for (const m of [
    getLibrarySettings,
    patchLibrarySettings,
    getQuarantine,
    getStorageTree,
    postStorageTreeBuild,
    getJob,
  ]) {
    m.mockReset();
  }
  setScopedPrefix('/curation/projects/holiday');
  getQuarantine.mockResolvedValue({ sentence: 'Served quarantine line.' });
  getStorageTree.mockResolvedValue(tree());
});

describe('TidySettings', () => {
  it('writes only through the page writer, with the change, the message and the undo', async () => {
    const { el, apply, close } = open();
    await settle();
    expect(el.querySelector('[data-testid="quarantine-help"]')!.textContent).toBe(
      'Served quarantine line.',
    );
    el.querySelector<HTMLInputElement>('[data-testid="setting-quarantine"]')!.click();
    await settle();
    expect(apply).toHaveBeenCalledWith({ quarantine: true }, 'Moving files aside is on', {
      quarantine: false,
    });
    expect(getLibrarySettings).not.toHaveBeenCalled();
    expect(patchLibrarySettings).not.toHaveBeenCalled();
    close();
  });

  it('saves the days and the layout through the writer, undoing to the settings on screen', async () => {
    const { el, apply, close } = open({ quarantine_days: 30 });
    await settle();
    const days = el.querySelector<HTMLInputElement>(
      '[data-testid="setting-quarantine-days"]',
    )!;
    days.value = '45';
    days.dispatchEvent(new Event('input', { bubbles: true }));
    el.querySelector<HTMLButtonElement>('[data-testid="quarantine-days-save"]')!.click();
    await settle();
    expect(apply).toHaveBeenLastCalledWith(
      { quarantine_days: 45 },
      'Files are held for 45 days',
      { quarantine_days: 30 },
    );
    const layout = el.querySelector<HTMLInputElement>(
      '[data-testid="setting-storage-tree-template"]',
    )!;
    layout.value = '{yyyy}/{filename}';
    layout.dispatchEvent(new Event('input', { bubbles: true }));
    el.querySelector<HTMLButtonElement>(
      '[data-testid="storage-tree-template-save"]',
    )!.click();
    await settle();
    expect(apply).toHaveBeenLastCalledWith(
      { storage_tree_template: '{yyyy}/{filename}' },
      'Folder layout saved',
      { storage_tree_template: librarySettings().storage_tree_template },
    );
    close();
  });

  it('reads the served sentences again when the page settings move to a new revision', async () => {
    const { el, page, close } = open();
    await settle();
    expect(getQuarantine).toHaveBeenCalledTimes(1);
    getQuarantine.mockResolvedValue({ sentence: 'After the write.' });
    page.settings = librarySettings({ revision: 5, quarantine: true });
    await settle();
    expect(getQuarantine).toHaveBeenCalledTimes(2);
    expect(getStorageTree).toHaveBeenCalledTimes(2);
    expect(el.querySelector('[data-testid="quarantine-help"]')!.textContent).toBe(
      'After the write.',
    );
    close();
  });

  it('disables its controls while the page has a write in flight', async () => {
    const { el, page, close } = open();
    await settle();
    page.busy = true;
    flushSync();
    expect(
      el.querySelector<HTMLInputElement>('[data-testid="setting-quarantine"]')!.disabled,
    ).toBe(true);
    close();
  });

  it('turns the tree switch off and says why when the server refuses the tree', async () => {
    getStorageTree.mockResolvedValue(
      tree({ refusal: 'A bucket store cannot keep a tree.' }),
    );
    const { el, close } = open();
    await settle();
    expect(
      el.querySelector<HTMLInputElement>('[data-testid="setting-storage-tree"]')!
        .disabled,
    ).toBe(true);
    expect(el.querySelector('[data-testid="storage-tree-refusal"]')!.textContent).toBe(
      'A bucket store cannot keep a tree.',
    );
    close();
  });

  it('shows a refused build on its own line, as it is not a settings write', async () => {
    postStorageTreeBuild.mockRejectedValue(new Error('The tree could not be started.'));
    const { el, close } = open({ storage_tree: true });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="storage-tree-build"]')!.click();
    await settle();
    expect(
      el.querySelector('[data-testid="storage-tree-build-error"]')!.textContent,
    ).toContain('The tree could not be started.');
    close();
  });

  it('follows the build and reads the tree again only once it ends, saying why it failed', async () => {
    const job = deferredJob();
    getJob.mockReturnValue(job.read);
    postStorageTreeBuild.mockResolvedValue(startedRef('Build the folder tree'));
    const { el, close } = open({ storage_tree: true });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="storage-tree-build"]')!.click();
    await settle();
    expect(el.querySelector('[data-testid="followed-job"]')).not.toBeNull();
    expect(getStorageTree).toHaveBeenCalledTimes(1);
    job.end('failed', 'The disk is full.');
    await vi.waitFor(() => expect(getStorageTree).toHaveBeenCalledTimes(2));
    expect(
      el.querySelector('[data-testid="followed-job"] [role="alert"]')!.textContent,
    ).toContain('The disk is full.');
    close();
  });

  it('says the served sentences could not be read and reads them again on Try again', async () => {
    getQuarantine.mockRejectedValueOnce(new Error('down'));
    const { el, close } = open();
    await settle();
    expect(el.querySelector('[data-testid="tidy-settings-failed"]')).not.toBeNull();
    el.querySelector<HTMLButtonElement>('[data-testid="tidy-settings-retry"]')!.click();
    await settle();
    expect(el.querySelector('[data-testid="setting-quarantine"]')).not.toBeNull();
    close();
  });
});
