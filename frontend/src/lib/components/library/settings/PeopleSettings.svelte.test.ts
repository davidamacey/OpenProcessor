import { flushSync, mount, unmount } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { LibrarySettings } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryPeople', () => ({ purgeFaces: vi.fn() }));
vi.mock('$lib/api_librarySettings', () => ({
  getLibrarySettings: vi.fn(),
  patchLibrarySettings: vi.fn(),
}));
import { getLibrarySettings, patchLibrarySettings } from '$lib/api_librarySettings';
import PeopleSettings from '$lib/components/library/settings/PeopleSettings.svelte';
import { librarySettings } from '$lib/test/fixtures/libraryWire';

const closers: Array<() => void> = [];

afterEach(() => {
  while (closers.length) closers.pop()!();
  vi.mocked(getLibrarySettings).mockReset();
  vi.mocked(patchLibrarySettings).mockReset();
});

/** Mounts the section the way the settings page does: the page's settings and writer as props. */
function open(over: Partial<LibrarySettings> = {}) {
  const page = $state({
    settings: librarySettings({ revision: 3, ...over }),
    busy: false,
  });
  const apply = vi.fn().mockResolvedValue(true);
  const target = document.createElement('div');
  document.body.appendChild(target);
  const instance = mount(PeopleSettings, {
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
  closers.push(() => {
    unmount(instance);
    target.remove();
  });
  flushSync();
  return { host: target, page, apply };
}

const box = (host: HTMLElement, id: string) =>
  host.querySelector<HTMLInputElement>(`[data-testid=${id}]`)!;

describe('PeopleSettings', () => {
  it('shows the two sections with each switch as the page has it', () => {
    const { host } = open({ face_regions_import: true });
    const headings = [...host.querySelectorAll('h2')].map((h) => h.textContent);
    expect(headings).toEqual(['Faces', 'Face names in files']);
    expect(box(host, 'setting-faces-enabled').checked).toBe(true);
    expect(box(host, 'setting-face-regions-import').checked).toBe(true);
    expect(box(host, 'setting-face-regions-export').checked).toBe(false);
  });

  it('never shows faces as on while the server has face recognition off', () => {
    const { host } = open({ faces_enabled: true, faces_available: false });
    const faces = box(host, 'setting-faces-enabled');
    expect(faces.checked).toBe(false);
    expect(faces.disabled).toBe(true);
  });

  it('writes a switch only through the page writer, with its message and its undo', () => {
    const { host, apply } = open();
    const faces = box(host, 'setting-faces-enabled');
    faces.checked = false;
    faces.dispatchEvent(new Event('change', { bubbles: true }));
    expect(apply).toHaveBeenCalledWith(
      { faces_enabled: false },
      'Face recognition is off',
      { faces_enabled: true },
    );
    expect(getLibrarySettings).not.toHaveBeenCalled();
    expect(patchLibrarySettings).not.toHaveBeenCalled();
  });

  it('writes each of the face name switches as its own setting', () => {
    const { host, apply } = open();
    const imp = box(host, 'setting-face-regions-import');
    imp.checked = true;
    imp.dispatchEvent(new Event('change', { bubbles: true }));
    const exp = box(host, 'setting-face-regions-export');
    exp.checked = true;
    exp.dispatchEvent(new Event('change', { bubbles: true }));
    expect(apply).toHaveBeenNthCalledWith(
      1,
      { face_regions_import: true },
      'Reading face names from files is on',
      { face_regions_import: false },
    );
    expect(apply).toHaveBeenNthCalledWith(
      2,
      { face_regions_export: true },
      'Writing face names into files is on',
      { face_regions_export: false },
    );
  });

  it('puts the switch back when the page writer refuses the change', async () => {
    const { host, apply } = open();
    apply.mockResolvedValue(false);
    const imp = box(host, 'setting-face-regions-import');
    imp.checked = true;
    imp.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(imp.checked).toBe(false));
  });

  it('follows the page: a new revision and a write in flight reach the switches', () => {
    const { host, page } = open();
    page.settings = librarySettings({ revision: 4, faces_enabled: false });
    page.busy = true;
    flushSync();
    expect(box(host, 'setting-faces-enabled').checked).toBe(false);
    expect(box(host, 'setting-faces-enabled').disabled).toBe(true);
  });

  it('offers to remove the faces found so far only while face recognition is off', () => {
    const on = open();
    expect(on.host.querySelector('[data-testid=setting-faces-purge]')).toBeNull();
    const off = open({ faces_enabled: false });
    expect(off.host.querySelector('[data-testid=setting-faces-purge]')).not.toBeNull();
    const server = open({ faces_available: false });
    expect(server.host.querySelector('[data-testid=setting-faces-purge]')).not.toBeNull();
  });

  it('cannot turn the switch on when the server has face recognition off', () => {
    const { host } = open({ faces_enabled: false, faces_available: false });
    expect(box(host, 'setting-faces-enabled').disabled).toBe(true);
  });
});
