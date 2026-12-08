import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import QuarantineList from './QuarantineList.svelte';

const getQuarantine = vi.fn();
const postQuarantineRestore = vi.fn();
const undoLibraryOperation = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  getQuarantine: (...a: unknown[]) => getQuarantine(...a),
  postQuarantineRestore: (...a: unknown[]) => postQuarantineRestore(...a),
}));
vi.mock('$lib/api_library', () => ({
  undoLibraryOperation: (...a: unknown[]) => undoLibraryOperation(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const item = (i: number, ready: boolean) => ({
  item_id: `id${i}`,
  source_name: 'NAS photos',
  path: `Trips/IMG_${i}.JPG`,
  size_bytes: 4_000_000,
  quarantined_at: '2026-10-01T09:00:00Z',
  ready_to_delete: ready,
  state_label: ready ? 'Ready for you to delete' : 'Held for 30 days',
});
const page = (items: unknown[], over: Record<string, unknown> = {}) => ({
  next_cursor: null,
  total: items.length,
  total_capped: false,
  total_unknown: false,
  enabled: true,
  days: 30,
  items,
  refusals: [],
  sentence: 'Files are moved into a hidden folder of their source and never deleted.',
  ...over,
});

beforeEach(() => {
  getQuarantine.mockReset();
  postQuarantineRestore.mockReset();
  undoLibraryOperation.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

laidOut();

describe('QuarantineList', () => {
  it('shows the served sentence, each file with its served state and the refusals', async () => {
    getQuarantine.mockResolvedValue(
      page([item(1, true), item(2, false)], { refusals: ['IMG_7.JPG was not moved.'] }),
    );
    const el = mountUi(QuarantineList, {});
    await settle();
    expect(
      el.querySelector('[data-testid="quarantine-sentence"]')!.textContent,
    ).toContain('never deleted');
    const states = [...el.querySelectorAll('[data-testid="quarantine-state"]')].map(
      (e) => e.textContent,
    );
    expect(states).toEqual(['Ready for you to delete', 'Held for 30 days']);
    expect(
      el.querySelector('[data-testid="quarantine-refusals"]')!.textContent,
    ).toContain('IMG_7.JPG was not moved.');
  });

  it('restores one file, says so with the count, and Undo calls the operation undo', async () => {
    getQuarantine.mockResolvedValue(page([item(1, false)]));
    postQuarantineRestore.mockResolvedValue({
      dry_run: false,
      n_photos: 1,
      changes: {},
      op_id: 'op-r1',
      job_id: null,
    });
    const el = mountUi(QuarantineList, {});
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="quarantine-restore"]')!.click();
    await settle();
    expect(postQuarantineRestore).toHaveBeenCalledWith({ item_ids: ['id1'] });
    const toast = toastStore.toasts[0]!;
    expect(toast.text).toContain('1 file');
    toast.action!.run();
    await settle();
    expect(undoLibraryOperation).toHaveBeenCalledWith('op-r1');
  });

  it('is absent while the library has no quarantine and holds nothing', async () => {
    getQuarantine.mockResolvedValue(page([], { enabled: false }));
    const el = mountUi(QuarantineList, {});
    await settle();
    expect(el.querySelector('[data-testid="quarantine-section"]')).toBeNull();
  });
});
