import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import MergeDialog from './MergeDialog.svelte';

const postCleanupMerge = vi.fn();
const undoLibraryOperation = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  postCleanupMerge: (...a: unknown[]) => postCleanupMerge(...a),
}));
vi.mock('$lib/api_library', () => ({
  undoLibraryOperation: (...a: unknown[]) => undoLibraryOperation(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const reply = (over: Record<string, unknown> = {}) => ({
  dry_run: true,
  n_photos: 123,
  changes: {},
  op_id: null,
  job_id: null,
  ...over,
});

beforeEach(() => {
  postCleanupMerge.mockReset();
  undoLibraryOperation.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

describe('MergeDialog', () => {
  it('counts first with a dry run and shows the served number', async () => {
    postCleanupMerge.mockResolvedValue(reply());
    const el = mountUi(MergeDialog, { onclose: vi.fn(), ondone: vi.fn() });
    await settle();
    expect(postCleanupMerge).toHaveBeenCalledWith({
      stack_ids: null,
      all_near_copies: true,
      dry_run: true,
    });
    expect(
      document.body.querySelector('[data-testid="merge-count"]')!.textContent,
    ).toContain('123');
    el.remove();
  });

  it('merges once when pressed twice, says what happened and Undo undoes that operation', async () => {
    postCleanupMerge.mockResolvedValueOnce(reply());
    let finish: (v: unknown) => void = () => {};
    postCleanupMerge.mockReturnValueOnce(new Promise((r) => (finish = r)));
    const ondone = vi.fn();
    mountUi(MergeDialog, { onclose: vi.fn(), ondone });
    await settle();
    const confirm = document.body.querySelector<HTMLButtonElement>(
      '[data-testid="merge-confirm"]',
    )!;
    confirm.click();
    confirm.click();
    flushSync();
    expect(postCleanupMerge).toHaveBeenCalledTimes(2);
    finish(reply({ dry_run: false, op_id: 'op-9' }));
    await settle();
    expect(postCleanupMerge).toHaveBeenLastCalledWith({
      stack_ids: null,
      all_near_copies: true,
      dry_run: false,
    });
    expect(ondone).toHaveBeenCalledOnce();
    const toast = toastStore.toasts[0]!;
    expect(toast.text).toContain('123');
    toast.action!.run();
    await settle();
    expect(undoLibraryOperation).toHaveBeenCalledWith('op-9');
  });

  it('shows the served refusal and stays open when the merge is refused', async () => {
    postCleanupMerge.mockResolvedValueOnce(reply());
    postCleanupMerge.mockRejectedValueOnce(
      new Error('Another operation holds these stacks.'),
    );
    const onclose = vi.fn();
    mountUi(MergeDialog, { onclose, ondone: vi.fn() });
    await settle();
    document.body
      .querySelector<HTMLButtonElement>('[data-testid="merge-confirm"]')!
      .click();
    await settle();
    expect(
      document.body.querySelector('[data-testid="merge-error"]')!.textContent,
    ).toContain('Another operation holds these stacks.');
    expect(onclose).not.toHaveBeenCalled();
  });
});
