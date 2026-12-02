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
  n_stacks: 41,
  n_trashed: 82,
  n_skipped: 1,
  capped: false,
  skipped: [
    {
      stack_id: 'stack-1',
      reason: 'model_used',
      reason_label: 'A trained model used a photo of this stack.',
    },
  ],
  sentence: '41 stacks keep their best photo; 82 photos go to the trash.',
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
    ).toContain('41 stacks keep their best photo; 82 photos go to the trash.');
    const skipped = document.body.querySelectorAll('[data-testid="merge-skipped"] li');
    expect(skipped).toHaveLength(1);
    expect(skipped[0]!.textContent).toContain(
      'A trained model used a photo of this stack.',
    );
    el.remove();
  });

  it('cannot merge when the dry run finds no stack', async () => {
    postCleanupMerge.mockResolvedValue(
      reply({
        n_stacks: 0,
        n_skipped: 0,
        skipped: [],
        sentence: 'There is nothing to merge.',
      }),
    );
    const el = mountUi(MergeDialog, { onclose: vi.fn(), ondone: vi.fn() });
    await settle();
    const confirm = document.body.querySelector<HTMLButtonElement>(
      '[data-testid="merge-confirm"]',
    )!;
    expect(confirm.getAttribute('aria-disabled')).toBe('true');
    confirm.click();
    await settle();
    expect(postCleanupMerge).toHaveBeenCalledTimes(1);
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
    finish(
      reply({ dry_run: false, op_id: 'op-9', sentence: 'Kept the best of 41 stacks.' }),
    );
    await settle();
    expect(postCleanupMerge).toHaveBeenLastCalledWith({
      stack_ids: null,
      all_near_copies: true,
      dry_run: false,
    });
    expect(ondone).toHaveBeenCalledOnce();
    const toast = toastStore.toasts[0]!;
    expect(toast.text).toBe('Kept the best of 41 stacks.');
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
