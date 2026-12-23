/**
 * The freeze modal is the only confirmation (no native `window.confirm`), and a refreeze of an
 * existing holdout sends `force`.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { freezeTestHoldout, previewTestHoldoutFreeze } from '$lib/api_export';
import { ApiError } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';
import {
  createFreezeHoldoutController,
  PREVIEW_DEBOUNCE_MS,
} from './freezeHoldoutController.svelte';

vi.mock('$lib/api_export', () => ({
  freezeTestHoldout: vi.fn(),
  previewTestHoldoutFreeze: vi.fn(),
}));

const PREVIEW = {
  n_frozen: 148,
  moved_by_near_dup: 0,
  n_photos_moved: 98,
  n_photos_total: 217,
  percent: 10,
  min_per_class: 5,
};

const FROZEN = {
  n_frozen: 4,
  n_classes_covered: 2,
  test_holdout_sha: 'x',
  per_class_counts: {},
  selection: 'sha1_per_class',
  min_per_class: 5,
  moved_by_near_dup: 0,
};

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(freezeTestHoldout).mockResolvedValue(FROZEN as never);
  vi.mocked(previewTestHoldoutFreeze).mockResolvedValue(PREVIEW);
  vi.spyOn(toastStore, 'success').mockImplementation(() => undefined as never);
});

const settled = () => new Promise((r) => setTimeout(r, 0));

describe('submitFreeze', () => {
  it('asks nothing natively and sends no force on a first freeze', async () => {
    const confirm = vi.spyOn(window, 'confirm');
    const freeze = createFreezeHoldoutController(async () => {});
    freeze.openFreeze();
    await settled();
    await freeze.submitFreeze();
    expect(confirm).not.toHaveBeenCalled();
    expect(freezeTestHoldout).toHaveBeenCalledWith({ percent: 10, force: undefined });
  });

  it('a refreeze sends force', async () => {
    const freeze = createFreezeHoldoutController(async () => {});
    freeze.openFreeze({ refreeze: true });
    expect(freeze.freezeForce).toBe(true);
    await settled();
    await freeze.submitFreeze();
    expect(freezeTestHoldout).toHaveBeenCalledWith({ percent: 10, force: true });
  });

  it('reopening as a first freeze clears a previous refreeze', () => {
    const freeze = createFreezeHoldoutController(async () => {});
    freeze.openFreeze({ refreeze: true });
    freeze.closeFreeze();
    freeze.openFreeze();
    expect(freeze.freezeForce).toBe(false);
  });
});

describe('the preview', () => {
  it('nothing is frozen until the server has said how many photos move', async () => {
    let answer: (p: typeof PREVIEW) => void = () => {};
    vi.mocked(previewTestHoldoutFreeze).mockReturnValue(
      new Promise((resolve) => (answer = resolve)),
    );
    const freeze = createFreezeHoldoutController(async () => {});
    freeze.openFreeze();
    await freeze.submitFreeze();
    expect(freezeTestHoldout).not.toHaveBeenCalled();
    answer(PREVIEW);
    await settled();
    expect(freeze.preview?.n_photos_moved).toBe(98);
    await freeze.submitFreeze();
    expect(freezeTestHoldout).toHaveBeenCalledTimes(1);
  });

  it('another percent drops the old count and asks again', async () => {
    vi.useFakeTimers();
    try {
      const freeze = createFreezeHoldoutController(async () => {});
      freeze.openFreeze({ refreeze: true });
      await vi.advanceTimersByTimeAsync(0);
      freeze.freezePercent = 20;
      expect(freeze.preview).toBeNull();
      await vi.advanceTimersByTimeAsync(PREVIEW_DEBOUNCE_MS);
      expect(vi.mocked(previewTestHoldoutFreeze).mock.calls.map((c) => c[0])).toEqual([
        { percent: 10, force: true },
        { percent: 20, force: true },
      ]);
      expect(freeze.preview).not.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it('a refused preview says why and leaves nothing to confirm', async () => {
    vi.mocked(previewTestHoldoutFreeze).mockRejectedValue(
      new ApiError(422, '/x', { detail: 'zero crops selected' }),
    );
    const freeze = createFreezeHoldoutController(async () => {});
    freeze.openFreeze();
    await settled();
    expect(freeze.previewError).toContain('zero crops selected');
    await freeze.submitFreeze();
    expect(freezeTestHoldout).not.toHaveBeenCalled();
  });
});
