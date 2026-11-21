import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import TrainingSetPanel from './TrainingSetPanel.svelte';
import { ApiError } from '$lib/api_errors';
import { createTrainingSetController } from '$lib/export/trainingSetController.svelte';
import type { TrainingSet, TrainingSetDetector } from '$lib/types_export';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
const tick = () => new Promise((r) => setTimeout(r, 0));

const row = (over: Partial<TrainingSetDetector>): TrainingSetDetector => ({
  id: 'yolo@1',
  name: 'yolo',
  version: '1',
  label: 'yolo 1',
  in_training_set: true,
  n_objects: 12000,
  n_labelled: 3400,
  counts_capped: false,
  ...over,
});

const SET: TrainingSet = {
  revision: 5,
  detectors: [
    row({}),
    row({
      id: 'yolo@2',
      version: '2',
      label: 'yolo 2',
      n_objects: 10000,
      counts_capped: true,
    }),
  ],
};

function mountPanel(read: () => Promise<TrainingSet>, save = vi.fn()) {
  const ctl = createTrainingSetController({ read, save });
  const onchanged = vi.fn();
  instance = mount(TrainingSetPanel, { target, props: { ctl, onchanged } });
  return { ctl, onchanged, save };
}
const q = (s: string) => target.querySelector<HTMLElement>(s);
const all = (s: string) => [...target.querySelectorAll<HTMLElement>(s)];

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target?.remove();
});

function setup() {
  target = document.createElement('div');
  document.body.appendChild(target);
}

describe('TrainingSetPanel', () => {
  it('shows a loading state, then one row per served detector id', async () => {
    setup();
    const { ctl } = mountPanel(async () => structuredClone(SET));
    expect(q('[role="status"][aria-label="Loading"]')).not.toBeNull();
    await ctl.load();
    flushSync();
    const rows = all('[data-testid="training-set-row"]');
    expect(rows).toHaveLength(2);
    expect(rows[0]!.textContent).toContain('yolo 1');
    expect(rows[1]!.textContent).toContain('yolo 2');
  });

  it('counts and the capped note are the served values', async () => {
    setup();
    const { ctl } = mountPanel(async () => structuredClone(SET));
    await ctl.load();
    flushSync();
    const counts = all('[data-testid="training-set-counts"]');
    expect(counts[0]!.textContent?.replace(/\s+/g, ' ')).toContain(
      '12,000 objects, 3,400 labelled',
    );
    expect(counts[0]!.title).toBe('');
    expect(counts[1]!.textContent).toContain('10,000+');
    expect(counts[1]!.title).toContain('there are more');
  });

  it('switching one version off saves only its id, at once, and tells the page', async () => {
    setup();
    const save = vi.fn(async (b: { excluded_detectors: string[] }) => ({
      revision: 6,
      excluded_detectors: b.excluded_detectors,
    }));
    const { ctl, onchanged } = mountPanel(async () => structuredClone(SET), save);
    await ctl.load();
    flushSync();
    const boxes = all('[data-testid="training-set-switch"]') as HTMLInputElement[];
    boxes[0]!.click();
    await tick();
    flushSync();
    expect(save).toHaveBeenCalledWith({
      excluded_detectors: ['yolo@1'],
      expected_revision: 5,
    });
    expect(onchanged).toHaveBeenCalledTimes(1);
    expect(q('[data-testid="training-set-status"]')!.textContent).toContain('Saved');
    expect(
      (all('[data-testid="training-set-switch"]') as HTMLInputElement[]).map(
        (b) => b.checked,
      ),
    ).toEqual([false, true]);
  });

  it('a conflict shows the served sentence and Reload re-reads', async () => {
    setup();
    const read = vi.fn(async () => structuredClone(SET));
    const save = vi.fn(async () => {
      throw new ApiError(409, '/x', {
        detail: { error: 'revision_conflict', message: 'settings changed: 9' },
      });
    });
    const { ctl, onchanged } = mountPanel(read, save);
    await ctl.load();
    flushSync();
    (all('[data-testid="training-set-switch"]')[0] as HTMLInputElement).click();
    await tick();
    flushSync();
    const box = q('[data-testid="training-set-conflict"]')!;
    expect(box.textContent).toContain('settings changed: 9');
    expect(
      (all('[data-testid="training-set-switch"]')[0] as HTMLInputElement).checked,
    ).toBe(true);
    [...box.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Reload'))!
      .click();
    await tick();
    flushSync();
    expect(read).toHaveBeenCalledTimes(2);
    expect(q('[data-testid="training-set-conflict"]')).toBeNull();
    expect(onchanged).toHaveBeenCalledTimes(1);
  });

  it('shows the empty state when no detector has objects, and the error state with Retry', async () => {
    setup();
    const empty = mountPanel(async () => ({ revision: 0, detectors: [] }));
    await empty.ctl.load();
    flushSync();
    expect(q('[data-testid="empty-state"]')!.textContent).toContain(
      'No detector has objects yet',
    );
    unmount(instance!);
    instance = null;

    const read = vi
      .fn()
      .mockRejectedValueOnce(new ApiError(404, '/x', { detail: 'Not Found' }))
      .mockResolvedValue(structuredClone(SET));
    const failing = mountPanel(read);
    await failing.ctl.load();
    flushSync();
    expect(q('[data-testid="error-state-message"]')!.textContent).toContain('Not Found');
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await tick();
    flushSync();
    expect(all('[data-testid="training-set-row"]')).toHaveLength(2);
  });
});
