import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import type { TrainingSet } from '$lib/types_export';
import { createTrainingSetController } from './trainingSetController.svelte';

const row = (id: string, on = true) => ({
  id,
  name: id.split('@')[0]!,
  version: id.split('@')[1] ?? '',
  label: id,
  in_training_set: on,
  n_objects: 10,
  n_labelled: 4,
  counts_capped: false,
});

const SET: TrainingSet = {
  revision: 3,
  detectors: [row('yolo@1'), row('yolo@2'), row('plain')],
};

function make(over: Partial<Parameters<typeof createTrainingSetController>[0]> = {}) {
  const read = vi.fn(async () => structuredClone(SET));
  const save = vi.fn(async (b: { excluded_detectors: string[] }) => ({
    revision: 4,
    excluded_detectors: b.excluded_detectors,
  }));
  return { read, save, c: createTrainingSetController({ read, save, ...over }) };
}

describe('trainingSetController', () => {
  it('reads the served rows and revision', async () => {
    const { c } = make();
    expect(c.phase).toBe('loading');
    await c.load();
    expect(c.phase).toBe('ready');
    expect(c.data?.detectors.map((d) => d.id)).toEqual(['yolo@1', 'yolo@2', 'plain']);
  });

  it('a save sends the served ids switched off and the revision it read, at once', async () => {
    const { c, save } = make();
    await c.load();
    expect(await c.setIncluded('yolo@1', false)).toBe(true);
    expect(save).toHaveBeenCalledWith({
      excluded_detectors: ['yolo@1'],
      expected_revision: 3,
    });
    expect(c.data?.revision).toBe(4);
    expect(c.data?.detectors.map((d) => d.in_training_set)).toEqual([false, true, true]);
    expect(c.saved).toBe(true);
  });

  it('switching a second version off keeps the first one off: two versions, two rows', async () => {
    const { c, save } = make();
    await c.load();
    await c.setIncluded('yolo@1', false);
    await c.setIncluded('yolo@2', false);
    expect(save).toHaveBeenLastCalledWith({
      excluded_detectors: ['yolo@1', 'yolo@2'],
      expected_revision: 4,
    });
    await c.setIncluded('yolo@1', true);
    expect(save).toHaveBeenLastCalledWith({
      excluded_detectors: ['yolo@2'],
      expected_revision: 4,
    });
  });

  it('a re-read after a save keeps the saved note and the fresh revision', async () => {
    const { c, read } = make();
    await c.load();
    await c.setIncluded('plain', false);
    read.mockResolvedValueOnce({ ...structuredClone(SET), revision: 9 });
    await c.load();
    expect(c.saved).toBe(true);
    expect(c.data?.revision).toBe(9);
    expect(c.phase).toBe('ready');
  });

  it('a 409 keeps the server sentence, changes nothing, and a reload clears it', async () => {
    const save = vi.fn(async () => {
      throw new ApiError(409, '/x', {
        detail: { error: 'revision_conflict', message: 'settings changed: 5' },
      });
    });
    const { c, read } = make({ save });
    await c.load();
    expect(await c.setIncluded('plain', false)).toBe(false);
    expect(c.conflict).toBe('settings changed: 5');
    expect(c.data?.detectors.every((d) => d.in_training_set)).toBe(true);
    expect(c.saved).toBe(false);
    await c.load();
    expect(read).toHaveBeenCalledTimes(2);
    expect(c.conflict).toBeNull();
  });

  it('another refusal is shown as served, apart from the conflict', async () => {
    const save = vi.fn(async () => {
      throw new ApiError(422, '/x', { detail: 'unknown detector' });
    });
    const { c } = make({ save });
    await c.load();
    await c.setIncluded('plain', false);
    expect(c.saveError).toContain('unknown detector');
    expect(c.conflict).toBeNull();
  });

  it('a failed read is the error state; an answer with no detector list is too', async () => {
    const down = make({
      read: vi.fn(async () => {
        throw new ApiError(404, '/x', { detail: 'Not Found' });
      }),
    });
    await down.c.load();
    expect(down.c.phase).toBe('error');
    expect(down.c.error).toContain('Not Found');
    const odd = make({ read: vi.fn(async () => ({}) as TrainingSet) });
    await odd.c.load();
    expect(odd.c.phase).toBe('error');
  });

  it('a second save cannot start while one is running', async () => {
    let release!: () => void;
    const save = vi.fn(
      () =>
        new Promise<{ revision: number; excluded_detectors: string[] }>((r) => {
          release = () => r({ revision: 4, excluded_detectors: ['plain'] });
        }),
    );
    const { c } = make({ save });
    await c.load();
    const first = c.setIncluded('plain', false);
    expect(c.savingId).toBe('plain');
    expect(await c.setIncluded('yolo@1', false)).toBe(false);
    release();
    await first;
    expect(save).toHaveBeenCalledTimes(1);
    expect(c.savingId).toBeNull();
  });
});
