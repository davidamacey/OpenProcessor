/**
 * Unit tests for the UndoStore ring buffer.
 *
 * The store is a module singleton, so every test clears it first.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { undoStore } from './undo.svelte';
import { toastStore } from './toast.svelte';
import { API_PREFIX, setScopedPrefix } from '$lib/api';
import { undoLabelOpToEnd } from '$lib/labelOps/runLabelOp';
import type { UndoEntry } from '$lib/types';

vi.mock('$lib/labelOps/runLabelOp', () => ({ undoLabelOpToEnd: vi.fn() }));

function entry(...ids: string[]): UndoEntry {
  return { crop_ids: ids, at: 0 };
}

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

describe('undoStore', () => {
  beforeEach(() => {
    undoStore.clear();
  });

  it('pops in LIFO order', () => {
    undoStore.push(entry('a'));
    undoStore.push(entry('b'));
    undoStore.push(entry('c'));
    expect(undoStore.pop()?.crop_ids).toEqual(['c']);
    expect(undoStore.pop()?.crop_ids).toEqual(['b']);
    expect(undoStore.pop()?.crop_ids).toEqual(['a']);
  });

  it('caps at 50 entries, dropping the oldest', () => {
    for (let i = 0; i < 51; i++) undoStore.push(entry(`e${i}`));
    expect(undoStore.stack).toHaveLength(50);
    expect(undoStore.stack[0]!.crop_ids).toEqual(['e1']);
    expect(undoStore.stack[49]!.crop_ids).toEqual(['e50']);
  });

  it('returns undefined when popping an empty stack', () => {
    expect(undoStore.pop()).toBeUndefined();
  });

  it('remove() drops exactly the given entries by identity', () => {
    const a = entry('a');
    const b = entry('b');
    const c = entry('c');
    undoStore.push(a);
    undoStore.push(b);
    undoStore.push(c);
    undoStore.remove([a, c]);
    expect(undoStore.stack.map((e) => e.crop_ids)).toEqual([['b']]);
  });

  it('remove() ignores entries that are no longer on the stack', () => {
    const a = entry('a');
    undoStore.push(a);
    undoStore.remove([entry('a')]); // structurally equal but a different object
    expect(undoStore.stack).toHaveLength(1);
  });

  it('recordWrites() pushes exactly ONE entry holding every served id, however many crops the write touched', () => {
    undoStore.recordWrites(['a', 'b', 'c']);
    expect(undoStore.stack).toHaveLength(1);
    expect(undoStore.stack[0]!.crop_ids).toEqual(['a', 'b', 'c']);
  });

  it('recordWrites() pushes one entry for a single-crop write too', () => {
    undoStore.recordWrites(['a']);
    expect(undoStore.stack).toHaveLength(1);
    expect(undoStore.stack[0]!.crop_ids).toEqual(['a']);
  });

  it('recordWrites() pushes nothing for an empty served list (e.g. every id was skipped)', () => {
    undoStore.recordWrites([]);
    expect(undoStore.stack).toHaveLength(0);
  });
});

describe('undoStore.undoLast — single-crop entry routes to the single undo endpoint', () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("POSTs the single-crop undo route and returns the server's restored item", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        jsonResponse(200, { crop_id: 'c1', class_id: 3, class_name: 'widget_a' }),
      );
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordWrites(['c1']);
    const toastsBefore = toastStore.toasts.length;

    const crops = await undoStore.undoLast();

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe(`${API_PREFIX}/crops/c1/label/undo`);
    expect(init.method).toBe('POST');
    expect(crops).toHaveLength(1);
    expect(crops[0]?.id).toBe('c1');
    expect(crops[0]?.class_id).toBe(3);
    expect(undoStore.stack).toHaveLength(0);
    // Confirms the success branch actually ran (not just that the request
    // succeeded) — a mutant that empties that branch's block still returns
    // the crop but never surfaces a 'success' toast.
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('success');
  });

  it('409 (nothing left to undo) returns [] and does not re-push', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(409, { detail: 'nothing to undo' })),
    );
    undoStore.recordWrites(['c1']);
    const toastsBefore = toastStore.toasts.length;

    expect(await undoStore.undoLast()).toEqual([]);

    expect(undoStore.stack).toHaveLength(0);
    // The 409 branch, specifically, must run — distinguishes it from the
    // generic-failure branch below, which re-pushes and toasts 'error'.
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('info');
  });

  it('any other failure re-pushes the entry so Z stays retryable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(404, { detail: 'unknown crop' })),
    );
    undoStore.recordWrites(['c1']);
    const toastsBefore = toastStore.toasts.length;

    expect(await undoStore.undoLast()).toEqual([]);

    expect(undoStore.stack.map((e) => e.crop_ids)).toEqual([['c1']]);
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('error');
  });

  it('an empty stack makes no request and leaves the stack empty', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    expect(await undoStore.undoLast()).toEqual([]);
    expect(fetchMock).not.toHaveBeenCalled();
    // Guards the early-return itself: without it, `entry` is undefined and
    // the catch block's re-push (`this.push(entry)`) would put an
    // undefined entry onto the stack instead of leaving it empty.
    expect(undoStore.stack).toHaveLength(0);
  });
});

describe('undoStore.undoLast — multi-crop entry routes to the batch undo endpoint', () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('POSTs undo_batch with every crop id from the one recorded entry and returns every restored item', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(200, {
        items: [
          { crop_id: 'c1', class_id: 1, class_name: 'widget_a' },
          { crop_id: 'c2', class_id: 1, class_name: 'widget_a' },
          { crop_id: 'c3', class_id: 1, class_name: 'widget_a' },
        ],
        undone: 3,
        nothing_to_undo: [],
        not_found: [],
      }),
    );
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordWrites(['c1', 'c2', 'c3']);
    const toastsBefore = toastStore.toasts.length;

    const crops = await undoStore.undoLast();

    // Exactly one request for the whole bulk write.
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe(`${API_PREFIX}/crops/label/undo_batch`);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body as string)).toEqual({ crop_ids: ['c1', 'c2', 'c3'] });
    expect(crops.map((c) => c.id)).toEqual(['c1', 'c2', 'c3']);
    expect(undoStore.stack).toHaveLength(0);
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('success');
    expect(toastStore.toasts.at(-1)?.text).toMatch(/Reverted 3\./);
  });

  it('surfaces nothing_to_undo counts in the toast when non-zero', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse(200, {
          items: [{ crop_id: 'c1', class_id: 1, class_name: 'widget_a' }],
          undone: 1,
          nothing_to_undo: ['c2'],
          not_found: [],
        }),
      ),
    );
    undoStore.recordWrites(['c1', 'c2']);

    const crops = await undoStore.undoLast();

    expect(crops.map((c) => c.id)).toEqual(['c1']);
    const toast = toastStore.toasts.at(-1);
    expect(toast?.text).toMatch(/Reverted 1\./);
    expect(toast?.text).toMatch(/1 nothing to undo/);
  });

  it('409 (nothing in the batch had anything to undo) returns [] and does not re-push', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(409, { detail: 'nothing to undo' })),
    );
    undoStore.recordWrites(['c1', 'c2']);
    const toastsBefore = toastStore.toasts.length;

    expect(await undoStore.undoLast()).toEqual([]);

    expect(undoStore.stack).toHaveLength(0);
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('info');
  });

  it('a transport/5xx failure re-pushes the whole entry so Z stays retryable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(500, { detail: 'boom' })),
    );
    undoStore.recordWrites(['c1', 'c2']);
    const toastsBefore = toastStore.toasts.length;

    expect(await undoStore.undoLast()).toEqual([]);

    expect(undoStore.stack).toHaveLength(1);
    expect(undoStore.stack[0]!.crop_ids).toEqual(['c1', 'c2']);
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('error');
  });
});

/**
 * M6: `kind: 'region'` entries route to the region-undo endpoints
 * (single or batch, same crop-count rule as label entries) instead of
 * the label-undo ones.
 */
describe("undoStore.undoLast — kind: 'region' routes to the region undo endpoints", () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('recordRegionWrites() pushes one kind: region entry holding every served id', () => {
    undoStore.recordRegionWrites(['c1', 'c2']);
    expect(undoStore.stack).toHaveLength(1);
    expect(undoStore.stack[0]).toMatchObject({ crop_ids: ['c1', 'c2'], kind: 'region' });
  });

  it('recordRegionWrites() pushes nothing for an empty served list', () => {
    undoStore.recordRegionWrites([]);
    expect(undoStore.stack).toHaveLength(0);
  });

  it('single-crop region entry POSTs /crops/{id}/region/undo, not the label route', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(jsonResponse(200, { crop_id: 'c1', region_status: 'detected' }));
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordRegionWrites(['c1']);

    const crops = await undoStore.undoLast();

    const [url] = fetchMock.mock.calls[0]!;
    expect(url).toBe(`${API_PREFIX}/crops/c1/region/undo`);
    expect(crops[0]?.id).toBe('c1');
    expect(undoStore.stack).toHaveLength(0);
  });

  it('multi-crop region entry POSTs /crops/region/undo_batch, not the label batch route', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(200, {
        items: [
          { crop_id: 'c1', region_status: 'detected' },
          { crop_id: 'c2', region_status: 'detected' },
        ],
        undone: 2,
        nothing_to_undo: [],
        not_found: [],
      }),
    );
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordRegionWrites(['c1', 'c2']);

    const crops = await undoStore.undoLast();

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe(`${API_PREFIX}/crops/region/undo_batch`);
    expect(JSON.parse(init.body as string)).toEqual({ crop_ids: ['c1', 'c2'] });
    expect(crops.map((c) => c.id)).toEqual(['c1', 'c2']);
  });

  it('409 on a region undo returns [] and does not re-push', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(409, { detail: 'nothing to undo' })),
    );
    undoStore.recordRegionWrites(['c1']);

    expect(await undoStore.undoLast()).toEqual([]);
    expect(undoStore.stack).toHaveLength(0);
  });
});

/** M6/V1: `kind: 'vlm_dismiss'` always routes to the single-crop
 *  `.../vlm_dismiss/undo` route — there's no batch form since a dismiss
 *  is only ever recorded one crop at a time. */
describe("undoStore.undoLast — kind: 'vlm_dismiss' routes to vlm_dismiss/undo", () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('recordVlmDismiss() pushes one kind: vlm_dismiss entry for the crop', () => {
    undoStore.recordVlmDismiss('c1');
    expect(undoStore.stack).toHaveLength(1);
    expect(undoStore.stack[0]).toMatchObject({ crop_ids: ['c1'], kind: 'vlm_dismiss' });
  });

  it('POSTs /crops/{id}/vlm_dismiss/undo and returns the restored item', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(200, {
        crop_id: 'c1',
        vlm_proposed_class_id: 5,
        vlm_proposed_class_name: 'widget_a',
      }),
    );
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordVlmDismiss('c1');
    const toastsBefore = toastStore.toasts.length;

    const crops = await undoStore.undoLast();

    const [url] = fetchMock.mock.calls[0]!;
    expect(url).toBe(`${API_PREFIX}/crops/c1/vlm_dismiss/undo`);
    expect(crops[0]?.id).toBe('c1');
    expect(undoStore.stack).toHaveLength(0);
    expect(toastStore.toasts.length).toBe(toastsBefore + 1);
    expect(toastStore.toasts.at(-1)?.kind).toBe('success');
  });

  it('409 (no dismissal to undo) returns [] and does not re-push', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(409, { detail: 'nothing to undo' })),
    );
    undoStore.recordVlmDismiss('c1');

    expect(await undoStore.undoLast()).toEqual([]);
    expect(undoStore.stack).toHaveLength(0);
  });

  it('a transport failure re-pushes the entry so Z stays retryable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse(500, { detail: 'boom' })),
    );
    undoStore.recordVlmDismiss('c1');

    expect(await undoStore.undoLast()).toEqual([]);
    expect(undoStore.stack.map((e) => e.crop_ids)).toEqual([['c1']]);
  });
});

describe("undoStore.undoLast — kind: 'probe_dismiss' routes to probe_dismiss/undo", () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('POSTs /crops/{id}/probe_dismiss/undo and returns the restored item', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, { crop_id: 'c1' }));
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordProbeDismiss('c1');
    expect(undoStore.stack[0]).toMatchObject({ crop_ids: ['c1'], kind: 'probe_dismiss' });

    const crops = await undoStore.undoLast();

    expect(fetchMock.mock.calls[0]![0]).toBe(`${API_PREFIX}/crops/c1/probe_dismiss/undo`);
    expect(crops[0]?.id).toBe('c1');
    expect(undoStore.stack).toHaveLength(0);
  });
});

/**
 * M6: kind-tagged ordering — Z always pops the truly most recent action
 * across kinds, not "the most recent label write." This is the concrete
 * behavior the ONE-stack-with-a-kind-tag design (vs. a separate stack
 * per kind) exists to guarantee — see undo.svelte.ts's header comment.
 */
describe('undoStore — cross-kind LIFO ordering', () => {
  beforeEach(() => {
    undoStore.clear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('a vlm_dismiss recorded after a label write is undone first, by Z', async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.includes('vlm_dismiss/undo')) {
        return Promise.resolve(jsonResponse(200, { crop_id: 'c2' }));
      }
      return Promise.resolve(jsonResponse(200, { crop_id: 'c1', class_id: 1 }));
    });
    vi.stubGlobal('fetch', fetchMock);

    undoStore.recordWrites(['c1']);
    undoStore.recordVlmDismiss('c2');

    const firstUndo = await undoStore.undoLast();
    expect(fetchMock.mock.calls.at(-1)![0]).toBe(
      `${API_PREFIX}/crops/c2/vlm_dismiss/undo`,
    );
    expect(firstUndo[0]?.id).toBe('c2');

    const secondUndo = await undoStore.undoLast();
    expect(fetchMock.mock.calls.at(-1)![0]).toBe(`${API_PREFIX}/crops/c1/label/undo`);
    expect(secondUndo[0]?.id).toBe('c1');
  });

  describe('project scoping (multi-project groundwork)', () => {
    afterEach(() => {
      // Every push tags the entry with the *current* scoped prefix — reset
      // it so a leaked override never bleeds into an unrelated test.
      setScopedPrefix(API_PREFIX);
    });

    it('tags each pushed entry with the active project prefix', () => {
      setScopedPrefix(`${API_PREFIX}/projects/acme`);
      undoStore.push(entry('a'));
      setScopedPrefix(`${API_PREFIX}/projects/widgetco`);
      undoStore.push(entry('b'));

      expect(
        undoStore.stack.map((e) => (e as unknown as { project: string }).project),
      ).toEqual([`${API_PREFIX}/projects/acme`, `${API_PREFIX}/projects/widgetco`]);
    });

    it("resetForProjectChange() clears every entry, including another project's", () => {
      setScopedPrefix(`${API_PREFIX}/projects/acme`);
      undoStore.push(entry('a'));
      undoStore.push(entry('b'));
      expect(undoStore.stack).toHaveLength(2);

      setScopedPrefix(`${API_PREFIX}/projects/widgetco`);
      undoStore.resetForProjectChange();

      expect(undoStore.stack).toHaveLength(0);
    });
  });
});

describe('undoStore: ignore / restore are label operations undone by id', () => {
  beforeEach(() => {
    undoStore.clear();
    toastStore.toasts.length = 0;
    vi.mocked(undoLabelOpToEnd).mockReset();
    vi.mocked(undoLabelOpToEnd).mockResolvedValue({
      op_id: 'op-1',
      dry_run: false,
      status: 'undone',
      matched: 2,
      restored: 2,
      already_undone: 0,
      kept_changed: 0,
      kept_holdout: 0,
      kept_stale_class: 0,
    });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('undoing a restore posts the operation undo and never excludes with ignore', async () => {
    const fetchMock = vi.fn(async () => jsonResponse(200, {}));
    vi.stubGlobal('fetch', fetchMock);
    undoStore.recordLabelOp('op-1', []);

    const crops = await undoStore.undoLast();

    expect(undoLabelOpToEnd).toHaveBeenCalledWith('op-1', false);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(crops).toEqual([]);
    expect(undoStore.stack).toHaveLength(0);
    expect(toastStore.toasts.at(-1)?.kind).toBe('success');
  });

  it('recordLabelOp returns the entry it pushed, null when nothing was written', () => {
    const entry = undoStore.recordLabelOp('op-1', []);
    expect(entry).toBe(undoStore.stack[0]);
    expect(undoStore.recordLabelOp(null, [])).toBeNull();
    expect(undoStore.stack).toHaveLength(1);
  });

  it('undoEntry undoes that entry only, leaving a newer entry of another screen', async () => {
    const mine = undoStore.recordLabelOp('op-1', [])!;
    undoStore.recordLabelOp('op-2', []);

    await undoStore.undoEntry(mine);

    expect(undoLabelOpToEnd).toHaveBeenCalledTimes(1);
    expect(undoLabelOpToEnd).toHaveBeenCalledWith('op-1', false);
    expect(undoStore.stack.map((e) => e.op_id)).toEqual(['op-2']);
  });

  it('undoEntry of an entry another screen already undid toasts and posts nothing', async () => {
    const mine = undoStore.recordLabelOp('op-1', [])!;
    undoStore.remove([mine]);

    const crops = await undoStore.undoEntry(mine);

    expect(crops).toEqual([]);
    expect(undoLabelOpToEnd).not.toHaveBeenCalled();
    expect(toastStore.toasts.at(-1)?.text).toBe('Nothing to undo.');
  });

  it('a failed undo of an entry puts it back so it stays retryable', async () => {
    vi.mocked(undoLabelOpToEnd).mockRejectedValueOnce(new Error('boom'));
    const mine = undoStore.recordLabelOp('op-1', [])!;

    await undoStore.undoEntry(mine);

    expect(undoStore.stack).toEqual([mine]);
    expect(toastStore.toasts.at(-1)?.kind).toBe('error');
  });
});
