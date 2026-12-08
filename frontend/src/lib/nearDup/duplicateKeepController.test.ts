import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { getStack, keepStackTop } from '$lib/api_libraryStacks';
import { createDuplicateKeepController } from './duplicateKeepController.svelte';
import type { LibraryOpResponse, Stack, StackMember } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryStacks', () => ({ getStack: vi.fn(), keepStackTop: vi.fn() }));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));

const member = (id: string, rank: number, reasons: string[] = []) =>
  ({ image_id: id, rank, reasons }) as StackMember;
const stack: Stack = {
  group_id: 'g1',
  members: [member('a', 1, ['Sharper faces']), member('b', 2), member('c', 3)],
  top_image_id: 'a',
  top_source: 'auto',
  reason: 'near_copy',
  reason_label: 'Near copies',
  revision: 4,
};
const op = (over: Partial<LibraryOpResponse>): LibraryOpResponse => ({
  dry_run: false,
  n_photos: 2,
  changes: {},
  op_id: 'op1',
  job_id: null,
  ...over,
});

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getStack).mockResolvedValue(stack);
});

describe('duplicate keep controller', () => {
  it('suggests the served top and starts with it chosen', async () => {
    const ctl = createDuplicateKeepController('g1', () => {});
    await ctl.load();
    expect(ctl.suggestedId).toBe('a');
    expect(ctl.choice).toBe('a');
    expect(ctl.reasonsOf('a')).toEqual(['Sharper faces']);
    expect(ctl.reasonsOf('b')).toEqual([]);
  });

  it('keeps a single choice', async () => {
    const ctl = createDuplicateKeepController('g1', () => {});
    await ctl.load();
    ctl.choose('c');
    ctl.choose('b');
    expect(ctl.choice).toBe('b');
  });

  it('asks the served dry run for the count before anything is written', async () => {
    vi.mocked(keepStackTop).mockResolvedValue(op({ dry_run: true, op_id: null }));
    const ctl = createDuplicateKeepController('g1', () => {});
    await ctl.load();
    ctl.choose('b');
    await ctl.ask();
    expect(keepStackTop).toHaveBeenCalledOnce();
    expect(keepStackTop).toHaveBeenCalledWith('g1', { dry_run: true, image_id: 'b' });
    expect(ctl.asking).toEqual({ count: 2 });
    ctl.cancel();
    expect(ctl.asking).toBeNull();
  });

  it('writes the chosen keep on confirm, tells the count and reports it kept', async () => {
    const onkept = vi.fn();
    vi.mocked(keepStackTop)
      .mockResolvedValueOnce(op({ dry_run: true, op_id: null }))
      .mockResolvedValueOnce(op({}));
    const ctl = createDuplicateKeepController('g1', onkept);
    await ctl.load();
    ctl.choose('c');
    await ctl.ask();
    await ctl.confirm();
    expect(keepStackTop).toHaveBeenLastCalledWith('g1', {
      dry_run: false,
      image_id: 'c',
    });
    expect(onkept).toHaveBeenCalled();
    expect(ctl.asking).toBeNull();
  });

  it('shows the served refusal and keeps the dialog group open', async () => {
    const onkept = vi.fn();
    vi.mocked(keepStackTop).mockRejectedValue(
      new ApiError(409, '/x', { detail: { error: 'x', message: 'The group changed.' } }),
    );
    const ctl = createDuplicateKeepController('g1', onkept);
    await ctl.load();
    await ctl.ask();
    expect(ctl.askError).toContain('The group changed.');
    expect(ctl.asking).toBeNull();
    expect(onkept).not.toHaveBeenCalled();
  });

  it('serves no suggestion when the stack cannot be read, and says why', async () => {
    vi.mocked(getStack).mockRejectedValue(
      new ApiError(404, '/x', { detail: { error: 'x', message: 'No such stack.' } }),
    );
    const ctl = createDuplicateKeepController('g1', () => {});
    await ctl.load();
    expect(ctl.suggestedId).toBeNull();
    expect(ctl.choice).toBeNull();
    expect(ctl.loadError).toContain('No such stack.');
  });
});
