import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getLibraryOperations: vi.fn(),
  undoLibraryOperation: vi.fn(),
}));
vi.mock('$lib/api_library', () => api);

import { undoLast } from './undoLast';

const op = (id: string, undone: boolean) => ({
  op_id: id,
  kind: 'trash',
  label: id,
  created_at: '2026-12-01T10:00:00Z',
  n_media: 1,
  undone,
  state: null as string | null,
  state_label: null as string | null,
});
const page = (operations: unknown[], next: string | null) => ({
  operations,
  next_cursor: next,
  total: 0,
  total_capped: false,
  total_unknown: false,
  undo_note: '',
});

beforeEach(() => {
  api.getLibraryOperations.mockReset();
  api.undoLibraryOperation.mockReset();
});

describe('undoLast', () => {
  it('undoes the newest of the caller own operations that is not undone', async () => {
    api.getLibraryOperations.mockResolvedValue(
      page([op('a', true), op('b', false), op('c', false)], null),
    );
    api.undoLibraryOperation.mockResolvedValue({ n_media: 1 });
    const done = await undoLast();
    expect(api.getLibraryOperations.mock.calls[0]![0]).toMatchObject({ mine: true });
    expect(api.undoLibraryOperation).toHaveBeenCalledWith('b');
    expect(done!.operation.op_id).toBe('b');
  });

  it('passes over an operation still being written and takes an interrupted one', async () => {
    api.getLibraryOperations.mockResolvedValue(
      page(
        [
          { ...op('a', false), state: 'writing', state_label: 'In progress' },
          { ...op('b', false), state: 'interrupted', state_label: 'Interrupted' },
        ],
        null,
      ),
    );
    api.undoLibraryOperation.mockResolvedValue({ n_media: 1 });
    await undoLast();
    expect(api.undoLibraryOperation).toHaveBeenCalledWith('b');
  });

  it('walks to the next page when a whole page is undone', async () => {
    api.getLibraryOperations
      .mockResolvedValueOnce(page([op('a', true)], 'c1'))
      .mockResolvedValueOnce(page([op('b', false)], null));
    api.undoLibraryOperation.mockResolvedValue({ n_media: 1 });
    await undoLast();
    expect(api.getLibraryOperations.mock.calls[1]![0]).toMatchObject({ cursor: 'c1' });
    expect(api.undoLibraryOperation).toHaveBeenCalledWith('b');
  });

  it('answers null and writes nothing when every operation is undone', async () => {
    api.getLibraryOperations.mockResolvedValue(page([op('a', true)], null));
    expect(await undoLast()).toBeNull();
    expect(api.undoLibraryOperation).not.toHaveBeenCalled();
  });

  it('passes on the server refusal', async () => {
    api.getLibraryOperations.mockRejectedValue(
      new Error('mine needs a signed-in person'),
    );
    await expect(undoLast()).rejects.toThrow('mine needs');
    expect(api.undoLibraryOperation).not.toHaveBeenCalled();
  });
});
