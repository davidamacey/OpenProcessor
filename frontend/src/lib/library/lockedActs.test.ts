import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({ moveIntoLocked: vi.fn(), moveOutOfLocked: vi.fn() }));
vi.mock('$lib/api_libraryLocked', async (orig) => ({
  ...(await orig<typeof import('$lib/api_libraryLocked')>()),
  ...api,
}));

import { LOCK_ACT, UNLOCK_ACT } from './lockedActs';

const SELECTION = { image_ids: ['a', 'b'], filter: null, buckets: null };
const answer = (over = {}) => ({
  count: 2,
  dry_run: false,
  op_id: 'op1',
  sentence: '2 photos moved to the locked folder.',
  ...over,
});

describe('the locked folder acts', () => {
  beforeEach(() => {
    api.moveIntoLocked.mockReset();
    api.moveOutOfLocked.mockReset();
  });

  it('moving in sends the selection and reports the served count and operation', async () => {
    api.moveIntoLocked.mockResolvedValue(answer());
    const res = await LOCK_ACT.write(SELECTION);
    expect(api.moveIntoLocked).toHaveBeenCalledWith(SELECTION);
    expect(res.n_photos).toBe(2);
    expect(res.op_id).toBe('op1');
    expect(LOCK_ACT.done('2 photos')).toBe('2 photos moved to the locked folder');
  });

  it('moving out sends the selection to the other route', async () => {
    api.moveOutOfLocked.mockResolvedValue(answer({ op_id: null }));
    const res = await UNLOCK_ACT.write(SELECTION);
    expect(api.moveOutOfLocked).toHaveBeenCalledWith(SELECTION);
    expect(api.moveIntoLocked).not.toHaveBeenCalled();
    expect(res.op_id).toBeNull();
    expect(UNLOCK_ACT.done('1 photo')).toBe('1 photo moved out of the locked folder');
  });
});
