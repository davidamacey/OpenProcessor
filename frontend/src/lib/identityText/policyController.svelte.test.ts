import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { createPolicyController } from './policyController.svelte';
import type { IdentityTextPolicy } from '$contracts/ts/libraryWire';

const POLICY: IdentityTextPolicy = {
  mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: 90,
  revision: 3,
  purge_job_id: null,
};

function make(over: Partial<IdentityTextPolicy> = {}, putImpl?: (b: unknown) => unknown) {
  const get = vi.fn().mockResolvedValue({ ...POLICY, ...over });
  const put = vi.fn(
    putImpl ??
      ((b: { mode: string }) =>
        Promise.resolve({
          ...POLICY,
          mode: b.mode,
          effective_mode: b.mode,
          revision: 4,
        })),
  );
  return { get, put, ctl: createPolicyController({ get, put } as never) };
}

describe('the privacy mode draft', () => {
  it('is clean after a load and dirty once the mode or the days change', async () => {
    const { ctl } = make();
    await ctl.load();
    expect(ctl.dirty).toBe(false);
    ctl.mode = 'off';
    expect(ctl.dirty).toBe(true);
    ctl.discard();
    expect(ctl.dirty).toBe(false);
    ctl.retention = '30';
    expect(ctl.dirty).toBe(true);
  });

  it('puts the draft with the revision last read, then adopts the answer', async () => {
    const { ctl, put } = make();
    await ctl.load();
    ctl.mode = 'off';
    expect(await ctl.save()).toBe(true);
    expect(put).toHaveBeenCalledWith({
      mode: 'off',
      raw_retention_days: null,
      expected_revision: 3,
    });
    expect(ctl.policy?.revision).toBe(4);
    expect(ctl.dirty).toBe(false);
  });

  it('sends the days as a number, and null for an empty field', async () => {
    const { ctl, put } = make();
    await ctl.load();
    ctl.retention = '30';
    await ctl.save();
    expect(put.mock.calls[0]![0]).toMatchObject({ mode: 'raw', raw_retention_days: 30 });
    ctl.retention = '';
    await ctl.save();
    expect(put.mock.calls[1]![0]).toMatchObject({ raw_retention_days: null });
  });

  it('keeps the draft and says the served sentence when the revision moved', async () => {
    const { ctl } = make({}, () =>
      Promise.reject(
        new ApiError(409, '/x', {
          detail: { error: 'revision_conflict', message: 'Someone else changed it.' },
        }),
      ),
    );
    await ctl.load();
    ctl.mode = 'off';
    expect(await ctl.save()).toBe(false);
    expect(ctl.saveError).toBe('Someone else changed it.');
    expect(ctl.conflict).toBe(true);
    expect(ctl.mode).toBe('off');
  });

  it('says the served sentence of a mode above the ceiling and is no conflict', async () => {
    const { ctl } = make({ ceiling: 'off', effective_mode: 'off', mode: 'off' }, () =>
      Promise.reject(
        new ApiError(422, '/x', {
          detail: {
            error: 'identity_text_mode_above_ceiling',
            message: 'The deployment ceiling is off; the mode cannot be raw.',
          },
        }),
      ),
    );
    await ctl.load();
    ctl.mode = 'raw';
    await ctl.save();
    expect(ctl.saveError).toBe('The deployment ceiling is off; the mode cannot be raw.');
    expect(ctl.conflict).toBe(false);
  });

  it('ignores the days while the mode stores nothing, and a save with no change sends nothing', async () => {
    const { ctl, put } = make({
      mode: 'off',
      effective_mode: 'off',
      raw_retention_days: null,
    });
    await ctl.load();
    ctl.retention = '30';
    expect(ctl.dirty).toBe(false);
    expect(await ctl.save()).toBe(false);
    expect(put).not.toHaveBeenCalled();
  });

  it('drops a failed load to an error and keeps no stale policy', async () => {
    const get = vi.fn().mockRejectedValue(new ApiError(503, '/x', { detail: 'down' }));
    const ctl = createPolicyController({ get, put: vi.fn() } as never);
    await ctl.load();
    expect(ctl.error).toBe('down');
    expect(ctl.policy).toBeNull();
  });
});
