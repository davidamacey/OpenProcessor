import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { createPrivacyController } from './privacyController.svelte';
import type { PrivacySettings } from '$contracts/ts/libraryWire';

const SETTINGS: PrivacySettings = {
  plate_mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: 90,
  faces: { in_app: 'show', shares: 'blur', exports: 'blur' },
  plates: { in_app: 'show', shares: 'hide', exports: 'hide' },
  faces_enabled: true,
  outbound_covers: true,
  revision: 3,
  purge_job_id: null,
};

function make(over: Partial<PrivacySettings> = {}, putImpl?: (b: unknown) => unknown) {
  const get = vi.fn().mockResolvedValue({ ...SETTINGS, ...over });
  const put = vi.fn(
    putImpl ??
      ((b: { plate_mode: string }) =>
        Promise.resolve({
          ...SETTINGS,
          ...b,
          effective_mode: b.plate_mode,
          revision: 4,
        })),
  );
  return { get, put, ctl: createPrivacyController({ get, put } as never) };
}

describe('the privacy draft', () => {
  it('is clean after a load and dirty once a choice, the mode or the days change', async () => {
    const { ctl } = make();
    await ctl.load();
    expect(ctl.dirty).toBe(false);
    ctl.setAction('faces', 'in_app', 'blur');
    expect(ctl.dirty).toBe(true);
    ctl.discard();
    expect(ctl.dirty).toBe(false);
    ctl.mode = 'off';
    expect(ctl.dirty).toBe(true);
    ctl.discard();
    ctl.retention = '30';
    expect(ctl.dirty).toBe(true);
  });

  it('puts the whole row with the revision last read, then adopts the answer', async () => {
    const { ctl, put } = make();
    await ctl.load();
    ctl.setAction('plates', 'in_app', 'hide');
    expect(await ctl.save()).toBe(true);
    expect(put).toHaveBeenCalledWith({
      plate_mode: 'raw',
      raw_retention_days: 90,
      faces: { in_app: 'show', shares: 'blur', exports: 'blur' },
      plates: { in_app: 'hide', shares: 'hide', exports: 'hide' },
      expected_revision: 3,
    });
    expect(ctl.settings?.revision).toBe(4);
    expect(ctl.dirty).toBe(false);
  });

  it('sends the days as a number, and null for an empty field', async () => {
    const { ctl, put } = make();
    await ctl.load();
    ctl.retention = '30';
    await ctl.save();
    expect(put.mock.calls[0]![0]).toMatchObject({ raw_retention_days: 30 });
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
    ctl.setAction('faces', 'exports', 'hide');
    expect(await ctl.save()).toBe(false);
    expect(ctl.saveError).toBe('Someone else changed it.');
    expect(ctl.conflict).toBe(true);
    expect(ctl.action('faces', 'exports')).toBe('hide');
  });

  it('says the served sentence of a mode above the ceiling and is no conflict', async () => {
    const { ctl } = make(
      { ceiling: 'off', effective_mode: 'off', plate_mode: 'off' },
      () =>
        Promise.reject(
          new ApiError(422, '/x', {
            detail: {
              error: 'plate_text_mode_above_ceiling',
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

  it('sends nothing when nothing changed', async () => {
    const { ctl, put } = make();
    await ctl.load();
    expect(await ctl.save()).toBe(false);
    expect(put).not.toHaveBeenCalled();
  });

  it('drops a failed load to an error and keeps no stale settings', async () => {
    const get = vi.fn().mockRejectedValue(new ApiError(503, '/x', { detail: 'down' }));
    const ctl = createPrivacyController({ get, put: vi.fn() } as never);
    await ctl.load();
    expect(ctl.error).toBe('down');
    expect(ctl.settings).toBeNull();
  });
});
