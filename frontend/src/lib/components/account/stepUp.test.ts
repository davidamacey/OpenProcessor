import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { StepUpCancelled, stepUp } from './stepUp.svelte';

const reauthRequired = () =>
  new ApiError(403, '/x', { detail: { error: 'reauth_required', message: 'Confirm.' } });

describe('stepUp.run', () => {
  it('runs an act that needs nothing once and never opens the dialog', async () => {
    const act = vi.fn(async () => 'ok');
    expect(await stepUp.run(act)).toBe('ok');
    expect(act).toHaveBeenCalledTimes(1);
    expect(stepUp.open).toBe(false);
  });

  it('opens the dialog on reauth_required and retries the act exactly once after it', async () => {
    const act = vi.fn().mockRejectedValueOnce(reauthRequired()).mockResolvedValue('done');
    const result = stepUp.run(act);
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    expect(act).toHaveBeenCalledTimes(1);
    stepUp.done();
    expect(await result).toBe('done');
    expect(act).toHaveBeenCalledTimes(2);
    expect(stepUp.open).toBe(false);
  });

  it('does not loop: a second reauth_required after the dialog is the answer', async () => {
    const act = vi.fn().mockRejectedValue(reauthRequired());
    const result = stepUp.run(act);
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.done();
    await expect(result).rejects.toBeInstanceOf(ApiError);
    expect(act).toHaveBeenCalledTimes(2);
    expect(stepUp.open).toBe(false);
  });

  it('cancel ends the act without a retry', async () => {
    const act = vi.fn().mockRejectedValue(reauthRequired());
    const result = stepUp.run(act);
    await vi.waitFor(() => expect(stepUp.open).toBe(true));
    stepUp.cancel();
    await expect(result).rejects.toBeInstanceOf(StepUpCancelled);
    expect(act).toHaveBeenCalledTimes(1);
  });

  it('passes every other refusal through untouched', async () => {
    const other = new ApiError(403, '/x', {
      detail: { error: 'admin_required', message: 'No.' },
    });
    await expect(stepUp.run(async () => Promise.reject(other))).rejects.toBe(other);
    expect(stepUp.open).toBe(false);
  });
});
