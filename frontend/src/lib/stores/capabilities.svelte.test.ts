import { afterEach, describe, expect, it, vi } from 'vitest';
import { getCapabilities } from '$lib/api_capabilities';
import { testCapabilities } from '$lib/test/fixtures/capabilities';
import { capabilitiesStore } from './capabilities.svelte';

vi.mock('$lib/api_capabilities', () => ({ getCapabilities: vi.fn() }));

afterEach(() => {
  capabilitiesStore.reset();
  vi.mocked(getCapabilities).mockReset();
});

describe('capabilitiesStore', () => {
  it('hides nothing while the document is unread', () => {
    expect(capabilitiesStore.off('training')).toBe(false);
    expect(capabilitiesStore.whyOff('training')).toBeNull();
  });

  it('reads once, answers off() and whyOff() from the served rows', async () => {
    vi.mocked(getCapabilities).mockResolvedValue(testCapabilities());
    await Promise.all([capabilitiesStore.ensure(), capabilitiesStore.ensure()]);
    await capabilitiesStore.ensure();
    expect(getCapabilities).toHaveBeenCalledTimes(1);
    expect(capabilitiesStore.off('training')).toBe(true);
    expect(capabilitiesStore.whyOff('training')).toContain(
      '--tiers core,trainer,cropwright',
    );
    expect(capabilitiesStore.off('faces')).toBe(false);
    expect(capabilitiesStore.whyOff('faces')).toBeNull();
    expect(capabilitiesStore.off('no_such_feature')).toBe(false);
  });

  it('keeps a failed read as an error, hides nothing, and asks again on the next ensure()', async () => {
    vi.mocked(getCapabilities).mockRejectedValueOnce(new Error('Server error'));
    await capabilitiesStore.ensure();
    expect(capabilitiesStore.error).toBeTruthy();
    expect(capabilitiesStore.off('training')).toBe(false);
    vi.mocked(getCapabilities).mockResolvedValue(testCapabilities());
    await capabilitiesStore.ensure();
    expect(capabilitiesStore.error).toBeNull();
    expect(capabilitiesStore.off('training')).toBe(true);
  });
});
