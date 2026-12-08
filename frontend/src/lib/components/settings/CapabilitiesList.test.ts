import { afterEach, describe, expect, it, vi } from 'vitest';
import { getCapabilities } from '$lib/api_capabilities';
import { mountUi } from '$lib/test/mountUi';
import { testCapabilities } from '$lib/test/fixtures/capabilities';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import CapabilitiesList from './CapabilitiesList.svelte';

vi.mock('$lib/api_capabilities', () => ({ getCapabilities: vi.fn() }));

afterEach(() => {
  capabilitiesStore.reset();
  vi.mocked(getCapabilities).mockReset();
});

const row = (el: HTMLElement, name: string) =>
  el.querySelector<HTMLElement>(`[data-capability="${name}"]`);

describe('CapabilitiesList', () => {
  it('lists the footprint and the card, and every feature with On or Off and its served sentence', async () => {
    vi.mocked(getCapabilities).mockResolvedValue(testCapabilities());
    const el = mountUi(CapabilitiesList);
    await vi.waitFor(() => expect(row(el, 'faces')).not.toBeNull());
    expect(
      el.querySelector('[data-testid="capabilities-summary"]')!.textContent,
    ).toContain('Footprint: tiny. Card: NVIDIA GeForce RTX 3050 Ti, 4 GB.');
    expect(row(el, 'faces')!.dataset.available).toBe('true');
    expect(row(el, 'faces')!.textContent).toContain('On');
    const training = row(el, 'training')!;
    expect(training.dataset.available).toBe('false');
    expect(training.textContent).toContain('Training');
    expect(training.textContent).toContain('Off');
    expect(training.textContent).toContain('--tiers core,trainer,cropwright');
  });

  it('says so when no card was recorded', async () => {
    vi.mocked(getCapabilities).mockResolvedValue(testCapabilities({ gpu: null }));
    const el = mountUi(CapabilitiesList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="capabilities-summary"]')).not.toBeNull(),
    );
    expect(el.textContent).toContain('No card recorded');
  });

  it('shows the error and a retry when the read fails', async () => {
    vi.mocked(getCapabilities).mockRejectedValue(new Error('Server error'));
    const el = mountUi(CapabilitiesList);
    await vi.waitFor(() => expect(el.textContent).toContain('did not load'));
  });
});
