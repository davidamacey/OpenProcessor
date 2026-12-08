import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import TrustOffer from './TrustOffer.svelte';

const trust = (over: Record<string, unknown> = {}) => ({
  n_accepted: 1,
  n_rejected: 9,
  rate: 0.1,
  offer: 'disable',
  sentence: 'You rejected 9 of 10 matches from this calendar. Turn it off?',
  ...over,
});

function render(t: Record<string, unknown>, busy = false) {
  const onturnoff = vi.fn();
  const onaccept = vi.fn();
  const onlater = vi.fn();
  const el = mountUi(TrustOffer, { trust: t, busy, onturnoff, onaccept, onlater });
  return { el, onturnoff, onaccept, onlater };
}

describe('TrustOffer', () => {
  it('shows the served sentence and the act of a disable offer', () => {
    const { el, onturnoff } = render(trust());
    expect(el.textContent).toContain('You rejected 9 of 10 matches');
    const btn = el.querySelector<HTMLButtonElement>('[data-testid="trust-turn-off"]')!;
    expect(btn.textContent).toContain('Turn this calendar off');
    expect(el.querySelector('[data-testid="trust-accept"]')).toBeNull();
    btn.click();
    expect(onturnoff).toHaveBeenCalledOnce();
  });

  it('offers to accept matches for an auto_accept offer', () => {
    const { el, onaccept } = render(
      trust({ offer: 'auto_accept', sentence: 'You accepted 10 of 10.' }),
    );
    el.querySelector<HTMLButtonElement>('[data-testid="trust-accept"]')!.click();
    expect(onaccept).toHaveBeenCalledOnce();
    expect(el.querySelector('[data-testid="trust-turn-off"]')).toBeNull();
  });

  it('says "Not now" on either offer and tells the page, which stores the answer', () => {
    for (const offer of ['disable', 'auto_accept']) {
      const { el, onlater, onturnoff, onaccept } = render(trust({ offer }));
      el.querySelector<HTMLButtonElement>('[data-testid="trust-later"]')!.click();
      expect(onlater).toHaveBeenCalledOnce();
      expect(onturnoff).not.toHaveBeenCalled();
      expect(onaccept).not.toHaveBeenCalled();
    }
  });

  it('shows nothing when the server makes no offer', () => {
    const { el } = render(trust({ offer: null, sentence: null }));
    expect(el.querySelector('[data-testid="trust-offer"]')).toBeNull();
  });

  it('cannot be pressed while a write is on its way', () => {
    const { el } = render(trust(), true);
    for (const id of ['trust-turn-off', 'trust-later']) {
      expect(el.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`)!.disabled).toBe(
        true,
      );
    }
  });
});
