/**
 * `<IdentityTextReading>`: what the box panel says about a reading that a vote over the frames of
 * one object decided: the confidence tier, how many frames agree, and the vote id behind a button.
 * It draws nothing for a box without these fields (no vote, or text off).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IdentityTextReading from './IdentityTextReading.svelte';
import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
import { makeSlotBox } from '$lib/test/fixtures/slotBox';
import type { SlotBox } from '$lib/annotations/types';

vi.mock('$lib/api_identityText', async () => {
  const { WORDS_FIXTURE } = await import('$lib/identityText/wordsFixture');
  return { getIdentityTextWords: vi.fn().mockResolvedValue(WORDS_FIXTURE) };
});

let target: HTMLDivElement | undefined;
let instance: unknown;

beforeEach(() => {
  identityTextWords.reset();
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  target = undefined;
});

function render(over: Partial<SlotBox>): HTMLDivElement {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(IdentityTextReading, {
    target,
    props: { box: makeSlotBox(over) },
  } as never);
  flushSync();
  return target;
}

const words = (el: HTMLElement) => (el.textContent ?? '').replace(/\s+/g, ' ').trim();

describe('the reading of a box', () => {
  it('says the served words of the tier and how many frames agree', async () => {
    const el = render({ textTier: 'confident', textFrames: 6, textFramesAgree: 5 });
    await vi.waitFor(() => expect(words(el)).toContain('Reading confidence: Sure'));
    expect(words(el)).toContain('5 of 6 frames agree');
  });

  it('says one frame, not "1 of 1 frames"', () => {
    const el = render({ textTier: 'partial', textFrames: 1, textFramesAgree: 1 });
    expect(words(el)).toContain('1 of 1 frame agrees');
  });

  it('keeps the vote id behind a button, never in the visible text', () => {
    const el = render({
      textTier: 'confident',
      textFrames: 3,
      textFramesAgree: 3,
      textVoteId: 'a4b1c2d3-5e6f-4a7b-8c9d-0e1f2a3b4c5d',
    });
    expect(words(el)).not.toContain('a4b1c2d3');
    expect(el.querySelector('[data-testid="copy-id-open"]')).not.toBeNull();
  });

  it('draws nothing for a box without a tier or frames', () => {
    const el = render({ text: 'AB0112XYZ987' });
    expect(el.querySelector('[data-testid="identity-text-reading"]')).toBeNull();
  });
});
