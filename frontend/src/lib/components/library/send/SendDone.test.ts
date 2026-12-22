/**
 * The end of "Send to project": what was copied, and a real link into the workspace it went to.
 */
import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import SendDone from './SendDone.svelte';
import { mountUi } from '$lib/test/mountUi';

const RESULT = {
  n_photos_copied: 1204,
  n_photos_failed: 0,
  n_items_copied: 2408,
  n_classes_copied: 3,
  n_left_out_by_rules: 0,
  n_video_stills_copied: 0,
  n_still_items_copied: 0,
  n_video_stills_failed: 0,
};

function render(over: Record<string, unknown> = {}) {
  const onclose = vi.fn();
  const el = mountUi(SendDone, {
    result: RESULT,
    includeItems: true,
    targetName: 'Street cars',
    slug: 'cars',
    onclose,
    ...over,
  });
  return { el, onclose };
}

describe('SendDone', () => {
  it('says what was copied, with counts, and where to', () => {
    const { el } = render();
    expect(
      el.querySelector('[role="status"]')!.textContent!.replace(/\s+/g, ' ').trim(),
    ).toBe('Sent 1,204 photos and 2,408 objects to Street cars.');
  });

  it('counts the video stills and their objects, and says how many stills failed', () => {
    const { el } = render({
      result: {
        ...RESULT,
        n_photos_copied: 10,
        n_items_copied: 20,
        n_video_stills_copied: 4,
        n_still_items_copied: 9,
        n_video_stills_failed: 2,
      },
    });
    expect(
      el.querySelector('[role="status"]')!.textContent!.replace(/\s+/g, ' ').trim(),
    ).toBe('Sent 10 photos, 4 video stills and 29 objects to Street cars.');
    expect(
      el
        .querySelector('[data-testid="send-done-stills-failed"]')!
        .textContent!.replace(/\s+/g, ' ')
        .trim(),
    ).toBe('2 video stills were not copied.');
  });

  it('says how many photos were not copied', () => {
    const { el } = render({ result: { ...RESULT, n_photos_failed: 1 } });
    expect(
      el
        .querySelector('[data-testid="send-done-photos-failed"]')!
        .textContent!.replace(/\s+/g, ' ')
        .trim(),
    ).toBe('1 photo was not copied.');
  });

  it('leaves the objects out of the sentence when they were not sent', () => {
    const { el } = render({ includeItems: false });
    expect(el.querySelector('[role="status"]')!.textContent).not.toContain('objects');
  });

  it('offers an "Open <workspace>" link, a real link into that workspace', () => {
    const { el } = render();
    const link = el.querySelector<HTMLAnchorElement>('[data-testid="send-open"]')!;
    expect(link.tagName).toBe('A');
    expect(link.textContent!.trim()).toBe('Open Street cars');
    expect(link.getAttribute('href')).toBe('/p/cars/workspace');
    // the link sits inside the success message, not beside the dialog buttons
    expect(link.closest('[data-testid="send-done"]')).not.toBeNull();
  });

  it('closes the dialog when the link is followed, and also from Close', () => {
    const { el, onclose } = render();
    el.querySelector<HTMLAnchorElement>('[data-testid="send-open"]')!.addEventListener(
      'click',
      (e) => e.preventDefault(),
    );
    el.querySelector<HTMLAnchorElement>('[data-testid="send-open"]')!.click();
    flushSync();
    expect(onclose).toHaveBeenCalledTimes(1);
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent!.trim() === 'Close')!
      .click();
    expect(onclose).toHaveBeenCalledTimes(2);
  });

  it('counts the photos the rules left out', () => {
    const { el } = render({ result: { ...RESULT, n_left_out_by_rules: 5 } });
    expect(
      el
        .querySelector('[data-testid="send-done-left-out"]')!
        .textContent!.replace(/\s+/g, ' ')
        .trim(),
    ).toBe('5 photos left out by your rules, or hidden or moved to the trash.');
  });
});
