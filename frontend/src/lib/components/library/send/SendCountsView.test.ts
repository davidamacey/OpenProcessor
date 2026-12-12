/**
 * The dry-run counts of "Send to project": photos, the kept video stills with boxes, and the
 * objects, as the server counted them.
 */
import { describe, expect, it } from 'vitest';
import SendCountsView from './SendCountsView.svelte';
import { mountUi } from '$lib/test/mountUi';
import type { SendCounts } from '$lib/library/sendToProject';

const COUNTS: SendCounts = {
  photos: 3,
  items: 5,
  stills: 2,
  stillBoxes: 4,
  left: 0,
  trashed: 0,
  classes: [{ class_name: 'person', count: 9 }],
};

const text = (el: HTMLElement, id: string) =>
  el.querySelector(`[data-testid="${id}"]`)?.textContent?.replace(/\s+/g, ' ').trim();

describe('SendCountsView', () => {
  it('says photos, video stills and the objects of both', () => {
    const el = mountUi(SendCountsView, { counts: COUNTS, includeItems: true });
    expect(text(el, 'send-counts')).toBe('3 photos, 2 video stills and 9 objects');
    expect(text(el, 'send-classes')).toContain('person 9');
  });

  it('leaves the objects out when they are not sent', () => {
    const el = mountUi(SendCountsView, { counts: COUNTS, includeItems: false });
    expect(text(el, 'send-counts')).toBe('3 photos and 2 video stills');
    expect(el.querySelector('[data-testid="send-classes"]')).toBeNull();
  });

  it('explains that a video is sent as its kept stills only when videos are selected', () => {
    const el = mountUi(SendCountsView, { counts: COUNTS, includeItems: true });
    expect(text(el, 'send-videos-note')).toContain('kept stills');
    const none = mountUi(SendCountsView, {
      counts: { ...COUNTS, stills: 0, stillBoxes: 0 },
      includeItems: true,
    });
    expect(none.querySelector('[data-testid="send-videos-note"]')).toBeNull();
  });

  it('warns that nothing can be sent only when there are no photos and no stills', () => {
    const empty = { ...COUNTS, photos: 0, stills: 0, stillBoxes: 0, items: 0 };
    expect(
      mountUi(SendCountsView, { counts: empty, includeItems: true }).textContent,
    ).toContain('None of these photos can be sent');
    const stillsOnly = { ...empty, stills: 2, stillBoxes: 3 };
    expect(
      mountUi(SendCountsView, { counts: stillsOnly, includeItems: true }).textContent,
    ).not.toContain('None of these');
  });

  it('shows the photos left out by rules and by the trash', () => {
    const el = mountUi(SendCountsView, {
      counts: { ...COUNTS, left: 2, trashed: 1 },
      includeItems: true,
    });
    expect(text(el, 'send-left-out')).toBe('2 photos left out by your rules.');
    expect(text(el, 'send-left-out-trashed')).toBe(
      '1 photo left out because it is in the trash.',
    );
  });
});
