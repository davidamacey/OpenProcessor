import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { EventCard } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import EventCardView from './EventCard.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const event = {
  event_id: 'e1',
  kind: 'event',
  title: 'Friday, November 8, 2024',
  start_local: '2024-11-08T10:00:00',
  end_local: '2024-11-08T11:03:00',
  place_label: null,
  photo_count: 10,
  cover_url: null,
  calendar_match: {
    calendar_event_id: 'c1',
    summary: 'Pancake morning',
    state: 'suggested',
  },
} as unknown as EventCard;

describe('EventCard cover', () => {
  it('draws the served blur and cover over the cover photo', () => {
    const el = mountUi(EventCardView, {
      event: {
        ...event,
        cover_url: '/t/1',
        redact: [{ kind: 'plate', style: 'cover', box: [0.3, 0.6, 0.5, 0.7] }],
        redact_pending: false,
      } as unknown as EventCard,
    });
    const img = el.querySelector('img')!;
    Object.defineProperty(img, 'naturalWidth', { value: 1500 });
    Object.defineProperty(img, 'naturalHeight', { value: 1000 });
    img.dispatchEvent(new Event('load'));
    flushSync();
    expect(el.querySelectorAll('[data-testid=redact-box]')).toHaveLength(1);
  });
});

describe('EventCard', () => {
  it('lets the review chip drop below a long entry name instead of wrapping inside the card', () => {
    const el = mountUi(EventCardView, { event });
    const line = el.querySelector('[data-testid="event-card-match"]')!;
    expect(line.className).toContain('flex-wrap');
    const name = line.querySelector('span[title]')!;
    expect(name.getAttribute('title')).toBe('Pancake morning');
    expect(name.className).toContain('truncate');
    const chip = line.lastElementChild!;
    expect(chip.className).toContain('whitespace-nowrap');
    expect(chip.textContent!.trim()).toBe('To review');
  });

  it('explains the review chip in its tooltip', () => {
    const el = mountUi(EventCardView, { event });
    const chip = el.querySelector('[data-testid="event-card-match"]')!.lastElementChild!;
    expect(chip.getAttribute('title')).toBe(
      'A calendar entry may match this event. Open the event to accept or reject it.',
    );
  });
});
