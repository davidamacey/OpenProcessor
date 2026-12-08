import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { TimelineBucket } from '$contracts/ts/libraryWire';
import TimelineScrubber from './TimelineScrubber.svelte';

const MONTH = 1000;
const SHORT = [
  'Jan',
  'Feb',
  'Mar',
  'Apr',
  'May',
  'Jun',
  'Jul',
  'Aug',
  'Sep',
  'Oct',
  'Nov',
  'Dec',
];
const FULL = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];

/** Newest first, as the server serves them: `from` back `count` months. */
function months(year: number, month: number, count: number): TimelineBucket[] {
  return Array.from({ length: count }, (_, i) => {
    const m = month - 1 - i;
    const y = year + Math.floor(m / 12);
    const mi = ((m % 12) + 12) % 12;
    return {
      key: `${y}-${String(mi + 1).padStart(2, '0')}`,
      label: `${FULL[mi]} ${y}`,
      short_label: SHORT[mi]!,
      noun: 'photo',
      count: 10,
      first_taken_local: null,
      last_taken_local: null,
    };
  });
}

let target: HTMLElement;
let instance: ReturnType<typeof mount> | undefined;

function mountScrubber(buckets: TimelineBucket[], props: { scrollTop: number }) {
  const offsets = Array.from({ length: buckets.length + 1 }, (_, i) => i * MONTH);
  instance = mount(TimelineScrubber, {
    target,
    props: {
      buckets,
      offsets,
      get scrollTop() {
        return props.scrollTop;
      },
      viewport: 500,
      onscrollto: vi.fn(),
    },
  });
  flushSync();
}

const texts = (sel: string) =>
  [...target.querySelectorAll(sel)].map((e) => e.textContent!.trim());

beforeEach(() => {
  target = document.createElement('div');
  document.body.appendChild(target);
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(600);
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.useFakeTimers();
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('TimelineScrubber marks', () => {
  it('labels every month of a single year by its served short label', () => {
    mountScrubber(months(2026, 9, 4), { scrollTop: 0 });
    expect(texts('[data-testid="scrubber-mark"]')).toEqual(['Sep', 'Aug', 'Jul', 'Jun']);
  });

  it('labels the years of a long span and ticks the months between', () => {
    mountScrubber(months(2026, 6, 72), { scrollTop: 0 });
    const labels = texts('[data-testid="scrubber-mark"]');
    expect(labels).toEqual(['2026', '2025', '2024', '2023', '2022', '2021', '2020']);
    expect(
      target.querySelectorAll('[data-testid="scrubber-tick"]').length,
    ).toBeGreaterThan(0);
  });
});

describe('TimelineScrubber position label', () => {
  it('shows the served month at the top while scrolling, then fades out', () => {
    const props = $state({ scrollTop: 0 });
    mountScrubber(months(2026, 9, 4), props);
    const pos = () => target.querySelector('[data-testid="scrubber-position"]')!;
    expect(pos().getAttribute('data-visible')).toBe('false');
    props.scrollTop = 2500;
    flushSync();
    expect(pos().getAttribute('data-visible')).toBe('true');
    expect(pos().textContent!.trim()).toBe('July 2026');
    vi.advanceTimersByTime(1500);
    flushSync();
    expect(pos().getAttribute('data-visible')).toBe('false');
  });
});
