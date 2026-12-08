import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import InfiniteFooter from './InfiniteFooter.svelte';

type Callback = IntersectionObserverCallback;
const observers: { callback: Callback; options: IntersectionObserverInit }[] = [];
class Stub {
  constructor(callback: Callback, options: IntersectionObserverInit) {
    observers.push({ callback, options });
  }
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
const enter = (): void =>
  observers
    .at(-1)!
    .callback(
      [{ isIntersecting: true } as IntersectionObserverEntry],
      {} as IntersectionObserver,
    );

beforeEach(() => {
  observers.length = 0;
  vi.stubGlobal('IntersectionObserver', Stub);
});
afterEach(() => vi.unstubAllGlobals());

const base = {
  shown: 48,
  total: 268,
  capped: false,
  unknown: false,
  noun: 'people',
};

describe('InfiniteFooter', () => {
  it('says how many of the list are on screen, and has no button to press', () => {
    const el = mountUi(InfiniteFooter, { ...base, onmore: vi.fn() });
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 48 of 268 people',
    );
    expect(el.querySelector('button')).toBeNull();
  });

  it('shows only the shown count when the total is not known', () => {
    const el = mountUi(InfiniteFooter, {
      ...base,
      total: 0,
      unknown: true,
      noun: 'photos',
      onmore: vi.fn(),
    });
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 48 photos',
    );
  });

  it('asks for the next page by itself when it nears the screen', () => {
    const onmore = vi.fn();
    mountUi(InfiniteFooter, { ...base, onmore });
    enter();
    expect(onmore).toHaveBeenCalledOnce();
  });

  it('is busy, and says so, while a page is on its way, without asking again', () => {
    const onmore = vi.fn();
    const el = mountUi(InfiniteFooter, { ...base, loading: true, onmore });
    expect(el.querySelector('[aria-busy="true"]')).not.toBeNull();
    expect(el.querySelector('[role="status"]')!.textContent).toContain(
      'Loading more people',
    );
    enter();
    expect(onmore).not.toHaveBeenCalled();
  });

  it('shows the served error with a Retry, and does not load behind it', () => {
    const onmore = vi.fn();
    const error = new ApiError(
      503,
      '/x',
      { detail: 'The index is busy' },
      undefined,
      'req-9',
    );
    const el = mountUi(InfiniteFooter, { ...base, error, onmore });
    expect(el.querySelector('[data-testid="error-state-message"]')!.textContent).toBe(
      'The index is busy',
    );
    enter();
    expect(onmore).not.toHaveBeenCalled();
    const retry = Array.from(el.querySelectorAll('button')).find((b) =>
      /retry/i.test(b.textContent ?? ''),
    )!;
    retry.click();
    flushSync();
    expect(onmore).toHaveBeenCalledOnce();
  });

  it('compact takes less room', () => {
    const el = mountUi(InfiniteFooter, {
      ...base,
      shown: 3,
      total: 9,
      noun: 'projects',
      compact: true,
      onmore: vi.fn(),
    });
    expect(el.firstElementChild!.className).toContain('py-1');
    expect(el.firstElementChild!.className).not.toContain('py-4');
  });
});
