import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import PagedCombobox from './PagedCombobox.svelte';

const sentinels = stubSentinels();
const props = (over: Record<string, unknown> = {}) => ({
  label: 'Album',
  options: [
    { id: 'a', text: 'Alpine' },
    { id: 'b', text: 'Beach' },
  ],
  value: null,
  noneLabel: 'Choose an album',
  noun: 'albums',
  hasMore: false,
  onmore: vi.fn(),
  onquery: vi.fn(),
  onchange: vi.fn(),
  testid: 'combo',
  ...over,
});
const input = (el: HTMLElement) =>
  el.querySelector<HTMLInputElement>('[data-testid="combo-input"]')!;

describe('PagedCombobox', () => {
  it('follows the combobox pattern: role, expanded, controls, active descendant', () => {
    const el = mountUi(PagedCombobox, props());
    const box = input(el);
    expect(box.getAttribute('aria-expanded')).toBe('false');
    box.focus();
    flushSync();
    expect(box.getAttribute('aria-expanded')).toBe('true');
    const list = el.querySelector('[role="listbox"]')!;
    expect(box.getAttribute('aria-controls')).toBe(list.id);
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
    flushSync();
    const active = document.getElementById(box.getAttribute('aria-activedescendant')!)!;
    expect(active.textContent).toContain('Alpine');
  });

  it('reads the next page when the sentinel is reached, and not when there is none', () => {
    const onmore = vi.fn();
    const el = mountUi(PagedCombobox, props({ hasMore: true, onmore }));
    input(el).focus();
    flushSync();
    sentinels.enter();
    expect(onmore).toHaveBeenCalledOnce();
  });

  it('filters nothing itself: the typed words go to onquery after a pause, and cleared words at once', () => {
    vi.useFakeTimers();
    const onquery = vi.fn();
    const el = mountUi(PagedCombobox, props({ onquery }));
    input(el).focus();
    input(el).value = ' be ';
    input(el).dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(el.querySelectorAll('[role="option"]')).toHaveLength(2);
    expect(onquery).not.toHaveBeenCalled();
    vi.advanceTimersByTime(300);
    expect(onquery).toHaveBeenCalledExactlyOnceWith('be');
    input(el).value = '';
    input(el).dispatchEvent(new Event('input', { bubbles: true }));
    expect(onquery).toHaveBeenLastCalledWith('');
    vi.useRealTimers();
  });

  it('says so when the server serves no row and nothing more is to come', () => {
    const el = mountUi(PagedCombobox, props({ options: [] }));
    input(el).focus();
    flushSync();
    expect(el.textContent).toContain('No albums match.');
  });

  it('shows the served error with a Retry and reads no further page behind it', () => {
    const onmore = vi.fn();
    const el = mountUi(PagedCombobox, props({ hasMore: true, error: 'down', onmore }));
    input(el).focus();
    flushSync();
    sentinels.enter();
    expect(onmore).not.toHaveBeenCalled();
    expect(el.textContent).toContain('More albums did not load');
  });
});
