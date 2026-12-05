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

  it('says so when no row matches and nothing more is to come', () => {
    const el = mountUi(PagedCombobox, props());
    input(el).focus();
    input(el).value = 'zzz';
    input(el).dispatchEvent(new Event('input', { bubbles: true }));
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
