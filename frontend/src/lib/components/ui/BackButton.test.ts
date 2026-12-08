import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { noteNavigation } from '$lib/navigation/historyBack';
import { mountUi } from '$lib/test/mountUi';
import BackButton from './BackButton.svelte';

const link = (props: Record<string, unknown>) =>
  mountUi(BackButton, props).querySelector<HTMLAnchorElement>('a')!;

describe('BackButton as a link', () => {
  it('names where it goes, with a chevron, and points at the parent page', () => {
    const a = link({ label: 'Albums', href: '/p/default/library/albums' });
    expect(a.textContent!.trim()).toBe('Albums');
    expect(a.getAttribute('aria-label')).toBe('Back to Albums');
    expect(a.getAttribute('href')).toContain('/p/default/library/albums');
    expect(a.querySelector('svg')).not.toBeNull();
    expect(a.getAttribute('data-testid')).toBe('page-back');
  });

  it('is the kit button tier, not a text link', () => {
    const a = link({ label: 'Albums', href: '/p/default/library/albums' });
    expect(a.classList.contains('btn-sm')).toBe(true);
    expect(a.classList.contains('link-meta')).toBe(false);
  });

  it('returns to the page before when the app has one (the list keeps its place), else goes to href', () => {
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    const a = link({ label: 'Search results', href: '/p/default/library/search' });
    a.addEventListener('click', (e) => e.preventDefault(), { once: true });
    a.click();
    expect(back).not.toHaveBeenCalled();
    noteNavigation({ url: new URL('http://x/p/default/library/search?q=beach') });
    a.click();
    expect(back).toHaveBeenCalledOnce();
    back.mockRestore();
  });

  it('shows the key that does the same in its tooltip', () => {
    const a = link({ label: 'Photos', href: '/p/default/library', shortcut: 'Esc' });
    expect(a.getAttribute('title')).toBe('Back to Photos (Esc)');
  });
});

describe('BackButton as a button', () => {
  it('runs its own handler when it has no address', () => {
    const onback = vi.fn();
    const el = mountUi(BackButton, { label: 'Clusters', onback });
    expect(el.querySelector('a')).toBeNull();
    const b = el.querySelector<HTMLButtonElement>('button')!;
    expect(b.getAttribute('type')).toBe('button');
    expect(b.getAttribute('aria-label')).toBe('Back to Clusters');
    b.click();
    expect(onback).toHaveBeenCalledOnce();
  });
});

describe('BackButton on a touch screen', () => {
  const css = readFileSync(resolve(__dirname, '../../../app.css'), 'utf8');

  it('is a 44 px target: .btn-sm is in the coarse-pointer rule that sets min-height 2.75rem', () => {
    const touch = css.slice(
      css.indexOf('@media (pointer: coarse), (width < 48rem) {\n    .btn,'),
    );
    const rule = touch.slice(0, touch.indexOf('}'));
    expect(rule).toContain('.btn-sm');
    expect(rule).toContain('min-height: 2.75rem');
  });

  it('keeps the focus ring: no rule removes the outline of a link or button', () => {
    expect(css).toMatch(/:focus-visible\s*\{\s*outline: 2px solid var\(--color-accent\)/);
  });
});
