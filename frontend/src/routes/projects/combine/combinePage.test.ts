/**
 * `/projects/combine` mounted with no source chosen: a back link to Projects, and the reason
 * Combine is disabled printed on the page, not only in a tooltip.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/projects/combine') } }));

import Page from './+page.svelte';

let instance: Record<string, unknown> | null = null;
let host: HTMLElement | null = null;

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  host?.remove();
});

describe('combine page', () => {
  it('has a back link to Projects and a visible reason for the disabled button', () => {
    host = document.createElement('div');
    document.body.append(host);
    instance = mount(Page, { target: host });
    flushSync();
    const back = host.querySelector('[data-testid="page-back"]');
    expect(back?.textContent).toContain('Projects');
    expect(back?.getAttribute('href')).toBe('/projects');
    const reason = host.querySelector('[data-testid="combine-start-reason"]');
    expect(reason?.textContent).toMatch(/at least one project/i);
    const start = host.querySelector('button[data-testid="combine-start"]')!;
    expect(start.getAttribute('aria-disabled')).toBe('true');
    expect(start.getAttribute('title')).toBe(reason?.textContent?.trim());
  });
});
