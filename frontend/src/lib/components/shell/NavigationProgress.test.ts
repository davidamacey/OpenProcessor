import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const state = vi.hoisted(() => ({ navigating: { to: null as unknown } }));
vi.mock('$app/state', () => state);

import NavigationProgress from './NavigationProgress.svelte';

let instance: ReturnType<typeof mount> | null = null;
afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  document.body.innerHTML = '';
});

function render(): HTMLElement {
  const target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(NavigationProgress, { target });
  flushSync();
  return target;
}

describe('NavigationProgress', () => {
  it('shows nothing while no page is on its way', () => {
    state.navigating.to = null;
    expect(render().querySelector('[role="progressbar"]')).toBeNull();
  });

  it('shows a labeled progress bar while a page loads', () => {
    state.navigating.to = { url: new URL('http://x/p/default/models') };
    const bar = render().querySelector('[role="progressbar"]');
    expect(bar?.getAttribute('aria-label')).toBe('Loading page');
  });

  it('has its live region on the page before the bar appears', () => {
    state.navigating.to = null;
    expect(render().querySelector('[aria-live="polite"]')).not.toBeNull();
  });
});
