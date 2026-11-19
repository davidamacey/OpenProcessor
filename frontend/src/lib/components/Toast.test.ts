import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { toastStore } from '$stores/toast.svelte';
import Toast from './Toast.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  toastStore.toasts = [];
});

function render(): HTMLElement {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(Toast, { target });
  flushSync();
  return target.querySelector<HTMLElement>('[aria-live]')!;
}

describe('Toast', () => {
  it('styles a warning with the warn tone, not the success one', () => {
    toastStore.warn('2 ingested, 1 failed');
    const el = render();
    const toast = el.querySelector('div')!;
    expect(toast.className).toContain('text-warn-text');
    expect(toast.className).not.toContain('text-success-text');
  });

  it('sits at the top on a narrow screen, so it does not cover the page content', () => {
    const el = render();
    expect(el.className).toContain('max-md:top-14');
    expect(el.className).toContain('max-md:bottom-auto');
  });
});
