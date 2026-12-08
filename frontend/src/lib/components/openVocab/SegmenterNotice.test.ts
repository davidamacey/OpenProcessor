/**
 * The segmenter fact the open-vocabulary pages show: every state reads as
 * served (nothing is assumed), nothing renders for an unread fact, and the
 * notice never carries a control that could hide the editor.
 */
import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import SegmenterNotice from './SegmenterNotice.svelte';
import type { SegmenterAvailability } from '$lib/types_openVocab';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

const READY = { configured: true, reachable: true, message: 'The segmenter is ready.' };
const SILENT = {
  configured: true,
  reachable: false,
  message: 'The segmenter is set up but does not answer.',
  next_step: 'Check that the segmenter service is running, then refresh this page.',
};
const NONE = {
  configured: false,
  reachable: false,
  message: 'No segmenter is set up for this installation.',
  next_step: 'Ask whoever installed this to set up a segmenter.',
};

function render(segmenter: SegmenterAvailability | null) {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(SegmenterNotice, { target, props: { segmenter } });
  flushSync();
  return target.querySelector('[data-testid="segmenter-notice"]');
}

describe('SegmenterNotice', () => {
  it('renders nothing before the fact is read', () => {
    expect(render(null)).toBeNull();
  });

  it('says a reachable segmenter is ready and names no next step', () => {
    const el = render(READY)!;
    expect(el.textContent).toContain('ready');
    expect(el.getAttribute('data-state')).toBe('ready');
    expect(el.querySelector('[data-testid="segmenter-next-step"]')).toBeNull();
  });

  it('shows the served sentence and next step when it does not answer', () => {
    const el = render(SILENT)!;
    expect(el.getAttribute('data-state')).toBe('unreachable');
    expect(el.textContent).toContain('does not answer');
    expect(
      el.querySelector('[data-testid="segmenter-next-step"]')!.textContent,
    ).toContain('service is running');
  });

  it('shows the served sentence and next step when none is set up', () => {
    const el = render(NONE)!;
    expect(el.getAttribute('data-state')).toBe('not_configured');
    expect(el.textContent).toContain('No segmenter is set up');
    expect(el.textContent).toContain('Ask whoever installed this');
    expect(el.textContent).not.toContain('OP_');
  });

  it('has no button or link that could hide the editor', () => {
    const el = render(NONE)!;
    expect(el.querySelector('button, a')).toBeNull();
  });
});
