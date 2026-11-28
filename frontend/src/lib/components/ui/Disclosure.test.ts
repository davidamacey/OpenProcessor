import { describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi, snip } from '$lib/test/mountUi';
import Disclosure from './Disclosure.svelte';

const mount = (props: Record<string, unknown> = {}) =>
  mountUi(Disclosure, {
    summary: snip('<span>Advanced</span>'),
    children: snip('<p>The body</p>'),
    ...props,
  });

describe('Disclosure', () => {
  it('is a details with the heading in its summary and the body after it', () => {
    const el = mount();
    const details = el.querySelector('details')!;
    expect(details.querySelector('summary')!.textContent).toContain('Advanced');
    expect(details.textContent).toContain('The body');
    expect(details.open).toBe(false);
  });

  it('draws a Lucide chevron and hides the browser marker', () => {
    const summary = mount().querySelector('summary')!;
    expect(summary.querySelector('svg.lucide-chevron-right')).not.toBeNull();
    expect(summary.querySelector('svg')!.getAttribute('aria-hidden')).toBe('true');
    expect(summary.className).toContain('list-none');
    expect(summary.className).toContain('-webkit-details-marker');
  });

  it('turns the chevron when open (group-open) and starts open when asked', () => {
    const el = mount({ open: true });
    expect(el.querySelector('details')!.open).toBe(true);
    expect(el.querySelector('summary svg')!.getAttribute('class')).toContain(
      'group-open:rotate-90',
    );
  });

  it('a press on the heading opens it', () => {
    const el = mount();
    el.querySelector('summary')!.click();
    flushSync();
    expect(el.querySelector('details')!.open).toBe(true);
  });

  it('passes class, summaryClass and data attributes through', () => {
    const el = mount({
      class: 'surface p-4',
      summaryClass: 'text-title',
      'data-testid': 'pipeline',
    });
    const details = el.querySelector('details')!;
    expect(details.className).toContain('surface');
    expect(details.getAttribute('data-testid')).toBe('pipeline');
    expect(details.querySelector('summary')!.className).toContain('text-title');
  });
});
