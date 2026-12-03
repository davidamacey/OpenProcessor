import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import CopyId from './CopyId.svelte';

describe('CopyId', () => {
  it('keeps the id out of the text until the info button opens its panel', () => {
    const el = mountUi(CopyId, { what: 'Metadata reader version', value: 'capture@2' });
    expect(el.textContent).not.toContain('capture@2');
    const open = el.querySelector<HTMLButtonElement>('[data-testid="copy-id-open"]')!;
    expect(open.getAttribute('aria-label')).toBe(
      'Show Metadata reader version: capture@2',
    );
    expect(open.getAttribute('title')).toBe('Show the metadata reader version');
    open.click();
    flushSync();
    expect(el.querySelector('[data-testid="copy-id-value"]')!.textContent).toBe(
      'capture@2',
    );
  });

  it('keeps an acronym in the tooltip as written', () => {
    const el = mountUi(CopyId, { what: 'GPS track id', value: 't1' });
    expect(
      el.querySelector<HTMLButtonElement>('[data-testid="copy-id-open"]')!.title,
    ).toBe('Show the GPS track id');
  });

  it('copies the id to the clipboard', () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    const el = mountUi(CopyId, { what: 'Project address', value: 'street-cars' });
    el.querySelector<HTMLButtonElement>('[data-testid="copy-id-open"]')!.click();
    flushSync();
    el.querySelector<HTMLButtonElement>('[data-testid="copy-id-copy"]')!.click();
    expect(writeText).toHaveBeenCalledWith('street-cars');
  });
});
