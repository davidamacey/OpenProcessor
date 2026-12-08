import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import LibraryHomeLink from './LibraryHomeLink.svelte';

describe('LibraryHomeLink', () => {
  it('says Back to the library and links to the library home', () => {
    const link = mountUi(LibraryHomeLink).querySelector('a')!;
    expect(link.textContent!.trim()).toBe('Back to the library');
    expect(link.getAttribute('href')).toMatch(/\/library$/);
  });

  it('is the primary button unless asked otherwise', () => {
    expect(mountUi(LibraryHomeLink).querySelector('a')!.className).toContain(
      'btn-primary',
    );
    expect(
      mountUi(LibraryHomeLink, { primary: false }).querySelector('a')!.className,
    ).not.toContain('btn-primary');
  });

  it('takes its words from the page when the next step is more than going back', () => {
    const link = mountUi(LibraryHomeLink, {
      label: 'Choose photos to add',
    }).querySelector('a')!;
    expect(link.textContent!.trim()).toBe('Choose photos to add');
  });
});
