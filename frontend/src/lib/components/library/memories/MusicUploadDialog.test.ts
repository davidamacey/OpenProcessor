import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import MusicUploadDialog from './MusicUploadDialog.svelte';

vi.mock('$lib/api_libraryMemories', () => ({ uploadMusic: vi.fn() }));

describe('MusicUploadDialog file field', () => {
  it('uses the kit file picker and keeps its accept, required and test id', () => {
    mountUi(MusicUploadDialog, { onclose: vi.fn(), onadded: vi.fn() });
    const input = document.querySelector<HTMLInputElement>('[data-testid="track-file"]')!;
    expect(input.getAttribute('accept')).toBe('audio/*');
    expect(input.required).toBe(true);
    expect(input.classList).toContain('sr-only');
    expect(document.querySelector(`label[for="${input.id}"]`)).not.toBeNull();
    expect(document.body.textContent).toContain('Audio file');
  });

  it('picking a file fills an empty title from its name and shows the name', () => {
    mountUi(MusicUploadDialog, { onclose: vi.fn(), onadded: vi.fn() });
    const input = document.querySelector<HTMLInputElement>('[data-testid="track-file"]')!;
    Object.defineProperty(input, 'files', {
      value: [new File(['x'], 'Nocturne.mp3')],
      configurable: true,
    });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(
      document.querySelector<HTMLInputElement>('[data-testid="track-title-input"]')!
        .value,
    ).toBe('Nocturne');
    expect(document.body.textContent).toContain('Nocturne.mp3');
  });
});
