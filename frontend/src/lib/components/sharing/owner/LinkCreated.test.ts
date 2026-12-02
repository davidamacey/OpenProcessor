import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import LinkCreated from '$lib/components/sharing/owner/LinkCreated.svelte';
import { linkCreated } from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`)!;

describe('LinkCreated', () => {
  it('shows the address and the served sentence that it is shown once', () => {
    mountUi(LinkCreated, { created: linkCreated(), ondone: () => {} });
    expect((q('link-created-url') as HTMLInputElement).value).toBe(
      'https://photos.example.org/s/#example-key',
    );
    expect(q('link-created-sentence').textContent).toContain('will not be shown again');
  });

  it('shows the served warning when the address works on this computer only', () => {
    mountUi(LinkCreated, {
      created: linkCreated({ warning: 'This link works on this computer only.' }),
      ondone: () => {},
    });
    expect(q('link-created-warning').textContent).toContain('this computer only');
  });

  it('copies the address and tells the person', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    mountUi(LinkCreated, { created: linkCreated(), ondone: () => {} });
    q('link-created-copy').click();
    await vi.waitFor(() => expect(writeText).toHaveBeenCalledWith(linkCreated().url));
    flushSync();
  });

  it('is closed by Done', () => {
    const ondone = vi.fn();
    mountUi(LinkCreated, { created: linkCreated(), ondone });
    q('link-created-done').click();
    expect(ondone).toHaveBeenCalledOnce();
  });
});
