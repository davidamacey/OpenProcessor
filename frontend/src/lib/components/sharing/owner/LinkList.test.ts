import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  revokeLink: vi.fn(),
  rotateLink: vi.fn(),
  removeLinkUploads: vi.fn(),
}));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
import { undoLibraryOperation } from '$lib/api_library';
import { removeLinkUploads, revokeLink, rotateLink } from '$lib/api_sharing';
import { toastStore } from '$stores/toast.svelte';
import LinkList from '$lib/components/sharing/owner/LinkList.svelte';
import { linkCreated, shareLink } from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  vi.mocked(revokeLink).mockReset();
  vi.mocked(rotateLink).mockReset();
  vi.mocked(removeLinkUploads).mockReset();
  vi.mocked(undoLibraryOperation).mockReset();
  toastStore.toasts = [];
  document.body.textContent = '';
});

function open(
  links = [shareLink({ title: 'Grandma link', uploaded_files: 3, allow_upload: true })],
) {
  const onchanged = vi.fn();
  mountUi(LinkList, { links, onchanged, label: 'Links' });
  return onchanged;
}
async function choose(item: string) {
  document.querySelector<HTMLButtonElement>('[data-testid=link-menu]')!.click();
  flushSync();
  [...document.querySelectorAll<HTMLElement>('[role=menuitem]')]
    .find((e) => e.textContent?.includes(item))!
    .click();
  flushSync();
}
const confirmButton = (name: string) =>
  [...document.querySelectorAll<HTMLButtonElement>('[role=dialog] button')].find(
    (b) => b.textContent?.trim() === name,
  )!;

describe('LinkList', () => {
  it('shows each link with its name, state, expiry and what guests added', () => {
    open();
    const text = document.body.textContent ?? '';
    expect(text).toContain('Grandma link');
    expect(text).toContain('Active');
    expect(text).toContain('Never opened');
    expect(text).toContain('3 photos');
  });

  it('asks once before it revokes, then revokes and reads the list again', async () => {
    vi.mocked(revokeLink).mockResolvedValue(undefined);
    const onchanged = open();
    await choose('Stop this link');
    expect(revokeLink).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('stops working at once');
    confirmButton('Stop the link').click();
    await vi.waitFor(() => expect(revokeLink).toHaveBeenCalledWith('l1'));
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalled());
  });

  it('shows the new address once after a rotation', async () => {
    vi.mocked(rotateLink).mockResolvedValue(
      linkCreated({ url: 'https://x.example/s/#new' }),
    );
    open();
    await choose('Make a new address');
    confirmButton('Make a new address').click();
    await vi.waitFor(() =>
      expect(
        (document.querySelector('[data-testid=link-created-url]') as HTMLInputElement)
          .value,
      ).toBe('https://x.example/s/#new'),
    );
  });

  it("removes a link's uploads only when guests added some", async () => {
    vi.mocked(removeLinkUploads).mockResolvedValue({} as never);
    open();
    await choose("Remove this link's uploads");
    expect(document.body.textContent).toContain('3 photos added through');
    confirmButton('Remove the photos').click();
    await vi.waitFor(() => expect(removeLinkUploads).toHaveBeenCalledWith('l1'));
  });

  it('offers to undo the removal with the served operation id', async () => {
    vi.mocked(removeLinkUploads).mockResolvedValue({
      dry_run: false,
      n_photos: 3,
      changes: {},
      op_id: 'op-9',
      job_id: null,
    });
    vi.mocked(undoLibraryOperation).mockResolvedValue({} as never);
    const onchanged = open();
    await choose("Remove this link's uploads");
    confirmButton('Remove the photos').click();
    await vi.waitFor(() => expect(toastStore.toasts).toHaveLength(1));
    const toast = toastStore.toasts[0]!;
    expect(toast.action?.label).toBe('Undo');
    toast.action!.run();
    await vi.waitFor(() => expect(undoLibraryOperation).toHaveBeenCalledWith('op-9'));
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledTimes(2));
  });

  it('offers no undo for a removal that runs as a job', async () => {
    vi.mocked(removeLinkUploads).mockResolvedValue({
      dry_run: false,
      n_photos: 300,
      changes: {},
      op_id: null,
      job_id: 'job-1',
    });
    open();
    await choose("Remove this link's uploads");
    confirmButton('Remove the photos').click();
    await vi.waitFor(() => expect(toastStore.toasts).toHaveLength(1));
    expect(toastStore.toasts[0]!.action).toBeUndefined();
  });

  it('turns a revoked link into one that cannot be stopped again', async () => {
    open([shareLink({ state: 'revoked' })]);
    document.querySelector<HTMLButtonElement>('[data-testid=link-menu]')!.click();
    flushSync();
    const stop = [
      ...document.querySelectorAll<HTMLButtonElement>('[role=menuitem]'),
    ].find((e) => e.textContent?.includes('Stop this link'))!;
    expect(stop.getAttribute('aria-disabled') === 'true' || stop.disabled).toBe(true);
  });
});
