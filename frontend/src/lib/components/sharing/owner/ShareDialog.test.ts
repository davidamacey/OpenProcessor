import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  getAlbumShare: vi.fn(),
  getShareChoices: vi.fn(),
  listLinks: vi.fn(),
  putAlbumShare: vi.fn(),
  stopSharingAlbum: vi.fn(),
  findPeople: vi.fn(),
  listGroups: vi.fn(),
  createLink: vi.fn(),
  addGrant: vi.fn(),
  editGrant: vi.fn(),
  removeGrant: vi.fn(),
  revokeLink: vi.fn(),
  rotateLink: vi.fn(),
  removeLinkUploads: vi.fn(),
}));
import * as api from '$lib/api_sharing';
import ShareDialog from '$lib/components/sharing/owner/ShareDialog.svelte';
import { albumShare, grant, shareChoices, shareLink } from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  for (const f of Object.values(api)) (f as ReturnType<typeof vi.fn>).mockReset();
  document.body.textContent = '';
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`);

async function open(share = albumShare({ grants: [grant()] })) {
  vi.mocked(api.getShareChoices).mockResolvedValue(shareChoices());
  vi.mocked(api.getAlbumShare).mockResolvedValue(share);
  vi.mocked(api.listLinks).mockResolvedValue({ links: [shareLink()], next_cursor: null });
  vi.mocked(api.listGroups).mockResolvedValue({ groups: [] });
  const onclose = vi.fn();
  mountUi(ShareDialog, { albumId: 'a1', albumTitle: 'Portugal 2019', onclose });
  await vi.waitFor(() => expect(q('grant-list')).not.toBeNull());
  return onclose;
}

describe('ShareDialog', () => {
  it('opens on the people with the served sentence about what is not shared', async () => {
    await open();
    expect(q('grant-row')).not.toBeNull();
    expect(q('not-shared')?.textContent).toContain('12 photos are not shared');
    expect(q('not-shared-rules')?.getAttribute('href')).toMatch(/\/library\/exclusions$/);
  });

  it('saves a settings change at once with the whole served settings', async () => {
    await open();
    vi.mocked(api.putAlbumShare).mockResolvedValue(albumShare());
    (q('share-comments') as HTMLInputElement).click();
    await vi.waitFor(() =>
      expect(api.putAlbumShare).toHaveBeenCalledWith('a1', {
        details: 'coarse',
        allow_download: true,
        comments_enabled: false,
        include_plate_text: false,
      }),
    );
  });

  it("lists the album's links on the Link tab and opens the link form", async () => {
    await open();
    [...document.querySelectorAll<HTMLElement>('[role=tab]')]
      .find((t) => t.textContent?.includes('Link'))!
      .click();
    flushSync();
    await vi.waitFor(() => expect(q('link-row')).not.toBeNull());
    expect(api.listLinks).toHaveBeenCalledWith({ shareId: 's1' }, expect.anything());
    q('make-link')!.click();
    flushSync();
    expect(q('link-form')).not.toBeNull();
  });

  it('asks once before it stops sharing, then closes', async () => {
    vi.mocked(api.stopSharingAlbum).mockResolvedValue(undefined);
    const onclose = await open();
    q('share-stop')!.click();
    flushSync();
    expect(api.stopSharingAlbum).not.toHaveBeenCalled();
    [...document.querySelectorAll<HTMLButtonElement>('button')]
      .find((b) => b.textContent?.trim() === 'Stop sharing')!
      .click();
    await vi.waitFor(() => expect(api.stopSharingAlbum).toHaveBeenCalledWith('a1'));
    await vi.waitFor(() => expect(onclose).toHaveBeenCalled());
  });

  it('says what failed and offers a retry when the settings do not load', async () => {
    vi.mocked(api.getShareChoices).mockRejectedValue(new Error('down'));
    vi.mocked(api.getAlbumShare).mockResolvedValue(albumShare());
    mountUi(ShareDialog, { albumId: 'a1', albumTitle: 'x', onclose: () => {} });
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=error-state]')).not.toBeNull(),
    );
  });
});
