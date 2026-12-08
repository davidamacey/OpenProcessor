import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  getSharedWithMe: vi.fn(),
  getSharedPartners: vi.fn(),
}));
import { getSharedPartners, getSharedWithMe } from '$lib/api_sharing';
import { partnerLibrary, sharedAlbum } from '$lib/test/fixtures/sharingRecipient';
import { mountUi } from '$lib/test/mountUi';
import SharedWithMe from './SharedWithMe.svelte';

afterEach(() => {
  vi.mocked(getSharedWithMe).mockReset();
  vi.mocked(getSharedPartners).mockReset();
});

const q = (id: string) => document.querySelectorAll<HTMLElement>(`[data-testid=${id}]`);

describe('SharedWithMe', () => {
  it('groups albums by owner, with the served count and role, and lists partner libraries', async () => {
    vi.mocked(getSharedWithMe).mockResolvedValue({
      albums: [
        sharedAlbum({
          share_id: 's1',
          title: 'Portugal',
          owner_name: 'Sam',
          role: 'contributor',
        }),
        sharedAlbum({ share_id: 's2', title: 'Ski', owner_name: 'Alex', role: 'viewer' }),
        sharedAlbum({
          share_id: 's3',
          title: 'Beach',
          owner_name: 'Sam',
          role: 'editor',
        }),
      ],
      sentence: null,
    });
    vi.mocked(getSharedPartners).mockResolvedValue({
      partners: [partnerLibrary({ partner_id: 'p1' })],
      sentence: null,
    });
    mountUi(SharedWithMe);
    await vi.waitFor(() => expect(q('shared-owner').length).toBe(2));
    expect([...q('shared-owner')].map((g) => g.querySelector('h3')!.textContent)).toEqual(
      ['Sam', 'Alex'],
    );
    expect(q('shared-album')[0]!.textContent).toContain('Contributor');
    expect(q('shared-album')[0]!.textContent).toContain('2 photos');
    expect(q('shared-album')[0]!.getAttribute('href')).toBe('/shared/albums/s1');
    await vi.waitFor(() => expect(q('shared-partner').length).toBe(1));
    expect(q('shared-partner')[0]!.getAttribute('href')).toBe('/shared/partners/p1');
    // The library is titled with its owner's name: the second line says only what is new.
    expect(q('shared-partner')[0]!.textContent).not.toContain('Sam, ');
    expect(q('shared-partner')[0]!.textContent).toContain('3 photos');
  });

  it('names a library by its title and its owner when they differ', async () => {
    vi.mocked(getSharedWithMe).mockResolvedValue({ albums: [], sentence: null });
    vi.mocked(getSharedPartners).mockResolvedValue({
      partners: [partnerLibrary({ title: 'Family', owner_name: 'Sam' })],
      sentence: null,
    });
    mountUi(SharedWithMe);
    await vi.waitFor(() => expect(q('shared-partner').length).toBe(1));
    expect(q('shared-partner')[0]!.textContent).toContain('Sam, 3 photos');
  });

  it('says nothing is shared, with the served sentence, and keeps the other list when one fails', async () => {
    vi.mocked(getSharedWithMe).mockResolvedValue({
      albums: [],
      sentence: 'Nobody has shared an album with you yet.',
    });
    vi.mocked(getSharedPartners).mockRejectedValue(new Error('down'));
    mountUi(SharedWithMe);
    await vi.waitFor(() =>
      expect(document.body.textContent).toContain(
        'Nobody has shared an album with you yet.',
      ),
    );
    await vi.waitFor(() => expect(q('error-state').length).toBe(1));
    expect(document.body.textContent).toContain('The shared libraries did not load');
  });

  it('says the page purpose once, and names a partner library owner only when the title does not', async () => {
    vi.mocked(getSharedWithMe).mockResolvedValue({
      albums: [sharedAlbum({ owner_name: 'Sam' })],
      sentence: null,
    });
    vi.mocked(getSharedPartners).mockResolvedValue({
      partners: [
        partnerLibrary({
          partner_id: 'p1',
          title: 'Sam',
          owner_name: 'Sam',
          n_photos: 3,
        }),
        partnerLibrary({
          partner_id: 'p2',
          title: 'Holidays',
          owner_name: 'Alex',
          n_photos: 1,
        }),
      ],
      sentence: null,
    });
    mountUi(SharedWithMe);
    await vi.waitFor(() => expect(q('shared-partner').length).toBe(2));
    expect(document.body.textContent).not.toContain(
      'Albums other people share with you.',
    );
    const lines = [...q('shared-partner')].map((a) =>
      a.querySelector('p:last-child')!.textContent!.trim(),
    );
    expect(lines).toEqual(['3 photos', 'Alex, 1 photo']);
  });
});
