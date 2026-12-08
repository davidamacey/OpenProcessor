import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  listLinks: vi.fn(),
  listPartners: vi.fn(),
  getShareChoices: vi.fn(),
  addPartner: vi.fn(),
  editPartner: vi.fn(),
  revokePartner: vi.fn(),
  findPeople: vi.fn(),
  listGroups: vi.fn(),
  createGroup: vi.fn(),
  renameGroup: vi.fn(),
  deleteGroup: vi.fn(),
  putGroupMembers: vi.fn(),
  getNotifications: vi.fn(),
  putNotifications: vi.fn(),
  getRemoteAccess: vi.fn(),
  revokeLink: vi.fn(),
  rotateLink: vi.fn(),
  removeLinkUploads: vi.fn(),
}));
import * as api from '$lib/api_sharing';
import LinksPage from '$lib/components/sharing/owner/LinksPage.svelte';
import PartnersPage from '$lib/components/sharing/owner/PartnersPage.svelte';
import { partner, shareChoices, shareLink, userPick } from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';

afterEach(() => {
  for (const f of Object.values(api)) (f as ReturnType<typeof vi.fn>).mockReset();
  document.body.textContent = '';
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`);
const all = (id: string) => [
  ...document.querySelectorAll<HTMLElement>(`[data-testid=${id}]`),
];
const button = (name: string) =>
  [...document.querySelectorAll<HTMLButtonElement>('button')].find(
    (b) => b.textContent?.trim() === name,
  )!;

const sentinels = stubSentinels();

describe('LinksPage', () => {
  it('pages the links by the served keyset', async () => {
    vi.mocked(api.listLinks)
      .mockResolvedValueOnce({ links: [shareLink({ link_id: 'l1' })], next_cursor: 'k1' })
      .mockResolvedValueOnce({
        links: [shareLink({ link_id: 'l2', title: 'Second' })],
        next_cursor: null,
      });
    mountUi(LinksPage);
    await vi.waitFor(() => expect(all('link-row')).toHaveLength(1));
    sentinels.enter();
    await vi.waitFor(() => expect(all('link-row')).toHaveLength(2));
    expect(api.listLinks).toHaveBeenLastCalledWith({ cursor: 'k1' }, expect.anything());
    expect(q('links-more')).toBeNull();
  });

  it('says why there are no links and where to make one', async () => {
    vi.mocked(api.listLinks).mockResolvedValue({ links: [], next_cursor: null });
    mountUi(LinksPage);
    await vi.waitFor(() => expect(q('empty-state')).not.toBeNull());
    expect(q('empty-state')!.textContent).toContain('No links yet');
    expect(q('links-to-albums')).not.toBeNull();
  });
});

describe('PartnersPage', () => {
  it('lists partners with the served details choices and revokes after asking', async () => {
    vi.mocked(api.listPartners).mockResolvedValue({ partners: [partner()] });
    vi.mocked(api.getShareChoices).mockResolvedValue(shareChoices());
    vi.mocked(api.revokePartner).mockResolvedValue(undefined);
    mountUi(PartnersPage);
    await vi.waitFor(() => expect(q('partner-row')).not.toBeNull());
    expect(all('partner-details')[0]!.querySelectorAll('option')).toHaveLength(4);
    q('partner-revoke')!.click();
    await vi.waitFor(() =>
      expect(document.body.textContent).toContain('no longer see any photo'),
    );
    expect(api.revokePartner).not.toHaveBeenCalled();
    button('Stop sharing').click();
    await vi.waitFor(() => expect(api.revokePartner).toHaveBeenCalledWith('p1'));
  });

  it('says in words what the details choice is for, beside the choice', async () => {
    vi.mocked(api.listPartners).mockResolvedValue({ partners: [partner()] });
    vi.mocked(api.getShareChoices).mockResolvedValue(shareChoices());
    mountUi(PartnersPage);
    await vi.waitFor(() => expect(q('partner-details')).not.toBeNull());
    const select = q('partner-details') as HTMLSelectElement;
    const label = select.closest('label');
    expect(label?.textContent).toContain('What Alex sees about each photo');
    expect(label?.querySelector('[data-testid=partner-details-label]')).not.toBeNull();
    expect(select.hasAttribute('aria-label')).toBe(false);
  });

  it('changes what a partner sees at once', async () => {
    vi.mocked(api.listPartners).mockResolvedValue({ partners: [partner()] });
    vi.mocked(api.getShareChoices).mockResolvedValue(shareChoices());
    vi.mocked(api.editPartner).mockResolvedValue(partner({ details: 'drop' }));
    mountUi(PartnersPage);
    await vi.waitFor(() => expect(q('partner-details')).not.toBeNull());
    const select = q('partner-details') as HTMLSelectElement;
    select.value = 'drop';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() =>
      expect(api.editPartner).toHaveBeenCalledWith('p1', { details: 'drop' }),
    );
  });

  it('adds a partner only after a person is picked', async () => {
    vi.mocked(api.listPartners).mockResolvedValue({ partners: [] });
    vi.mocked(api.getShareChoices).mockResolvedValue(shareChoices());
    vi.mocked(api.findPeople).mockResolvedValue({ picks: [userPick({ user_id: 'u5' })] });
    vi.mocked(api.addPartner).mockResolvedValue(partner());
    mountUi(PartnersPage);
    await vi.waitFor(() => expect(q('partner-add')).not.toBeNull());
    q('partner-add')!.click();
    await vi.waitFor(() => expect(q('partner-form')).not.toBeNull());
    expect(q('partner-save')!.getAttribute('aria-disabled')).toBe('true');
    const search = q('grantee-search') as HTMLInputElement;
    search.value = 'sa';
    search.dispatchEvent(new Event('input', { bubbles: true }));
    await vi.waitFor(() => expect(q('grantee-person')).not.toBeNull());
    q('grantee-person')!.click();
    await vi.waitFor(() => expect(q('partner-picked')).not.toBeNull());
    q('partner-save')!.click();
    await vi.waitFor(() =>
      expect(api.addPartner).toHaveBeenCalledWith({
        user_id: 'u5',
        details: 'coarse',
        allow_download: true,
        include_plate_text: false,
      }),
    );
  });
});
