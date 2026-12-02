import { flushSync } from 'svelte';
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
import EmailSection from '$lib/components/sharing/owner/EmailSection.svelte';
import GroupsSection from '$lib/components/sharing/owner/GroupsSection.svelte';
import RemoteAccessPage from '$lib/components/sharing/owner/RemoteAccessPage.svelte';
import { userGroup, userPick } from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';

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

describe('GroupsSection', () => {
  it('shows the groups with their members and makes a new one', async () => {
    vi.mocked(api.listGroups).mockResolvedValue({ groups: [userGroup()] });
    vi.mocked(api.createGroup).mockResolvedValue(userGroup());
    mountUi(GroupsSection);
    await vi.waitFor(() => expect(q('group-card')).not.toBeNull());
    expect(q('group-card')!.textContent).toContain('Family');
    expect(q('group-card')!.textContent).toContain('Sam');
    q('group-new')!.click();
    await vi.waitFor(() => expect(q('group-name')).not.toBeNull());
    const name = q('group-name') as HTMLInputElement;
    name.value = 'Friends';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    q('group-create')!.click();
    await vi.waitFor(() =>
      expect(api.createGroup).toHaveBeenCalledWith({ name: 'Friends', user_ids: [] }),
    );
  });

  it('sends the whole member list without the removed person', async () => {
    vi.mocked(api.listGroups).mockResolvedValue({
      groups: [
        userGroup({
          n_members: 2,
          members: [userPick(), userPick({ user_id: 'u2', display_name: 'Alex' })],
        }),
      ],
    });
    vi.mocked(api.putGroupMembers).mockResolvedValue(userGroup());
    mountUi(GroupsSection);
    await vi.waitFor(() => expect(q('group-card')).not.toBeNull());
    document
      .querySelector<HTMLButtonElement>('[aria-label="Remove Sam from Family"]')!
      .click();
    await vi.waitFor(() =>
      expect(api.putGroupMembers).toHaveBeenCalledWith('grp1', { user_ids: ['u2'] }),
    );
  });

  it('asks before it deletes a group', async () => {
    vi.mocked(api.listGroups).mockResolvedValue({ groups: [userGroup()] });
    vi.mocked(api.deleteGroup).mockResolvedValue(undefined);
    mountUi(GroupsSection);
    await vi.waitFor(() => expect(q('group-delete')).not.toBeNull());
    q('group-delete')!.click();
    await vi.waitFor(() => expect(document.body.textContent).toContain('is deleted'));
    expect(api.deleteGroup).not.toHaveBeenCalled();
    button('Delete group').click();
    await vi.waitFor(() => expect(api.deleteGroup).toHaveBeenCalledWith('grp1'));
  });
});

describe('EmailSection', () => {
  const prefs = {
    prefs: [
      {
        kind: 'album_shared',
        label: 'When an album is shared with me',
        help: 'One email.',
        email: true,
      },
    ],
    mail_configured: false,
    sentence: 'No email is sent until the server has a mail account.',
  };

  it('shows the served kinds and the served sentence when there is no mail account', async () => {
    vi.mocked(api.getNotifications).mockResolvedValue(prefs);
    mountUi(EmailSection);
    await vi.waitFor(() => expect(q('email-pref')).not.toBeNull());
    expect(q('email-sentence')!.textContent).toContain('No email is sent');
    expect(document.body.textContent).toContain('When an album is shared with me');
  });

  it('switches one kind at once', async () => {
    vi.mocked(api.getNotifications).mockResolvedValue(prefs);
    vi.mocked(api.putNotifications).mockResolvedValue({
      ...prefs,
      prefs: [{ ...prefs.prefs[0]!, email: false }],
    });
    mountUi(EmailSection);
    await vi.waitFor(() => expect(q('email-pref')).not.toBeNull());
    q('email-pref')!.click();
    await vi.waitFor(() =>
      expect(api.putNotifications).toHaveBeenCalledWith({
        changes: [{ kind: 'album_shared', email: false }],
      }),
    );
  });
});

describe('RemoteAccessPage', () => {
  it('renders every served check with its sentence and its guide', async () => {
    vi.mocked(api.getRemoteAccess).mockResolvedValue({
      links_ready: false,
      sentence: 'Links work only at home for now.',
      checks: [
        {
          check: 'https',
          state: 'problem',
          label: 'Secure connection',
          sentence: 'The public address is not https.',
          guide_url: '/docs/remote',
        },
        {
          check: 'public_url',
          state: 'ok',
          label: 'Public address',
          sentence: 'It is set.',
          guide_url: null,
        },
      ],
    });
    mountUi(RemoteAccessPage);
    await vi.waitFor(() => expect(all('remote-check')).toHaveLength(2));
    expect(q('remote-summary')!.textContent).toContain('only at home');
    expect(all('remote-check')[0]!.textContent).toContain(
      'The public address is not https.',
    );
    expect(all('remote-guide')).toHaveLength(1);
    expect(q('remote-guide')!.getAttribute('href')).toBe('/docs/remote');
  });
});
