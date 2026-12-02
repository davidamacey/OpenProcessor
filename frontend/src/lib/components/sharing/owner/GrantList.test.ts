import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  addGrant: vi.fn(),
  editGrant: vi.fn(),
  removeGrant: vi.fn(),
  findPeople: vi.fn(),
  listGroups: vi.fn(),
}));
import {
  addGrant,
  editGrant,
  findPeople,
  listGroups,
  removeGrant,
} from '$lib/api_sharing';
import GrantList from '$lib/components/sharing/owner/GrantList.svelte';
import {
  albumShare,
  grant,
  shareChoices,
  userGroup,
  userPick,
} from '$lib/test/fixtures/sharing';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  for (const f of [addGrant, editGrant, removeGrant, findPeople, listGroups])
    vi.mocked(f).mockReset();
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`)!;
function open(grants = [grant()]) {
  vi.mocked(listGroups).mockResolvedValue({ groups: [userGroup()] });
  vi.mocked(findPeople).mockResolvedValue({
    picks: [userPick({ user_id: 'u9', display_name: 'Sam' })],
  });
  const onchange = vi.fn();
  mountUi(GrantList, {
    albumId: 'a1',
    share: albumShare({ grants }),
    roles: shareChoices().roles,
    onchange,
  });
  return onchange;
}

describe('GrantList', () => {
  it('says so when the album is shared with nobody', () => {
    open([]);
    expect(q('grants-empty').textContent).toContain('Not shared with anyone yet');
  });

  it('adds a found person with the chosen role and hands on the served share', async () => {
    const next = albumShare({ grants: [grant({ grant_id: 'g2' })] });
    vi.mocked(addGrant).mockResolvedValue(next);
    const onchange = open([]);
    const role = q('new-grant-role') as HTMLSelectElement;
    role.value = 'contributor';
    role.dispatchEvent(new Event('change', { bubbles: true }));
    const search = q('grantee-search') as HTMLInputElement;
    search.value = 'sa';
    search.dispatchEvent(new Event('input', { bubbles: true }));
    await vi.waitFor(() => expect(q('grantee-person')).not.toBeNull());
    q('grantee-person').click();
    await vi.waitFor(() => expect(onchange).toHaveBeenCalledWith(next));
    expect(addGrant).toHaveBeenCalledWith('a1', {
      user_id: 'u9',
      group_id: null,
      role: 'contributor',
    });
  });

  it('adds one of the groups', async () => {
    vi.mocked(addGrant).mockResolvedValue(albumShare());
    open([]);
    const role = q('new-grant-role') as HTMLSelectElement;
    role.value = 'editor';
    role.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(q('grantee-group')).not.toBeNull());
    q('grantee-group').click();
    await vi.waitFor(() =>
      expect(addGrant).toHaveBeenCalledWith('a1', {
        user_id: null,
        group_id: 'grp1',
        role: 'editor',
      }),
    );
  });

  it('changes a role and removes a grant', async () => {
    vi.mocked(editGrant).mockResolvedValue(albumShare());
    vi.mocked(removeGrant).mockResolvedValue(albumShare());
    const onchange = open();
    const role = q('grant-role') as HTMLSelectElement;
    role.value = 'editor';
    role.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() =>
      expect(editGrant).toHaveBeenCalledWith('a1', 'g1', { role: 'editor' }),
    );
    await vi.waitFor(() => expect(onchange).toHaveBeenCalledOnce());
    await vi.waitFor(() =>
      expect((q('grant-remove') as HTMLButtonElement).disabled).toBe(false),
    );
    q('grant-remove').click();
    await vi.waitFor(() => expect(removeGrant).toHaveBeenCalledWith('a1', 'g1'));
  });
});
