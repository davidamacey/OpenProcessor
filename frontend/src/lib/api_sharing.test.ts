import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import * as api from '$lib/api_sharing';

const fetchMock = vi.fn();
const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  return { url: new URL(url, 'http://x'), init: init ?? {} };
};
const OWNER = '/curation/projects/holiday/library';

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('owner routes ({L})', () => {
  it('reads the choices and an album share from the library scope', async () => {
    await api.getShareChoices();
    await api.getAlbumShare('a/1');
    expect(call(0).url.pathname).toBe(`${OWNER}/shares/choices`);
    expect(call(1).url.pathname).toBe(`${OWNER}/albums/a%2F1/share`);
  });

  it('writes settings, grants and the end of a share with the verbs of the table', async () => {
    await api.putAlbumShare('a1', {
      details: 'coarse',
      allow_download: true,
      comments_enabled: false,
      include_plate_text: false,
    });
    await api.addGrant('a1', { user_id: 'u1', group_id: null, role: 'viewer' });
    await api.editGrant('a1', 'g1', { role: 'editor' });
    await api.removeGrant('a1', 'g1');
    await api.stopSharingAlbum('a1');
    const verbs = [0, 1, 2, 3, 4].map((n) => call(n).init.method);
    expect(verbs).toEqual(['PUT', 'POST', 'PATCH', 'DELETE', 'DELETE']);
    expect(call(1).url.pathname).toBe(`${OWNER}/albums/a1/share/grants`);
    expect(call(2).url.pathname).toBe(`${OWNER}/albums/a1/share/grants/g1`);
    expect(call(4).url.pathname).toBe(`${OWNER}/albums/a1/share`);
    expect(JSON.parse(call(0).init.body as string)).toMatchObject({ details: 'coarse' });
  });

  it('pages links by keyset and narrows them to one share', async () => {
    await api.listLinks({ shareId: 's1', cursor: 'c9', limit: 50 });
    await api.listLinks({});
    expect(call(0).url.pathname).toBe(`${OWNER}/shares/links`);
    expect(call(0).url.searchParams.get('share_id')).toBe('s1');
    expect(call(0).url.searchParams.get('cursor')).toBe('c9');
    expect(call(0).url.searchParams.get('limit')).toBe('50');
    expect(call(1).url.search).toBe('');
  });

  it('creates, edits, rotates and revokes a link, and removes what guests added', async () => {
    await api.createLink({
      target: 'album',
      album_id: 'a1',
      image_ids: null,
      title: null,
      password: null,
      slug: null,
      expires_in_days: 30,
      details: 'keep',
      allow_download: true,
      include_plate_text: false,
      allow_upload: false,
      upload_max_files: null,
      upload_max_bytes: null,
    });
    await api.editLink('l1', { allow_download: false });
    await api.rotateLink('l1');
    await api.revokeLink('l1');
    await api.getLinkUploads('l1');
    await api.removeLinkUploads('l1');
    expect(call(0).init.method).toBe('POST');
    expect(call(1).init.method).toBe('PATCH');
    expect(call(2).url.pathname).toBe(`${OWNER}/shares/links/l1/rotate`);
    expect(call(3).init.method).toBe('DELETE');
    expect(call(4).url.pathname).toBe(`${OWNER}/shares/links/l1/uploads`);
    expect(call(5).init.method).toBe('DELETE');
    expect(call(5).url.pathname).toBe(`${OWNER}/shares/links/l1/uploads`);
  });

  it('manages partners and the links of a person', async () => {
    await api.listPartners();
    await api.addPartner({
      user_id: 'u1',
      details: 'drop',
      allow_download: true,
      include_plate_text: false,
    });
    await api.editPartner('p1', { allow_download: false });
    await api.revokePartner('p1');
    await api.getPersonLinks('pe1');
    await api.findPersonLinks('pe1');
    await api.acceptPersonLink('pe1', 'l1');
    await api.refusePersonLink('pe1', 'l1');
    await api.removePersonLink('pe1', 'l1');
    await api.putShareOptout('pe1', { never_share: true });
    const paths = fetchMock.mock.calls.map((_, n) =>
      call(n).url.pathname.replace(OWNER, ''),
    );
    expect(paths).toEqual([
      '/partners',
      '/partners',
      '/partners/p1',
      '/partners/p1',
      '/people/pe1/links',
      '/people/pe1/links/find',
      '/people/pe1/links/l1/accept',
      '/people/pe1/links/l1/refuse',
      '/people/pe1/links/l1',
      '/people/pe1/share_optout',
    ]);
    expect(call(9).init.method).toBe('PUT');
  });
});

describe('the signed-in person ({U}) and a recipient ({R})', () => {
  it('reaches groups, people, notifications and remote access outside any project', async () => {
    await api.listGroups();
    await api.createGroup({ name: 'Family', user_ids: [] });
    await api.renameGroup('g1', { name: 'Close family' });
    await api.putGroupMembers('g1', { user_ids: ['u1'] });
    await api.deleteGroup('g1');
    await api.findPeople('Sa m');
    await api.getNotifications();
    await api.putNotifications({ changes: [{ kind: 'album_shared', email: false }] });
    await api.getUnsubscribe('t/1');
    await api.getRemoteAccess();
    const paths = fetchMock.mock.calls.map((_, n) => call(n).url.pathname);
    expect(paths).toEqual([
      '/curation/account/groups',
      '/curation/account/groups',
      '/curation/account/groups/g1',
      '/curation/account/groups/g1/members',
      '/curation/account/groups/g1',
      '/curation/account/people',
      '/curation/account/notifications',
      '/curation/account/notifications',
      '/curation/notifications/unsubscribe/t%2F1',
      '/curation/server/remote_access',
    ]);
    expect(call(5).url.searchParams.get('q')).toBe('Sa m');
  });

  it('reads and edits a shared album, its photos, order, removals, copies and exit', async () => {
    await api.getSharedWithMe();
    await api.getSharedPartners();
    await api.getSharedAlbum('s1');
    await api.getSharedPhotos('s1', 'c2');
    await api.getSharedPhoto('s1', 'i1');
    await api.editSharedAlbum('s1', {
      title: 'New',
      description: null,
      cover_image_id: null,
      expected_revision: 3,
    });
    await api.orderSharedAlbum('s1', {
      image_ids: ['i1'],
      after_image_id: null,
      expected_revision: 3,
    });
    await api.removeSharedPhotos('s1', { image_ids: ['i1'] });
    await api.copyToSharedAlbum('s1', { from_project: 'mine', image_ids: ['i2'] });
    await api.getSharedCopy('s1', 'j/1');
    await api.leaveSharedAlbum('s1');
    const seen = fetchMock.mock.calls.map(
      (_, n) => `${call(n).init.method ?? 'GET'} ${call(n).url.pathname}`,
    );
    expect(seen).toEqual([
      'GET /curation/shared',
      'GET /curation/shared/partners',
      'GET /curation/shared/albums/s1',
      'GET /curation/shared/albums/s1/photos',
      'GET /curation/shared/albums/s1/photos/i1',
      'PATCH /curation/shared/albums/s1',
      'PUT /curation/shared/albums/s1/order',
      'DELETE /curation/shared/albums/s1/photos',
      'POST /curation/shared/albums/s1/copy',
      'GET /curation/shared/albums/s1/copy/j%2F1',
      'DELETE /curation/shared/albums/s1/membership',
    ]);
    expect(call(3).url.searchParams.get('cursor')).toBe('c2');
  });

  it('reads activity and a partner library', async () => {
    await api.getShareActivity('s1', 'x1');
    await api.postShareActivity('s1', { body: 'Lovely', image_id: null });
    await api.deleteShareActivity('s1', 'act1');
    await api.getPartnerLibrary('p1');
    await api.getPartnerPhotos('p1', null);
    await api.getPartnerPhoto('p1', 'i1');
    expect(call(0).url.searchParams.get('cursor')).toBe('x1');
    expect(call(1).init.method).toBe('POST');
    expect(call(2).url.pathname).toBe('/curation/shared/albums/s1/activity/act1');
    expect(call(3).url.pathname).toBe('/curation/shared/partners/p1');
    expect(call(4).url.pathname).toBe('/curation/shared/partners/p1/photos');
    expect(call(5).url.pathname).toBe('/curation/shared/partners/p1/photos/i1');
  });
});

describe('a link visitor ({V})', () => {
  it('sends the key only in the body of the open call, never in an address', async () => {
    await api.openLink({ key: 'the-secret-key', slug: null });
    const { url, init } = call(0);
    expect(url.pathname).toBe('/curation/s/open');
    expect(url.search).toBe('');
    expect(url.href).not.toContain('the-secret-key');
    expect(JSON.parse(init.body as string)).toEqual({
      key: 'the-secret-key',
      slug: null,
    });
  });

  it('walks the gate, the gallery and the zip under the link id', async () => {
    await api.sendLinkPassword('l1', { password: 'pw' });
    await api.putGuestName('l1', { name: 'Grandma' });
    await api.getLinkView('l1');
    await api.getLinkPhotos('l1', 'c1');
    await api.getLinkPhoto('l1', 'i1');
    await api.startLinkZip('l1');
    await api.getLinkZip('l1', 'z1');
    const seen = fetchMock.mock.calls.map(
      (_, n) => `${call(n).init.method ?? 'GET'} ${call(n).url.pathname}`,
    );
    expect(seen).toEqual([
      'POST /curation/s/l1/password',
      'PUT /curation/s/l1/me',
      'GET /curation/s/l1',
      'GET /curation/s/l1/photos',
      'GET /curation/s/l1/photos/i1',
      'POST /curation/s/l1/zip',
      'GET /curation/s/l1/zip/z1',
    ]);
    expect(call(3).url.searchParams.get('cursor')).toBe('c1');
  });
});
