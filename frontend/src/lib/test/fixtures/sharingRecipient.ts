import type {
  PartnerLibrary,
  ShareActivityItem,
  SharedAlbum,
  SharedPhoto,
} from '$contracts/ts/libraryWire';

const SHARE = '7c1e9a40-3b52-4d68-9e07-5a2f8b1c4d30';
const base = `/pictures/${SHARE}`;

/** An album shared as a contributor: may add and comment, not edit, remove others' or leave-less. */
export function sharedAlbum(over: Partial<SharedAlbum> = {}): SharedAlbum {
  return {
    share_id: SHARE,
    title: 'Portugal 2019',
    description: null,
    owner_name: 'Sam',
    role: 'contributor',
    role_label: 'Contributor',
    cover_url: `${base}/p1/thumbnail`,
    photo_count: 2,
    sort: 'position',
    revision: 3,
    details: 'coarse',
    allow_download: true,
    comments_enabled: true,
    can_add: true,
    can_remove_any: false,
    can_edit: false,
    can_comment: true,
    can_leave: true,
    comments_off_sentence: null,
    comment_max_length: 2000,
    ...over,
  };
}

export function sharedPhoto(id: string, over: Partial<SharedPhoto> = {}): SharedPhoto {
  return {
    image_id: id,
    width: 4032,
    height: 3024,
    alt: `Photo ${id}`,
    thumbnail_url: `${base}/${id}/thumbnail`,
    preview_url: `${base}/${id}/preview`,
    full_url: `${base}/${id}/full`,
    download_url: `${base}/${id}/download`,
    media_kind: 'photo',
    duration_s: null,
    playback_url: null,
    picture_pending: false,
    taken: '2019-06-02T10:15:00',
    added_by: { kind: 'user', name: 'Sam' },
    can_remove: false,
    ...over,
  };
}

export function activityItem(over: Partial<ShareActivityItem> = {}): ShareActivityItem {
  return {
    activity_id: 'a1',
    kind: 'comment',
    author: { kind: 'user', name: 'Sam' },
    body: 'What a day!',
    image_id: null,
    thumbnail_url: null,
    n_photos: null,
    sentence: 'Sam commented.',
    created_at: '2026-12-01T09:30:00Z',
    can_delete: false,
    ...over,
  };
}

export function partnerLibrary(over: Partial<PartnerLibrary> = {}): PartnerLibrary {
  return {
    partner_id: 'e6a3b8d1',
    title: 'Sam',
    owner_name: 'Sam',
    details: 'coarse',
    allow_download: true,
    n_photos: 3,
    months: [
      { year: 2019, month: 6, count: 2 },
      { year: 2019, month: 5, count: 1 },
    ],
    undated: 0,
    ...over,
  };
}
