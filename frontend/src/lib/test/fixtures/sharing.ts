import type {
  AlbumShare,
  Grant,
  PartnerShare,
  ShareChoices,
  ShareLink,
  ShareLinkCreated,
  UserGroup,
  UserPick,
} from '$contracts/ts/libraryWire';

/** The served choices of a library: three roles, the four details choices (any of them refused
 *  with its reason), expiries with one default, and the limits. */
export function shareChoices(over: Partial<ShareChoices> = {}): ShareChoices {
  return {
    roles: [
      { value: 'viewer', label: 'Viewer', help: 'Can look at the album.' },
      { value: 'contributor', label: 'Contributor', help: 'Can add photos.' },
      { value: 'editor', label: 'Editor', help: 'Can change the album.' },
    ],
    details: [
      ['keep', 'Everything'],
      ['coarse', 'Blur the place'],
      ['drop', 'No place'],
      ['strip', 'Only the picture'],
    ].map(([value, label]) => ({
      value: value!,
      label: label!,
      help: `${label} help`,
      allowed: true,
      reason: null,
      default: value === 'coarse',
    })),
    expiries: [
      { days: 7, label: '7 days', default: false },
      { days: 30, label: '30 days', default: true },
    ],
    limits: {
      grants_max: 500,
      group_members_max: 200,
      link_photos_max: 2000,
      slug_min: 8,
      slug_max: 64,
      comment_max: 2000,
      guest_name_max: 40,
      group_name_max: 80,
      upload_files_default: 200,
      upload_files_max: 2000,
      upload_bytes_default: 2 * 1024 ** 3,
      upload_bytes_max: 20 * 1024 ** 3,
    },
    public_url: 'https://photos.example.org',
    public_url_state: 'https',
    public_url_sentence: null,
    ...over,
  };
}

export function grant(over: Partial<Grant> = {}): Grant {
  return {
    grant_id: 'g1',
    user_id: 'u1',
    group_id: null,
    name: 'Sam',
    role: 'viewer',
    n_members: null,
    created_at: '2026-12-01T09:30:00Z',
    ...over,
  };
}

export function albumShare(over: Partial<AlbumShare> = {}): AlbumShare {
  return {
    album_id: 'a1',
    shared: true,
    share_id: 's1',
    settings: {
      details: 'coarse',
      allow_download: true,
      comments_enabled: true,
      include_plate_text: false,
    },
    grants: [],
    not_shared: {
      reasons: [],
      total: 12,
      unknown: false,
      sentence: '12 photos are not shared: hidden or kept out by your rules.',
    },
    ...over,
  };
}

export function shareLink(over: Partial<ShareLink> = {}): ShareLink {
  return {
    link_id: 'l1',
    target: 'album',
    album_id: 'a1',
    album_title: 'Portugal 2019',
    title: null,
    state: 'active',
    has_password: false,
    slug: null,
    expires_at: '2026-12-31T09:30:00Z',
    details: 'coarse',
    allow_download: true,
    include_plate_text: false,
    allow_upload: false,
    upload_max_files: null,
    upload_max_bytes: null,
    uploaded_files: 0,
    uploaded_bytes: 0,
    n_photos: 120,
    created_at: '2026-12-01T09:30:00Z',
    last_opened_at: null,
    ...over,
  };
}

export function linkCreated(over: Partial<ShareLinkCreated> = {}): ShareLinkCreated {
  return {
    link: shareLink(),
    url: 'https://photos.example.org/s/#example-key',
    warning: null,
    sentence: 'Copy this address now. It will not be shown again.',
    ...over,
  };
}

export function partner(over: Partial<PartnerShare> = {}): PartnerShare {
  return {
    partner_id: 'p1',
    user_id: 'u2',
    display_name: 'Alex',
    details: 'coarse',
    allow_download: true,
    include_plate_text: false,
    created_at: '2026-12-01T09:30:00Z',
    ...over,
  };
}

export function userPick(over: Partial<UserPick> = {}): UserPick {
  return {
    user_id: 'u1',
    display_name: 'Sam',
    address_hint: 's***@example.org',
    ...over,
  };
}

export function userGroup(over: Partial<UserGroup> = {}): UserGroup {
  return {
    group_id: 'grp1',
    name: 'Family',
    n_members: 1,
    members: [userPick()],
    created_at: '2026-12-01T09:30:00Z',
    ...over,
  };
}
