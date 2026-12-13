import type {
  LinkView,
  SharedPhoto,
  SharedPhotoDetail,
  SharedPhotos,
  ShareZip,
} from '$contracts/ts/libraryWire';

const BASE = '/served/l1/photos';

/** What a visitor's page reads of an open link (`GET {V}/{link_id}`). */
export function linkView(over: Partial<LinkView> = {}): LinkView {
  return {
    link_id: 'l1',
    title: 'Portugal 2019',
    shared_by: 'Sam',
    details: 'coarse',
    allow_download: true,
    allow_upload: false,
    can_zip: true,
    n_photos: 2,
    expires_at: '2026-12-31T09:30:00Z',
    guest_name: null,
    upload_files_left: null,
    upload_bytes_left: null,
    sentence: 'Shared by Sam. This link works until December 31, 2026.',
    ...over,
  };
}

export function sharedPhoto(id: string, over: Partial<SharedPhoto> = {}): SharedPhoto {
  return {
    image_id: id,
    width: 4000,
    height: 3000,
    alt: `Photo ${id}`,
    thumbnail_url: `${BASE}/${id}/thumbnail`,
    preview_url: `${BASE}/${id}/preview`,
    full_url: `${BASE}/${id}/full`,
    download_url: `${BASE}/${id}/download`,
    media_kind: 'photo',
    duration_s: null,
    playback_url: null,
    picture_pending: false,
    taken: '2019-06-02T10:15:00',
    added_by: null,
    can_remove: false,
    ...over,
  };
}

export function sharedPhotos(
  photos: SharedPhoto[] = [sharedPhoto('p1'), sharedPhoto('p2')],
  over: Partial<SharedPhotos> = {},
): SharedPhotos {
  return {
    next_cursor: null,
    total: photos.length,
    total_capped: false,
    total_unknown: false,
    photos,
    ...over,
  };
}

export function photoDetail(
  id: string,
  over: Partial<SharedPhotoDetail> = {},
): SharedPhotoDetail {
  return {
    ...sharedPhoto(id),
    place: 'Lisbon, Portugal',
    position: [38.72, -9.14],
    camera: 'Canon EOS R6',
    lens: null,
    exposure: '1/250 s, f/8, ISO 100',
    file_name: null,
    people: [],
    plate_text: [],
    can_download: true,
    can_comment: false,
    liked_by_me: false,
    comment_max_length: 2000,
    ...over,
  };
}

export function shareZip(over: Partial<ShareZip> = {}): ShareZip {
  return {
    export_id: 'z1',
    state: 'running',
    state_label: 'Making the zip',
    n_photos: 2,
    progress_photos: 1,
    size_bytes: null,
    expires_at: null,
    file_url: null,
    sentence: 'The zip is being made.',
    ...over,
  };
}
