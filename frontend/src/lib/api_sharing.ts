/**
 * Every sharing route (chapter 15, `INTERFACE.md` section 11), in four groups by who calls
 * it: the library's owner (`{L}` = `{scoped()}/library`), the signed-in person's own
 * settings (`{U}` = `/curation/account`), a signed-in recipient (`{R}` = `/curation/shared`)
 * and a link visitor (`{V}` = `/curation/s`). Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 *
 * Every picture address comes from a served field (`thumbnail_url`, `preview_url`, ...);
 * nothing here builds one. A link key is sent only in the body of `openLink`, never in a path
 * or a query, so no log of the server holds it.
 */
import { apiFetch, globalApi, qs, scoped } from '$lib/api';
import type {
  AlbumShare,
  AlbumShareSettings,
  CommentCreate,
  GrantCreate,
  GrantEdit,
  GroupCreate,
  GroupEdit,
  GroupMembers,
  GuestName,
  JobRefWire,
  LikeCreate,
  LinkCreate,
  LinkEdit,
  LinkGate,
  LinkOpen,
  LinkPassword,
  LinkUploads,
  LinkView,
  NotificationPrefs,
  NotificationPrefsPut,
  PartnerCreate,
  PartnerEdit,
  PartnerLibrary,
  PartnerShare,
  PartnerShares,
  PersonLinks,
  RemoteAccess,
  ShareActivity,
  ShareActivityItem,
  ShareChoices,
  ShareLink,
  ShareLinkCreated,
  ShareLinks,
  ShareOptout,
  SharedAlbum,
  SharedAlbumEdit,
  SharedCopy,
  SharedOrder,
  SharedPartners,
  SharedPhotoDetail,
  SharedPhotos,
  SharedRemove,
  SharedWithMe,
  ShareZip,
  UnsubscribeView,
  UserGroup,
  UserGroups,
  UserPicks,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;
const GLOBAL = { global: true } as const;

const json = (method: string, body?: unknown): RequestInit =>
  body === undefined ? { method } : { method, body: JSON.stringify(body) };

const owner = (): string => `${scoped()}/library`;
const account = (): string => `${globalApi()}/account`;
const shared = (): string => `${globalApi()}/shared`;
const visitor = (): string => `${globalApi()}/s`;

// -- the owner: {L} -----------------------------------------------------------------

/** `GET {L}/shares/choices`: the roles, details, expiries and limits the dialogs offer. */
export function getShareChoices(signal?: AbortSignal): Promise<ShareChoices> {
  return apiFetch<ShareChoices>(`${owner()}/shares/choices`, {}, signal);
}

/** `GET {L}/albums/{album_id}/share` */
export function getAlbumShare(
  albumId: string,
  signal?: AbortSignal,
): Promise<AlbumShare> {
  return apiFetch<AlbumShare>(`${owner()}/albums/${id(albumId)}/share`, {}, signal);
}

/** `PUT {L}/albums/{album_id}/share`: what everyone of the share may do. */
export function putAlbumShare(
  albumId: string,
  body: AlbumShareSettings,
): Promise<AlbumShare> {
  return apiFetch<AlbumShare>(
    `${owner()}/albums/${id(albumId)}/share`,
    json('PUT', body),
  );
}

/** `POST {L}/albums/{album_id}/share/grants`: 422 `share_self`, `share_unknown_user`. */
export function addGrant(albumId: string, body: GrantCreate): Promise<AlbumShare> {
  return apiFetch<AlbumShare>(
    `${owner()}/albums/${id(albumId)}/share/grants`,
    json('POST', body),
  );
}

/** `PATCH {L}/albums/{album_id}/share/grants/{grant_id}` */
export function editGrant(
  albumId: string,
  grantId: string,
  body: GrantEdit,
): Promise<AlbumShare> {
  return apiFetch<AlbumShare>(
    `${owner()}/albums/${id(albumId)}/share/grants/${id(grantId)}`,
    json('PATCH', body),
  );
}

/** `DELETE {L}/albums/{album_id}/share/grants/{grant_id}` */
export function removeGrant(albumId: string, grantId: string): Promise<AlbumShare> {
  return apiFetch<AlbumShare>(
    `${owner()}/albums/${id(albumId)}/share/grants/${id(grantId)}`,
    json('DELETE'),
  );
}

/** `DELETE {L}/albums/{album_id}/share`: the grants, links and activity go with it. */
export function stopSharingAlbum(albumId: string): Promise<void> {
  return apiFetch<void>(`${owner()}/albums/${id(albumId)}/share`, json('DELETE'));
}

/** `POST {L}/shares/links`: 409 `share_public_url_missing`, `share_needs_https`; 422
 *  `share_slug_taken`, `share_slug_needs_password`, `share_details_refused`. */
export function createLink(body: LinkCreate): Promise<ShareLinkCreated> {
  return apiFetch<ShareLinkCreated>(`${owner()}/shares/links`, json('POST', body));
}

/** `GET {L}/shares/links`: a keyset page, newest first; `shareId` narrows it to one album. */
export function listLinks(
  query: { shareId?: string | null; after?: string | null; limit?: number },
  signal?: AbortSignal,
): Promise<ShareLinks> {
  return apiFetch<ShareLinks>(
    `${owner()}/shares/links${qs({
      share_id: query.shareId,
      after: query.after,
      limit: query.limit,
    })}`,
    {},
    signal,
  );
}

/** `PATCH {L}/shares/links/{link_id}` */
export function editLink(linkId: string, body: LinkEdit): Promise<ShareLink> {
  return apiFetch<ShareLink>(
    `${owner()}/shares/links/${id(linkId)}`,
    json('PATCH', body),
  );
}

/** `POST {L}/shares/links/{link_id}/rotate`: a new address; the old one stops working. */
export function rotateLink(linkId: string): Promise<ShareLinkCreated> {
  return apiFetch<ShareLinkCreated>(
    `${owner()}/shares/links/${id(linkId)}/rotate`,
    json('POST'),
  );
}

/** `DELETE {L}/shares/links/{link_id}` */
export function revokeLink(linkId: string): Promise<void> {
  return apiFetch<void>(`${owner()}/shares/links/${id(linkId)}`, json('DELETE'));
}

/** `GET {L}/shares/links/{link_id}/uploads`: what guests added through a link. */
export function getLinkUploads(
  linkId: string,
  signal?: AbortSignal,
): Promise<LinkUploads> {
  return apiFetch<LinkUploads>(
    `${owner()}/shares/links/${id(linkId)}/uploads`,
    {},
    signal,
  );
}

/** `DELETE {L}/shares/links/{link_id}/uploads`: 202, the guests' photos go to the trash. */
export function removeLinkUploads(linkId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${owner()}/shares/links/${id(linkId)}/uploads`,
    json('DELETE'),
  );
}

/** `GET {L}/partners` */
export function listPartners(signal?: AbortSignal): Promise<PartnerShares> {
  return apiFetch<PartnerShares>(`${owner()}/partners`, {}, signal);
}

/** `POST {L}/partners` */
export function addPartner(body: PartnerCreate): Promise<PartnerShare> {
  return apiFetch<PartnerShare>(`${owner()}/partners`, json('POST', body));
}

/** `PATCH {L}/partners/{partner_id}` */
export function editPartner(partnerId: string, body: PartnerEdit): Promise<PartnerShare> {
  return apiFetch<PartnerShare>(
    `${owner()}/partners/${id(partnerId)}`,
    json('PATCH', body),
  );
}

/** `DELETE {L}/partners/{partner_id}` */
export function revokePartner(partnerId: string): Promise<void> {
  return apiFetch<void>(`${owner()}/partners/${id(partnerId)}`, json('DELETE'));
}

const person = (personId: string): string => `${owner()}/people/${id(personId)}`;

/** `GET {L}/people/{person_id}/links`: the shared people this person may be the same as. */
export function getPersonLinks(
  personId: string,
  signal?: AbortSignal,
): Promise<PersonLinks> {
  return apiFetch<PersonLinks>(`${person(personId)}/links`, {}, signal);
}

/** `POST {L}/people/{person_id}/links/find`: 202, looks for the same person in the shares. */
export function findPersonLinks(personId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${person(personId)}/links/find`, json('POST'));
}

/** `POST {L}/people/{person_id}/links/{link_id}/accept` */
export function acceptPersonLink(personId: string, linkId: string): Promise<PersonLinks> {
  return apiFetch<PersonLinks>(
    `${person(personId)}/links/${id(linkId)}/accept`,
    json('POST'),
  );
}

/** `POST {L}/people/{person_id}/links/{link_id}/refuse` */
export function refusePersonLink(personId: string, linkId: string): Promise<PersonLinks> {
  return apiFetch<PersonLinks>(
    `${person(personId)}/links/${id(linkId)}/refuse`,
    json('POST'),
  );
}

/** `DELETE {L}/people/{person_id}/links/{link_id}`: undo an accept or a refusal. */
export function removePersonLink(personId: string, linkId: string): Promise<PersonLinks> {
  return apiFetch<PersonLinks>(`${person(personId)}/links/${id(linkId)}`, json('DELETE'));
}

/** `PUT {L}/people/{person_id}/share_optout`: never proposed, never named in a share. */
export function putShareOptout(
  personId: string,
  body: ShareOptout,
): Promise<PersonLinks> {
  return apiFetch<PersonLinks>(`${person(personId)}/share_optout`, json('PUT', body));
}

// -- the signed-in person's own settings: {U} -------------------------------------------

/** `GET {U}/groups` */
export function listGroups(signal?: AbortSignal): Promise<UserGroups> {
  return apiFetch<UserGroups>(`${account()}/groups`, {}, signal, GLOBAL);
}

/** `POST {U}/groups` */
export function createGroup(body: GroupCreate): Promise<UserGroup> {
  return apiFetch<UserGroup>(
    `${account()}/groups`,
    json('POST', body),
    undefined,
    GLOBAL,
  );
}

/** `PATCH {U}/groups/{group_id}` */
export function renameGroup(groupId: string, body: GroupEdit): Promise<UserGroup> {
  return apiFetch<UserGroup>(
    `${account()}/groups/${id(groupId)}`,
    json('PATCH', body),
    undefined,
    GLOBAL,
  );
}

/** `DELETE {U}/groups/{group_id}` */
export function deleteGroup(groupId: string): Promise<void> {
  return apiFetch<void>(
    `${account()}/groups/${id(groupId)}`,
    json('DELETE'),
    undefined,
    GLOBAL,
  );
}

/** `PUT {U}/groups/{group_id}/members`: the whole member list. */
export function putGroupMembers(groupId: string, body: GroupMembers): Promise<UserGroup> {
  return apiFetch<UserGroup>(
    `${account()}/groups/${id(groupId)}/members`,
    json('PUT', body),
    undefined,
    GLOBAL,
  );
}

/** `GET {U}/people?q=`: active people whose name starts with the text, at most 20. */
export function findPeople(q: string, signal?: AbortSignal): Promise<UserPicks> {
  return apiFetch<UserPicks>(`${account()}/people${qs({ q })}`, {}, signal, GLOBAL);
}

/** `GET {U}/notifications` */
export function getNotifications(signal?: AbortSignal): Promise<NotificationPrefs> {
  return apiFetch<NotificationPrefs>(`${account()}/notifications`, {}, signal, GLOBAL);
}

/** `PUT {U}/notifications`: only the kinds named change. */
export function putNotifications(body: NotificationPrefsPut): Promise<NotificationPrefs> {
  return apiFetch<NotificationPrefs>(
    `${account()}/notifications`,
    json('PUT', body),
    undefined,
    GLOBAL,
  );
}

/** `GET /curation/notifications/unsubscribe/{token}`: what the confirmation page asks. */
export function getUnsubscribe(
  token: string,
  signal?: AbortSignal,
): Promise<UnsubscribeView> {
  return apiFetch<UnsubscribeView>(
    `${globalApi()}/notifications/unsubscribe/${id(token)}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET /curation/server/remote_access` (admin): the checks, each with its sentence. */
export function getRemoteAccess(signal?: AbortSignal): Promise<RemoteAccess> {
  return apiFetch<RemoteAccess>(
    `${globalApi()}/server/remote_access`,
    {},
    signal,
    GLOBAL,
  );
}

// -- a signed-in recipient: {R} ----------------------------------------------------------

const sharedAlbum = (shareId: string): string => `${shared()}/albums/${id(shareId)}`;

/** `GET {R}`: the albums shared with the signed-in person. */
export function getSharedWithMe(signal?: AbortSignal): Promise<SharedWithMe> {
  return apiFetch<SharedWithMe>(shared(), {}, signal, GLOBAL);
}

/** `GET {R}/partners` */
export function getSharedPartners(signal?: AbortSignal): Promise<SharedPartners> {
  return apiFetch<SharedPartners>(`${shared()}/partners`, {}, signal, GLOBAL);
}

/** `GET {R}/albums/{share_id}` */
export function getSharedAlbum(
  shareId: string,
  signal?: AbortSignal,
): Promise<SharedAlbum> {
  return apiFetch<SharedAlbum>(sharedAlbum(shareId), {}, signal, GLOBAL);
}

/** `GET {R}/albums/{share_id}/photos` */
export function getSharedPhotos(
  shareId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SharedPhotos> {
  return apiFetch<SharedPhotos>(
    `${sharedAlbum(shareId)}/photos${qs({ cursor })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET {R}/albums/{share_id}/photos/{image_id}` */
export function getSharedPhoto(
  shareId: string,
  imageId: string,
  signal?: AbortSignal,
): Promise<SharedPhotoDetail> {
  return apiFetch<SharedPhotoDetail>(
    `${sharedAlbum(shareId)}/photos/${id(imageId)}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `PATCH {R}/albums/{share_id}` (editor): title, description, cover; 409 on a stale revision. */
export function editSharedAlbum(
  shareId: string,
  body: SharedAlbumEdit,
): Promise<SharedAlbum> {
  return apiFetch<SharedAlbum>(
    sharedAlbum(shareId),
    json('PATCH', body),
    undefined,
    GLOBAL,
  );
}

/** `PUT {R}/albums/{share_id}/order` (editor) */
export function orderSharedAlbum(
  shareId: string,
  body: SharedOrder,
): Promise<SharedAlbum> {
  return apiFetch<SharedAlbum>(
    `${sharedAlbum(shareId)}/order`,
    json('PUT', body),
    undefined,
    GLOBAL,
  );
}

/** `DELETE {R}/albums/{share_id}/photos`: out of the album only, never the trash. */
export function removeSharedPhotos(
  shareId: string,
  body: SharedRemove,
): Promise<SharedAlbum> {
  return apiFetch<SharedAlbum>(
    `${sharedAlbum(shareId)}/photos`,
    json('DELETE', body),
    undefined,
    GLOBAL,
  );
}

/** `POST {R}/albums/{share_id}/copy`: 202, a selection of the person's own library. */
export function copyToSharedAlbum(
  shareId: string,
  body: SharedCopy,
): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${sharedAlbum(shareId)}/copy`,
    json('POST', body),
    undefined,
    GLOBAL,
  );
}

/** `DELETE {R}/albums/{share_id}/membership`: leave the album. */
export function leaveSharedAlbum(shareId: string): Promise<void> {
  return apiFetch<void>(
    `${sharedAlbum(shareId)}/membership`,
    json('DELETE'),
    undefined,
    GLOBAL,
  );
}

/** `GET {R}/albums/{share_id}/activity` */
export function getShareActivity(
  shareId: string,
  after: string | null,
  signal?: AbortSignal,
): Promise<ShareActivity> {
  return apiFetch<ShareActivity>(
    `${sharedAlbum(shareId)}/activity${qs({ after })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `POST {R}/albums/{share_id}/activity`: a comment or a like. */
export function postShareActivity(
  shareId: string,
  body: CommentCreate | LikeCreate,
): Promise<ShareActivityItem> {
  return apiFetch<ShareActivityItem>(
    `${sharedAlbum(shareId)}/activity`,
    json('POST', body),
    undefined,
    GLOBAL,
  );
}

/** `DELETE {R}/albums/{share_id}/activity/{activity_id}` */
export function deleteShareActivity(shareId: string, activityId: string): Promise<void> {
  return apiFetch<void>(
    `${sharedAlbum(shareId)}/activity/${id(activityId)}`,
    json('DELETE'),
    undefined,
    GLOBAL,
  );
}

/** `GET {R}/partners/{partner_id}` */
export function getPartnerLibrary(
  partnerId: string,
  signal?: AbortSignal,
): Promise<PartnerLibrary> {
  return apiFetch<PartnerLibrary>(
    `${shared()}/partners/${id(partnerId)}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET {R}/partners/{partner_id}/photos` */
export function getPartnerPhotos(
  partnerId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SharedPhotos> {
  return apiFetch<SharedPhotos>(
    `${shared()}/partners/${id(partnerId)}/photos${qs({ cursor })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET {R}/partners/{partner_id}/photos/{image_id}` */
export function getPartnerPhoto(
  partnerId: string,
  imageId: string,
  signal?: AbortSignal,
): Promise<SharedPhotoDetail> {
  return apiFetch<SharedPhotoDetail>(
    `${shared()}/partners/${id(partnerId)}/photos/${id(imageId)}`,
    {},
    signal,
    GLOBAL,
  );
}

// -- a link visitor: {V} -----------------------------------------------------------------

/** `POST {V}/open`: the key (from the address fragment) or the custom address, in the body. */
export function openLink(body: LinkOpen): Promise<LinkGate> {
  return apiFetch<LinkGate>(`${visitor()}/open`, json('POST', body), undefined, GLOBAL);
}

/** `POST {V}/{link_id}/password` */
export function sendLinkPassword(linkId: string, body: LinkPassword): Promise<LinkGate> {
  return apiFetch<LinkGate>(
    `${visitor()}/${id(linkId)}/password`,
    json('POST', body),
    undefined,
    GLOBAL,
  );
}

/** `PUT {V}/{link_id}/me`: the name a guest's uploads are shown under. */
export function putGuestName(linkId: string, body: GuestName): Promise<LinkGate> {
  return apiFetch<LinkGate>(
    `${visitor()}/${id(linkId)}/me`,
    json('PUT', body),
    undefined,
    GLOBAL,
  );
}

/** `GET {V}/{link_id}`: 404 means the visit's cookie is gone; the page asks to open it again. */
export function getLinkView(linkId: string, signal?: AbortSignal): Promise<LinkView> {
  return apiFetch<LinkView>(`${visitor()}/${id(linkId)}`, {}, signal, GLOBAL);
}

/** `GET {V}/{link_id}/photos` */
export function getLinkPhotos(
  linkId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SharedPhotos> {
  return apiFetch<SharedPhotos>(
    `${visitor()}/${id(linkId)}/photos${qs({ cursor })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET {V}/{link_id}/photos/{image_id}` */
export function getLinkPhoto(
  linkId: string,
  imageId: string,
  signal?: AbortSignal,
): Promise<SharedPhotoDetail> {
  return apiFetch<SharedPhotoDetail>(
    `${visitor()}/${id(linkId)}/photos/${id(imageId)}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `POST {V}/{link_id}/zip`: 202, the zip's job. */
export function startLinkZip(linkId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${visitor()}/${id(linkId)}/zip`,
    json('POST'),
    undefined,
    GLOBAL,
  );
}

/** `GET {V}/{link_id}/zip/{export_id}`: the zip's state; `file_url` is served when ready. */
export function getLinkZip(
  linkId: string,
  exportId: string,
  signal?: AbortSignal,
): Promise<ShareZip> {
  return apiFetch<ShareZip>(
    `${visitor()}/${id(linkId)}/zip/${id(exportId)}`,
    {},
    signal,
    GLOBAL,
  );
}
