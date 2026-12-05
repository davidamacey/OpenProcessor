/**
 * The library's people routes (`{prefix}/library/people/...`): the people list, one person, the
 * person's faces and the suggestions waiting for a yes or a no, the writes (name, hide, cover,
 * confirm, reject, move, merge, split, forget) and the grouping run. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, resolveApiUrl, scoped } from '$lib/api';
import type {
  FaceActRequest,
  Faces,
  ForgetRequest,
  ForgetResponse,
  GroupingStatus,
  JobRefWire,
  PeopleMergeRequest,
  People,
  PeopleQuery,
  PeopleWriteResponse,
  Person,
  PersonPatch,
  ReviewCounts,
  SplitRequest,
  SplitResponse,
} from '$contracts/ts/libraryWire';

/** One page of people is at most this many cards. */
export const PEOPLE_PAGE_LIMIT = 60;
/** One page of faces is at most this many. */
export const FACES_PAGE_LIMIT = 60;

/** The JSON body of a write (`apiFetch` sets the content type). */
function json(body: unknown): Pick<RequestInit, 'body'> {
  return { body: JSON.stringify(body) };
}

/** `GET {L}/people`: one page of the people list, in the served order. */
export function getPeople(
  query: Pick<PeopleQuery, 'include_hidden' | 'named' | 'sort' | 'cursor' | 'limit'>,
  signal?: AbortSignal,
): Promise<People> {
  return apiFetch<People>(`${scoped()}/library/people${qs({ ...query })}`, {}, signal);
}

/** A person write: `birth_date` and `pinned` are left out to keep them; a value sets them and
 *  null clears `birth_date`. */
export type PersonWrite = Omit<PersonPatch, 'birth_date' | 'pinned'> &
  Partial<Pick<PersonPatch, 'birth_date' | 'pinned'>>;

/** `GET {L}/people/{person_id}`: the person with the counts and the revision to edit against. */
export function getPerson(id: string, signal?: AbortSignal): Promise<Person> {
  return apiFetch<Person>(
    `${scoped()}/library/people/${encodeURIComponent(id)}`,
    {},
    signal,
  );
}

/** `PATCH {L}/people/{person_id}`: a name, hidden or not, the cover face, the birth date. */
export function patchPerson(id: string, body: PersonWrite): Promise<Person> {
  return apiFetch<Person>(`${scoped()}/library/people/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    ...json(body),
  });
}

/** `GET {L}/people/{person_id}/faces`: the person's faces, all or in one state. */
export function getPersonFaces(
  id: string,
  query: { state: string | null; cursor: string | null; limit: number },
  signal?: AbortSignal,
): Promise<Faces> {
  return apiFetch<Faces>(
    `${scoped()}/library/people/${encodeURIComponent(id)}/faces${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/people/{person_id}/suggestions`: the faces in the review band, closest first. */
export function getPersonSuggestions(
  id: string,
  query: { cursor: string | null; limit: number },
  signal?: AbortSignal,
): Promise<Faces> {
  return apiFetch<Faces>(
    `${scoped()}/library/people/${encodeURIComponent(id)}/suggestions${qs({ ...query })}`,
    {},
    signal,
  );
}

/** The faces of a bulk act on a person's faces: by id, or by the list they are in (`select`, with
 *  the `expected_count` a dry run served when it is written). A dry run writes nothing. */
export type FaceBatch = Partial<
  Pick<FaceActRequest, 'face_ids' | 'select' | 'dry_run' | 'expected_count'>
>;

/** `POST {L}/people/{person_id}/faces/confirm` (these faces are this person) or `.../reject`
 *  (they are not). */
export function actOnFaces(
  verb: 'confirm' | 'reject',
  id: string,
  batch: FaceBatch,
): Promise<PeopleWriteResponse> {
  const person = `${scoped()}/library/people/${encodeURIComponent(id)}`;
  return apiFetch<PeopleWriteResponse>(
    verb === 'confirm' ? `${person}/faces/confirm` : `${person}/faces/reject`,
    { method: 'POST', ...json(batch) },
  );
}

/** `POST {L}/people/{person_id}/faces/move`: faces the person holds go to another person. */
export function moveFaces(
  id: string,
  intoPersonId: string,
  batch: FaceBatch,
): Promise<PeopleWriteResponse> {
  return apiFetch<PeopleWriteResponse>(
    `${scoped()}/library/people/${encodeURIComponent(id)}/faces/move`,
    { method: 'POST', ...json({ ...batch, into_person_id: intoPersonId }) },
  );
}

/** `POST {L}/people/merge`: the other people become one person. */
export function mergePeople(body: PeopleMergeRequest): Promise<Person> {
  return apiFetch<Person>(`${scoped()}/library/people/merge`, {
    method: 'POST',
    ...json(body),
  });
}

/** `POST {L}/people/{person_id}/split`: these faces leave for a new person. */
export function splitPerson(id: string, body: SplitRequest): Promise<SplitResponse> {
  return apiFetch<SplitResponse>(
    `${scoped()}/library/people/${encodeURIComponent(id)}/split`,
    { method: 'POST', ...json(body) },
  );
}

/** `POST {L}/people/{person_id}/forget`: the counts of a dry run, or the erasure job. */
export function forgetPerson(id: string, body: ForgetRequest): Promise<ForgetResponse> {
  return apiFetch<ForgetResponse>(
    `${scoped()}/library/people/${encodeURIComponent(id)}/forget`,
    { method: 'POST', ...json(body) },
  );
}

/** `POST {L}/people/purge`: the counts of removing every face the library found (a dry run), or
 *  with the counted number of faces the removal job. Refused (409) while face recognition is on. */
export function purgeFaces(body: ForgetRequest): Promise<ForgetResponse> {
  return apiFetch<ForgetResponse>(`${scoped()}/library/people/purge`, {
    method: 'POST',
    ...json(body),
  });
}

/** `GET {L}/people/grouping/status`: when faces were last grouped and how many wait. */
export function getGroupingStatus(signal?: AbortSignal): Promise<GroupingStatus> {
  return apiFetch<GroupingStatus>(
    `${scoped()}/library/people/grouping/status`,
    {},
    signal,
  );
}

/** `POST {L}/people/grouping/runs`: groups the faces not yet in a group. */
export function startGrouping(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/people/grouping/runs`, {
    method: 'POST',
    ...json({ mode: 'incremental' }),
  });
}

/** `GET {L}/people/review_counts`: what waits for the person (people to name, faces to review,
 *  faces in no group), each count as the list it opens counts. */
export function getReviewCounts(signal?: AbortSignal): Promise<ReviewCounts> {
  return apiFetch<ReviewCounts>(`${scoped()}/library/people/review_counts`, {}, signal);
}

/** The edge range the face thumbnail route serves (`size`, pinned to the contract by a test). */
export const FACE_SIZE_MIN = 32;
export const FACE_SIZE_MAX = 512;

/** The picture of a face at `size` px, kept inside the range the route serves (it answers 422 outside). */
export function faceSrc(url: string, size: number): string {
  const edge = Math.min(FACE_SIZE_MAX, Math.max(FACE_SIZE_MIN, size));
  return resolveApiUrl(`${url}${qs({ size: edge })}`);
}
