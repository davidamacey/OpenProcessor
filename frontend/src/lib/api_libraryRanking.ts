/**
 * The ranking that learns (`{prefix}/library/memories_ranking`): its state and the sentences that
 * explain it, turning it on and resetting it. Not under `/library/memories/`, where a memory's id
 * would take the word.
 */
import { apiFetch, scoped } from '$lib/api';
import type { RankingPatch, RankingStatus } from '$contracts/ts/libraryWire';

/** `GET {L}/memories_ranking`: the state, the reason and the numbers behind it. */
export function getRanking(signal?: AbortSignal): Promise<RankingStatus> {
  return apiFetch<RankingStatus>(`${scoped()}/library/memories_ranking`, {}, signal);
}

/** `PATCH {L}/memories_ranking`: turn it on (only when offered) or reset it. */
export function patchRanking(body: RankingPatch): Promise<RankingStatus> {
  return apiFetch<RankingStatus>(`${scoped()}/library/memories_ranking`, {
    method: 'PATCH',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}
