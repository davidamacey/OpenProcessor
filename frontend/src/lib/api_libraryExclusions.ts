/**
 * The library's exclusion routes (`{prefix}/library/exclusions/...`): the rules, what a rule
 * would do before it is saved, its coverage, the candidates waiting for a decision, the sweep
 * and the reset; plus the two reads the rule form needs (the holidays of the library's country)
 * and the library settings the "no visible face" switch writes. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  ExclusionCandidates,
  ExclusionCoverage,
  ExclusionCreated,
  ExclusionDecisionRequest,
  ExclusionPreview,
  ExclusionPreviewRequest,
  ExclusionResetRequest,
  ExclusionResetResponse,
  ExclusionRule,
  ExclusionRuleCreate,
  ExclusionRulePatch,
  ExclusionRules,
  Holidays,
  JobRefWire,
  LibraryOpResponse,
  LibrarySettings,
  LibrarySettingsPatch,
} from '$contracts/ts/libraryWire';

/** One page of candidates is at most this many photos. */
export const CANDIDATES_PAGE_LIMIT = 50;

const JSON_HEADERS = { 'content-type': 'application/json' };

function body(value: unknown): Pick<RequestInit, 'headers' | 'body'> {
  return { headers: JSON_HEADERS, body: JSON.stringify(value) };
}

/** `GET {L}/exclusions`: every rule of the library, with its served counts. */
export function getExclusions(signal?: AbortSignal): Promise<ExclusionRules> {
  return apiFetch<ExclusionRules>(`${scoped()}/library/exclusions`, {}, signal);
}

/** `POST {L}/exclusions`: a new rule; a person rule also starts a sweep. */
export function createExclusion(request: ExclusionRuleCreate): Promise<ExclusionCreated> {
  return apiFetch<ExclusionCreated>(`${scoped()}/library/exclusions`, {
    method: 'POST',
    ...body(request),
  });
}

/** `GET {L}/exclusions/{rule_id}`: one rule with the revision to edit against. */
export function getExclusion(
  ruleId: string,
  signal?: AbortSignal,
): Promise<ExclusionRule> {
  return apiFetch<ExclusionRule>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}`,
    {},
    signal,
  );
}

/** `PATCH {L}/exclusions/{rule_id}`: the level, on or off, or the note. */
export function patchExclusion(
  ruleId: string,
  patch: Partial<ExclusionRulePatch> & Pick<ExclusionRulePatch, 'expected_revision'>,
): Promise<ExclusionRule> {
  return apiFetch<ExclusionRule>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}`,
    {
      method: 'PATCH',
      ...body(patch),
    },
  );
}

/** `DELETE {L}/exclusions/{rule_id}`: everything the rule left out comes back on the next read. */
export function deleteExclusion(ruleId: string): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}`,
    { method: 'DELETE' },
  );
}

/** `POST {L}/exclusions/preview`: what a rule would do, before it is saved. */
export function previewExclusion(
  request: ExclusionPreviewRequest,
  signal?: AbortSignal,
): Promise<ExclusionPreview> {
  return apiFetch<ExclusionPreview>(
    `${scoped()}/library/exclusions/preview`,
    { method: 'POST', ...body(request) },
    signal,
  );
}

/** `GET {L}/exclusions/{rule_id}/coverage`: what the rule covers, what waits, and its audit. */
export function getExclusionCoverage(
  ruleId: string,
  signal?: AbortSignal,
): Promise<ExclusionCoverage> {
  return apiFetch<ExclusionCoverage>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}/coverage`,
    {},
    signal,
  );
}

/** `POST {L}/exclusions/{rule_id}/sweep`: looks for more photos the rule covers (a job). */
export function startExclusionSweep(ruleId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}/sweep`,
    { method: 'POST' },
  );
}

/** `GET {L}/exclusions/{rule_id}/candidates`: photos the rule might cover, best match first. */
export function getExclusionCandidates(
  ruleId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<ExclusionCandidates> {
  return apiFetch<ExclusionCandidates>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}/candidates${qs({
      cursor: query.cursor,
      limit: CANDIDATES_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `POST {L}/exclusions/{rule_id}/candidates/decide`: keep photos under the rule or release them. */
export function decideExclusionCandidates(
  ruleId: string,
  request: ExclusionDecisionRequest,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(
    `${scoped()}/library/exclusions/${encodeURIComponent(ruleId)}/candidates/decide`,
    { method: 'POST', ...body(request) },
  );
}

/** `POST {L}/exclusions/reset`: the rule count of a dry run, or every rule deleted. */
export function resetExclusions(
  request: ExclusionResetRequest,
): Promise<ExclusionResetResponse> {
  return apiFetch<ExclusionResetResponse>(`${scoped()}/library/exclusions/reset`, {
    method: 'POST',
    ...body(request),
  });
}

/** `GET {L}/holidays`: the holidays of the library's country in one year. */
export function getHolidays(year: number, signal?: AbortSignal): Promise<Holidays> {
  return apiFetch<Holidays>(`${scoped()}/library/holidays${qs({ year })}`, {}, signal);
}

/** `GET {L}/settings`: the library settings (the "no visible face" switch is one of them). */
export function getLibrarySettings(signal?: AbortSignal): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {}, signal);
}

/** `PATCH {L}/settings`: only the keys sent change, so a switch sends its own key. */
export function patchLibrarySettings(
  patch: Partial<LibrarySettingsPatch> & Pick<LibrarySettingsPatch, 'expected_revision'>,
): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {
    method: 'PATCH',
    ...body(patch),
  });
}
