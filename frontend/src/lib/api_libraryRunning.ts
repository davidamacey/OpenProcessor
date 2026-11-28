/**
 * The library's running-it routes: the health report, the queues and the stages that can run
 * again, the statistics snapshot and what leaves this host (`{prefix}/library/health_report`,
 * `queues`, `stages`, `statistics`, `outbound`), plus the project's failed jobs and the retry of
 * one. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  HealthReport,
  JobRefWire,
  LibraryStatistics,
  Outbound,
  Queues,
  StageRunRequest,
} from '$contracts/ts/libraryWire';
import type { JobPage } from '$lib/types_jobs';

const JSON_HEADERS = { 'content-type': 'application/json' };

/** Findings per page of the health report and failed jobs per page of the jobs page. */
export const RUNNING_PAGE_LIMIT = 50;

function post(path: string, body?: unknown): RequestInit & { method: 'POST' } {
  return body === undefined
    ? { method: 'POST' }
    : { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body) };
}

/** `GET {L}/health_report`: the open findings, or (`closed`) the dismissed and resolved ones. */
export function getHealthReport(
  params: { closed: boolean; cursor: string | null },
  signal?: AbortSignal,
): Promise<HealthReport> {
  const query = qs({
    closed: params.closed ? 'true' : undefined,
    cursor: params.cursor,
    limit: RUNNING_PAGE_LIMIT,
  });
  return apiFetch<HealthReport>(`${scoped()}/library/health_report${query}`, {}, signal);
}

/** `POST {L}/health_report/run`: starts the check now; answers its job. */
export function runHealthCheck(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/health_report/run`, post(''));
}

/** `POST {L}/health_report/{finding_id}/dismiss`: hides a finding, or (`dismissed: false`) shows
 *  it again, which is the Undo. Answers the report as the open list now reads. */
export function setFindingDismissed(
  findingId: string,
  dismissed: boolean,
): Promise<HealthReport> {
  return apiFetch<HealthReport>(
    `${scoped()}/library/health_report/${encodeURIComponent(findingId)}/dismiss`,
    post('', { dismissed }),
  );
}

/** `GET {L}/queues`: the queues with their counts and the stages that can run again. */
export function getQueues(signal?: AbortSignal): Promise<Queues> {
  return apiFetch<Queues>(`${scoped()}/library/queues`, {}, signal);
}

/** `POST {L}/queues/{queue}/pause` and `/resume`: hold or release a queue for every library. */
export function setQueuePaused(queue: string, paused: boolean): Promise<Queues> {
  return apiFetch<Queues>(
    `${scoped()}/library/queues/${encodeURIComponent(queue)}/${paused ? 'pause' : 'resume'}`,
    post(''),
  );
}

/** `POST {L}/queues/{queue}/clear_failed`: removes this library's failed jobs of the queue,
 *  after the served count is confirmed. */
export function clearFailedJobs(queue: string, confirmCount: number): Promise<Queues> {
  return apiFetch<Queues>(
    `${scoped()}/library/queues/${encodeURIComponent(queue)}/clear_failed`,
    post('', { confirm_count: confirmCount }),
  );
}

/** `GET /jobs?status=failed`: this project's failed jobs, newest first. */
export function getFailedJobs(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<JobPage> {
  return apiFetch<JobPage>(
    `${scoped()}/jobs${qs({ status: 'failed', limit: RUNNING_PAGE_LIMIT, cursor })}`,
    {},
    signal,
  );
}

/** `POST /jobs/{job_id}/retry`: a failed job again, as a new job. */
export function retryJob(jobId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/jobs/${encodeURIComponent(jobId)}/retry`,
    post(''),
  );
}

/** `POST {L}/stages/{stage}/run`: a stage again for the photos that miss it, or for all. */
export function runStage(stage: string, body: StageRunRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/library/stages/${encodeURIComponent(stage)}/run`,
    post('', body),
  );
}

/** `GET {L}/statistics`: the last snapshot, with its time. */
export function getStatistics(signal?: AbortSignal): Promise<LibraryStatistics> {
  return apiFetch<LibraryStatistics>(`${scoped()}/library/statistics`, {}, signal);
}

/** `POST {L}/statistics/refresh`: computes the snapshot again; answers its job. */
export function refreshStatistics(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/statistics/refresh`, post(''));
}

/** `GET {L}/outbound`: every place the product can send data off this host, and its state. */
export function getOutbound(signal?: AbortSignal): Promise<Outbound> {
  return apiFetch<Outbound>(`${scoped()}/library/outbound`, {}, signal);
}
