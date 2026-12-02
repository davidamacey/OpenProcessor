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

/** Findings per page of the health report and failed jobs per page of the jobs page. */
export const RUNNING_PAGE_LIMIT = 50;

/** `GET {L}/health_report`: the open findings, or (`closed`) the dismissed and resolved ones. */
export function getHealthReport(
  params: { closed: boolean; cursor: string | null },
  signal?: AbortSignal,
): Promise<HealthReport> {
  return apiFetch<HealthReport>(
    `${scoped()}/library/health_report${qs({
      closed: params.closed ? 'true' : undefined,
      cursor: params.cursor,
      limit: RUNNING_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `POST {L}/health_report/run`: starts the check now; answers its job. */
export function runHealthCheck(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/health_report/run`, {
    method: 'POST',
  });
}

/** `POST {L}/health_report/{finding_id}/dismiss`: hides a finding, or (`dismissed: false`) shows
 *  it again, which is the Undo. Answers the report as the open list now reads. */
export function setFindingDismissed(
  findingId: string,
  dismissed: boolean,
): Promise<HealthReport> {
  return apiFetch<HealthReport>(
    `${scoped()}/library/health_report/${encodeURIComponent(findingId)}/dismiss`,
    { method: 'POST', body: JSON.stringify({ dismissed }) },
  );
}

/** `GET {L}/queues`: the queues with their counts and the stages that can run again. */
export function getQueues(signal?: AbortSignal): Promise<Queues> {
  return apiFetch<Queues>(`${scoped()}/library/queues`, {}, signal);
}

/** `POST {L}/queues/{queue}/pause` and `/resume`: hold or release a queue for every library. */
export function setQueuePaused(queue: string, paused: boolean): Promise<Queues> {
  const name = encodeURIComponent(queue);
  return paused
    ? apiFetch<Queues>(`${scoped()}/library/queues/${name}/pause`, { method: 'POST' })
    : apiFetch<Queues>(`${scoped()}/library/queues/${name}/resume`, { method: 'POST' });
}

/** `POST {L}/queues/{queue}/clear_failed`: removes this library's failed jobs of the queue,
 *  after the served count is confirmed. */
export function clearFailedJobs(queue: string, confirmCount: number): Promise<Queues> {
  return apiFetch<Queues>(
    `${scoped()}/library/queues/${encodeURIComponent(queue)}/clear_failed`,
    { method: 'POST', body: JSON.stringify({ confirm_count: confirmCount }) },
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
  return apiFetch<JobRefWire>(`${scoped()}/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: 'POST',
  });
}

/** `POST {L}/stages/{stage}/run`: a stage again for the photos that miss it, or for all. */
export function runStage(stage: string, body: StageRunRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/library/stages/${encodeURIComponent(stage)}/run`,
    { method: 'POST', body: JSON.stringify(body) },
  );
}

/** `GET {L}/statistics`: the last snapshot, with its time. */
export function getStatistics(signal?: AbortSignal): Promise<LibraryStatistics> {
  return apiFetch<LibraryStatistics>(`${scoped()}/library/statistics`, {}, signal);
}

/** `POST {L}/statistics/refresh`: computes the snapshot again; answers its job. */
export function refreshStatistics(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/statistics/refresh`, {
    method: 'POST',
  });
}

/** `GET {L}/outbound`: every place the product can send data off this host, and its state. */
export function getOutbound(signal?: AbortSignal): Promise<Outbound> {
  return apiFetch<Outbound>(`${scoped()}/library/outbound`, {}, signal);
}
