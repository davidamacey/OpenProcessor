/**
 * The auto-label loop (`{prefix}/assist/loops`): start (a dry run by default),
 * list, read, the node table and a node's members, cancel, pause, resume, the budget edit, rollback, the metrics and the review queues.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  AssistLoopMetrics,
  AssistLoopRequest,
  AssistLoopState,
  LoopBudgetLimit,
  LoopMembersPage,
  LoopNodePage,
  LoopRollbackResponse,
  ReviewAnswer,
  ReviewDecisionIn,
  ReviewPage,
  ReviewQueue,
} from '$lib/types_assistLoop';

export function createAssistLoop(
  body: AssistLoopRequest,
  signal?: AbortSignal,
): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

export function listAssistLoops(
  opts: { active?: boolean; limit?: number } = {},
  signal?: AbortSignal,
): Promise<{ loops: AssistLoopState[] }> {
  return apiFetch<{ loops: AssistLoopState[] }>(
    `${scoped()}/assist/loops${qs({ active: opts.active, limit: opts.limit })}`,
    {},
    signal,
  );
}

export function getAssistLoop(
  loopId: string,
  signal?: AbortSignal,
): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}`,
    {},
    signal,
  );
}

export function listLoopNodes(
  loopId: string,
  opts: {
    level?: number;
    decision?: string;
    cursor?: string | null;
    limit?: number;
  } = {},
  signal?: AbortSignal,
): Promise<LoopNodePage> {
  return apiFetch<LoopNodePage>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/nodes${qs({
      level: opts.level,
      decision: opts.decision,
      cursor: opts.cursor,
      limit: opts.limit,
    })}`,
    {},
    signal,
  );
}

export function listLoopNodeMembers(
  loopId: string,
  nodePath: string,
  opts: { cursor?: string | null; limit?: number } = {},
  signal?: AbortSignal,
): Promise<LoopMembersPage> {
  return apiFetch<LoopMembersPage>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/nodes/${encodeURIComponent(nodePath)}/members${qs(
      {
        cursor: opts.cursor,
        limit: opts.limit,
      },
    )}`,
    {},
    signal,
  );
}

export function cancelAssistLoop(loopId: string): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/cancel`,
    { method: 'POST' },
  );
}

export function pauseAssistLoop(loopId: string): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/pause`,
    { method: 'POST' },
  );
}

export function editAssistLoopBudget(
  loopId: string,
  limits: LoopBudgetLimit[],
): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/budget`,
    { method: 'PATCH', body: JSON.stringify({ limits }) },
  );
}

export function resumeAssistLoop(loopId: string): Promise<AssistLoopState> {
  return apiFetch<AssistLoopState>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/resume`,
    { method: 'POST' },
  );
}

export function rollbackAssistLoop(
  loopId: string,
  body: { node_paths: string[] | null; dry_run: boolean },
): Promise<LoopRollbackResponse> {
  return apiFetch<LoopRollbackResponse>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/rollback`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  );
}

export function getAssistLoopMetrics(
  loopId: string,
  signal?: AbortSignal,
): Promise<AssistLoopMetrics> {
  return apiFetch<AssistLoopMetrics>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/metrics`,
    {},
    signal,
  );
}

export function getLoopReviewPage(
  loopId: string,
  queue: ReviewQueue,
  opts: { cursor?: string | null; limit?: number } = {},
  signal?: AbortSignal,
): Promise<ReviewPage> {
  return apiFetch<ReviewPage>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/review${qs({
      queue,
      cursor: opts.cursor,
      limit: opts.limit,
    })}`,
    {},
    signal,
  );
}

export function postLoopReviewDecisions(
  loopId: string,
  decisions: ReviewDecisionIn[],
  signal?: AbortSignal,
): Promise<ReviewAnswer> {
  return apiFetch<ReviewAnswer>(
    `${scoped()}/assist/loops/${encodeURIComponent(loopId)}/review`,
    { method: 'POST', body: JSON.stringify({ decisions }) },
    signal,
  );
}
