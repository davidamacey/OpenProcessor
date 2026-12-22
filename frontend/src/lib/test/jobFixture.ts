/** A job read the test ends by hand, so "not yet ended" and "ended" can both be asserted. */
import type { JobStatus, JobView } from '$lib/types_jobs';

export function jobView(status: JobStatus, over: Partial<JobView> = {}): JobView {
  return { id: 'job-1', status, error_message: null, ...over } as JobView;
}

export function deferredJob() {
  let end!: (job: JobView) => void;
  const read = new Promise<JobView>((r) => (end = r));
  return {
    read,
    end: (status: JobStatus, error_message: string | null = null) =>
      end(jobView(status, { error_message })),
  };
}

export const startedRef = (kind_label: string) => ({
  kind: 'k',
  kind_label,
  id: 'job-1',
  label: 'thing',
  started_at: null,
});
