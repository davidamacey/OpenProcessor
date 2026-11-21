/**
 * Sending a library selection to a project, as the dialog drives it. A selection is a list of
 * parts (single photos, chosen months) and the server takes one part per request, so a dry run
 * is one call per part, summed, and the copy is one job per part, followed one after another.
 * A new project is made by the first request; the rest add to it.
 */
import type {
  LibrarySelection,
  SendToProjectJobResult,
  SendToProjectRequest,
  SendToProjectResponse,
} from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { postSendToProject } from '$lib/api_librarySend';
import { followJob } from '$lib/jobs/followJob';

export type SendTarget = SendToProjectRequest['target'];

export interface SendCounts {
  photos: number;
  items: number;
  left: number;
  classes: { class_name: string; count: number }[];
}

/** The dry runs of every part as one count. */
export function sumAnswers(answers: readonly SendToProjectResponse[]): SendCounts {
  const classes: Record<string, number> = {};
  for (const a of answers) {
    for (const c of a.classes)
      classes[c.class_name] = (classes[c.class_name] ?? 0) + c.count;
  }
  return {
    photos: answers.reduce((n, a) => n + a.n_photos, 0),
    items: answers.reduce((n, a) => n + a.n_items, 0),
    left: answers.reduce((n, a) => n + a.n_left_out_by_rules, 0),
    classes: Object.entries(classes).map(([class_name, count]) => ({
      class_name,
      count,
    })),
  };
}

/** What every part of the selection would copy, from the server's dry runs. */
export async function checkParts(
  parts: readonly LibrarySelection[],
  target: SendTarget,
  includeItems: boolean,
): Promise<SendCounts> {
  const answers = await Promise.all(
    parts.map((selection) =>
      postSendToProject({
        selection,
        target,
        include_items: includeItems,
        dry_run: true,
      }),
    ),
  );
  return sumAnswers(answers);
}

export type Sent =
  | { ok: true; total: SendToProjectJobResult; slug: string }
  | { ok: false; message: string };

/** Starts the copy of every part and follows each job to its end. `onStatus` is told the job's
 *  status as it moves. */
export async function sendParts(
  parts: readonly LibrarySelection[],
  target: SendTarget,
  includeItems: boolean,
  onStatus: (status: string) => void,
): Promise<Sent> {
  const slug = 'new' in target ? target.new.slug : target.slug;
  const total: SendToProjectJobResult = {
    n_photos_copied: 0,
    n_items_copied: 0,
    n_classes_copied: 0,
    n_left_out_by_rules: 0,
  };
  try {
    const jobs: string[] = [];
    for (const [i, selection] of parts.entries()) {
      const answer = await postSendToProject({
        selection,
        target: i === 0 ? target : { slug },
        include_items: includeItems,
        dry_run: false,
      });
      if (answer.job_id) jobs.push(answer.job_id);
    }
    for (const id of jobs) {
      const job = await followJob(id, { onUpdate: (j) => onStatus(j.status) });
      if (job.status !== 'completed' && job.status !== 'completed_with_errors') {
        return {
          ok: false,
          message:
            job.error_message ??
            'The photos were not all copied. Try sending them again.',
        };
      }
      const r = (job.result ?? {}) as Partial<SendToProjectJobResult>;
      total.n_photos_copied += r.n_photos_copied ?? 0;
      total.n_items_copied += r.n_items_copied ?? 0;
      total.n_classes_copied = Math.max(total.n_classes_copied, r.n_classes_copied ?? 0);
      total.n_left_out_by_rules += r.n_left_out_by_rules ?? 0;
    }
    return { ok: true, total, slug };
  } catch (e) {
    return { ok: false, message: apiErrorText(e) };
  }
}
