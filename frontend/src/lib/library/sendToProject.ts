/**
 * Sending a library selection to a project, as the dialog drives it. A selection is a list of
 * parts (single photos, chosen months) and the server takes one part per request, so a dry run
 * is one call per part, summed, and the copy is one job per part. A new project is claimed by the
 * first request and the rest add to it straight away: the server runs the parts side by side and a
 * part waits for the project to be made, so every part is posted at once and the jobs are followed
 * together, as one progress.
 */
import type {
  LibrarySelection,
  SendToProjectJobResult,
  SendToProjectRequest,
  SendToProjectResponse,
} from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { postSendToProject } from '$lib/api_librarySend';
import { plural } from '$lib/format/plural';
import { followJob } from '$lib/jobs/followJob';

export type SendTarget = SendToProjectRequest['target'];

export interface SendCounts {
  photos: number;
  items: number;
  /** Kept stills of the selected videos that hold boxes: each is sent as a photo. */
  stills: number;
  /** The boxes on those stills; each becomes an item (0 when the objects are not sent). */
  stillBoxes: number;
  left: number;
  trashed: number;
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
    stills: answers.reduce((n, a) => n + a.n_video_stills, 0),
    stillBoxes: answers.reduce((n, a) => n + a.n_still_boxes, 0),
    left: answers.reduce((n, a) => n + a.n_left_out_by_rules, 0),
    trashed: answers.reduce((n, a) => n + a.n_left_out_trashed, 0),
    classes: Object.entries(classes).map(([class_name, count]) => ({
      class_name,
      count,
    })),
  };
}

/** What is sent, as the person reads it: "3 photos, 2 video stills and 7 objects". A count of
 *  zero is left out unless it would leave nothing to say; `objects` null leaves the objects out. */
export function sentWords(
  photos: number,
  stills: number,
  objects: number | null,
): string {
  const words: string[] = [];
  if (photos > 0 || stills === 0) words.push(plural(photos, 'photo'));
  if (stills > 0) words.push(plural(stills, 'video still'));
  if (objects !== null) words.push(plural(objects, 'object'));
  return words.length < 2
    ? words.join('')
    : `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`;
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

/** One status for the jobs of all parts: running while any part runs, then queued, else the first. */
export function combinedStatus(statuses: readonly string[]): string {
  for (const wanted of ['running', 'queued', 'cancelling']) {
    if (statuses.includes(wanted)) return wanted;
  }
  return statuses[0] ?? 'queued';
}

/** Adds what one part's job copied to the total (the classes are the same set for every part). */
function addResult(
  total: SendToProjectJobResult,
  r: Partial<SendToProjectJobResult>,
): void {
  total.n_photos_copied += r.n_photos_copied ?? 0;
  total.n_photos_failed += r.n_photos_failed ?? 0;
  total.n_items_copied += r.n_items_copied ?? 0;
  total.n_classes_copied = Math.max(total.n_classes_copied, r.n_classes_copied ?? 0);
  total.n_left_out_by_rules += r.n_left_out_by_rules ?? 0;
  total.n_video_stills_copied += r.n_video_stills_copied ?? 0;
  total.n_still_items_copied += r.n_still_items_copied ?? 0;
  total.n_video_stills_failed += r.n_video_stills_failed ?? 0;
}

/** Starts the copy of every part, then follows all the jobs to their end. `onStatus` is told the
 *  combined status as any job moves. */
export async function sendParts(
  parts: readonly LibrarySelection[],
  target: SendTarget,
  includeItems: boolean,
  onStatus: (status: string) => void,
): Promise<Sent> {
  const slug = 'new' in target ? target.new.slug : target.slug;
  const total: SendToProjectJobResult = {
    n_photos_copied: 0,
    n_photos_failed: 0,
    n_items_copied: 0,
    n_classes_copied: 0,
    n_left_out_by_rules: 0,
    n_video_stills_copied: 0,
    n_still_items_copied: 0,
    n_video_stills_failed: 0,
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
    const statuses = new Map<string, string>();
    const finished = await Promise.all(
      jobs.map((id) =>
        followJob(id, {
          onUpdate: (j) => {
            statuses.set(id, j.status);
            onStatus(combinedStatus([...statuses.values()]));
          },
        }),
      ),
    );
    for (const job of finished) {
      if (job.status !== 'completed' && job.status !== 'completed_with_errors') {
        return {
          ok: false,
          message:
            job.error_message ??
            'The photos were not all copied. Try sending them again.',
        };
      }
      addResult(total, (job.result ?? {}) as Partial<SendToProjectJobResult>);
    }
    return { ok: true, total, slug };
  } catch (e) {
    return { ok: false, message: apiErrorText(e) };
  }
}
