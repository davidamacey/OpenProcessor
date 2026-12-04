/**
 * The one request of a guest's upload: `POST /curation/s/{link_id}/upload`, the front's upload
 * dialect (multipart, one `images` part per photo). The page sends one photo per request so each
 * photo has its own served answer and the page can show progress and stop. The answer collapses
 * every outcome to accepted or refused (no word about duplicates), and a limit is a 413 with the
 * server's sentence.
 */
import { apiFetch, globalApi } from '$lib/api';
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';

const id = encodeURIComponent;

export interface UploadOutcome {
  accepted: boolean;
  /** The served reason of a refused photo; null for an accepted one. */
  text: string | null;
}

export async function uploadToLink(
  linkId: string,
  file: File,
  signal?: AbortSignal,
): Promise<UploadOutcome> {
  const body = new FormData();
  body.append('images', file, file.name);
  const answer = await apiFetch<CurationBatchIngestResponse>(
    `${globalApi()}/s/${id(linkId)}/upload`,
    { method: 'POST', body },
    signal,
    { global: true },
  );
  const result = answer.results[0];
  if (!result || result.status === 'failed') {
    return { accepted: false, text: result?.error ?? null };
  }
  return { accepted: true, text: null };
}
