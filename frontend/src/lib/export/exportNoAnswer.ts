/**
 * An export build is one long request. When a gateway gives up on it (504) or the connection drops,
 * the server may still be writing the dataset, so the build is not known to have failed.
 */
import { ApiError, isNetworkFailure } from '$lib/api_errors';

export function exportMayStillRun(e: unknown): boolean {
  return (e instanceof ApiError && e.status === 504) || isNetworkFailure(e);
}

export const EXPORT_NO_ANSWER_TEXT =
  'No answer came back in time. The server may still be working on the export, so do not start ' +
  'it again yet. When it is done, it appears in the dataset versions on the Train page (reload ' +
  'that page).';
