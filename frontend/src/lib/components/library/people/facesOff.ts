/**
 * The people routes refuse with 409 `faces_off` while face recognition is off for the library or
 * the server. The refusal's own sentence is what the people screens show.
 */
import { apiErrorText, structuredDetail } from '$lib/api_errors';

/** The served sentence when `e` is the `faces_off` refusal, else null. */
export function facesOffMessage(e: unknown): string | null {
  const detail = structuredDetail<{ error: string; message: string }>(e);
  return detail?.error === 'faces_off' ? apiErrorText(e) : null;
}
