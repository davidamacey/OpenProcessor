import { ApiError, structuredDetail } from '$lib/api_errors';

/** The served sentence of a 409 `encoder_mismatch` (the library's photos are of another search
 *  model than this install serves); `null` for any other failure. */
export function encoderMismatchMessage(e: unknown): string | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null;
  const d = structuredDetail(e);
  return d?.error === 'encoder_mismatch' ? d.message : null;
}
